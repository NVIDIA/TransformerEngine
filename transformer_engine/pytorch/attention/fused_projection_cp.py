# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Experimental fusion of MHA projections with context-parallel communication.

At the MHA level, projection with CP combines the QKV and output projections with
their context-parallel exchanges. This implementation supports all-to-all (A2A).
For each selected projection, the optional MegaUP library fuses GEMM and A2A.
Its peer-write kernels perform GEMM then A2A for QKV forward and the output input
gradient. Its pull kernels perform A2A then GEMM for output forward and the QKV
input gradient. TE plans the exchanges and computes weight gradients with its GEMM.

To use projection fusion in training, set max_local_tokens in set_context_parallel_group()
at the start. The workspace capacity stays the same throughout the training run.
Each projection allocates its workspace on first eligible use. Layers on the same CP
group and device reuse it when the projection width matches and the local tokens fit.
During an iteration, layers can reuse the THD metadata because they usually see the
same packed sequence boundaries. The CP group shares the QKV and output fusion choices
and workspaces. Each layer still decides whether its inputs can use those fusions,
and each forward saves the route and operands its backward will use. All CP ranks must
follow the same route.

With an active fusion plan, MHA puts exchanged QKV in sequence order (original token
order within each sequence) before RoPE and attention. It groups the attention output
by CP rank before the output projection, so the all-to-all can return tokens to their
owners. A disabled projection uses its native module and a separate A2A under this
plan. Without a plan, native attention handles CP communication.
"""

from importlib import import_module

from packaging.version import InvalidVersion, Version as PkgVersion
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single
import transformer_engine_torch as tex

from transformer_engine.pytorch.distributed_weight import is_distributed_weight
from transformer_engine.pytorch.module import LayerNormLinear, Linear
from transformer_engine.pytorch.cpp_extensions import general_gemm
from transformer_engine.pytorch.quantization import FP8GlobalStateManager
from transformer_engine.pytorch.cpu_offload import is_cpu_offload_enabled
from transformer_engine.pytorch.constants import CPLoadBalancingStrategy, _FusedProjectionsWithCP
from transformer_engine.debug.pytorch.debug_state import TEDebugState
from ..module._common import apply_normalization
from .dot_product_attention.context_parallel import (
    get_seq_chunk_ids_for_reordering_before_attn,
    thd_cp_rank_order_to_sequence_order,
    thd_sequence_order_to_cp_rank_order,
)


# CP group -> [QKV, output]. Each workspace is allocated collectively on first use.
_RUNTIMES = {}
_GROUP_SETTINGS = {}
_THD_METADATA = {}

_MIN_MEGAUP_VERSION = PkgVersion("0.4.0.dev0")
_REQUIRED_MEGAUP_EXPORTS = (
    "initialize_runtime",
    "peer_write_gemm_thd",
    "prepare_peer_write_gemm_thd",
    "prepare_headshard_pull_gemm_thd",
)


def _load_megaup():
    """Load the optional kernel library before allocating a projection workspace."""
    module = import_module("mega_up")
    version = getattr(module, "__version__", None)
    try:
        installed = PkgVersion(version)
    except (TypeError, InvalidVersion) as error:
        raise ImportError(f"Invalid mega_up.__version__: {version!r}") from error
    if installed < _MIN_MEGAUP_VERSION:
        raise ImportError(f"Found mega_up {installed}, need >= {_MIN_MEGAUP_VERSION}")
    for name in _REQUIRED_MEGAUP_EXPORTS:
        if not callable(getattr(module, name, None)):
            raise ImportError(f"mega_up {installed} is missing callable {name}")
    return module


def _group_mask(group):
    """Return the choices shared by layers bound to this CP group."""
    return (
        _GROUP_SETTINGS.get(group, (0, None, 0))[0] if isinstance(group, dist.ProcessGroup) else 0
    )


def _configure_group(group, qkv, out, max_local_tokens):
    """Agree on explicit projection choices before publishing this group's settings."""
    if not isinstance(group, dist.ProcessGroup):
        raise TypeError("Projection CP fusion requires a process group")
    previous, capacity, generation = _GROUP_SETTINGS.get(
        group, (_FusedProjectionsWithCP(0), None, 0)
    )
    mask = previous
    explicit = qkv is not None or out is not None
    error = None
    for enabled, bit in ((qkv, _FusedProjectionsWithCP.QKV), (out, _FusedProjectionsWithCP.OUT)):
        if enabled is not None:
            if not isinstance(enabled, bool):
                error = (TypeError, "Projection CP fusion switches must be booleans")
                break
            mask = mask | bit if enabled else mask & ~bit
    if max_local_tokens is not None:
        if (
            isinstance(max_local_tokens, bool)
            or not isinstance(max_local_tokens, int)
            or max_local_tokens <= 0
        ):
            error = (ValueError, "max_local_tokens must be a positive integer")
        elif capacity is not None and capacity != max_local_tokens:
            error = (ValueError, "max_local_tokens must match the CP group's configured capacity")
        else:
            capacity = max_local_tokens
    if mask and capacity is None and error is None:
        error = (ValueError, "Set max_local_tokens before enabling projection CP fusion")
    if explicit:
        record = (int(mask), capacity, error)
        records = [None] * dist.get_world_size(group)
        dist.all_gather_object(records, record, group=group)
        if any(peer != record for peer in records):
            raise ValueError("Projection CP fusion settings must match on all CP ranks")
    if error:
        error_type, message = error
        raise error_type(message)
    # A layer may never run while all projections are disabled.
    _GROUP_SETTINGS[group] = (mask, capacity, generation + int(bool(mask & ~previous)))


class _THDReorder(torch.autograd.Function):
    """Reuse TE's THD permutation with its explicit inverse in autograd."""

    @staticmethod
    def forward(ctx, x, cu_seqlens, cp, to_sequence):
        """Reorder QKV for attention or the attention output for projection."""
        ctx.save_for_backward(cu_seqlens)
        ctx.cp = cp
        ctx.to_sequence = to_sequence
        reorder = (
            thd_cp_rank_order_to_sequence_order
            if to_sequence
            else thd_sequence_order_to_cp_rank_order
        )
        return reorder(x.contiguous(), cu_seqlens, cp)

    @staticmethod
    def backward(ctx, grad):
        """Restore the incoming gradient to the original token order."""
        (cu_seqlens,) = ctx.saved_tensors
        inverse = (
            thd_sequence_order_to_cp_rank_order
            if ctx.to_sequence
            else thd_cp_rank_order_to_sequence_order
        )
        return inverse(grad.contiguous(), cu_seqlens, ctx.cp), None, None, None


def _linear_supported(linear):
    """Check this native module's eligibility on the calling rank."""
    from transformer_engine.pytorch.utils import (
        torch_is_autocast_gpu_enabled,
        torch_get_autocast_gpu_dtype,
    )

    weight = getattr(linear, "weight", None)
    return (
        type(linear) in (Linear, LayerNormLinear)
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and not is_distributed_weight(weight)
        and not torch.compiler.is_compiling()
        and not FP8GlobalStateManager.is_fp8_enabled()
        and not FP8GlobalStateManager.is_fp8_calibration()
        and not TEDebugState.debug_enabled
        and not is_cpu_offload_enabled()
        and (
            not torch_is_autocast_gpu_enabled() or torch_get_autocast_gpu_dtype() == torch.bfloat16
        )
        and not linear.use_bias
        and linear.tp_size == 1
        and not linear.sequence_parallel
        and linear.fsdp_group is None
        and not linear.is_fsdp2
        and not linear.fuse_wgrad_accumulation
        and not linear.wgrad_store.delay_wgrad_compute()
        and not any(
            getattr(linear, name)
            for name in (
                "ub_overlap_ag_fprop",
                "ub_overlap_rs_fprop",
                "ub_overlap_ag_dgrad",
                "ub_overlap_rs_dgrad",
                "ub_bulk_dgrad",
                "ub_bulk_wgrad",
            )
        )
    )


def _exchange(x, group, cp, to_heads):
    """Exchange local tokens for local heads, or restore local tokens in the inverse direction."""
    rows, width = x.shape
    if to_heads:
        send = x.reshape(rows, cp, width // cp).transpose(0, 1).contiguous()
    else:
        send = x.contiguous().view(cp, rows // cp, width)
    recv = torch.empty_like(send)
    recv = all_to_all_single(recv, send, group=group)
    return recv.flatten(0, 1) if to_heads else recv.transpose(0, 1).reshape(rows // cp, cp * width)


class _ProjectionCPFusionRunner:
    """Run one projection using the choices captured by its forward graph.

    Peer runs GEMM then A2A for QKV forward and output input gradient.
    Pull runs A2A then GEMM for output forward and QKV input gradient.
    """

    def __init__(
        self,
        runtime,
        is_qkv,
        head_dim=128,
        interleave_heads=None,
        validate_group=True,
        validation_state=None,
        peer_cache=None,
        *,
        group,
        cp,
    ):
        if head_dim <= 0 or (interleave_heads is not None and interleave_heads <= 0):
            raise ValueError("CP projection head dimensions must be positive")
        self.group, self.cp = group, cp
        self.runtime, self.is_qkv, self.head_dim = runtime, is_qkv, head_dim
        self.interleave_heads = interleave_heads
        self.validate_group, self.validation_state = validate_group, validation_state
        self.peer_cache = peer_cache

    def validate(self, linear, x):
        """Raise ValueError if the module or its 2-D input cannot use this runner."""
        weight = getattr(linear, "weight", None)
        if not (
            _linear_supported(linear)
            and type(x) in (torch.Tensor, torch.nn.Parameter)
            and x.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and x.dtype == weight.dtype == torch.bfloat16
            and x.device == weight.device
            and x.ndim == 2
        ):
            raise ValueError(
                "CP projections require eager BF16 TP1 plain weights without auxiliary features"
            )
        n, k = weight.shape
        p, d = self.cp, self.head_dim
        if k % d or n % d or (n if self.is_qkv else k) % (p * d):
            raise ValueError("CP projection weights must contain whole heads per rank")
        if self.interleave_heads is not None and n != 3 * self.interleave_heads * d:
            raise ValueError("CP QKV packing does not match the weight rows")
        if x.shape[1] != (k if self.is_qkv else k // self.cp):
            raise ValueError("CP projection input width does not match the weight")
        if not self.is_qkv and x.shape[0] % self.cp:
            raise ValueError("CP projection input rows must be divisible by CP size")

    def _pull(self, weight, x):
        from mega_up import prepare_headshard_pull_gemm_thd

        n, k = weight.shape
        d, p = self.head_dim, self.cp
        # Each prepared Pull owns its output and materialized input for this graph.
        pull = prepare_headshard_pull_gemm_thd(
            weight.detach(),
            self.runtime,
            tokens=x.shape[0] // p,
            heads=k // d,
            head_dim=d,
            workspace_epochs=1,
            validate_group=self.validate_group,
        )
        y = pull(
            x.detach().contiguous().view(-1, k // (p * d), d), validate_group=self.validate_group
        )
        return y.reshape(-1, n), pull.materialized_input

    def _pack_qkv_rows(self, weight):
        if self.interleave_heads is None:
            return weight
        n, k = weight.shape
        return weight.view(3, self.interleave_heads, self.head_dim, k).transpose(0, 1).reshape(n, k)

    def forward(self, weight, x):
        """Project and exchange rows, retaining the local weight-gradient operand."""
        n, k = weight.shape
        d, p = self.head_dim, self.cp
        weight = self._pack_qkv_rows(weight)
        if self.is_qkv:
            from mega_up import peer_write_gemm_thd, prepare_peer_write_gemm_thd

            cache = (
                self.peer_cache
                if (
                    self.interleave_heads is None
                    and weight.is_contiguous()
                    and not self.validate_group
                )
                else None
            )
            weight = weight.contiguous()
            source = x.detach().contiguous().view(-1, k // d, d)
            if cache is None:
                y = peer_write_gemm_thd(
                    source, weight.detach(), self.runtime, validate_group=self.validate_group
                )
            else:
                # Once validated, bind the layer's contiguous weight storage. Peer reads live
                # values, so an in-place update keeps the binding. Repacking bypasses it.
                key = (
                    weight.data_ptr(),
                    tuple(weight.shape),
                    weight.stride(),
                    weight.dtype,
                    weight.device,
                    id(self.runtime),
                    source.shape[0],
                    d,
                )
                entry = cache.get("binding")
                if entry is None or entry[0] is not weight or entry[1] != key:
                    prepared = prepare_peer_write_gemm_thd(
                        weight.detach(),
                        self.runtime,
                        tokens=source.shape[0],
                        heads=k // d,
                        head_dim=d,
                        validate_group=False,
                    )
                    entry = (weight, key, prepared)
                    # Replacing the binding drops its reference to the old weight. The caller
                    # must keep that weight alive until other streams finish using it.
                    cache["binding"] = entry
                # Each call stages through the group workspace and returns a fresh output.
                y = entry[2](source, validate_group=False)
            return y.reshape(-1, n // p).detach(), x
        weight = weight.contiguous()
        y, materialized_input = self._pull(weight, x)
        return y.detach(), materialized_input

    def dgrad(self, weight, dy, need_dx):
        """Return the input gradient and the rows needed for the weight gradient."""
        if self.is_qkv and not need_dx:
            # Wgrad-only needs the inverse exchange, not an otherwise unused GEMM.
            return None, _exchange(dy, self.group, self.cp, False)
        weight = self._pack_qkv_rows(weight)
        if self.is_qkv:
            dx, materialized_dy = self._pull(weight.detach().t().contiguous(), dy)
        else:
            dx, materialized_dy = self._peer_dgrad(weight, dy), dy
        if self.validate_group and self.validation_state is not None:
            # Only the last fused projection in backward owns the readiness signal.
            self.validation_state["ready"] = True
        return dx, materialized_dy

    def _peer_dgrad(self, weight, dy):
        from mega_up import peer_write_gemm_thd

        n, k = weight.shape
        d, p = self.head_dim, self.cp
        dx = peer_write_gemm_thd(
            dy.detach().contiguous().view(-1, n // d, d),
            weight.detach().t().contiguous(),
            self.runtime,
            validate_group=self.validate_group,
        )
        return dx.reshape(-1, k // p)

    def restore_weight_rows(self, dw):
        """Restore QKV weight gradients to the parameter's row order."""
        if dw is not None and self.interleave_heads is not None:
            dw = dw.view(self.interleave_heads, 3, self.head_dim, -1).transpose(0, 1).reshape_as(dw)
        return dw


class _ProjectionCPFusionPlan:
    """Hold one forward's QKV and output runners and maps between rank and attention order."""

    def __init__(self, mha, x, runtimes, cp, cu, batch, sequence, validate, contract):
        self.format, self.cu = mha.qkv_format, cu
        self.batch, self.sequence, self.cp = batch, sequence, cp
        self.d = mha.hidden_size_per_attention_head
        self.qkv_width = mha.hidden_size_q + 2 * mha.hidden_size_kv
        qkv_runtime, out_runtime = runtimes
        peer_cache = None
        if qkv_runtime is not None:
            peer_cache = getattr(mha, "_megaup_peer_binding", None)
            if peer_cache is None:
                peer_cache = {}
                object.__setattr__(mha, "_megaup_peer_binding", peer_cache)
        self.group = mha.core_attention.cp_group
        self.qkv_proj = (
            None
            if qkv_runtime is None
            else _ProjectionCPFusionRunner(
                qkv_runtime,
                True,
                self.d,
                None if mha.qkv_weight_interleaved else mha.num_attention_heads,
                validate,
                contract,
                peer_cache,
                group=mha.core_attention.cp_group,
                cp=cp,
            )
        )
        self.out_proj = (
            None
            if out_runtime is None
            else _ProjectionCPFusionRunner(
                out_runtime,
                False,
                self.d,
                validate_group=validate,
                validation_state=contract if qkv_runtime is None else None,
                group=self.group,
                cp=cp,
            )
        )
        self.to_sequence = self.to_rank = None
        if self.format != "thd":
            key = (self.cp, batch, sequence, self.format, x.device)
            cached = getattr(mha, "_megaup_batched_token_indices", None)
            if cached is None or cached[0] != key:
                # Later training graphs may save these indices for backward.
                with torch.inference_mode(False):
                    token_indices = torch.arange(self.cp * batch * sequence, device=x.device).view(
                        self.cp, batch, 2, sequence // 2
                    )
                    token_indices = token_indices.permute(1, 0, 2, 3).reshape(
                        batch, 2 * self.cp, sequence // 2
                    )
                    before = get_seq_chunk_ids_for_reordering_before_attn(self.cp, x.device)
                    forward = token_indices.index_select(1, before).reshape(
                        batch, self.cp * sequence
                    )
                    # All samples share the token permutation. Index the two axes directly
                    # so a strided SBHD attention output can be reordered without copying it first.
                    tokens = forward[0].argsort().view(self.cp, 1, sequence)
                    samples = torch.arange(batch, device=x.device).view(1, batch, 1)
                    to_rank = (samples, tokens)
                    if self.format == "sbhd":
                        forward = forward.transpose(0, 1)
                        to_rank = (tokens, samples)
                    cached = (key, forward.flatten(), to_rank)
                object.__setattr__(mha, "_megaup_batched_token_indices", cached)
            self.to_sequence, self.to_rank = cached[1:]

    def local_rows(self, x):
        """Flatten this rank's tokens in the projection's input order."""
        if self.format == "sbhd":
            x = x.transpose(0, 1)
        return x.contiguous().view(-1, x.shape[-1])

    def to_attention_order(self, raw):
        """Order the exchanged QKV rows for attention and rotary embeddings."""
        width = self.qkv_width // self.cp
        if self.format == "thd":
            return _THDReorder.apply(
                raw.view(-1, width // self.d, self.d), self.cu, self.cp, True
            ).view(-1, width)
        shape = (self.batch, self.cp * self.sequence)
        if self.format == "sbhd":
            shape = shape[::-1]
        return raw.index_select(0, self.to_sequence).view(*shape, width)

    def to_output_projection_order(self, context):
        """Put sequence-order attention output in rank order for either output projection."""
        width = context.shape[-1]
        if self.format == "thd":
            return _THDReorder.apply(
                context.view(-1, width // self.d, self.d), self.cu, self.cp, False
            ).view(-1, width)
        return context[self.to_rank].view(-1, width)

    def exchange_native_qkv(self, projected, interleaved):
        """Exchange native QKV activations with complete head groups on each rank."""
        rows = self.local_rows(projected)
        if not interleaved:
            rows = rows.view(rows.shape[0], 3, -1, self.d).transpose(1, 2).reshape_as(rows)
        return _exchange(rows, self.group, self.cp, True)

    def native_output_input(self, context):
        """Gather full-width local tokens in the native output projection's input shape."""
        return self.restore_output(_exchange(context, self.group, self.cp, False))

    def restore_output(self, x):
        """Restore local output rows to the model layout."""
        if self.format == "thd":
            return x
        out = x.view(self.batch, self.sequence, x.shape[-1])
        return out.transpose(0, 1).contiguous() if self.format == "sbhd" else out


def _thd_values(cu):
    """Copy packed THD boundaries to the host, synchronizing with their device."""
    return tuple(cu.tolist())


def _thd_metadata(x, cp, cu_seqlens, max_seqlens):
    """Check packed THD boundaries before the projection collectives.

    Logical and padded Q/KV boundaries must agree, span all CP rows from zero,
    and give each document a positive length divisible by twice the CP size.
    """
    first, *others = cu_seqlens
    for cu in cu_seqlens:
        if not (
            isinstance(cu, torch.Tensor)
            and cu.device == x.device
            and cu.dtype == torch.int32
            and cu.ndim == 1
            and cu.is_contiguous()
        ):
            raise ValueError("THD boundaries must be contiguous device int32 vectors")
    bounds = _thd_values(first)
    if any(cu is not first and _thd_values(cu) != bounds for cu in others):
        raise ValueError("THD Q/KV logical and physical boundaries must match")
    lengths = tuple(b - a for a, b in zip(bounds, bounds[1:]))
    if not (
        bounds
        and bounds[0] == 0
        and lengths
        and bounds[-1] == cp * x.shape[0]
        and all(length > 0 and length % (2 * cp) == 0 for length in lengths)
    ):
        raise ValueError("THD requires positive, dual-chunk-aligned global lengths")
    maximum = max(lengths)
    maxima = tuple(maximum if value is None else value for value in max_seqlens)
    # pylint: disable-next=unidiomatic-typecheck
    if any(type(value) is not int or value < maximum for value in maxima):
        raise ValueError("THD maximum sequence lengths must cover every sequence")
    return first, bounds, maxima


def _cached_thd_metadata(group, x, cp, metadata, max_seqlens):
    """Share the last validated pack across layers using the same CP group."""
    if not all(isinstance(cu, torch.Tensor) for cu in metadata) or any(
        # pylint: disable-next=unidiomatic-typecheck
        maximum is not None and type(maximum) is not int
        for maximum in max_seqlens
    ):
        return _thd_metadata(x, cp, metadata, max_seqlens)
    try:
        key = (
            cp,
            tuple(x.shape),
            x.device,
            max_seqlens,
            tuple(
                (
                    cu._version,
                    tuple(cu.shape),
                    cu.stride(),
                    cu.dtype,
                    cu.device,
                    cu.data_ptr(),
                    cu.storage_offset(),
                )
                for cu in metadata
            ),
        )
    except RuntimeError:
        # Inference tensors have no version counter; reread rather than cache.
        return _thd_metadata(x, cp, metadata, max_seqlens)
    cached = _THD_METADATA.get(group)
    if (
        cached is not None
        and cached[0] == key
        and all(old is new for old, new in zip(cached[1], metadata))
    ):
        return cached[2]
    result = _thd_metadata(x, cp, metadata, max_seqlens)
    # Strong references prevent allocator address reuse from resembling a hit.
    _THD_METADATA[group] = (key, metadata, result)
    return result


def prepare_projection_cp_fusion(
    mha,
    x,
    *,
    eligible_call,
    rotary_pos_emb,
    attn_mask_type,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    cu_seqlens_q_padded=None,
    cu_seqlens_kv_padded=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
):
    """Return a projection plan for this call, or None for native attention.

    Ranks compare eligibility before collectively allocating a missing workspace.
    Once the required workspaces exist, each rank decides locally.
    Call geometry, gradient requirements and fusion choices must agree or a collective can hang.
    """
    contract = getattr(mha, "_megaup_validated_contract", None)
    group = mha.core_attention.cp_group
    if not isinstance(group, dist.ProcessGroup) or dist.get_world_size(group) == 1:
        return None
    mask, capacity, generation = _GROUP_SETTINGS.get(group, (0, None, 0))
    if not mask:
        return None
    if x.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Projection CP fusion does not support CUDA graph capture")

    cp = dist.get_world_size(group)
    heads, head_dim = mha.num_attention_heads, mha.hidden_size_per_attention_head
    # Model width, query attention width and packed KV-group width can differ.
    hidden, groups = getattr(mha.proj, "out_features", None), mha.num_gqa_groups
    width = heads * head_dim
    qkv_width = (heads + 2 * groups) * head_dim
    thd = mha.qkv_format == "thd"
    cu_seqlens, bounds, maxima = None, None, (None, None)
    metadata_valid = True
    metadata = (cu_seqlens_q, cu_seqlens_kv, cu_seqlens_q_padded, cu_seqlens_kv_padded)
    if thd:
        if cu_seqlens_q_padded is None and cu_seqlens_kv_padded is None:
            # The same full-row coverage and Q/KV equality checks apply to an unpadded pack.
            metadata = (cu_seqlens_q, cu_seqlens_kv) * 2
        try:
            cu_seqlens, bounds, maxima = _cached_thd_metadata(
                group, x, cp, metadata, (max_seqlen_q, max_seqlen_kv)
            )
        except (ValueError, TypeError, RuntimeError, IndexError):
            metadata_valid = False
    else:
        metadata_valid = all(value is None for value in (*metadata, max_seqlen_q, max_seqlen_kv))
    qkv = getattr(mha, "layernorm_qkv" if mha.input_layernorm else "qkv", None)
    norm_params = ()
    if type(qkv) is LayerNormLinear:  # pylint: disable=unidiomatic-typecheck
        norm_params = tuple(
            p for p in (qkv.layer_norm_weight, qkv.layer_norm_bias) if p is not None
        )
    weight = getattr(qkv, "weight", None)
    out_weight = getattr(mha.proj, "weight", None)
    qkv_type = LayerNormLinear if mha.input_layernorm else Linear
    valid = (
        eligible_call
        and metadata_valid
        and mha.attention_type == "self"
        and type(qkv) is qkv_type  # pylint: disable=unidiomatic-typecheck
        and type(mha.proj) is Linear  # pylint: disable=unidiomatic-typecheck
        and (not mha.input_layernorm or _norm_supported(qkv, x))
        and mha.tp_size == 1
        and not mha.sequence_parallel
        # Interleaved GQA stores each group's queries, K and V contiguously,
        # so one rank shard contains whole groups without repeating KV.
        and (groups == heads or mha.qkv_weight_interleaved)
        and mha.q_norm is None
        and mha.k_norm is None
        and mha.softmax_type == "vanilla"
        and mha.core_attention.cp_comm_type == "a2a"
        and mha.core_attention.load_balancing_strategy is CPLoadBalancingStrategy.DUAL_CHUNK_SWAP
        and mha.core_attention.attention_dropout == 0
        and not mha.core_attention.return_max_logit
        and mha.qkv_format in ("bshd", "sbhd", "thd")
        and attn_mask_type in (("padding_causal", "padding") if thd else ("causal", "no_mask"))
        and _linear_supported(qkv)
        and _linear_supported(mha.proj)
        and type(x) in (torch.Tensor, torch.nn.Parameter)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == (2 if thd else 3)
        and x.shape[-1] == hidden
        and cp in (2, 4, 8)
        and heads % cp == 0
        and groups % cp == 0
        and head_dim > 0
        and hidden % head_dim == 0
        and hidden % 256 == 0
        and width % 256 == 0
        and qkv_width % 256 == 0
        and (width // cp) % 128 == 0
        and (qkv_width // cp) % 128 == 0
        and torch.cuda.get_device_capability(x.device)[0] == 10
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (qkv_width, hidden)
        and weight.device == x.device
        and out_weight.dtype == torch.bfloat16
        and tuple(out_weight.shape) == (hidden, width)
        and out_weight.device == x.device
        and out_weight.is_contiguous()
    )
    shape = tuple(x.shape)
    batch, sequence = (
        (1, shape[0])
        if thd and len(shape) == 2
        else (
            (shape[:2] if mha.qkv_format == "bshd" else shape[1::-1]) if len(shape) == 3 else (0, 0)
        )
    )
    runtimes = _RUNTIMES.get(group, (None, None))
    widths = (qkv_width, width)
    required = (mask & _FusedProjectionsWithCP.QKV, mask & _FusedProjectionsWithCP.OUT)
    missing = [i for i in range(2) if required[i] and runtimes[i] is None]
    rows = batch * sequence
    valid = valid and sequence > 0 and (thd or sequence % 2 == 0) and batch > 0
    valid = (
        valid
        and rows <= capacity
        and all(
            runtime is None or (runtime.hidden == channels and runtime.device == x.device)
            for runtime, channels, enabled in zip(runtimes, widths, required)
            if enabled
        )
    )

    signature = (
        bool(valid),
        torch.is_grad_enabled(),
        tuple(
            t.requires_grad if t is not None else None
            for t in (x, weight, out_weight, *norm_params)
        ),
        getattr(qkv, "normalization", None),
        shape,
        heads,
        groups,
        hidden,
        head_dim,
        mha.qkv_format,
        mha.qkv_weight_interleaved,
        attn_mask_type,
        rotary_pos_emb is not None,
        bounds,
        maxima,
    )
    if group not in _RUNTIMES or missing:
        slots = tuple(None if r is None else r.hidden for r in runtimes)
        record = (signature, mask, slots, capacity)
        records = [None] * cp
        dist.all_gather_object(records, record, group=group)
        if not all(peer == record for peer in records):
            return None
    if not valid:
        return None
    if group not in _RUNTIMES:
        runtimes = _RUNTIMES[group] = [None, None]
    if missing:
        import_error = None
        backend = None
        try:
            backend = _load_megaup()
        except Exception as error:  # pylint: disable=broad-exception-caught
            # An import failure on one rank must reach the others before any allocation.
            import_error = f"{type(error).__name__}: {error}"
        errors = [None] * cp
        dist.all_gather_object(errors, import_error, group=group)
        if any(error is not None for error in errors):
            raise ImportError(
                f"Projection/CP fusion requires the optional mega_up package: {errors}"
            )
        for i in missing:
            runtimes[i] = backend.initialize_runtime(
                group, hidden=widths[i], max_rows=capacity, device=x.device
            )

    same_input = (
        contract is not None
        and contract["group"] is group
        and contract["generation"] == generation
        and contract["signature"] == signature
    )
    if not same_input or mask != contract["mask"]:
        # Older graphs keep their contract. New inputs or newly enabled projections need validation.
        ready = same_input and contract["ready"]
        contract = {
            "group": group,
            "signature": signature,
            "mask": mask,
            "ready": ready,
            "generation": generation,
        }
        object.__setattr__(mha, "_megaup_validated_contract", contract)
    validate_group = not contract["ready"]
    active = tuple(runtime if enabled else None for runtime, enabled in zip(runtimes, required))
    plan = _ProjectionCPFusionPlan(
        mha, x, active, cp, cu_seqlens, batch, sequence, validate_group, contract
    )
    plan.maxima = maxima
    return plan


class _Projection(torch.autograd.Function):
    """Use the runner for forward and input gradients, and TE GEMM for weight gradients."""

    @staticmethod
    def forward(ctx, x, weight, projection):
        """Save this graph's original weight, local operands and exchange policy."""
        out, wgrad_input = projection.forward(weight, x)
        # Saving the original Parameter lets autograd reject in-place changes before backward.
        ctx.save_for_backward(wgrad_input if ctx.needs_input_grad[1] else None, weight)
        ctx.projection = projection
        return out

    @staticmethod
    def backward(ctx, dy):
        """Compute local parameter gradients and return input rows to their owner."""
        wgrad_input, weight = ctx.saved_tensors
        projection = ctx.projection
        need_dx, need_dw, _ = ctx.needs_input_grad
        dx = dw = None
        dy = dy.contiguous()
        if need_dx or projection.is_qkv:
            # Frozen QKV input still needs the inverse exchange to form local dW.
            dx, dy = projection.dgrad(weight, dy, need_dx)
        if need_dw:
            dw, *_ = general_gemm(
                wgrad_input,
                dy,
                out_dtype=weight.dtype,
                layout="NT",
                grad=True,
            )
            dw = projection.restore_weight_rows(dw)
        return dx, dw, None


class _Normalization(torch.autograd.Function):
    """Use this forward's input, gamma and statistics in backward even if gamma is replaced."""

    @staticmethod
    def forward(ctx, x, gamma, beta, module, sm_margin):
        """Normalize the local tokens and save their statistics."""
        matrix = x.contiguous().view(-1, x.shape[-1])
        out, mean, rsigma = apply_normalization(
            matrix,
            None,
            gamma,
            beta,
            module.eps,
            None,
            x.dtype,
            module.normalization,
            sm_margin,
            module.zero_centered_gamma,
        )
        ctx.save_for_backward(matrix, gamma, mean, rsigma)
        ctx.zero_centered_gamma = module.zero_centered_gamma
        ctx.sm_margin = module.bwd_ln_sm_margin
        return out.view_as(x)

    @staticmethod
    def backward(ctx, dz):
        """Differentiate the local normalization using its forward statistics."""
        x, gamma, mean, rsigma = ctx.saved_tensors
        grad = dz.contiguous().view_as(x)
        if mean is None:
            dx, dg = tex.rmsnorm_bwd(grad, x, rsigma, gamma, ctx.sm_margin, ctx.zero_centered_gamma)
            db = None
        else:
            dx, dg, db = tex.layernorm_bwd(
                grad, x, mean, rsigma, gamma, ctx.sm_margin, ctx.zero_centered_gamma
            )
        return dx.view_as(dz), dg, db, None, None


def _norm_supported(module, inp):
    if module.normalization == "RMSNorm" and module.layer_norm_bias is None:
        params = (module.layer_norm_weight,)
    elif module.normalization == "LayerNorm":
        params = (module.layer_norm_weight, module.layer_norm_bias)
    else:
        return False
    return all(
        type(p) is torch.nn.Parameter  # pylint: disable=unidiomatic-typecheck
        and not is_distributed_weight(p)
        and p.dtype == inp.dtype == torch.bfloat16
        and p.device == inp.device
        and p.shape == (module.in_features,)
        and p.is_contiguous()
        for p in params
    )


def linear_with_cp_a2a(module, inp, projection):
    """Project using the parameters of a native, bias-free Linear."""
    if type(module) is not Linear:  # pylint: disable=unidiomatic-typecheck
        raise ValueError("CP projection requires a native Linear")
    projection.validate(module, inp)
    return _Projection.apply(inp, module.weight, projection)


def layernorm_linear_with_cp_a2a(module, inp, projection):
    """Return the exchanged QKV output and the normalized local rows."""
    # pylint: disable-next=unidiomatic-typecheck
    if type(module) is not LayerNormLinear or not projection.is_qkv:
        raise ValueError("Normalized CP projection requires LayerNormLinear and a QKV descriptor")
    projection.validate(module, inp)
    margin = module.fwd_ln_sm_margin if torch.is_grad_enabled() else module.inf_ln_sm_margin
    z = _Normalization.apply(inp, module.layer_norm_weight, module.layer_norm_bias, module, margin)
    return _Projection.apply(z, module.weight, projection), z
