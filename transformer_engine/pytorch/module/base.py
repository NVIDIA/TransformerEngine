# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Base modules and utilities for TransformerEngine PyTorch API"""

import functools
import io
import math
import os
import pickle
import warnings
from enum import Enum
from abc import ABC, abstractmethod
from typing import Any, Dict, Generator, List, Optional, Tuple, Union
from contextlib import contextmanager
from types import MethodType

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

import transformer_engine_torch as tex

from transformer_engine.pytorch.device import te_device_type
from ._common import _ParameterInitMeta, noop_cat, sum_bias_grad
from .._extra_state import (
    extra_state_pickle_advisory,
    is_stateless_recipe,
    should_load_extra_state_pickle,
    unsafe_pickle_extra_state_enabled,
)
from ..quantization import (
    MXFP8BlockScalingRecipeState,
    DelayedScalingRecipeState,
    Float8CurrentScalingRecipeState,
    Float8BlockScalingRecipeState,
    NVFP4BlockScalingRecipeState,
    CustomRecipeState,
    FP8GlobalStateManager,
    QuantizerRole,
    RecipeState,
    _has_delayed_scaling_state,
)
from ..distributed import (
    gather_along_first_dim,
    is_fp8_activation_recompute_enabled,
    in_fp8_activation_recompute_phase,
    _fsdp_gather_tensors,
)
from ..constants import dist_group_type
from ..cpp_extensions.gemm import _NUM_MAX_UB_STREAMS
from ..quantized_tensor import QuantizedTensor, QuantizedTensorStorage, Quantizer
from ..tensor.float8_tensor import Float8Quantizer, Float8CurrentScalingQuantizer
from ..tensor.mxfp8_tensor import MXFP8Quantizer
from ..tensor.mxfp4_tensor import MXFP4Quantizer
from ..tensor.nvfp4_tensor import NVFP4Quantizer
from ..tensor.float8_blockwise_tensor import Float8BlockQuantizer
from ..tensor.hybrid_tensor import HybridQuantizer
from ..tensor.identity_tensor import IdentityQuantizer
from ..tensor.utils import is_custom
from ..tensor.storage.float8_tensor_storage import Float8TensorStorage
from ..tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from ..tensor.storage.mxfp4_tensor_storage import MXFP4TensorStorage
from ..tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage
from ..tensor.storage.hybrid_tensor_storage import HybridQuantizedTensorStorage
from ..tensor.storage.grouped_tensor_storage import GroupedTensorStorage
from ..tensor.grouped_tensor import GroupedTensor
from ..utils import (
    is_non_tn_fp8_gemm_supported,
    torch_get_autocast_gpu_dtype,
    torch_is_autocast_gpu_enabled,
    get_device_compute_capability,
    get_nvtx_range_context,
    nvtx_range_push,
    nvtx_range_pop,
)
from ..tensor.storage.float8_blockwise_tensor_storage import Float8BlockwiseQTensorStorage
from ...common.recipe import DelayedScaling, Recipe
from ...debug.pytorch.debug_state import TEDebugState
from ...debug.pytorch.debug_quantization import DebugQuantizer, DebugQuantizedTensor
from ...debug.pytorch.utils import next_iter_when_debug_should_be_run, any_feature_enabled

__all__ = [
    "initialize_ub",
    "destroy_ub",
    "is_ub_initialized",
    "using_cublasmp_backend",
    "UserBufferQuantizationMode",
]

_ub_communicators = None
_ub_initialized = False
_ub_with_cublasmp = False
_MIN_STREAM_PRIORITY, _MAX_STREAM_PRIORITY = None, None
layers_atomic_ring_exchange = []

# Default overlap method for each comm+GEMM overlap, named "<ub_name>_<fprop|dgrad|wgrad>"
_DEFAULT_UB_METHODS = {
    "ring_exchange": ["qkv_fprop", "fc1_fprop", "proj_dgrad", "fc2_dgrad"],
    "pipeline": ["proj_fprop", "fc2_fprop"],
    "bulk": ["qkv_dgrad", "qkv_wgrad", "fc1_dgrad", "fc1_wgrad"],
    "external": ["proj_wgrad", "fc2_wgrad"],
}
_UB_NAMES = list(
    dict.fromkeys(
        name.rsplit("_", 1)[0] for names in _DEFAULT_UB_METHODS.values() for name in names
    )
)


def _get_high_precision_init_val(parameter: torch.Tensor) -> Optional[torch.Tensor]:
    """Return temporary pre-quantization initialization stored on a parameter."""
    return getattr(parameter, "_high_precision_init_val", None)


def _clear_high_precision_init_val(parameter: torch.Tensor) -> None:
    """Release temporary pre-quantization initialization stored on a parameter."""
    if hasattr(parameter, "_high_precision_init_val"):
        del parameter._high_precision_init_val


def _attach_high_precision_init_val(
    parameter: torch.Tensor,
    high_precision_init_val: torch.Tensor,
) -> None:
    """Attach TE's temporary high-precision initialization contract to a parameter."""
    parameter._high_precision_init_val = high_precision_init_val
    parameter.get_high_precision_init_val = MethodType(_get_high_precision_init_val, parameter)
    parameter.clear_high_precision_init_val = MethodType(_clear_high_precision_init_val, parameter)


def is_ub_initialized() -> bool:
    """Whether the Userbuffers communicators have been initialized."""
    return _ub_initialized


def using_cublasmp_backend() -> bool:
    """Whether the active comm+GEMM overlap backend is cuBLASMp."""
    return _ub_initialized and _ub_with_cublasmp


class UserBufferQuantizationMode(Enum):
    """
    UserBufferQuantizationMode is an enum that represents the quantization mode of the UserBuffer.
    """

    NONE = "none"
    FP8 = "fp8"


def initialize_ub(
    shape: list,
    tp_size: int,
    use_fp8: bool = False,
    quantization_modes: List[UserBufferQuantizationMode] = None,
    dtype: torch.dtype = torch.bfloat16,
    ub_cfgs: Optional[Union[dict, List[dict]]] = None,
    bootstrap_backend: Union[str, torch.distributed.Backend] = None,
    with_cublasmp: bool = False,
    ub_names: Optional[List[str]] = None,
) -> None:
    r"""
    Initialize the Userbuffers communicator for overlapping tensor-parallel communications with
    GEMM compute in ``te.Linear``, ``te.LayerNormLinear`` and ``te.LayerNormMLP`` modules.

    Parameters
    ----------
    shape : list
            shape of the communication buffer, typically set to be the same as the global shape of
            the input tensor to a ``te.TransformerLayer`` forward pass, with the sequence and batch
            dimensions collapsed together -- i.e.: ``(sequence_length * batch_size, hidden_size)``
    tp_size : int
              number of GPUs in the tensor-parallel process group
    use_fp8 : bool = False
              allocate the communication buffer for FP8 GEMM inputs/outputs.
              DEPRECATED: Please use ``quantization_modes`` instead.
    quantization_modes : List[UserBufferQuantizationMode] = None
              if a list of UserBufferQuantizationMode is provided, a UB communicator is created for each quantization setting in the list.
              falls back to the legacy ``use_fp8`` parameter if ``None`` is provided.
    dtype : torch.dtype = torch.bfloat16
            non-FP8 data type of the communication buffer when ``use_fp8 = False``
    ub_cfgs : dict or List[dict] = None
             Configuration dictionary with the structure::

                 {
                    <gemm_name> : {
                        "method": <"ring_exchange", "pipeline", "bulk", or "external">,
                        "is_reduce_scatter": bool,
                        "num_sm": int,
                        "cga_size": int,
                        "set_sm_margin": bool,
                        "num_splits": int,
                        "aggregate": bool,
                        "atomic_gemm": bool,
                        "use_ce": bool,
                        "fp8_buf": bool,
                    }
                 }

             for ``te.TransformerLayer`` GEMM layers in ``["qkv_fprop", "qkv_dgrad", "qkv_wgrad",
             "proj_fprop", "proj_dgrad", "proj_wgrad", "fc1_fprop", "fc1_dgrad", "fc2_dgrad",
             "fc2_fprop", "fc2_wgrad"]``.

             With ``with_cublasmp=False``, the following defaults apply. Entries in
             ``ub_cfgs`` are merged with the per-GEMM defaults. Omitted GEMMs use the
             defaults below; changing a method can also affect a paired GEMM.

             .. csv-table:: Default Userbuffers overlap configurations
                :header: "GEMM", "Communication", "Method", "num_sm", "num_splits"

                "qkv_fprop", "AllGather", "ring_exchange", 1, tp_size
                "qkv_dgrad", "AllGather", "bulk", 16, 4
                "qkv_wgrad", "ReduceScatter", "bulk", 16, 4
                "proj_fprop", "ReduceScatter", "pipeline", 16, 4
                "proj_dgrad", "AllGather", "ring_exchange", 1, tp_size
                "proj_wgrad", "AllGather", "external", 16, 4
                "fc1_fprop", "AllGather", "ring_exchange", 1, tp_size
                "fc1_dgrad", "AllGather", "bulk", 16, 4
                "fc1_wgrad", "ReduceScatter", "bulk", 16, 4
                "fc2_fprop", "ReduceScatter", "pipeline", 16, 4
                "fc2_dgrad", "AllGather", "ring_exchange", 1, tp_size
                "fc2_wgrad", "AllGather", "external", 16, 4

             ``num_splits`` is a default configuration value; ``ring_exchange``
             does not use it. Changing ``qkv_dgrad`` or ``fc1_dgrad`` to a non-``bulk``
             method configures its communicator for ReduceScatter and disables the
             corresponding ``*_wgrad`` overlap communicator. To use DGRAD+ReduceScatter
             overlap, also set ``sequence_parallel=True`` and ``ub_overlap_rs_dgrad=True``
             on the layer. ``te.TransformerLayer`` additionally requires
             ``ub_tp_comm_overlap=True``; ``te.Linear`` and ``te.LayerNormLinear``
             require ``parallel_mode="column"``. The ``external`` overlaps for
             ``proj_wgrad`` and ``fc2_wgrad`` require ``ring_exchange`` on
             ``proj_dgrad`` and ``fc2_dgrad``, respectively.

             With ``with_cublasmp=True``, ``qkv_dgrad`` and ``fc1_dgrad`` default to
             ReduceScatter with ``ring_exchange``, ``num_sm=1``, and
             ``num_splits=tp_size`` in their configurations. The ``qkv_wgrad``,
             ``fc1_wgrad``, ``proj_wgrad``, and ``fc2_wgrad`` overlap communicators
             are not created. cuBLASMp does not support ``bulk`` or ``external``
             overlap methods. With cuBLASMp, a layer requesting ``ub_bulk_dgrad=True``
             instead uses DGRAD+ReduceScatter overlap, even if
             ``ub_overlap_rs_dgrad=False``, when sequence parallelism is active (and
             ``ub_tp_comm_overlap=True`` for ``te.TransformerLayer``). The column-parallel
             requirement still applies to ``te.Linear`` and ``te.LayerNormLinear``.

             A list may be provided to specify a separate configuration for each
             quantization mode in ``quantization_modes``.
    bootstrap_backend : str = None
                        ``torch.distributed`` communication backend for the all-gather, broadcast and
                        barrier collectives during Userbuffers initialization. Not all backends are
                        valid for every cluster configuration and distributed launch method even if
                        they are available in PyTorch. When left unset, the initialization prefers
                        to use the MPI backend, falling back first on Gloo and then NCCL if MPI is
                        not available. Setting ``NVTE_UB_WITH_MPI=1`` when building TE overrides this
                        option and always initializes Userbuffers with direct MPI calls in C++,
                        which also requires ``MPI_HOME=/path/to/mpi/root`` to be set at compile time.
    with_cublasmp : bool = False
                    Whether to use cuBlasMp for the all-gather and reduce-scatter overlaps. TE must
                    be compiled with `NVTE_WITH_CUBLASMP=1` for this option to work.
    ub_names : List[str] = None
               layer names (the ``ub_name`` of each module) to create communicators for, out of
               ``["qkv", "proj", "fc1", "fc2"]``. For example, ``["proj"]`` creates only the
               ``proj_*`` communicators. All layers are initialized when left unset. Modules
               whose ``ub_name`` is not listed cannot use comm+GEMM overlap.

    """
    if ub_names is not None:
        invalid_names = [name for name in ub_names if name not in _UB_NAMES]
        if invalid_names:
            raise ValueError(f"Invalid ub_names {invalid_names}, must be a subset of {_UB_NAMES}")

    # The cuBLASMp backend falls back to a non-multicast algorithm in C++ when multicast is
    # unsupported or disabled (via UB_SKIPMC), so only enforce the multicast requirement for
    # the Userbuffers backend.
    if not tex.device_supports_multicast() and not with_cublasmp:
        if not bool(int(os.getenv("UB_SKIPMC", "0"))):
            raise RuntimeError(
                "CUDA device, driver and/or toolkit version does not support comm+GEMM overlap "
                "with CUDA Multicast. Launch app with UB_SKIPMC=1 to try CUDA IPC instead."
            )

    if not quantization_modes:
        warnings.warn(
            "Initializing Userbuffers with use_fp8 is deprecated. Please use quantization_modes"
            " instead.",
            DeprecationWarning,
        )
        quantization_modes = [
            UserBufferQuantizationMode.FP8 if use_fp8 else UserBufferQuantizationMode.NONE
        ]
    else:
        if not isinstance(quantization_modes, list):
            raise TypeError(
                f"quantization_modes must be a list, got {type(quantization_modes).__name__}"
            )
        invalid_modes = [
            mode for mode in quantization_modes if not isinstance(mode, UserBufferQuantizationMode)
        ]
        if invalid_modes:
            raise TypeError(
                "quantization_modes must be a list of UserBufferQuantizationMode, "
                f"got invalid entries: {invalid_modes}"
            )

    if isinstance(ub_cfgs, dict) or ub_cfgs is None:
        ub_cfgs = [ub_cfgs] * len(quantization_modes)
    else:
        if len(ub_cfgs) != len(quantization_modes):
            raise ValueError(
                f"Number of ub_cfgs settings ({len(ub_cfgs)}) must match number of "
                f"quantization configurations ({len(quantization_modes)})"
            )

    global _ub_communicators, _ub_with_cublasmp
    if _ub_communicators is not None:
        raise RuntimeError("UB communicators are already initialized.")
    _ub_communicators = {}
    _ub_with_cublasmp = with_cublasmp

    if tex.ubuf_built_with_mpi() and not with_cublasmp:
        # We're bootstrapping with direct calls to MPI in Userbuffers code so we need to force
        # an MPI_Init() here by creating a new MPI process group...
        if not torch.distributed.is_mpi_available():
            raise RuntimeError(
                "MPI backend is not available in torch.distributed but is required "
                "when Userbuffers is built with MPI support"
            )
        _ = torch.distributed.new_group(backend="mpi")
        helper = tex.CommOverlapHelper()
    else:
        # Bootstrapping with torch.distributed API, so check backend and construct
        # intra/inter-node process groups. The cuBLASMp backend always takes this path
        # (even when Userbuffers is built with MPI) because it derives its NCCL
        # communicators from the helper's PyTorch process groups, which the dummy
        # MPI-bootstrap helper does not provide.
        if not torch.distributed.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before using Userbuffers")
        if bootstrap_backend is None:
            bootstrap_backend = "nccl"
            if torch.distributed.is_mpi_available():
                bootstrap_backend = "mpi"
            elif torch.distributed.is_gloo_available():
                bootstrap_backend = "gloo"
        else:
            if bootstrap_backend not in ["gloo", "mpi", "nccl"]:
                raise ValueError(
                    f"Invalid torch.distributed backend '{bootstrap_backend}' for bootstrapping "
                    "Userbuffers. Must be one of: 'gloo', 'mpi', 'nccl'"
                )
            if not torch.distributed.is_backend_available(bootstrap_backend):
                raise RuntimeError(
                    f"PyTorch must be compiled with '{bootstrap_backend}' support in order to "
                    f"bootstrap Userbuffers with '{bootstrap_backend}' collectives."
                )

        world_group = torch.distributed.new_group(backend=bootstrap_backend)
        world_rank = torch.distributed.get_rank(world_group)
        world_size = torch.distributed.get_world_size(world_group)

        num_domains = world_size // tp_size
        mydomain_idx = world_rank // tp_size
        if num_domains > 1:
            ranks_per_domain_list = [
                [i * tp_size + t for t in range(tp_size)] for i in range(num_domains)
            ]
            tp_domain_group, _ = torch.distributed.new_subgroups_by_enumeration(
                ranks_per_domain_list, backend=bootstrap_backend
            )
            local_rank = torch.distributed.get_rank(tp_domain_group)
            tp_domain_ranks = torch.distributed.get_process_group_ranks(tp_domain_group)

            helper = tex.CommOverlapHelper(world_group, tp_domain_group)
        else:
            # TP model on single NVLink domain, no replication, no data-parallelism
            mydomain_idx = 0
            local_rank = world_rank
            tp_domain_ranks = list(range(world_size))

            helper = tex.CommOverlapHelper(world_group, world_group)

        if world_rank == 0:
            print(f"!!! [UB] Number of TP domains: {num_domains}\n", end="", flush=True)
        if local_rank == 0:
            print(
                f"!!! [UB] Global ranks on TP domain {mydomain_idx}: {tp_domain_ranks}\n",
                end="",
                flush=True,
            )

    # Default buffer precision: AllGather buffers use fp8 when using fp8 recipe
    layers_all_gather_overlap = [
        "qkv_fprop",
        "qkv_dgrad",
        "proj_dgrad",
        "proj_wgrad",
        "fc1_fprop",
        "fc1_dgrad",
        "fc2_dgrad",
        "fc2_wgrad",
    ]
    layers_reduce_scatter_overlap = ["proj_fprop", "fc2_fprop", "qkv_wgrad", "fc1_wgrad"]
    dgrad_reduce_scatter_overlap = ["qkv_dgrad", "fc1_dgrad"]

    # Copied because user configs and the cuBLASMp backend change methods below
    methods = {method: list(names) for method, names in _DEFAULT_UB_METHODS.items()}

    # AG-RS overlap pairs of layers forming a tensor-parallel block
    ag_rs_pairs = {"qkv_fprop": "proj_fprop", "fc1_fprop": "fc2_fprop"}
    rs_ag_pairs = {v: k for k, v in ag_rs_pairs.items()}
    external_gemm_to_overlap = {"proj_wgrad": "proj_dgrad", "fc2_wgrad": "fc2_dgrad"}
    global layers_atomic_ring_exchange
    layers_atomic_ring_exchange = []

    def get_method(name):
        for method, names in methods.items():
            if name in names:
                return method
        raise KeyError(f"Given layer name {name} does not exist.")

    def get_default_config(name):
        global _MIN_STREAM_PRIORITY, _MAX_STREAM_PRIORITY
        method = get_method(name)
        is_reduce_scatter = name in layers_reduce_scatter_overlap
        if _MIN_STREAM_PRIORITY is None or _MAX_STREAM_PRIORITY is None:
            _MIN_STREAM_PRIORITY, _MAX_STREAM_PRIORITY = tex.get_stream_priority_range()
        default_cfg = {
            "method": method,
            "is_reduce_scatter": is_reduce_scatter,
            "num_sm": 1 if method == "ring_exchange" else 16,
            "cga_size": 1 if method == "ring_exchange" else 2,
            "set_sm_margin": not method == "ring_exchange",
            "num_splits": tp_size if method == "ring_exchange" else 4,
            "aggregate": False,
            "atomic_gemm": False,
            "use_ce": True,
            "fp8_buf": name in layers_all_gather_overlap,
            "comm_priority": _MAX_STREAM_PRIORITY,
            "gemm_priority": _MIN_STREAM_PRIORITY,
            "pipeline_rs_overlap_first_gemm": False,
        }
        return default_cfg

    def add_ub(
        name: str,
        quantization_mode: UserBufferQuantizationMode,
        method: str,
        is_reduce_scatter: bool,
        num_sm: int = 16,
        cga_size: int = 2,
        set_sm_margin: bool = False,
        num_splits: int = 0,
        aggregate: bool = False,
        atomic_gemm: bool = False,
        use_ce: bool = True,
        fp8_buf: bool = False,
        comm_priority: int = 0,
        gemm_priority: int = 0,
        pipeline_rs_overlap_first_gemm: bool = False,
    ) -> None:
        if with_cublasmp and method in ("bulk", "external"):
            raise ValueError(
                f"At {name}, cuBLASMp does not support `{method}` overlap method. "
                "Please select a different method or set with_cublasmp=False."
            )
        if atomic_gemm:
            warnings.warn(
                "Atomic GEMM uses a beta API from cublas and is not tested for all use cases."
            )
            if quantization_mode != UserBufferQuantizationMode.FP8:
                raise ValueError(
                    "Atomic GEMM overlap supported only for FP8 GEMM, "
                    f"got quantization_mode={quantization_mode}"
                )
            if method in ("bulk", "external"):
                warnings.warn(
                    f"At {name}, atomic GEMM not is supported for a bulk overlap."
                    "Defaulting to `atomic_gemm=False`."
                )
                atomic_gemm = 0
        if not is_reduce_scatter and method == "pipeline":
            raise ValueError(
                f"At {name}, `pipeline` overlap method is not supported for AllGather."
            )
        # Check if both AG and RS overlaps use `atomic GEMM`` + `p2p ring-exchange`.
        # Using atomic GEMM + p2p ring-exchange in only one of the pair breaks functionality.
        global layers_atomic_ring_exchange
        if atomic_gemm and method == "ring_exchange" and name in ag_rs_pairs:
            layers_atomic_ring_exchange += [name, ag_rs_pairs[name]]
        if name in rs_ag_pairs:
            assert_message = (
                f"At {name}, atomic AG-GEMM overlap with `ring_exchange` shuffles GEMM chunk "
                "outputs, and  RS-GEMM overlap un-suffle them. When one of the GEMM-AG and "
                "GEMM-RS overlaps forming a TP block (e.g., qkv_fprop and proj_fprop) uses "
                "`atomic gemm` and `ring_exhcnage`, its pair must use the same overlap config "
                "for functionality."
            )
            if name in layers_atomic_ring_exchange:
                if not (atomic_gemm and method == "ring_exchange"):
                    raise ValueError(assert_message)
            else:
                if atomic_gemm and method == "ring_exchange":
                    if rs_ag_pairs[name] not in layers_atomic_ring_exchange:
                        raise ValueError(assert_message)

        if name in external_gemm_to_overlap:
            if method != "external":
                raise ValueError(
                    f"At {name}, `external` overlap method is specified, but the selected method "
                    f"is {method}"
                )
            if external_gemm_to_overlap[name] not in methods["ring_exchange"]:
                raise ValueError(
                    f"At {name}, `external` overlap method is specified, but the external gemm "
                    f"{external_gemm_to_overlap[name]} is not using `ring_exchange` overlap method"
                )

        buffer_dtype = (
            torch.uint8
            if (quantization_mode == UserBufferQuantizationMode.FP8 and fp8_buf)
            else dtype
        )
        comm_type = tex.CommOverlapType.RS if is_reduce_scatter else tex.CommOverlapType.AG
        if method == "ring_exchange":
            ub_obj = tex.CommOverlapP2P(
                shape,  # Communication buffer shape
                buffer_dtype,  # Communication buffer data type
                helper,  # Helper for torch.distributed callbacks during bootstrapping
                tp_size,  # Tensor-parallel group size (may differ from local_size)
                comm_type,
                use_cublasmp=with_cublasmp,
                num_max_streams=_NUM_MAX_UB_STREAMS,
                comm_cga_size=cga_size,
                num_comm_sm=num_sm,
                set_sm_margin=set_sm_margin,
                atomic_gemm=atomic_gemm,
                use_ce=use_ce,
                aggregate=aggregate,
                gemm_priority=gemm_priority,
                comm_priority=comm_priority,
            )
        else:
            ub_obj = tex.CommOverlap(
                shape,  # Communication buffer shape
                buffer_dtype,  # Communication buffer data type
                helper,  # Helper for torch.distributed callbacks during bootstrapping
                tp_size,  # Tensor-parallel group size (may differ from local_size)
                use_cublasmp=with_cublasmp,
                comm_type=comm_type,
                num_splits=num_splits,
                num_max_streams=_NUM_MAX_UB_STREAMS,
                comm_cga_size=cga_size,
                num_comm_sm=num_sm,
                set_sm_margin=set_sm_margin,
                atomic_gemm=atomic_gemm,
                gemm_priority=gemm_priority,
                comm_priority=comm_priority,
                rs_overlap_first_gemm=pipeline_rs_overlap_first_gemm,
            )
        _ub_communicators[(name, quantization_mode)] = ub_obj

    for quantization_mode, user_ub_cfg in zip(quantization_modes, ub_cfgs):
        if user_ub_cfg is not None:
            for name in dgrad_reduce_scatter_overlap:
                if (
                    name in user_ub_cfg
                    and "method" in user_ub_cfg[name]
                    and user_ub_cfg[name]["method"] != "bulk"
                ):
                    wgrad_name = name.replace("dgrad", "wgrad")
                    if wgrad_name in user_ub_cfg:
                        raise ValueError(
                            f"Cannot specify user UB config for '{wgrad_name}' when its "
                            f"corresponding dgrad '{name}' uses a non-bulk overlap method "
                            f"('{user_ub_cfg[name]['method']}')"
                        )
                    layers_reduce_scatter_overlap.remove(wgrad_name)
                    layers_all_gather_overlap.remove(name)
                    layers_reduce_scatter_overlap.append(name)
                    methods["bulk"].remove(name)
                    new_method = user_ub_cfg[name]["method"]
                    methods[new_method].append(name)

        # Adjust defaults to account for the fact that cuBLASMp does not support
        # bulk or external overlaps
        if with_cublasmp:
            warnings.warn(
                "cuBLASMp does not support bulk or external overlaps. "
                "'qkv_dgrad' and 'fc1_dgrad' GEMMs will be configured with 'ring_exchange'"
                "overlap unless user configuration specifies otherwise. Bulk overlaps for the "
                "corresponding 'qkv_wgrad' and 'fc1_wgrad' GEMMs will be disabled."
            )
            methods["bulk"] = []
            methods["external"] = []
            external_gemm_to_overlap.clear()

            for name in dgrad_reduce_scatter_overlap:
                wgrad_name = name.replace("dgrad", "wgrad")
                if name not in layers_reduce_scatter_overlap:
                    layers_reduce_scatter_overlap.append(name)
                if wgrad_name in layers_reduce_scatter_overlap:
                    layers_reduce_scatter_overlap.remove(wgrad_name)
                if name not in methods["ring_exchange"] and name not in methods["pipeline"]:
                    methods["ring_exchange"].append(name)

        configured_methods = ["ring_exchange", "pipeline", "bulk", "external"]
        for name in (m for k in configured_methods for m in methods[k]):
            if ub_names is not None and name.rsplit("_", 1)[0] not in ub_names:
                continue
            ub_cfg = get_default_config(name)
            if user_ub_cfg is not None and name in user_ub_cfg:
                fp8_buf = (name in layers_all_gather_overlap) or (
                    user_ub_cfg[name].get("fp8_buf", False) and name in methods["pipeline"]
                )
                ub_cfg.update(user_ub_cfg[name])
                ub_cfg["fp8_buf"] = fp8_buf
            add_ub(name, quantization_mode, **ub_cfg)

    global _ub_initialized
    _ub_initialized = True


def get_ub(name: str, use_fp8: bool):
    """Get userbuffer communicator corresponding to give key."""
    # For now use `use_fp8` boolean input as it matches the current design in the modules
    # So favour simplicity until the correct design becomes clear.
    # This is mainly an internal API so we don't need to worry about future changes
    key = (name, UserBufferQuantizationMode.FP8 if use_fp8 else UserBufferQuantizationMode.NONE)
    if not _ub_initialized or _ub_communicators is None:
        raise RuntimeError("UB manager is not initialized.")
    if key not in _ub_communicators:
        raise KeyError(f"UB for {name} with use_fp8={use_fp8} is not registered.")
    return _ub_communicators[key]


def check_ub_name_initialized(ub_name: str) -> None:
    """Raise an error if initialize_ub created no communicators for a layer name."""
    if not any(name.rsplit("_", 1)[0] == ub_name for name, _ in _ub_communicators):
        raise RuntimeError(
            f"initialize_ub() did not create comm+GEMM overlap communicators for '{ub_name}'. "
            f"If `ub_names` was passed to initialize_ub(), it must include '{ub_name}'."
        )


@torch.compiler.assume_constant_result
def get_ub_is_fp8(name: str, use_fp8: bool) -> bool:
    """Query is_fp8_ubuf for a named UB communicator; treated as compile-time constant."""
    return get_ub(name, use_fp8).is_fp8_ubuf()


def destroy_ub():
    """Destroy all allocated userbuffer communicators."""
    global _ub_communicators, _ub_with_cublasmp, _ub_initialized
    _ub_communicators = None
    _ub_with_cublasmp = False
    _ub_initialized = False
    global layers_atomic_ring_exchange
    layers_atomic_ring_exchange = []
    # Compiled graphs may have baked is_fp8_ubuf() via assume_constant_result;
    # reset so re-init with different settings doesn't read stale constants.
    torch.compiler.reset()


def fill_userbuffers_buffer_for_all_gather(
    comm,
    local_tensor: torch.Tensor,
    quantizer: Optional[Quantizer],
    process_group,
) -> tuple[torch.Tensor | QuantizedTensorStorage, torch.Tensor | QuantizedTensorStorage]:
    """Fill local shard of Userbuffers buffer with data for all-gather

    Returns the full tensor and the local shard, both using the
    Userbuffers buffer as their underlying data. These tensors should
    be used carefully (e.g. only immediately before and after a
    Userbuffers operation) since the underlying data may be
    overwritten by other Userbuffers operations.

    May perform blocking communication if needed for the gathered
    tensor's metadata, e.g. scaling factors.

    """
    # cuBlasMp handles its own buffer filling and gather, but its fused all-gather + GEMM
    # still needs an already-quantized local tensor for FP8 GEMMs. The standard FP8 paths
    # pre-quantize before this call and the quantized-norm path produces an already-quantized
    # tensor, but custom-recipe paths pass an unquantized tensor and rely on this helper to
    # quantize it. The callers configure the quantizer usage (rowwise) expected by cuBLASMp.
    if comm.with_cublasmp():
        if quantizer is not None and not isinstance(local_tensor, QuantizedTensorStorage):
            local_tensor = quantizer(local_tensor)
        return local_tensor, local_tensor

    # Tensor dimensions
    local_shape = local_tensor.size()
    if not local_shape:
        raise ValueError(f"Invalid local tensor (shape={tuple(local_shape)})")
    process_group_size = torch.distributed.get_world_size(process_group)
    global_shape = list(local_shape)
    global_shape[0] *= process_group_size

    # Unquantized data
    if quantizer is None:
        if isinstance(local_tensor, QuantizedTensorStorage):
            local_tensor = local_tensor.dequantize()
        if comm.is_fp8_ubuf():
            raise RuntimeError(
                "Attempting to all-gather unquantized tensor, "
                "but Userbuffers is initialized with FP8 buffers"
            )
        comm.copy_into_buffer(local_tensor, local_chunk=True)
        global_tensor = comm.get_buffer(shape=global_shape)
        return global_tensor, local_tensor

    # FP8 data
    if isinstance(quantizer, (Float8Quantizer, Float8CurrentScalingQuantizer)):
        if not isinstance(local_tensor, Float8TensorStorage):
            if isinstance(local_tensor, QuantizedTensorStorage):
                local_tensor.dequantize()
            quantizer.set_usage(rowwise=True, columnwise=False)
            local_tensor = quantizer(local_tensor)
        if not comm.is_fp8_ubuf():
            raise RuntimeError(
                "Attempting to all-gather FP8 tensor, "
                "but Userbuffers is not initialized with FP8 buffers"
            )
        comm.copy_into_buffer(local_tensor._data, local_chunk=True)
        global_tensor_data = comm.get_buffer(shape=global_shape)
        global_tensor = Float8TensorStorage(
            data=global_tensor_data,
            fp8_scale_inv=local_tensor._scale_inv,
            fp8_dtype=local_tensor._fp8_dtype,
            fake_dtype=local_tensor._dtype,
            quantizer=quantizer,
        )
        return global_tensor, local_tensor

    # MXFP8 data
    if isinstance(quantizer, MXFP8Quantizer):

        # Cast to MXFP8 if needed
        if not isinstance(local_tensor, MXFP8TensorStorage):
            if isinstance(local_tensor, QuantizedTensorStorage):
                local_tensor.dequantize()
            local_tensor = quantizer(local_tensor)
        if not comm.is_fp8_ubuf():
            raise RuntimeError(
                "Attempting to all-gather MXFP8 tensor, "
                "but Userbuffers is not initialized with FP8 buffers"
            )

        # Check which MXFP8 buffer to communicate
        if quantizer.rowwise_usage == quantizer.columnwise_usage:
            raise ValueError(
                "Userbuffers can only communicate one MXFP8 buffer at a time, "
                f"but quantizer has rowwise_usage={quantizer.rowwise_usage}, "
                f"columnwise_usage={quantizer.columnwise_usage}"
            )
        with_rowwise_data = quantizer.rowwise_usage

        # Copy MXFP8 data to local chunk of Userbuffers buffer
        local_data = (
            local_tensor._rowwise_data if with_rowwise_data else local_tensor._columnwise_data
        )
        comm.copy_into_buffer(local_data, local_chunk=True)

        # Gather scaling-inverses
        if math.prod(local_shape[:-1]) % 128 != 0:
            raise ValueError(
                "Userbuffers requires MXFP8 tensor dims that are divisible by 128, "
                f"but got MXFP8 tensor with shape={tuple(local_shape)}"
            )
        if local_tensor._with_gemm_swizzled_scales:
            raise ValueError("Userbuffers assumes MXFP8 tensors have unswizzled scales")
        local_scale_inv = (
            local_tensor._rowwise_scale_inv
            if with_rowwise_data
            else local_tensor._columnwise_scale_inv
        )
        local_scale_inv_size = list(local_scale_inv.size())
        global_scale_inv = torch.empty(
            [process_group_size * local_scale_inv_size[0]] + local_scale_inv_size[1:],
            dtype=local_scale_inv.dtype,
            device=local_scale_inv.device,
        )
        torch.distributed.all_gather_into_tensor(
            global_scale_inv,
            local_scale_inv,
            group=process_group,
        )

        # Construct MXFP8 tensor with Userbuffers buffer
        rowwise_data, rowwise_scale_inv = None, None
        columnwise_data, columnwise_scale_inv = None, None
        global_data = comm.get_buffer(shape=global_shape)
        if with_rowwise_data:
            rowwise_data, rowwise_scale_inv = global_data, global_scale_inv
        else:
            columnwise_data, columnwise_scale_inv = global_data, global_scale_inv
        global_tensor = MXFP8TensorStorage(
            rowwise_data=rowwise_data,
            rowwise_scale_inv=rowwise_scale_inv,
            columnwise_data=columnwise_data,
            columnwise_scale_inv=columnwise_scale_inv,
            fp8_dtype=local_tensor._fp8_dtype,
            quantizer=quantizer,
            with_gemm_swizzled_scales=False,
            fake_dtype=local_tensor._dtype,
        )
        return global_tensor, local_tensor

    # Unsupported data format
    raise ValueError(f"Unsupported quantizer for Userbuffers ({quantizer})")


@functools.lru_cache(maxsize=None)
def _cublasmp_keeps_gathered_input() -> bool:
    """Whether the loaded cuBLASMp leaves the gathered all-gather GEMM input at the start of its workspace

    cuBLASMp 0.11.0 and newer do; earlier versions keep it elsewhere.

    """
    return tex.nvte_cublasmp_version() >= 1100


def get_cublasmp_all_gather_output(
    comm,
    local_tensor: torch.Tensor | QuantizedTensorStorage,
    quantizer: Optional[Quantizer],
    process_group,
) -> Optional[torch.Tensor | QuantizedTensorStorage]:
    """Get the tensor gathered by the last cuBLASMp all-gather GEMM

    cuBLASMp leaves the gathered input at the start of its workspace,
    which ``comm.get_buffer`` views. As with the Userbuffers buffer of
    ``fill_userbuffers_buffer_for_all_gather``, the returned tensor
    uses that memory and is overwritten by the next operation with
    ``comm`` on any rank. ``local_tensor`` must be the input of that
    GEMM.

    Returns ``None`` for formats that wgrad cannot use as gathered
    (anything but unquantized and per-tensor FP8 data) and with
    cuBLASMp versions before 0.11.0, which keep the gathered input
    elsewhere; callers all-gather those separately.

    """
    if not _cublasmp_keeps_gathered_input():
        return None
    if isinstance(local_tensor, Float8TensorStorage):
        local_data = local_tensor._data
    elif isinstance(local_tensor, QuantizedTensorStorage):
        return None
    else:
        local_data = local_tensor
    if local_data is None:
        return None
    global_shape = list(local_data.size())
    global_shape[0] *= torch.distributed.get_world_size(process_group)
    global_data = comm.get_buffer(shape=global_shape)
    if global_data.dtype != local_data.dtype:
        return None
    if not isinstance(local_tensor, Float8TensorStorage):
        return global_data
    return Float8TensorStorage(
        data=global_data,
        fp8_scale_inv=local_tensor._scale_inv,
        fp8_dtype=local_tensor._fp8_dtype,
        fake_dtype=local_tensor._dtype,
        quantizer=quantizer,
    )


def _quantized_grad_output_matches(
    grad_output: QuantizedTensorStorage,
    quantizer: Optional[Quantizer],
    *,
    requires_wgrad: bool,
) -> bool:
    """Whether a gradient that arrives quantized can be used as is by a backward that would
    quantize it with ``quantizer``.

    Only MXFP8 and per-tensor FP8 gradients are used as is, since their data and scales
    describe the values completely. Other formats depend on quantizer settings that the
    tensor does not record, such as NVFP4's random Hadamard transform, which wgrad needs on
    both of its operands. The gradient needs the quantizer's format and FP8 dtype, row-wise
    data, column-wise data if wgrad is computed, and compact scales if the quantizer keeps
    compact ones (for example to all-gather the gradient)."""

    if quantizer is None or is_custom(quantizer):
        return False
    if isinstance(quantizer, MXFP8Quantizer):
        if not isinstance(grad_output, MXFP8TensorStorage):
            return False
        # The GEMM swizzles compact scales itself, but other consumers of compact scales,
        # such as the all-gather, would misread swizzled ones.
        if grad_output._with_gemm_swizzled_scales and not quantizer.optimize_for_gemm:
            return False
        has_rowwise = grad_output._rowwise_data is not None
        has_columnwise = grad_output._columnwise_data is not None
    elif isinstance(quantizer, (Float8Quantizer, Float8CurrentScalingQuantizer)):
        if not isinstance(grad_output, Float8TensorStorage):
            return False
        # Per-tensor FP8 makes the transpose for column-wise usage from its data.
        has_rowwise = has_columnwise = grad_output._data is not None
    else:
        return False
    if grad_output._fp8_dtype != quantizer.dtype:
        return False
    return has_rowwise and (has_columnwise or not requires_wgrad)


def dequantize_unusable_grad_output(
    ctx: Any,
    grad_output: torch.Tensor,
    quantizer: Optional[Quantizer],
    *,
    requires_wgrad: bool,
) -> torch.Tensor:
    """Dequantize an output gradient that arrives quantized (for example from
    ``parallel_cross_entropy``) unless the layer's backward can use it as is.

    Call it before the gradient is used: some all-gathers of the wgrad path read the
    gradient as it arrived rather than the one ``grad_output_preprocess`` returns. ``ctx``
    provides ``fp8``, ``backward_override``, ``debug`` and ``activation_dtype``."""

    if not isinstance(grad_output, QuantizedTensorStorage) or ctx.debug:
        return grad_output
    use_fp8_bwd = ctx.fp8 and ctx.backward_override is None
    if use_fp8_bwd and _quantized_grad_output_matches(
        grad_output, quantizer, requires_wgrad=requires_wgrad
    ):
        return grad_output
    warnings.warn(
        f"Received a quantized gradient ({type(grad_output).__name__}) that this backward "
        "cannot use as is, since it is not quantized or needs the gradient in another format, "
        "scale layout or usage; dequantizing it.",
        stacklevel=2,
    )
    return grad_output.dequantize(dtype=ctx.activation_dtype)


def _is_weight_workspace_valid(
    workspace: QuantizedTensorStorage,
    quantizer: Quantizer,
) -> bool:
    """Check if a cached weight workspace is compatible with the quantizer's current usage."""
    if isinstance(workspace, Float8TensorStorage):
        if (
            not is_non_tn_fp8_gemm_supported()
            and quantizer.columnwise_usage
            and workspace._transpose is None
        ):
            return False
    elif isinstance(workspace, MXFP8TensorStorage):
        if quantizer.rowwise_usage and workspace._rowwise_data is None:
            return False
        if quantizer.columnwise_usage and workspace._columnwise_data is None:
            return False
    elif isinstance(workspace, (NVFP4TensorStorage, MXFP4TensorStorage)):
        if quantizer.rowwise_usage and workspace._rowwise_data is None:
            return False
        if quantizer.columnwise_usage and workspace._columnwise_data is None:
            return False
    elif isinstance(workspace, HybridQuantizedTensorStorage):
        # Workspace cached under one flag setting (e.g. inference with
        # ``columnwise=False``) becomes stale when the next call needs the
        # missing direction; invalidate so a fresh workspace is built.
        if quantizer.rowwise_usage and workspace._rowwise_storage is None:
            return False
        if quantizer.columnwise_usage and workspace._columnwise_storage is None:
            return False
    elif isinstance(workspace, QuantizedTensorStorage) and is_custom(workspace):
        # A custom storage reports the directions it holds; a cached entry whose
        # rowwise data was released after a previous forward must be rebuilt.
        usages = workspace.get_usages()
        if quantizer.rowwise_usage and not usages["rowwise"]:
            return False
        if quantizer.columnwise_usage and not usages["columnwise"]:
            return False
    if isinstance(workspace, DebugQuantizedTensor) != isinstance(quantizer, DebugQuantizer):
        return False
    return True


# Cached GEMM-swizzled scales of primary quantized weights
#
# Primary MXFP8/NVFP4 weights keep their block scales in the compact layout, which all-gather,
# dequantization and checkpointing expect, so every GEMM would swizzle them again. With
# ``is_first_microbatch`` set, the modules keep a view of each such weight that shares its data
# and owns its scales in the GEMM-swizzled layout. The view is refreshed when the weights may
# have changed (the first micro-batch); under CUDA graphs the refresh is recorded on every capture
# and skipped on the device when ``skip_update_flag`` holds 1. Refreshes write into the view's
# existing buffers, so captured graphs stay valid.
#
# There are two paths: a list of weights (a dense layer is a list of one; GroupedLinear experts
# with discrete weights are a list of several), and a single grouped tensor.
#
# A view is saved for backward in place of the weight, so it is only built when the weight holds
# both data orientations, and not for weights whose data buffers are reassigned between forward
# and backward (Megatron-FSDP marks those with ``__fsdp_param__``).

_warned_swizzled_scales_view_missed_in_capture = False


def _swizzled_scales_view_missed_in_capture() -> bool:
    """Whether a missing view must not be built now. Warns once when it is during graph capture.

    An allocation made during capture belongs to the graph's memory pool, so a view is never
    built there; the captured GEMMs then swizzle the weight's compact scales on every replay.
    """
    global _warned_swizzled_scales_view_missed_in_capture
    if not torch.cuda.is_current_stream_capturing():
        return False
    if not _warned_swizzled_scales_view_missed_in_capture:
        warnings.warn(
            "The GEMM-swizzled scales of a quantized weight were not cached before CUDA graph"
            " capture, so the captured GEMMs swizzle them on every replay. Run a warmup"
            " iteration with is_first_microbatch set before capturing."
        )
        _warned_swizzled_scales_view_missed_in_capture = True
    return True


def _can_cache_swizzled_scales_view(tensor: QuantizedTensorStorage, columnwise_data) -> bool:
    """Whether a view of ``tensor`` can stand in for it in forward and backward.

    Backward may need column-wise data. A weight without it gets it built in backward (NVFP4
    derives it from compact row-wise scales), which must happen on the weight itself, so such a
    weight is not cached until it holds both orientations. Grad mode cannot tell whether
    backward will run: module forwards execute inside autograd functions, where it is disabled.
    """
    return columnwise_data is not None and not getattr(tensor, "__fsdp_param__", False)


def _needs_gemm_swizzled_scales_view(tensor: QuantizedTensor) -> bool:
    """Whether a primary quantized weight keeps compact block scales that each GEMM swizzles,
    and a cached view of it can be used."""
    return (
        isinstance(tensor, (MXFP8TensorStorage, NVFP4TensorStorage))
        and tensor._quantizer is not None
        and not tensor._with_gemm_swizzled_scales
        and _can_cache_swizzled_scales_view(tensor, tensor._columnwise_data)
    )


def _swizzled_scales_like(
    scales: Optional[torch.Tensor],
    quantizer: Quantizer,
    shape: Tuple[int, ...],
    columnwise: bool,
    num_tensors: int = 1,
) -> Optional[torch.Tensor]:
    """Uninitialized buffer for the GEMM-swizzled layout of ``scales``.

    ``scales`` belong to ``num_tensors`` weights of the same ``shape``: one dense weight, or the
    experts of a grouped weight, stored one after another. The swizzled scales of each weight are
    padded to the GEMM tile, which is the quantizer's scale shape.
    """
    if scales is None:
        return None
    scale_shape = quantizer.get_scale_shape(shape, columnwise)
    if num_tensors > 1:
        scale_shape = [num_tensors * math.prod(scale_shape)]
    return torch.empty(scale_shape, dtype=scales.dtype, device=scales.device)


def _make_gemm_swizzled_scales_view(tensor: QuantizedTensor) -> QuantizedTensor:
    """View of ``tensor`` that shares its data and owns buffers for GEMM-swizzled scales."""
    kwargs = tensor.get_metadata()
    for key, columnwise in (("rowwise_scale_inv", False), ("columnwise_scale_inv", True)):
        kwargs[key] = _swizzled_scales_like(
            kwargs[key], tensor._quantizer, tensor.shape, columnwise
        )
    kwargs["with_gemm_swizzled_scales"] = True
    return type(tensor)(
        shape=tensor.shape,
        dtype=tensor.dtype,
        requires_grad=False,
        device=tensor.device,
        **kwargs,
    )


def _view_shares_buffers(view: Optional[QuantizedTensor], tensor: QuantizedTensor) -> bool:
    """Whether a cached view was built from the weight's current data (and NVFP4 amax) buffers."""
    if type(view) is not type(tensor):
        return False
    if view._rowwise_data is not tensor._rowwise_data:
        return False
    if view._columnwise_data is not tensor._columnwise_data:
        return False
    if isinstance(tensor, NVFP4TensorStorage):
        return (
            view._amax_rowwise is tensor._amax_rowwise
            and view._amax_columnwise is tensor._amax_columnwise
        )
    return True


def _get_gemm_swizzled_scales_views(
    tensors: List[QuantizedTensor],
    views: List[Optional[QuantizedTensor]],
    update_views: bool,
    skip_update_flag: Optional[torch.Tensor],
) -> Tuple[List[QuantizedTensor], List[Optional[QuantizedTensor]]]:
    """Return the cached GEMM-swizzled-scales views of a list of weights, refreshing them.

    All weights are refreshed together, with one swizzle launch per scale orientation. A view
    stays valid while the weight keeps the data buffers it was built from; buffers replaced by
    reassignment are detected by identity, so the check costs no device or shape queries.

    Returns the tensors to use in the GEMMs and, per weight, a newly built view for the caller
    to cache (``None`` if the cached view was reused).
    """
    gemm_tensors, new_views = [], []
    for tensor, view in zip(tensors, views):
        if _view_shares_buffers(view, tensor):
            gemm_tensors.append(view)
            new_views.append(None)
            continue
        if _swizzled_scales_view_missed_in_capture():
            return list(tensors), [None] * len(tensors)
        view = _make_gemm_swizzled_scales_view(tensor)
        gemm_tensors.append(view)
        new_views.append(view)
    if any(view is not None for view in new_views):
        # Newly built views must be filled, whatever the flag says.
        tex.multi_tensor_swizzle_scales_for_gemm_into_(tensors, gemm_tensors)
    elif skip_update_flag is not None:
        tex.multi_tensor_swizzle_scales_for_gemm_into_(tensors, gemm_tensors, skip_update_flag)
    elif update_views:
        tex.multi_tensor_swizzle_scales_for_gemm_into_(tensors, gemm_tensors)
    return gemm_tensors, new_views


def _needs_grouped_tensor_gemm_swizzled_scales_view(tensor: GroupedTensorStorage) -> bool:
    """Whether a primary quantized grouped weight keeps compact block scales, and a cached view
    of it can be used.

    Only recipes that the grouped scale swizzle in the common layer supports (MXFP8) qualify;
    the grouped GEMM swizzles exactly those on every call. A grouped weight's experts all have
    the same shape.
    """
    return (
        isinstance(tensor.quantizer, MXFP8Quantizer)
        and tensor.all_same_shape()
        and not tensor._with_gemm_swizzled_scales
        and _can_cache_swizzled_scales_view(tensor, tensor.columnwise_data)
    )


def _make_grouped_tensor_gemm_swizzled_scales_view(tensor: GroupedTensorStorage) -> GroupedTensor:
    """Grouped counterpart of :func:`_make_gemm_swizzled_scales_view`."""
    expert_shape = (tensor.get_common_first_dim(), tensor.get_common_last_dim())
    return GroupedTensor(
        shape=tensor.logical_shape,
        dtype=tensor.fake_dtype,
        num_tensors=tensor.num_tensors,
        shapes=tensor.tensor_shapes,
        quantizer=tensor.quantizer,
        data=tensor.rowwise_data,
        columnwise_data=tensor.columnwise_data,
        scale_inv=_swizzled_scales_like(
            tensor.scale_inv, tensor.quantizer, expert_shape, False, tensor.num_tensors
        ),
        columnwise_scale_inv=_swizzled_scales_like(
            tensor.columnwise_scale_inv, tensor.quantizer, expert_shape, True, tensor.num_tensors
        ),
        amax=tensor.amax,
        columnwise_amax=tensor.columnwise_amax,
        scale=tensor.scale,
        first_dims=tensor.first_dims,
        last_dims=tensor.last_dims,
        tensor_offsets=tensor.tensor_offsets,
        offsets=tensor.offsets,
        with_gemm_swizzled_scales=True,
        scale_inv_dtype=tensor._scale_inv_dtype,
    )


def _get_grouped_tensor_gemm_swizzled_scales_view(
    tensor: GroupedTensorStorage,
    view: Optional[GroupedTensor],
    update_view: bool,
    skip_update_flag: Optional[torch.Tensor],
) -> Tuple[GroupedTensorStorage, Optional[GroupedTensor]]:
    """Grouped counterpart of :func:`_get_gemm_swizzled_scales_views` for one grouped weight.

    Returns the tensor to use in the GEMM and a newly built view for the caller to cache
    (``None`` if the cached view was reused).
    """
    if (
        isinstance(view, GroupedTensor)
        and view.rowwise_data is tensor.rowwise_data
        and view.columnwise_data is tensor.columnwise_data
        and view.amax is tensor.amax
        and view.columnwise_amax is tensor.columnwise_amax
    ):
        if skip_update_flag is not None:
            tex.grouped_swizzle_for_gemm_into_(tensor, view, skip_update_flag)
        elif update_view:
            tex.grouped_swizzle_for_gemm_into_(tensor, view)
        return view, None
    if _swizzled_scales_view_missed_in_capture():
        return tensor, None
    view = _make_grouped_tensor_gemm_swizzled_scales_view(tensor)
    tex.grouped_swizzle_for_gemm_into_(tensor, view)
    return view, view


def _update_primary_weight_usage(tensor: QuantizedTensor, quantizer: Quantizer) -> None:
    """Make an already-quantized weight hold the data orientations its quantizer uses."""
    tensor.update_usage(
        rowwise_usage=True if quantizer.rowwise_usage else None,
        columnwise_usage=True if quantizer.columnwise_usage else None,
    )


def quantize_weight(
    *,
    tensor: Optional[torch.Tensor] = None,
    quantizer: Optional[Quantizer] = None,
    workspace: Optional[QuantizedTensorStorage] = None,
    update_workspace: bool = True,
    skip_update_flag: Optional[torch.Tensor] = None,
    fsdp_group: Optional["dist_group_type"] = None,
    workspace_dtype: Optional[torch.dtype] = None,
    cache: bool = False,
) -> Tuple[QuantizedTensorStorage, Optional[QuantizedTensorStorage]]:
    """Quantize a weight tensor, optionally reusing a cached workspace.

    Parameters
    ----------
    tensor: torch.Tensor, optional
        Weight tensor to quantize.
    quantizer: Quantizer, optional
        Quantizer for casting the weight.
    workspace: QuantizedTensorStorage, optional
        Previously cached workspace (from the module's ``_fp8_workspaces``).
        ``None`` indicates a cache miss.
    update_workspace: bool, default = True
        Whether to update an existing workspace with fresh values.
    skip_update_flag: torch.Tensor, optional
        GPU flag to conditionally skip the update.
    fsdp_group: dist_group_type, optional
        FSDP process group the weights are distributed over.
    workspace_dtype: torch.dtype, optional
        High-precision dtype for debug quantization workspaces.
    cache: bool, default = False
        If ``True`` and a new workspace is created, it will be returned
        as the second element so the caller can store it. For a primary
        MXFP8/NVFP4 weight with compact scales, the workspace is a view
        that shares the weight's data and holds GEMM-swizzled scales; it is
        refreshed under the same rules as a quantized workspace.

    Returns
    -------
    (weightmat, new_workspace)
        *weightmat*: quantized weight ready for GEMM.
        *new_workspace*: non-``None`` only when a brand-new workspace was
        created **and** ``cache=True``.  The caller should store it in
        ``_fp8_workspaces``.
    """

    # Already-quantized weight (primary FP8 parameters)
    if isinstance(tensor, QuantizedTensor):
        _update_primary_weight_usage(tensor, quantizer)
        if isinstance(quantizer, DebugQuantizer):
            tensor = quantizer.wrap_quantized_tensor(tensor)
            return tensor, None
        if not cache or fsdp_group is not None or not _needs_gemm_swizzled_scales_view(tensor):
            return tensor, None
        (view,), (new_view,) = _get_gemm_swizzled_scales_views(
            [tensor], [workspace], update_workspace, skip_update_flag
        )
        return view, new_view

    # Validate workspace
    if workspace is not None and quantizer is not None:
        if not _is_weight_workspace_valid(workspace, quantizer):
            workspace = None

    # FSDP gather on cached workspace
    if (
        workspace is not None
        and tensor is not None
        and fsdp_group is not None
        and workspace.data.shape != tensor.data.shape
    ):
        _fsdp_gather_tensors(fsdp_group, [tensor.data.shape], workspace)

    # Cache hit — update in-place and return
    if workspace is not None:
        if skip_update_flag is not None:
            update_workspace = True
        if update_workspace:
            if tensor is None:
                raise ValueError("tensor kwarg must be provided to update FP8 workspace")
            if hasattr(workspace, "quantize_"):
                workspace.quantize_(tensor, noop_flag=skip_update_flag)
            else:
                tex.quantize(tensor, quantizer, workspace, skip_update_flag)
        return workspace, None

    # Cache miss — create new workspace
    if tensor is None or quantizer is None:
        raise ValueError("tensor and quantizer kwargs must be provided to construct FP8 workspace")
    if cache:
        # Ensure the tensor in the cache is an instance of torch.Tensor,
        # as it persists beyond a single forward pass.
        # Setting internal=True would cause the data to be removed in prepare_for_saving(...).
        saved_internal = quantizer.internal
        quantizer.internal = False
    out = quantizer.quantize(tensor, dtype=workspace_dtype)
    if cache:
        quantizer.internal = saved_internal
        return out, out
    return out, None


def quantize_weights(
    *,
    tensors: List[torch.Tensor],
    quantizers: List[Optional[Quantizer]],
    workspaces: Optional[List[Optional[QuantizedTensorStorage]]],
    update_workspace: bool,
    skip_update_flag: Optional[torch.Tensor],
    workspace_dtype: Optional[torch.dtype],
    cache: bool,
) -> Tuple[List[QuantizedTensorStorage], List[Optional[QuantizedTensorStorage]]]:
    """Apply :func:`quantize_weight` to several weights, e.g. the experts of a grouped GEMM.

    The weights are assumed to be of one kind, as GroupedLinear experts are, so the first one
    decides the path: primary MXFP8/NVFP4 weights refresh their cached GEMM-swizzled scales
    together, with one swizzle launch per scale orientation; other weights go through
    :func:`quantize_weight` one at a time.

    Returns per-weight ``(weightmat, new_workspace)`` lists, as :func:`quantize_weight`.
    """
    if not tensors:
        return [], []
    workspaces = workspaces if workspaces else [None] * len(tensors)
    if (
        cache
        and isinstance(tensors[0], QuantizedTensor)
        and not isinstance(quantizers[0], DebugQuantizer)
    ):
        for tensor, quantizer in zip(tensors, quantizers):
            _update_primary_weight_usage(tensor, quantizer)
        if not _needs_gemm_swizzled_scales_view(tensors[0]):
            return list(tensors), [None] * len(tensors)
        return _get_gemm_swizzled_scales_views(
            tensors, workspaces, update_workspace, skip_update_flag
        )
    weightmats, new_workspaces = [], []
    for tensor, quantizer, workspace in zip(tensors, quantizers, workspaces):
        weightmat, new_workspace = quantize_weight(
            tensor=tensor,
            quantizer=quantizer,
            workspace=workspace,
            update_workspace=update_workspace,
            skip_update_flag=skip_update_flag,
            workspace_dtype=workspace_dtype,
            cache=cache,
        )
        weightmats.append(weightmat)
        new_workspaces.append(new_workspace)
    return weightmats, new_workspaces


class TransformerEngineBaseModule(torch.nn.Module, ABC):
    """Base TE module."""

    def __init__(self, name: Optional[str] = None) -> None:
        super().__init__()
        if not torch.cuda.is_available():
            raise RuntimeError("TransformerEngine needs CUDA.")
        self.name = name
        self.next_iter_when_debug_should_be_run = 0
        self.fp8_initialized = False
        self.fp8 = False
        self.fp8_calibration = False
        self.fp8_meta = {}
        self.fp8_meta["fp8_checkpoint"] = False
        self.fp8_meta["fp8_group"] = None
        self.fp8_meta_tensors_initialized = False
        self.quantizers = {"scaling_fwd": [], "scaling_bwd": []}
        self.tp_group = None
        self.tp_group_initialized = False
        self.tp_size = 1
        self.sequence_parallel = False
        self.param_init_meta = {}
        self.primary_weights_in_fp8 = FP8GlobalStateManager.with_fp8_parameters()
        self.preserve_high_precision_init_val = FP8GlobalStateManager.with_high_precision_init_val()
        self.fsdp_wrapped = False
        self.fsdp_group = None
        self._fp8_workspaces: Dict[str, QuantizedTensor] = {}
        self.activation_dtype: Optional[torch.dtype] = None
        self.wgrad_accumulation_and_reduce_hooks = []
        self.wgrad_store = None
        self._output_quantizer_role: Optional[QuantizerRole] = None
        self._grad_input_quantizer_role: Optional[QuantizerRole] = None

        if not TEDebugState.debug_enabled:
            TEDebugState.initialize()
        self._validate_name()

    def fast_setattr(self, name: str, value: Any) -> None:
        """
        Fast version of the Module's set attribute function.
        Should be used for regular attributes, but not properties nor parameters/buffers.
        """
        self.__dict__[name] = value

    def module_setattr(self, name: str, value: Any) -> None:
        """
        Regular version of the Module's set attribute function.
        Should be used only when the fast version cannot be used - for the properties,
        parameters and buffers.
        """
        super().__setattr__(name, value)

    def _apply(self, *args, **kwargs):
        """Re-attach attributes that ``swap_tensors`` moves off a quantized or grouped parameter.

        ``_apply`` moves wrapper subclasses by exchanging the parameter's whole
        ``__dict__``, which carries the inner buffers over but takes externally
        attached state (``_high_precision_init_val``, ``main_grad``, ...) with it.
        """
        snapshots = {
            name: (param, dict(param.__dict__))
            for name, param in self._parameters.items()
            if isinstance(param, (QuantizedTensorStorage, GroupedTensorStorage))
        }
        out = super()._apply(*args, **kwargs)
        for name, (old_param, attrs) in snapshots.items():
            new_param = self._parameters.get(name)
            if new_param is None:
                raise RuntimeError(
                    f"{type(self).__name__}.{name} disappeared during _apply; the state"
                    " attached to it cannot be restored"
                )
            for key, value in attrs.items():
                # Still present -> tensor state; the post-swap value is the right one.
                if key in new_param.__dict__:
                    continue
                if isinstance(value, MethodType) and value.__self__ is old_param:
                    value = MethodType(value.__func__, new_param)
                setattr(new_param, key, value)
        return out

    @property
    def output_quantizer_role(self) -> Optional[QuantizerRole]:
        """Caller-configurable :class:`QuantizerRole` for the forward output quantizer.

        When set, overrides the default role used by :meth:`get_quantizer_roles`
        for the forward-pass output quantizer slot.  Setting this after
        quantizers have been created forces their recreation on the next
        forward pass.

        See also :attr:`grad_input_quantizer_role` for the backward-pass
        counterpart.
        """
        return self._output_quantizer_role

    @output_quantizer_role.setter
    def output_quantizer_role(self, role: Optional[QuantizerRole]) -> None:
        if role == self._output_quantizer_role:
            return
        self._output_quantizer_role = role
        if self.fp8_meta_tensors_initialized:
            self.fp8_meta_tensors_initialized = False

    @property
    def grad_input_quantizer_role(self) -> Optional[QuantizerRole]:
        """Caller-configurable :class:`QuantizerRole` for the grad-input quantizer.

        Backward-pass counterpart of :attr:`output_quantizer_role`.
        """
        return self._grad_input_quantizer_role

    @grad_input_quantizer_role.setter
    def grad_input_quantizer_role(self, role: Optional[QuantizerRole]) -> None:
        if role == self._grad_input_quantizer_role:
            return
        self._grad_input_quantizer_role = role
        if self.fp8_meta_tensors_initialized:
            self.fp8_meta_tensors_initialized = False

    def _warn_missing_output_quantizer_role(
        self,
        fp8_output: bool,
        fp8_grad: bool,
    ) -> None:
        """Warn when quantized output is requested but no consumer role is set.

        Only relevant for ``CustomRecipe`` where the ``qfactory`` dispatches
        on roles.  Built-in recipes ignore role metadata.
        """
        recipe = FP8GlobalStateManager.get_fp8_recipe()
        if not recipe.custom():
            return
        if fp8_output and self._output_quantizer_role is None:
            warnings.warn(
                f"{type(self).__name__}: fp8_output=True but "
                "output_quantizer_role is not set.  The CustomRecipe qfactory "
                "will receive None for the output quantizer role.",
                stacklevel=3,
            )
        if fp8_grad and self._grad_input_quantizer_role is None:
            warnings.warn(
                f"{type(self).__name__}: fp8_grad=True but "
                "grad_input_quantizer_role is not set.  The CustomRecipe "
                "qfactory will receive None for the grad-input quantizer role.",
                stacklevel=3,
            )

    @property
    def is_fsdp2(self) -> bool:
        """Whether this module is wrapped with FSDP2."""
        if not hasattr(self, "_is_fsdp2"):
            try:
                from ..distributed import _get_module_fsdp_state

                _get_module_fsdp_state(self)
                self._is_fsdp2 = True
            except (RuntimeError, ImportError):
                self._is_fsdp2 = False
        return self._is_fsdp2

    def adjust_amax_history_length(self, length: int, fwd: Optional[bool] = None) -> None:
        """
        Delayed scaling only.

        Increase or decrease size of amax history based on given `length`.

        .. warning::
            This changes the underlying amax memory location.
        """
        if fwd is None:
            fp8_meta_tensor_keys = ("scaling_fwd", "scaling_bwd")
        else:
            fp8_meta_tensor_keys = ("scaling_fwd" if fwd else "scaling_bwd",)

        for meta_key in fp8_meta_tensor_keys:
            if meta_key not in self.fp8_meta:
                # Handles non-parameter FP8 modules, e.g. DPA.
                continue
            curr_len = self.fp8_meta[meta_key].amax_history.shape[0]
            if length == curr_len:
                continue
            if length < curr_len:
                self.fp8_meta[meta_key].amax_history = (
                    self.fp8_meta[meta_key].amax_history[:length].clone()
                )
            elif length > curr_len:
                extra_rows = length - curr_len
                self.fp8_meta[meta_key].amax_history = F.pad(
                    self.fp8_meta[meta_key].amax_history, pad=(0, 0, 0, extra_rows)
                )

            # Update quantizers with new amax pointers.
            self.quantizers[meta_key] = self.fp8_meta[meta_key].make_quantizers()
            # Make sure weight tensors has correct quantizers
            self._update_weight_quantizers()

            # Update the global buffers with new amax and history pointers.
            if FP8GlobalStateManager.get_buffer_info() in self.fp8_meta:
                fwd_pos, fwd_key, bwd_pos, bwd_key = self.fp8_meta[
                    FP8GlobalStateManager.get_buffer_info()
                ]
                qstate = FP8GlobalStateManager.quantization_state
                for pos, buffer_key in zip((fwd_pos, bwd_pos), (fwd_key, bwd_key)):
                    if buffer_key in qstate.global_amax_buffer:
                        if buffer_key not in qstate.global_amax_history_buffer:
                            raise RuntimeError(
                                "TE internal error during amax history change: "
                                f"buffer_key '{buffer_key}' found in global_amax_buffer "
                                "but missing from global_amax_history_buffer"
                            )
                        qstate.global_amax_history_buffer[buffer_key][pos] = self.fp8_meta[
                            meta_key
                        ].amax_history
                        qstate.global_amax_buffer[buffer_key][pos] = self.fp8_meta[
                            meta_key
                        ].amax_history[0]

    def set_meta_tensor(self, fwd: bool, recipe: Recipe) -> None:
        """Init scales and amaxes for fwd | bwd."""
        fp8_meta_tensor_key = "scaling_fwd" if fwd else "scaling_bwd"

        # Return early if recipe state matches recipe
        if self.fp8_meta_tensors_initialized:
            recipe_state = self.fp8_meta[fp8_meta_tensor_key]
            # TODO(#3157): Match built-in recipes by full config, not just RecipeState type, so
            # same-class mid-training changes rebuild quantizers/workspaces correctly.
            if recipe.delayed() and isinstance(recipe_state, DelayedScalingRecipeState):
                self.adjust_amax_history_length(recipe.amax_history_len, fwd=fwd)
                return
            if recipe.mxfp8() and isinstance(recipe_state, MXFP8BlockScalingRecipeState):
                return
            if recipe.float8_current_scaling() and isinstance(
                recipe_state, Float8CurrentScalingRecipeState
            ):
                return
            if recipe.float8_block_scaling() and isinstance(
                recipe_state, Float8BlockScalingRecipeState
            ):
                return
            if recipe.nvfp4() and isinstance(recipe_state, NVFP4BlockScalingRecipeState):
                return
            if recipe.custom() and isinstance(recipe_state, CustomRecipeState):
                # TODO(#3157): Compare CustomRecipe/qfactory config here. qfactory changes made
                # mid-training on the same recipe object currently do not take effect because
                # stale quantizers are reused.
                if recipe_state.recipe is recipe:
                    return

        # Max. number of fp8 tensors per GEMM = 3 (input, weight, output) for fwd and
        # 2 (grad_output and grad_input) for bwd
        num_fp8_tensors = self.fp8_meta["num_gemms"] * 3 if fwd else self.fp8_meta["num_gemms"] * 2

        # Initialize recipe state and quantizers
        roles = self.get_quantizer_roles(  # pylint: disable=assignment-from-none
            fwd=fwd, num_quantizers=num_fp8_tensors
        )
        if roles is not None:
            assert (
                len(roles) == num_fp8_tensors
            ), f"Recipe roles must match number of quantizers ({len(roles)=} vs {num_fp8_tensors=})"
        recipe_state = RecipeState.create(  # pylint: disable=assignment-from-none
            recipe,
            mode=("forward" if fwd else "backward"),
            num_quantizers=num_fp8_tensors,
            roles=roles,
        )

        # Reached the rebuild path because ``fp8_meta_tensors_initialized``
        # was flipped to False after first init — most commonly because the
        # ``output_quantizer_role`` / ``grad_input_quantizer_role`` setter
        # invalidated state when a parent module (e.g. ``MultiheadAttention``)
        # wired boundary roles. That setter is recipe-agnostic, so this code
        # fires even for built-in recipes that don't consume role information
        # in ``make_quantizers``.
        #
        # Rebuilding the recipe state must preserve persistent training
        # buffers (delayed-scaling ``scale`` / ``amax_history``) so the new
        # quantizer instances and the ``FP8GlobalStateManager`` reduction
        # buffers end up viewing the SAME tensor objects, and so any
        # checkpoint-loaded state isn't silently destroyed on the first
        # forward after ``load_state_dict``.
        old_state = self.fp8_meta.get(fp8_meta_tensor_key)
        if old_state is not None:
            recipe_state.inherit_state_from(old_state)

        self.fp8_meta[fp8_meta_tensor_key] = recipe_state
        self.quantizers[fp8_meta_tensor_key] = recipe_state.make_quantizers()

    def get_quantizer_roles(
        self,
        *,
        fwd: bool,  # pylint: disable=unused-argument
        num_quantizers: int,  # pylint: disable=unused-argument
    ) -> Optional[List[QuantizerRole]]:
        """Return an ordered list of :class:`QuantizerRole` for quantizers.

        Overview
        --------
        When using ``CustomRecipe``, the quantizer factory is called once
        per quantizer slot.  Each call receives a ``QuantizerRole`` that
        tells the factory *what* is being quantized so it can return the
        right quantizer.

        This method builds the role list.  Subclasses override it to
        describe their internal GEMM layout.

        Slot layout
        -----------
        Return one ``QuantizerRole`` per slot, in the same order as the
        module's quantizer array.  For example, ``Linear`` uses 3
        forward slots ``[input, weight, output]`` and 2 backward slots
        ``[grad_output, grad_input]``.  Multi-GEMM modules like
        ``LayerNormMLP`` repeat that pattern for each GEMM:
        ``[fc1_input, fc1_weight, fc1_output, fc2_input, fc2_weight, fc2_output]``.

        What to put in each slot
        ------------------------
        Create a ``QuantizerRole(module_type=..., tensor_type=...,
        name=...)`` for each slot:

        * **module_type** — the kind of module: ``"linear"``,
          ``"grouped_linear"``, ``"dpa"``, etc.  The factory can dispatch
          on this to use different quantization formats per module type.
        * **tensor_type** — what tensor this slot holds, in the module's
          own vocabulary.  For linears: ``"input"``, ``"weight"``,
          ``"grad_output"``, etc.  For DPA: ``"qkv"``, ``"s"``,
          ``"do"``, ``"dp"``, etc.
        * **name** — the instance name (e.g. ``"encoder.layer0.fc1"``),
          propagated from the ``name=`` constructor argument.  The factory
          can dispatch on this to target specific layers.

        Boundary slots
        --------------
        The last slot of a forward GEMM group (output) and the last slot
        of a backward group (grad_input) are **boundary** slots — the
        tensor leaves this module and enters an unknown consumer.  For
        these slots, use ``self._output_quantizer_role`` (fwd) and
        ``self._grad_input_quantizer_role`` (bwd), which default to
        ``None``.  A parent module (e.g. ``MultiheadAttention``) can set
        these attributes to fill in the consumer identity; see
        ``MultiheadAttention._update_output_quantizer_roles`` for an
        example.

        Return value
        ------------
        * A list of ``QuantizerRole`` with length ``num_quantizers``.
        * ``None`` to opt out of role-based dispatch.

        Not implemented (default)
        ~~~~~~~~~~~~~~~~~~~~~~~~~
        The base implementation returns ``None``.  When ``None`` is
        returned, ``CustomRecipeState`` emits a warning and falls back
        to bare ``QuantizerRole()`` instances (all fields empty) for
        every slot.  The factory still gets called once per slot, but
        every call receives an identical empty role — it cannot
        distinguish input from weight, forward from backward, or one
        module from another.  What happens then depends entirely on the
        factory: it may return the same quantizer for all slots (acting
        as a uniform recipe), or it may raise an error if it requires
        meaningful roles to dispatch on.
        """
        return None

    def _update_weight_quantizers(self) -> None:
        """Update the quantizers for the weight tensors."""
        weight_tensors = self._get_weight_tensors()
        weight_quantizers = self._get_weight_quantizers()
        if len(weight_tensors) != len(weight_quantizers):
            raise ValueError(
                f"Number of weight tensors ({len(weight_tensors)}) and quantizers "
                f"({len(weight_quantizers)}) must match"
            )
        for weight, quantizer in zip(weight_tensors, weight_quantizers):
            if quantizer is not None and isinstance(weight, QuantizedTensorStorage):
                weight.update_quantizer(quantizer)

    def _get_weight_tensors(self) -> List[Union[torch.Tensor, QuantizedTensorStorage]]:
        """Get the weight tensors of the module."""
        raise NotImplementedError(
            f"{self.__class__.__name__} class does not implement _get_weight_tensors function"
        )

    def _get_weight_quantizers(self) -> List[Quantizer]:
        """Get the weight quantizers of the module."""
        raise NotImplementedError(
            f"{self.__class__.__name__} class does not implement _get_weight_quantizers function"
        )

    def _enable_weight_preswizzle(
        self,
        quantizer: Quantizer,
        weight: torch.Tensor,
    ) -> bool:
        """Whether to fuse scale-factor swizzling into weight quantization.

        When enabled, scales are preswizzled during quantization instead of lazily
        inside every GEMM. Disabled when primary weights are already quantized
        (dequant and FSDP2 all-gather expect the unswizzled layout). For NVFP4,
        enabled only for shapes/architectures where the fused swizzle+quantize
        kernel is supported. Weight quantization always uses the single-tensor
        kernel (including GroupedLinear's cached weights), so NVFP4 RHT
        eligibility uses that kernel's 64-row alignment.
        """
        if self.primary_weights_in_fp8:
            return False
        if isinstance(quantizer, (MXFP8Quantizer, MXFP4Quantizer)):
            return True
        if isinstance(quantizer, NVFP4Quantizer):
            rows, cols = weight.numel() // weight.shape[-1], weight.shape[-1]
            arch_supported = get_device_compute_capability() >= (10, 0)
            if quantizer.with_rht:
                return arch_supported and rows % 64 == 0 and cols % 128 == 0
            return (
                arch_supported
                and quantizer.with_2d_quantization
                and not quantizer.row_scaled_nvfp4
                and not quantizer.nvfp4_use_4over6
                and rows % 128 == 0
                and cols % 128 == 0
            )
        return False

    def init_fp8_meta_tensors(self, recipe: Recipe) -> None:
        """Init scales and amaxes."""
        self.set_meta_tensor(True, recipe)
        self.set_meta_tensor(False, recipe)

        self.fast_setattr("fp8_meta_tensors_initialized", True)

    def get_fp8_meta_tensors(self) -> None:
        """Get scales and amaxes."""
        fwd_key, bwd_key = "scaling_fwd", "scaling_bwd"
        if fwd_key not in self.fp8_meta or bwd_key not in self.fp8_meta:
            return None

        fp8_meta_tensors = {fwd_key: [], bwd_key: []}
        with torch.no_grad():
            for key in (fwd_key, bwd_key):
                fp8_meta_tensors[key].append(self.fp8_meta[key].scale.clone())
                fp8_meta_tensors[key].append(self.fp8_meta[key].amax_history.clone())
        return fp8_meta_tensors

    def reset_fp8_meta_tensors(self, fp8_meta_tensors=None) -> None:
        """Reset scales and amaxes."""

        def reset(key):
            if key in self.fp8_meta:
                if fp8_meta_tensors is None:
                    self.fp8_meta[key].scale.copy_(torch.ones_like(self.fp8_meta[key].scale))
                    self.fp8_meta[key].amax_history.copy_(
                        torch.zeros_like(self.fp8_meta[key].amax_history)
                    )
                else:
                    if key not in fp8_meta_tensors:
                        raise KeyError(
                            f"Cannot reset fp8 tensors: key '{key}' not found in fp8_meta_tensors. "
                            f"Available keys: {list(fp8_meta_tensors.keys())}"
                        )
                    self.fp8_meta[key].scale.copy_(fp8_meta_tensors[key][0])
                    self.fp8_meta[key].amax_history.copy_(fp8_meta_tensors[key][1])

        with torch.no_grad():
            reset("scaling_fwd")
            reset("scaling_bwd")

    def get_extra_state(self) -> torch.Tensor:
        """Save before checkpointing."""

        # This implementation is working around a few issues:
        #
        # (1) PyTorch's "extra state" infrastructure might be able to
        #     support any picklable type, but they make no guarantees.
        #     We have experienced problems (e.g. in ONNX export) with
        #     non-tensor extra state.
        # (2) PyTorch's checkpointing infrastructure does not remap
        #     devices for "extra state" like it does for "state dict".
        #     Thus, we want to avoid putting extra state on the GPU
        #     since it may be loaded on the wrong device.
        # (3) The extra state consists of many small tensors. If we
        #     want to copy them all to CPU, then we need to avoid the
        #     overhead of many GPU-CPU memory transfers.
        #
        # See: https://github.com/NVIDIA/TransformerEngine/pull/351
        # See: https://github.com/NVIDIA/TransformerEngine/pull/363

        def to_cpu(src: torch.Tensor) -> torch.Tensor:
            """Helper function to make CPU copy of tensor

            Memory transfer is asynchronous w.r.t. host, so GPU should
            be synchronized before using result.

            """
            dst = torch.empty_like(src, device="cpu")
            dst.copy_(src, non_blocking=True)
            return dst

        # Store FP8 state if needed
        state = None
        fp8_checkpoint = self.fp8_meta["fp8_checkpoint"] or self.fp8 or self.fp8_calibration
        if not fp8_checkpoint:
            return torch.empty(0, dtype=torch.uint8)

        recipe = self.fp8_meta["recipe"]
        if is_stateless_recipe(recipe):
            return torch.empty(0, dtype=torch.uint8)

        # Copy tensors to CPU and store
        state = {}
        state["recipe"] = recipe
        if _has_delayed_scaling_state(self.fp8_meta):
            state["scale_fwd"] = to_cpu(self.fp8_meta["scaling_fwd"].scale)
            state["amax_history_fwd"] = to_cpu(self.fp8_meta["scaling_fwd"].amax_history)
            state["scale_bwd"] = to_cpu(self.fp8_meta["scaling_bwd"].scale)
            state["amax_history_bwd"] = to_cpu(self.fp8_meta["scaling_bwd"].amax_history)

        # Store other pickelable values
        extra = {}
        for k, v in self.fp8_meta.items():
            if k != "buffer_index_and_autocast_key" and isinstance(
                v, (bool, int, float, str, tuple, list)
            ):
                extra[k] = v
        state["extra_fp8_variables"] = extra

        # Serialize state into byte tensor
        torch.cuda.synchronize()
        state_serialized = bytearray(pickle.dumps(state))
        state_serialized = torch.frombuffer(state_serialized, dtype=torch.uint8)
        return state_serialized

    def set_extra_state(self, state: torch.Tensor) -> None:
        """Load previous state."""

        # Maintain backwards compatibility with older checkpoints.
        if state is None:
            return

        # Load state
        context = self.__class__.__name__
        if isinstance(state, torch.Tensor):
            # Empty extra state does not need pickle handling.
            if state.numel() == 0:
                return
            state_bytes = state.detach().cpu().numpy().tobytes()
            if not should_load_extra_state_pickle(state_bytes, context):
                return
            state = pickle.loads(state_bytes)
        elif isinstance(state, io.BytesIO):
            # Deprecated format with io.BytesIO. Treat it as unsafe pickle.
            if not unsafe_pickle_extra_state_enabled():
                raise RuntimeError(extra_state_pickle_advisory(context))
            state.seek(0)
            state = torch.load(state, map_location=te_device_type(), weights_only=False)
        else:
            raise RuntimeError("Unsupported checkpoint format.")

        if state is None:
            return

        # TE 1.x checkpoint compatibility: add DelayedScaling recipe if missing
        if "recipe" not in state:
            # TE 1.x only supported delayed scaling, which was the default recipe
            state["recipe"] = DelayedScaling()
            # TE 1.x also saved scale_inv, which is not needed with Recipe object
            state.pop("scale_inv_fwd", None)
            state.pop("scale_inv_bwd", None)

        # Load extra items
        self.fp8_meta.update(state["extra_fp8_variables"])
        self.fp8_meta["recipe"] = state["recipe"]
        if "global_fp8_buffer_pos_fwd_recompute" in self.fp8_meta:
            del self.fp8_meta["global_fp8_buffer_pos_fwd_recompute"]

        # Initialize before loading
        self.init_fp8_meta_tensors(self.fp8_meta["recipe"])

        def copy_tensor(src: torch.Tensor, dst: torch.Tensor) -> None:
            """Helper function to copy tensor from CPU

            Memory transfer is asynchronous w.r.t. host, so GPU should
            be synchronized before using result.

            """
            dst.copy_(src, non_blocking=True)

        # Load tensors
        if _has_delayed_scaling_state(self.fp8_meta):
            copy_tensor(state["scale_fwd"], self.fp8_meta["scaling_fwd"].scale)
            copy_tensor(state["amax_history_fwd"], self.fp8_meta["scaling_fwd"].amax_history)
            copy_tensor(state["scale_bwd"], self.fp8_meta["scaling_bwd"].scale)
            copy_tensor(state["amax_history_bwd"], self.fp8_meta["scaling_bwd"].amax_history)
        torch.cuda.synchronize()

    def set_activation_dtype(self, inp: torch.Tensor) -> None:
        """Get activation data type for AMP."""
        # Native AMP (`torch.autocast`) gets highest priority
        if torch_is_autocast_gpu_enabled():
            self.fast_setattr("activation_dtype", torch_get_autocast_gpu_dtype())
            return
        dtype = inp.dtype
        # All checks after this have already been performed once, thus skip
        if self.activation_dtype == dtype:
            return

        if not self.allow_different_data_and_param_types:
            for name, param in self.named_parameters():
                if param is not None:
                    if dtype != param.dtype:
                        raise TypeError(
                            "Data types for parameters must match when outside of autocasted "
                            f"region. Found input dtype: {dtype} and {name!r} dtype: {param.dtype}"
                        )
        self.fast_setattr("activation_dtype", dtype)

    def set_tensor_parallel_group(self, tp_group: Union[dist_group_type, None]) -> None:
        """
        Set the tensor parallel group for the given
        module before executing the forward pass.

        Parameters
        ----------
        tp_group : ProcessGroup, default = None
                  tensor parallel process group.
        """
        self.fast_setattr("tp_group", tp_group)
        self.fast_setattr("tp_group_initialized", True)

    def _get_fp8_params(self) -> Union[List[torch.Tensor], None]:
        """returns the FP8 weights."""
        fp8_params = []
        for param in self.parameters(recurse=False):
            if isinstance(param, QuantizedTensor) and param.requires_grad:
                fp8_params.append(param)
        if len(fp8_params) == 0:
            return None
        return fp8_params

    # This routine is shared across FP8 and FP8_calibration paths so should not actually
    # assume FP8 execution.
    def init_fp8_metadata(self, num_gemms: int = 1) -> None:
        """Initialize fp8 related metadata and tensors during fprop."""
        meta = self.fp8_meta

        fp8 = FP8GlobalStateManager.is_fp8_enabled()
        fp8_parameters = FP8GlobalStateManager.with_fp8_parameters()
        fp8_calibration = FP8GlobalStateManager.is_fp8_calibration()
        self.fast_setattr("fp8_parameters", fp8_parameters)
        self.fast_setattr("fp8", fp8)
        self.fast_setattr("fp8_calibration", fp8_calibration)
        fp8_enabled = fp8 or fp8_calibration
        meta["fp8_checkpoint"] = fp8_enabled

        _original_recipe = None

        if fp8_parameters or fp8_enabled:
            _original_recipe = meta.get("recipe", None)
            if self.fp8_initialized and FP8GlobalStateManager.get_fp8_recipe() == _original_recipe:
                # FP8 init has already been run and recipe is the same, don't do anything.
                return
            meta["recipe"] = FP8GlobalStateManager.get_fp8_recipe()
        else:
            # If fp8 isn't enabled, turn off and return.
            self.fast_setattr("fp8_initialized", False)
            return

        if fp8_parameters and not self.fp8_initialized:
            meta["num_gemms"] = num_gemms
            self.init_fp8_meta_tensors(meta["recipe"])

        if fp8_enabled:
            # Set FP8 and other FP8 metadata
            meta["num_gemms"] = num_gemms
            meta["fp8_group"] = FP8GlobalStateManager.get_fp8_group()

            # Set FP8_MAX per tensor according to recipe
            if hasattr(meta["recipe"], "fp8_format"):
                meta["fp8_max_fwd"] = meta["recipe"].fp8_format.value.max_fwd
                meta["fp8_max_bwd"] = meta["recipe"].fp8_format.value.max_bwd

            # Allocate scales and amaxes
            self.init_fp8_meta_tensors(meta["recipe"])
            self.fast_setattr("fp8_initialized", True)

            meta["recipe"] = FP8GlobalStateManager.get_fp8_recipe()

        _current_recipe = meta["recipe"]
        if _original_recipe is not None and not (
            issubclass(_current_recipe.__class__, _original_recipe.__class__)
            or issubclass(_original_recipe.__class__, _current_recipe.__class__)
        ):
            warnings.warn(
                f"Recipe type changed from {_original_recipe.__class__.__name__} "
                f"to {_current_recipe.__class__.__name__}. "
                "This may affect model behavior."
            )
            # Clear cached workspaces as they were created with the old recipe/quantizer type
            self._fp8_workspaces.clear()

    def prepare_forward(
        self,
        inp: torch.Tensor,
        num_gemms: int = 1,
        allow_non_contiguous: bool = False,
        allow_different_data_and_param_types: bool = False,
    ) -> torch.Tensor:
        """Checks and prepares for FWD execution."""
        self.fast_setattr(
            "allow_different_data_and_param_types", allow_different_data_and_param_types
        )
        self.fast_setattr("forwarded_at_least_once", True)

        # Activation recomputation is used and this is the second forward phase.
        if self.fp8 and in_fp8_activation_recompute_phase():
            delayed_scaling_recipe = _has_delayed_scaling_state(self.fp8_meta)
            FP8GlobalStateManager.get_old_fp8_meta_tensors_for_recompute(self.fp8_meta)
        else:
            if inp.device.type != te_device_type():
                raise RuntimeError(
                    f"TransformerEngine needs {te_device_type()}. Got input on device: {inp.device}"
                )

            if self.tp_size > 1:
                if not self.tp_group_initialized:
                    raise RuntimeError(
                        "Tensor parallel group not initialized. Call "
                        "set_tensor_parallel_group() before forward pass when tp_size > 1."
                    )

            self.set_activation_dtype(inp)
            self.init_fp8_metadata(num_gemms=num_gemms)
            self._check_weight_tensor_recipe_correspondence()

            delayed_scaling_recipe = self.fp8 and _has_delayed_scaling_state(self.fp8_meta)
            if delayed_scaling_recipe:
                if self.sequence_parallel:
                    assert (
                        self.fp8_meta["recipe"].custom() or self.fp8_meta["recipe"].reduce_amax
                    ), (
                        "Amax reduction across tensor parallel group is "
                        "necessary when using sequence parallelism with FP8."
                    )

                if not FP8GlobalStateManager.fp8_graph_capturing():
                    FP8GlobalStateManager.add_fp8_tensors_to_global_buffer(self.fp8_meta)

                # Activation recomputation is used and this is the first forward phase.
                if is_fp8_activation_recompute_enabled():
                    FP8GlobalStateManager.copy_forward_fp8_meta_tensors_for_recompute(self.fp8_meta)

        nvtx_range_push(self.__class__.__name__ + " forward")
        if not allow_non_contiguous and not inp.is_contiguous():
            inp = inp.contiguous()
        return inp

    def end_forward(self):
        """
        Required to be called at the end of the forward function to properly handle
        DelayedScaling metadata handling and the NVTX ranges.
        """
        delayed_scaling_recipe = self.fp8 and _has_delayed_scaling_state(self.fp8_meta)
        if delayed_scaling_recipe and self.fp8 and in_fp8_activation_recompute_phase():
            FP8GlobalStateManager.restore_fp8_meta_tensors(self.fp8_meta)
        nvtx_range_pop()

    @contextmanager
    def prepare_forward_ctx(
        self,
        inp: torch.Tensor,
        num_gemms: int = 1,
        allow_non_contiguous: bool = False,
        allow_different_data_and_param_types: bool = False,
    ) -> Generator[torch.Tensor, None, None]:
        """Checks and prepares for FWD execution."""
        inp = self.prepare_forward(
            inp, num_gemms, allow_non_contiguous, allow_different_data_and_param_types
        )
        try:
            yield inp
        finally:
            self.end_forward()

    def set_nccl_overlap_warning_if_tp(self) -> None:
        """When using TP, the NCCL communication needs to be scheduled
        before the GEMM for there to be a guaranteed overlap. From the
        host side in TE, the comm calls are always launched first, but
        to ensure that the GEMM isn't scheduled first, the environment
        variable `CUDA_DEVICE_MAX_CONNECTIONS` needs to be set to 1 to
        force a single channel.
        """
        if self.tp_size == 1:
            return
        num_cuda_work_queues = int(os.getenv("CUDA_DEVICE_MAX_CONNECTIONS", "0"))
        if num_cuda_work_queues != 1:
            warnings.warn(
                "To guarantee overlapping TP and SP collectives with the backward"
                "GEMMs, set environment variable CUDA_DEVICE_MAX_CONNECTIONS = 1"
            )

    @staticmethod
    def grad_output_preprocess(
        ctx,
        grad_output: torch.Tensor,
        row_parallel_mode: bool,
        quantizer: Optional[Quantizer],
    ) -> Tuple[Union[torch.Tensor, None], ...]:
        """Utility function for backward.
        Returns tuple in order (all optional/None based on training precion/recipe):
            R1: gathered `grad_output`.
            R2: bias gradient on R1.

        """
        grad_output = grad_output.contiguous()
        gather_grad_output = row_parallel_mode and ctx.sequence_parallel
        use_fp8_bwd = ctx.fp8 and ctx.backward_override is None

        # Non-FP8 case: bgrad is fused with wgrad for this case.
        if not use_fp8_bwd and not ctx.debug:
            if gather_grad_output:
                if not ctx.ub_overlap_ag:  # Perform NCCL all-gather
                    grad_output, _ = gather_along_first_dim(grad_output, ctx.tp_group)
                else:  # Initialize Userbuffers all-gather
                    grad_output, _ = fill_userbuffers_buffer_for_all_gather(
                        ctx.ub_obj_gradout,
                        grad_output,
                        None,
                        ctx.tp_group,
                    )
            return grad_output, None

        # FP8 with all-gather: unfused bgrad, fused cast + transpose
        # Also supports debug quantization, which is handled inside gather_along_first_dim.
        if gather_grad_output:
            grad_bias = None
            if ctx.use_bias:
                grad_bias = sum_bias_grad(grad_output)
            if ctx.ub_overlap_ag:
                # Quantize the gradient if needed
                if not isinstance(
                    grad_output,
                    (
                        QuantizedTensor,
                        Float8TensorStorage,
                        MXFP8TensorStorage,
                        Float8BlockwiseQTensorStorage,
                    ),
                ):
                    grad_output = quantizer(grad_output)

                # Copy into communication buffer, and replace original gradient with it
                grad_output, _ = fill_userbuffers_buffer_for_all_gather(
                    ctx.ub_obj_gradout,
                    grad_output,
                    quantizer,
                    ctx.tp_group,
                )
            else:
                grad_output, _ = gather_along_first_dim(
                    grad_output,
                    ctx.tp_group,
                    quantizer=quantizer,
                )
            return grad_output, grad_bias

        # Debug without all-gather: unfused cast and bgrad
        # bgrad only if wgrad is in FP8, otherwise it is fused with wgrad and we return None
        if ctx.debug:
            grad_output_ = quantizer(grad_output)
            if ctx.use_bias:
                grad_bias = sum_bias_grad(grad_output)
            else:
                grad_bias = None
            grad_output = grad_output_
            return grad_output, grad_bias

        # FP8 without all-gather: fused bgrad + cast + transpose
        grad_bias = None
        if ctx.use_bias:
            if isinstance(
                grad_output,
                (
                    QuantizedTensor,
                    Float8TensorStorage,
                    MXFP8TensorStorage,
                    Float8BlockwiseQTensorStorage,
                ),
            ):
                grad_bias = sum_bias_grad(grad_output.dequantize())
            else:
                if isinstance(
                    quantizer, (Float8BlockQuantizer, HybridQuantizer, IdentityQuantizer)
                ) or is_custom(quantizer):
                    # Float8BlockQuantizer: unfused until cast_transpose + dgrad is ready.
                    # HybridQuantizer: tex.bgrad_quantize doesn't recognize hybrid quantizers.
                    # IdentityQuantizer: high-precision passthrough; bgrad computed in HP.
                    # Custom recipes may provide quantizers unknown to the C++ extension.
                    grad_bias = sum_bias_grad(grad_output)
                else:
                    grad_bias, grad_output = tex.bgrad_quantize(grad_output, quantizer)
        if not isinstance(grad_output, QuantizedTensorStorage):
            grad_output = quantizer(grad_output)
        return grad_output, grad_bias

    def register_parameter(self, name, param, **kwargs):
        """
        Thin wrapper around PyTorch parameter registration to stash additional parameter
        metedata used in deferred initialization.
        """
        super().register_parameter(name, param)
        # Initialize param_init_meta exactly once during the init. FSDP2 can call
        # register parameter again to change parameters to DTensors. And it calls
        # it without custom fp8 specific kwargs that we need. And so we dont want
        # to reset/loose our fp8 init attributes.
        if hasattr(self, "param_init_meta") and name not in self.param_init_meta:
            self.param_init_meta[name] = _ParameterInitMeta(**kwargs)

    def reset_parameters(self, defer_init: Optional[bool] = False) -> None:
        """
        Reset all module parameters to initial values. Unless deferred initialization
        is specified, all parameters on a 'meta' device are also materialized on a real cuda
        device before the values are reset to initial.
        """
        if defer_init:
            return

        for name, param in self.named_parameters(recurse=False):
            # Check if parameter is a DTensor (FSDP2) or regular tensor
            is_dtensor = isinstance(param, DTensor)
            dtensor_param = param if is_dtensor else None
            # Need to update/quantize local tensor in case of DTensor
            param = param._local_tensor if is_dtensor else param
            # Ensure parameter is on a real device
            if param.device == torch.device("meta"):
                param = torch.empty_like(param, device=te_device_type())
            # Initialize the parameter values on device
            init_fn = self.param_init_meta[name].init_fn
            get_rng_state_tracker = self.param_init_meta[name].get_rng_state_tracker
            if get_rng_state_tracker is None:
                init_fn(param)
            else:
                if hasattr(self, "rng_tracker_name") and self.rng_tracker_name:
                    with get_rng_state_tracker().fork(self.rng_tracker_name):
                        init_fn(param)
                else:
                    with get_rng_state_tracker().fork():
                        init_fn(param)

            # Wrap parameters in QuantizedTensor if needed
            fp8_meta_index = self.param_init_meta[name].fp8_meta_index
            high_precision_init_val = None
            if self.primary_weights_in_fp8 and fp8_meta_index is not None:

                # Keep high-precision values on CPU if needed
                if self.preserve_high_precision_init_val:
                    high_precision_init_val = param.detach().cpu()

                # Configure quantizer
                quantizer = self.quantizers["scaling_fwd"][fp8_meta_index]
                if quantizer is None:
                    raise RuntimeError("Weight quantizer has not been initialized")
                quantizer.set_usage(rowwise=True, columnwise=torch.is_grad_enabled())
                quantizer.internal = False
                # HybridQuantizer is included so its current-scaling / NVFP4
                # sub-quantizers get the same cross-shard amax reduction as the
                # vanilla path (no-op for block-scaled sub-quantizers like MXFP8).
                if is_dtensor and isinstance(
                    quantizer, (Float8CurrentScalingQuantizer, NVFP4Quantizer, HybridQuantizer)
                ):
                    device_mesh = dtensor_param.device_mesh
                    amax_reduction_group = (
                        device_mesh.get_group(mesh_dim="shard")
                        if device_mesh.ndim > 1
                        else device_mesh.get_group()
                    )
                    quantizer.amax_reduction_group = amax_reduction_group
                    quantizer.with_amax_reduction = True
                # Quantize parameter
                param = quantizer(param)

            # Redo parameter wrap in case we broke it above
            # NOTE: Currently this can only be broken when primary weights are in Fp8 but
            #       re-applying the nn.Parameter() wrap is a no-op when the input is already
            #       a parameter so we always re-apply it just for extra safety.
            if is_dtensor:
                # recreate the DTensor from the parameter.
                dtensor_param = DTensor.from_local(
                    param,
                    device_mesh=dtensor_param.device_mesh,
                    placements=dtensor_param.placements,
                    shape=dtensor_param.size(),
                    stride=dtensor_param.stride(),
                )
                dtensor_param = torch.nn.Parameter(dtensor_param)
            else:
                param = torch.nn.Parameter(param)

            # Keep high-precision values on CPU if needed
            if high_precision_init_val is not None:

                # - Master weights are initialized from model weights, if we use fp8 primary
                #   weights to initialize master weights, the numerical values of master weights
                #   are not consistent with the numerical values when we initialize them from
                #   bf16/fp16 weights.
                # - So we add a `_high_precision_init_val` attribute to each model weight to store
                #   the original bf16/fp16 weight on cpu before casting it to fp8. And users can
                #   use `get_high_precision_init_val` to get this cpu tensor.
                # - This cpu tensor is not needed once the master weight is initialized, so users
                #   should call `clear_high_precision_init_val` to remove it after master weight
                #   is initialized.

                # DTensor.from_local() does not preserve object identity,
                # so attach to the DTensor's local tensor when applicable.
                target = dtensor_param._local_tensor if is_dtensor else param
                _attach_high_precision_init_val(target, high_precision_init_val)

            if not is_dtensor:
                self.module_setattr(name, param)
            else:
                self.module_setattr(name, dtensor_param)

    @abstractmethod
    def forward(self):
        """Needs override."""

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """
        This function loads tensors and extra state including fp8 metadata.
        This metadata is essential for copying fp8 tensors, as the copy_ function
        uses the scale_inv parameter from fp8_meta to set the correct scaling factor
        for the new tensor.
        Hence, this extra state must be loaded before the tensor copying process,
        not after, as is typically done in _load_from_state_dict.
        Tensors are copied into fp8 tensors only when self.primary_weights_in_fp8=True,
        otherwise, this behavior is not required.
        """
        if self.primary_weights_in_fp8:
            extra_state_key = prefix + torch.nn.modules.module._EXTRA_STATE_KEY_SUFFIX
            if extra_state_key in state_dict:
                self.set_extra_state(state_dict[extra_state_key])
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def register_wgrad_accumulation_and_reduce_hooks(self, wgrad_accumulation_and_reduce_hook):
        """
        This method is used to manually control the weight gradient accumulation and reduce.
        This method should be called before the backward() method.
        Set the skip_wgrad_accumulation_and_reduce to True to skip the weight gradient accumulation
        and reduce in backward();
        And register the wgrad_accumulation_and_reduce_func to be called in backward_dw() method.
        """
        self.wgrad_accumulation_and_reduce_hooks.append(wgrad_accumulation_and_reduce_hook)

    def need_backward_dw(self):
        """
        Check if this module needs to execute the delayed weight gradient computation.
        This method should be used at the beginning of self.backward_dw() to determine if it
        should actually be executed or just return without doing anything.
        User can also manually call this method to check that before calling into backward_dw().
        """
        return self.wgrad_store is not None and self.wgrad_store.delay_wgrad_compute()

    def backward_dw(self):
        """
        Execute the delayed weight gradient computation.
        This method is called after the main backward pass to compute weight gradients.
        """
        if not self.need_backward_dw():
            return
        with get_nvtx_range_context(f"_{self.__class__.__name__}_wgrad"):
            (wgrad, bgrad), _ = self.wgrad_store.pop()
            if not self.fuse_wgrad_accumulation:
                weight_tensor = noop_cat(self._get_weight_tensors())
                wgrad = wgrad.to(weight_tensor.dtype)
                # Tied parameters and microbatches contribute to the same gradient.
                if weight_tensor.grad is None:
                    weight_tensor.grad = wgrad
                else:
                    weight_tensor.grad.add_(wgrad)
            if self.use_bias and bgrad is not None and bgrad.numel() != 0:
                bias_tensor = noop_cat([getattr(self, name) for name in self.bias_names])
                bgrad = bgrad.to(bias_tensor.dtype)
                if bias_tensor.grad is None:
                    bias_tensor.grad = bgrad
                else:
                    bias_tensor.grad.add_(bgrad)
            del wgrad
            del bgrad
            self._trigger_wgrad_accumulation_and_reduce_hooks()

    def _trigger_wgrad_accumulation_and_reduce_hooks(self):
        """
        Trigger the wgrad accumulation and reduce hooks.
        """
        for wgrad_accumulation_and_reduce_hook in self.wgrad_accumulation_and_reduce_hooks:
            wgrad_accumulation_and_reduce_hook()

    def is_debug_iter(self) -> bool:
        """
        This function checks if the debug should be enabled for this layer.
        """
        debug = TEDebugState.debug_enabled
        if not debug:
            return False

        # If layer is run first time in new iteration,
        # we need to check if the debug should be enabled for this layer -
        # maybe in previous iterations debug features returned information
        # that no feature will be active for this layer for multiple next iterations.
        started_new_iteration = TEDebugState.get_iteration() != getattr(
            self, "debug_last_iteration", None
        )
        if started_new_iteration:
            if self.next_iter_when_debug_should_be_run is None:
                debug = False
            else:
                debug = TEDebugState.get_iteration() >= self.next_iter_when_debug_should_be_run
            self.fast_setattr("debug_last_iteration", TEDebugState.get_iteration())
            self.fast_setattr("debug_enabled_in_this_iteration", debug)
        else:
            # If this is the same iteration as previous invocation of the module,
            # we use the debug value from the first invocation in the iteration.
            debug = self.debug_enabled_in_this_iteration

        self.fast_setattr("debug_last_iteration", TEDebugState.get_iteration())

        if self.wgrad_store is not None:
            if debug and self.wgrad_store.delay_wgrad_compute():
                raise RuntimeError("Delayed wgrad compute is not supported in debug mode.")

        return debug

    def no_debug_features_active(self, quantizers):
        """
        Checks if any debug feature is active for this layer.
        """
        run_current = any_feature_enabled(quantizers)

        # Sometimes features inform that they will not be enabled for particular layer
        # for multiple next iterations.
        self.fast_setattr(
            "next_iter_when_debug_should_be_run", next_iter_when_debug_should_be_run(quantizers)
        )

        if not run_current:
            return True

        return False

    def _validate_name(self):
        """
        Validate name passed to the module.
        It creates a default name with layer count as the variable
        which may be changed by the user of the module.
        """
        if self.name is not None:
            return

        self.name = f"Layer_{TEDebugState.get_layer_count()}"

    def _check_weight_tensor_recipe_correspondence(self) -> None:
        """
        Verify that the weight tensor types match their corresponding recipe type.
        This is invoked in the forward().

        This establishes a 1:1 correspondence between recipe types and tensor types:
        - DelayedScaling → Float8Tensor
        - Float8CurrentScaling → Float8Tensor
        - MXFP8BlockScaling → MXFP8Tensor
        - Float8BlockScaling → Float8BlockTensor

        Example case to check: recipe is DelayedScaling (DelayedScaling is set in autocast()),
        but the weight tensor is MXFP8Tensor (MXFP8BlockScaling is set in quantized_model_init()).
        """
        if not self.fp8 and not self.fp8_calibration:
            return
        if not self.primary_weights_in_fp8:
            return
        if not hasattr(self, "weight_names") or not self.weight_names:
            return

        recipe = self.fp8_meta["recipe"]
        if recipe.custom():
            # Custom quantization recipes are compatible with all quantizers
            return

        weight_tensors = [getattr(self, name) for name in self.weight_names]
        for i, tensor in enumerate(weight_tensors):
            if isinstance(tensor, QuantizedTensorStorage):
                quantizer = tensor._get_quantizer()
                if quantizer is None:
                    continue
                compatible_recipe_class = quantizer._get_compatible_recipe()
                if compatible_recipe_class is None:
                    continue
                if not isinstance(recipe, compatible_recipe_class):
                    raise RuntimeError(
                        f"Recipe mismatch for '{self.weight_names[i]}': tensor supports recipe"
                        f" {compatible_recipe_class.__name__}, but got {recipe.__class__.__name__}."
                        " Please check the recipes assigned during quantized_model_init() and"
                        " autocast() calls."
                    )
