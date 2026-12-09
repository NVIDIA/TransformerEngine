# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Joint fused operation for MoE grouped MLP."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import functools
import inspect
import os
import warnings
from importlib.metadata import PackageNotFoundError, version as get_pkg_version
from typing import Any, Literal, Optional

import torch
from packaging.version import Version as PkgVersion

import transformer_engine_torch as tex
from ....common.recipe import Format as RecipeFormat
from ...constants import DType, MXFP8_BLOCK_SCALING_SIZE, NVFP4_BLOCK_SCALING_SIZE, TE_DType
from ...cpu_offload import is_cpu_offload_enabled, mark_activation_offload, start_offload
from ...cpp_extensions import general_gemm, general_grouped_gemm_for_grouped_tensor
from ...distributed_weight import (
    is_distributed_weight,
    materialize_weight_for_forward,
    materialize_weight_for_backward,
    finalize_weight_grads,
    weight_grad_dtype,
)
from ...module.base import _2X_ACC_WGRAD
from ...quantization import Recipe, get_fp8_torch_dtype
from ...tensor import NVFP4Quantizer, NVFP4Tensor, NVFP4TensorStorage, Quantizer
from ...tensor.grouped_tensor import GroupedTensor
from ...tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
from ...tensor.storage.grouped_tensor_storage import GroupedTensorStorage
from ...triton.grouped_dbias_dscales import compute_grouped_dbias, compute_grouped_dbias_dscales
from ...triton.nvfp4_dglu_amax import nvfp4_amax_from_dglu_amax
from ...triton.nvfp4_global_scale import nvfp4_global_scale_pair
from ...utils import (
    ceil_div,
    clear_tensor_data,
    get_cached_ones_tensor,
    get_device_compute_capability,
    mark_grouped_tensor,
    round_up_to_nearest_multiple,
)
from ..basic import (
    GroupedLinear,
    ScaledClampedQGeGLU,
    ScaledSiTUGLU,
    ScaledSReLU,
    ScaledSwiGLU,
    ScaledTanhSReLU,
)
from ..fuser import register_forward_backward_fusion
from ..op import FusedOperation, FusibleOperation, OperationContext
from .._common import (
    get_accumulate_flag_in_param,
    mark_wgrads_accumulated,
    get_main_grad_from_param,
    is_quantized_tensor,
    maybe_autocast_dtype,
    maybe_dequantize,
    validate_or_alloc_output,
    view_main_grad_as_grouped_buffer,
)
from ..basic.grouped_linear import GRAD_INPUT_BUFFER_KEY, OUTPUT_BUFFER_KEY


@functools.lru_cache(maxsize=None)
def _cudnn_frontend_version_at_least(min_version: str) -> bool:
    """Check cuDNN frontend package version."""
    try:
        return PkgVersion(get_pkg_version("nvidia-cudnn-frontend")) >= PkgVersion(min_version)
    except PackageNotFoundError:
        return False


def _cudnn_frontend_version_supported() -> bool:
    """Check the minimum cuDNN frontend version for block-scaled grouped MLP."""
    return _cudnn_frontend_version_at_least("1.31.0")


@functools.lru_cache(maxsize=None)
def _cudnn_frontend_grouped_gemm_hadamard_supports(parameter: str) -> bool:
    """Whether the cuDNN FE grouped GEMM + Hadamard wrapper accepts ``parameter``.

    Detected by signature because the minimum supported cuDNN frontend predates it.
    """
    try:
        from cudnn import (  # pylint: disable=import-outside-toplevel
            grouped_gemm_glu_hadamard_wrapper_sm100,
        )
    except ImportError:
        return False
    try:
        signature = inspect.signature(grouped_gemm_glu_hadamard_wrapper_sm100)
        return parameter in signature.parameters
    except (TypeError, ValueError):
        return False


def _cudnn_frontend_supports_grouped_gemm_srelu_tanh_hadamard() -> bool:
    """Whether the cuDNN FE grouped GEMM + Hadamard wrapper accepts tanh_clamp_scale.

    With it, the clamped SReLU uses the fused RHT-amax kernel like the unclamped one
    instead of the plain SReLU kernel plus a separate amax pass.
    """
    return _cudnn_frontend_grouped_gemm_hadamard_supports("tanh_clamp_scale")


def _cudnn_frontend_supports_grouped_gemm_hadamard_sign_mask() -> bool:
    """Whether the cuDNN FE grouped GEMM + Hadamard wrapper accepts rht_sign_mask.

    The kernel's post-RHT amax must be computed for the same randomized Hadamard
    transform the NVFP4 quantizer applies; without the mask it describes the plain
    transform and the column-wise cast gets a wrong global scale.
    """
    return _cudnn_frontend_grouped_gemm_hadamard_supports("rht_sign_mask")


def _cudnn_frontend_supports_single_group_runtime_offsets(
    activation_type: type[FusibleOperation],
) -> bool:
    """Check cuDNN FE support for single-group runtime offsets."""
    # The srelu/dsrelu wrappers do not accept use_single_group_runtime_offsets.
    return not issubclass(activation_type, (ScaledSReLU, ScaledTanhSReLU))


def _deterministic_algorithms_required() -> bool:
    """Whether bit-exact reproducibility was asked for. Same union as ``DotProductAttention``.

    Uncached: both knobs can change during the process.
    """
    return (
        not bool(int(os.getenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")))
        or torch.are_deterministic_algorithms_enabled()
    )


_DETERMINISM_REQUESTED = (
    "Deterministic execution was requested (NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 or"
    " torch.use_deterministic_algorithms)"
)


def _wrap_single_quantized_as_grouped(
    tensor: torch.Tensor,
    quantized: MXFP8Tensor | NVFP4Tensor | NVFP4TensorStorage,
    quantizer: MXFP8Quantizer | NVFP4Quantizer,
    split_sizes: Optional[torch.Tensor],
    *,
    tensor_offsets: Optional[torch.Tensor] = None,
) -> GroupedTensor:
    """Wrap a single quantized tensor in GroupedTensor storage."""
    with_gemm_swizzled_scales = quantized._with_gemm_swizzled_scales
    if quantizer.optimize_for_gemm:
        tex.swizzle_scales_for_gemm_(quantized)
        with_gemm_swizzled_scales = True

    rowwise_data = quantized._rowwise_data
    rowwise_scale = quantized._rowwise_scale_inv
    columnwise_data = quantized._columnwise_data
    columnwise_scale = quantized._columnwise_scale_inv
    amax = getattr(quantized, "_amax_rowwise", None)
    columnwise_amax = getattr(quantized, "_amax_columnwise", None)

    if split_sizes is None:
        split_sizes = torch.full((1,), tensor.shape[0], dtype=torch.int64, device=tensor.device)
    else:
        split_sizes = split_sizes.to(dtype=torch.int64, device=tensor.device)

    m_dim = tensor.shape[0]
    if isinstance(quantizer, NVFP4Quantizer) and rowwise_data is not None:
        k_dim = rowwise_data.shape[-1] * 2
    elif isinstance(quantizer, NVFP4Quantizer) and columnwise_data is not None:
        k_dim = columnwise_data.shape[0]
    else:
        k_dim = tensor.shape[-1]

    return GroupedTensor(
        shape=(m_dim, k_dim),
        dtype=tensor.dtype,
        quantizer=quantizer,
        num_tensors=1,
        data=rowwise_data,
        columnwise_data=columnwise_data,
        scale_inv=rowwise_scale,
        columnwise_scale_inv=columnwise_scale,
        amax=amax,
        columnwise_amax=columnwise_amax,
        first_dims=split_sizes,
        tensor_offsets=tensor_offsets,
        with_gemm_swizzled_scales=with_gemm_swizzled_scales,
    )


def _group_quantize_for_grouped_mlp(
    tensor: torch.Tensor,
    quantizer: Quantizer,
    num_groups: int,
    split_sizes: Optional[torch.Tensor],
    *,
    tensor_offsets: Optional[torch.Tensor] = None,
    use_dense_single_group: bool = False,
) -> GroupedTensor:
    """Quantize into grouped storage."""

    if not use_dense_single_group:
        return tex.group_quantize(
            tensor,
            quantizer,
            num_groups,
            split_sizes,
            tensor_offsets=tensor_offsets,
        )

    quantized = tex.quantize(tensor, quantizer)
    return _wrap_single_quantized_as_grouped(
        tensor,
        quantized,
        quantizer,
        split_sizes,
        tensor_offsets=tensor_offsets,
    )


def _group_quantize_with_amax_for_grouped_mlp(
    tensor: torch.Tensor,
    quantizer: Quantizer,
    num_groups: int,
    split_sizes: Optional[torch.Tensor],
    rowwise_amax: torch.Tensor,
    columnwise_amax: torch.Tensor,
    *,
    tensor_offsets: Optional[torch.Tensor] = None,
    use_dense_single_group: bool = False,
) -> GroupedTensor:
    """Quantize with precomputed NVFP4 amaxes into grouped storage."""
    if not isinstance(quantizer, NVFP4Quantizer):
        return _group_quantize_for_grouped_mlp(
            tensor,
            quantizer,
            num_groups,
            split_sizes,
            tensor_offsets=tensor_offsets,
            use_dense_single_group=use_dense_single_group,
        )

    if not use_dense_single_group:
        return tex.nvfp4_group_quantize_with_amax(
            tensor,
            quantizer,
            num_groups,
            split_sizes,
            rowwise_amax=rowwise_amax,
            columnwise_amax=columnwise_amax,
            tensor_offsets=tensor_offsets,
        )

    quantized = tex.nvfp4_quantize_with_amax(
        tensor, quantizer, rowwise_amax.view(-1)[:1], columnwise_amax.view(-1)[:1]
    )
    return _wrap_single_quantized_as_grouped(
        tensor,
        quantized,
        quantizer,
        split_sizes,
        tensor_offsets=tensor_offsets,
    )


def _nvfp4_group_hadamard_amax(
    tensor: torch.Tensor,
    quantizer: Quantizer,
    num_groups: int,
    split_sizes: Optional[torch.Tensor],
    *,
    tensor_offsets: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Per-group (pre-RHT, post-RHT) NVFP4 amax of ``tensor`` without quantizing it.

    Returns ``None`` when the grouped metadata is incomplete; callers then quantize with
    amax computed on the fly.
    """
    if not isinstance(quantizer, NVFP4Quantizer) or split_sizes is None or tensor_offsets is None:
        return None
    return tex.nvfp4_group_hadamard_amax(
        tensor, quantizer, num_groups, split_sizes, tensor_offsets=tensor_offsets
    )


def _weight_quantizers(op: GroupedLinear, num_groups: int) -> list[Quantizer]:
    """Per-expert weight quantizers of ``op``.

    Only built where they are consumed (discrete or distributed weights), so the single grouped
    weight path does not pay for ``num_groups`` lookups it never uses.
    """
    return [op.get_quantizer("forward", 2 * idx + 1) for idx in range(num_groups)]


def _quantize_unquantized_weights(
    weights: Iterable[Any],
    quantizers: Sequence[Quantizer],
    *,
    rowwise: bool,
    columnwise: bool,
    expected_shape: Optional[tuple[int, int]] = None,
) -> list:
    """Quantize plain weights with the given per-expert weight quantizers.

    Quantized entries (native-quantized params, incl. native GTP shards gathered as quantized
    tensors) pass through. A distributed (e.g. GTP) BF16 weight gathers as BF16 and must be
    quantized with the layer's own quantizer, mirroring ``module/linear.py``'s handling of a
    re-gathered BF16 distributed weight.

    ``quantizers`` must be the ones saved on the forward context, not read from the live op:
    a later forward under a different (or no) recipe replaces or clears the op's quantizers
    before an earlier backward runs.
    """
    if not isinstance(weights, (list, tuple)):
        weights = list(weights)
    if len(weights) != len(quantizers):
        raise RuntimeError(
            f"Grouped MLP materialized {len(weights)} weights, but expected {len(quantizers)}."
        )
    if expected_shape is not None and any(tuple(w.shape) != expected_shape for w in weights):
        raise RuntimeError(
            f"Grouped MLP materialized weights of shapes {[tuple(w.shape) for w in weights]}, "
            f"but expected full weights of shape {expected_shape}."
        )
    out = []
    for weight, quantizer in zip(weights, quantizers):
        if is_quantized_tensor(weight):
            out.append(weight)
            continue
        quantizer.set_usage(rowwise=rowwise, columnwise=columnwise)
        out.append(quantizer(weight))
    return out


def _nvfp4_amax(
    tensors: GroupedTensor | Iterable[NVFP4TensorStorage],
    *,
    columnwise: bool,
) -> torch.Tensor:
    """Get one NVFP4 amax value per group."""
    grouped_attr = "columnwise_amax" if columnwise else "amax"
    tensor_attr = "_amax_columnwise" if columnwise else "_amax_rowwise"

    if hasattr(tensors, grouped_attr):
        amax = getattr(tensors, grouped_attr)
        if amax is None:
            raise RuntimeError(f"NVFP4 GroupedTensor is missing {grouped_attr}.")
        return amax.view(-1)

    amaxes = [getattr(tensor, tensor_attr) for tensor in tensors]
    if any(amax is None for amax in amaxes):
        raise RuntimeError(f"NVFP4 tensor list is missing {tensor_attr}.")
    return torch.cat([amax.view(-1) for amax in amaxes], dim=0)


# TODO(kainingz): remove this temporary workaround after pytorch & tvm-ffi supports e5m3 GEMM
def _nvfp4_sf_dtype_override(quantizer: Optional[Quantizer]) -> Literal["e5m3"] | None:
    """Returns a string to indicate the real scale factor dtype for cuDNN.

    Since pytorch doesn't have a native e5m3 dtype, we need let e5m3 pretend to be e4m3 and
    use this string to indicate cuDNN to interpret the scale factors as e5m3 correctly when
    it enters CuTeDSL region which has e5m3 support.
    """
    if quantizer is None or not isinstance(quantizer, NVFP4Quantizer):
        return None
    if getattr(quantizer, "nvfp4_use_4over6", False):
        # We don't use e5m3 for 4over6
        return None
    scale_dtype = getattr(quantizer, "scale_dtype", None)
    if scale_dtype is not None and scale_dtype == DType.kFloat8UE5M3:
        return "e5m3"
    # If we don't use e5m3 we don't need to pass this string to override
    return None


def _nvfp4_scale_max(quantizer: Quantizer) -> float:
    """Return the maximum representable magnitude of an NVFP4 scale factor."""
    # 4over6 might override e4m3's max to 256 over default 448
    override_max = getattr(quantizer, "nvfp4_e4m3_max", 0)
    # NVFP4Quantizer's initialization sets nvfp4_e4m3_max to 0 if no override
    if override_max != 0:
        return float(override_max)
    scale_dtype = getattr(quantizer, "scale_dtype", None)
    if scale_dtype is not None and scale_dtype == DType.kFloat8UE5M3:
        return 114688.0
    return 448.0


def _nvfp4_global_scale(
    tensors: GroupedTensor | Iterable[NVFP4TensorStorage],
    quantizer: Quantizer,
    *,
    columnwise: bool,
    num_groups: int,
    device: torch.device,
) -> torch.Tensor:
    """Return the per-group global scale factor for an NVFP4 operand."""
    if getattr(quantizer, "disable_second_level_scale", False):
        # The second-level scale is disabled, so the global scale is always 1.0.
        return get_cached_ones_tensor(num_groups, torch.float32, device)
    # 6.0 is NVFP4_FP4_MAX
    denom = 6.0 * _nvfp4_scale_max(quantizer)
    return _nvfp4_amax(tensors, columnwise=columnwise).to(torch.float32) / denom


def _nvfp4_global_scale_pair(
    tensors_a: GroupedTensor | Iterable[NVFP4TensorStorage],
    quantizer_a: Quantizer,
    columnwise_a: bool,
    tensors_b: GroupedTensor | Iterable[NVFP4TensorStorage],
    quantizer_b: Quantizer,
    columnwise_b: bool,
    *,
    num_groups: int,
    device: torch.device,
    combine: Optional[Literal["product", "sqrt_product"]] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Per-group NVFP4 global scales of a GEMM operand pair.

    Returns both scales, or with ``combine`` their product (the GEMM alpha) or its square
    root. When both operands have a second-level scale, a single Triton kernel computes the
    result instead of several small eager kernels; its output is bit-identical to
    ``_nvfp4_global_scale`` and the eager combination.
    """
    if not getattr(quantizer_a, "disable_second_level_scale", False) and not getattr(
        quantizer_b, "disable_second_level_scale", False
    ):
        fused = nvfp4_global_scale_pair(
            _nvfp4_amax(tensors_a, columnwise=columnwise_a),
            _nvfp4_amax(tensors_b, columnwise=columnwise_b),
            6.0 * _nvfp4_scale_max(quantizer_a),
            6.0 * _nvfp4_scale_max(quantizer_b),
            combine=combine,
        )
        if fused is not None:
            return fused
    scale_a = _nvfp4_global_scale(
        tensors_a, quantizer_a, columnwise=columnwise_a, num_groups=num_groups, device=device
    )
    scale_b = _nvfp4_global_scale(
        tensors_b, quantizer_b, columnwise=columnwise_b, num_groups=num_groups, device=device
    )
    if combine is None:
        return scale_a, scale_b
    if combine == "sqrt_product":
        return torch.sqrt(scale_a * scale_b)
    return (scale_a * scale_b).to(torch.float32)


def _single_quantized_tensor_from_grouped(
    grouped: GroupedTensor,
    quantizer: Optional[MXFP8Quantizer | NVFP4Quantizer] = None,
    *,
    fp4_dtype: Optional[torch.dtype] = None,
) -> MXFP8Tensor | NVFP4Tensor:
    """Build a single quantized tensor view over a one-member grouped storage."""
    if quantizer is None:
        quantizer = grouped.quantizer
    if not isinstance(quantizer, (MXFP8Quantizer, NVFP4Quantizer)):
        raise TypeError("Expected an MXFP8 or NVFP4 GroupedTensor.")

    shape = tuple(grouped.logical_shape)
    if isinstance(quantizer, NVFP4Quantizer):
        data_shape = quantizer.convert_shape_for_fp4(shape)
        columnwise_shape = quantizer.convert_shape_for_fp4(quantizer.get_columnwise_shape(shape))
    else:
        data_shape = shape
        columnwise_shape = quantizer.get_columnwise_shape(shape)

    rowwise_data = None
    if grouped.rowwise_data is not None:
        rowwise_data = grouped.rowwise_data.view(data_shape)

    rowwise_scale_inv = None
    if grouped.scale_inv is not None:
        rowwise_scale_inv = grouped.scale_inv.view(quantizer.get_scale_shape(shape, False))

    columnwise_data = None
    if grouped.columnwise_data is not None:
        columnwise_data = grouped.columnwise_data.view(columnwise_shape)

    columnwise_scale_inv = None
    if grouped.columnwise_scale_inv is not None:
        columnwise_scale_inv = grouped.columnwise_scale_inv.view(
            quantizer.get_scale_shape(shape, True)
        )

    if isinstance(quantizer, MXFP8Quantizer):
        return MXFP8Tensor(
            shape=shape,
            dtype=grouped.get_dtype(),
            rowwise_data=rowwise_data,
            rowwise_scale_inv=rowwise_scale_inv,
            columnwise_data=columnwise_data,
            columnwise_scale_inv=columnwise_scale_inv,
            fp8_dtype=quantizer.dtype,
            quantizer=quantizer,
            requires_grad=False,
            with_gemm_swizzled_scales=grouped._with_gemm_swizzled_scales,
        )

    return NVFP4Tensor(
        shape=shape,
        dtype=grouped.get_dtype(),
        rowwise_data=rowwise_data,
        rowwise_scale_inv=rowwise_scale_inv,
        columnwise_data=columnwise_data,
        columnwise_scale_inv=columnwise_scale_inv,
        amax_rowwise=grouped.amax,
        amax_columnwise=grouped.columnwise_amax,
        fp4_dtype=fp4_dtype or quantizer.dtype,
        scale_dtype=quantizer.scale_dtype,
        quantizer=quantizer,
        requires_grad=False,
        with_gemm_swizzled_scales=grouped._with_gemm_swizzled_scales,
    )


def _pack_grouped_linear_bias_for_cudnn(linear_op: GroupedLinear) -> Optional[torch.Tensor]:
    """Bias layout expected by cuDNN grouped GEMM: shape (n, num_groups), stride (1, n)."""
    if not linear_op.has_bias:
        return None
    num_groups = linear_op.num_groups
    grouped_bias = getattr(linear_op, "bias", None)
    if grouped_bias is not None:
        packed = grouped_bias.rowwise_data.view(num_groups, -1)
        return packed.transpose(0, 1)
    rows = [getattr(linear_op, f"bias{group_idx}") for group_idx in range(num_groups)]
    # stack to [num_groups, n] but cuDNN expects [n, num_groups] with stride [1, n].
    return torch.stack(rows, dim=0).transpose(0, 1)


@functools.lru_cache(maxsize=1)
def _use_fc1_dy_amax_from_dglu() -> bool:
    """Whether FC1 grad output NVFP4 amaxes come from the FC2 dGLU epilogue amax."""
    return os.environ.get("NVTE_NVFP4_RECIPE_FC1_DY_AMAX_FROM_DGLU", "0") == "1"


def _can_quantize_with_dglu_amax(
    dglu_amax: Optional[torch.Tensor], quantizer: Quantizer, num_groups: int
) -> bool:
    """Whether the dGLU epilogue amax can provide the NVFP4 amaxes of its output."""
    # The amax is laid out as (num_groups, 2, ...): one per group and GLU half. Any other
    # layout with the same element count would mix amaxes across groups.
    return (
        dglu_amax is not None
        and dglu_amax.dtype == torch.float32
        and dglu_amax.shape[:2] == (num_groups, 2)
        and dglu_amax.numel() == 2 * num_groups
        and isinstance(quantizer, NVFP4Quantizer)
        and not quantizer.row_scaled_nvfp4
    )


@functools.lru_cache(maxsize=1)
def _use_tmem_post_rht_amax() -> bool:
    """Whether the FC1 GLU+RHT+amax kernel should use TMEM post-RHT amax."""
    return os.environ.get("NVTE_CUTEDSL_FUSED_GROUPED_MLP_FC1_GLU_RHT_AMAX_TMEM", "0") == "1"


@functools.lru_cache(maxsize=1)
def _cudnn_unfused_gemm_disabled() -> bool:
    """Whether the unfused GEMMs run on cuBLAS instead of the cuDNN CuTe DSL kernels.

    Applies to the GEMMs without a fused activation: FC2 fprop, FC1 dgrad and wgrad. Set by
    the environment variable ``NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP``.

    ``NVTE_DISABLE_CUTEDSL_WGRAD_FUSED_GROUPED_MLP``, which used to cover wgrad only, is
    still honored as a deprecated alias when the new variable is unset.
    """
    value = os.environ.get("NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP")
    if value is None:
        value = os.environ.get("NVTE_DISABLE_CUTEDSL_WGRAD_FUSED_GROUPED_MLP")
        if value is not None:
            warnings.warn(
                "NVTE_DISABLE_CUTEDSL_WGRAD_FUSED_GROUPED_MLP is deprecated, use "
                "NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP instead. Note that it also moves "
                "the FC2 forward and FC1 input-gradient GEMMs to cuBLAS.",
                DeprecationWarning,
                stacklevel=2,
            )
    return int(value or "0") >= 1


def _use_cutedsl_fprop_dgrad_gemm(
    kernel: Callable,
    grouped_input: GroupedTensorStorage,
    *,
    use_nvfp4: bool,
) -> bool:
    """Whether an FC2 fprop or FC1 dgrad GEMM runs on its CuTe DSL kernel instead of cuBLAS.

    NVFP4 operands are passed in cuDNN's canonical layouts, so the kernel has to accept
    them and the input scales must be swizzled for GEMM. Otherwise the NVFP4 GEMM runs
    on cuBLAS, even when the cuDNN unfused GEMMs are not disabled.
    """
    if _cudnn_unfused_gemm_disabled():
        return False
    if not use_nvfp4:
        return True
    return (
        getattr(kernel, "supports_canonical_layouts", False)
        and grouped_input._with_gemm_swizzled_scales
    )


def _single_group_wgrad_gemm(
    grouped_x: GroupedTensor,
    grouped_dy: GroupedTensor,
    wgrad_output,
    *,
    weight_shape: tuple[int, int],
    accumulate: bool,
) -> None:
    """Run one-group MXFP8/NVFP4 wgrad with regular GEMM instead of grouped GEMM."""
    x_single = _single_quantized_tensor_from_grouped(grouped_x)
    dy_single = _single_quantized_tensor_from_grouped(grouped_dy)
    if isinstance(wgrad_output, GroupedTensor):
        out = wgrad_output.rowwise_data.view(1, *weight_shape)[0]
    else:
        out = wgrad_output[0]

    general_gemm(
        x_single,
        dy_single,
        out_dtype=out.dtype,
        out=out,
        layout="NT",
        accumulate=accumulate,
        use_split_accumulator=_2X_ACC_WGRAD,
    )


def _single_group_fc2_gemm(
    grouped_x: GroupedTensor,
    grouped_weight,
    input_quantizer: MXFP8Quantizer | NVFP4Quantizer,
    out: torch.Tensor,
    *,
    single_grouped_weight: bool,
    bias: Optional[torch.Tensor],
    bias_scale: Optional[torch.Tensor],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Run one-group MXFP8/NVFP4 FC2 with regular GEMM."""
    if single_grouped_weight:
        weight = _single_quantized_tensor_from_grouped(grouped_weight)
    else:
        weight = grouped_weight[0]

    fp4_dtype = weight._fp4_dtype if isinstance(weight, NVFP4Tensor) else None
    x = _single_quantized_tensor_from_grouped(
        grouped_x,
        input_quantizer,
        fp4_dtype=fp4_dtype,
    )
    general_gemm(
        weight,
        x,
        out_dtype=dtype,
        out=out,
        layout="TN",
        use_split_accumulator=False,
    )

    if bias is not None:
        token_bias = bias.transpose(0, 1).contiguous().expand(out.shape[0], -1)
        if bias_scale is not None:
            out.add_(token_bias * bias_scale.view(-1, 1))
        else:
            out.add_(token_bias)
    return out


def _single_group_dgrad_gemm(
    grouped_dy: GroupedTensor,
    grouped_weight,
    out: torch.Tensor,
    *,
    single_grouped_weight: bool,
    dtype: torch.dtype,
) -> None:
    """Run one-group MXFP8/NVFP4 dgrad with regular GEMM."""
    if single_grouped_weight:
        weight = _single_quantized_tensor_from_grouped(grouped_weight)
    else:
        weight = grouped_weight[0]
    dy = _single_quantized_tensor_from_grouped(grouped_dy)
    general_gemm(
        weight,
        dy,
        out_dtype=dtype,
        out=out,
        layout="NN",
    )


def _cudnn_compute_wgrad(
    grouped_x: GroupedTensor,
    grouped_dy: GroupedTensor,
    wgrad_output,
    weight_shape: tuple,
    offsets: torch.Tensor,
    accumulate: bool,
    wgrad_kernel_fn,
    single_grouped_weight: bool,
    use_nvfp4: bool,
    data_dtype: torch.dtype,
    scale_view_dtype: torch.dtype,
    sf_vec_size: int,
    current_stream=None,
):
    """Compute wgrad using the cuDNN CuTe DSL grouped GEMM wgrad kernel.

    The cuDNN wgrad kernel computes:
        wgrad[e] = a[:, tok_start:tok_end] @ b[tok_start:tok_end, :]
    where a = DY^T = (out_features, total_tokens) row-major and
          b = X  = (total_tokens, in_features) column-major.
    """
    if current_stream is None:
        current_stream = torch.cuda.current_stream().cuda_stream

    out_features, in_features = weight_shape
    total_tokens = grouped_dy.logical_shape[0]
    device = grouped_dy.columnwise_data.device

    dy_quantizer = getattr(grouped_dy, "quantizer", None)
    x_quantizer = getattr(grouped_x, "quantizer", None)

    sfa_leading_dim = round_up_to_nearest_multiple(out_features, 128)
    sfb_leading_dim = round_up_to_nearest_multiple(in_features, 128)

    if total_tokens == 0:
        # A workaround for the case with zero-token experts.
        # Even for this case, cuteDSL still requires the same
        # stride requirements for the input and scale tensors.
        a_tensor = torch.empty_strided(
            (out_features, 0),
            (16, 1),
            dtype=data_dtype,
            device=device,
        )
        b_tensor = torch.empty_strided(
            (0, in_features),
            (1, 16) if use_nvfp4 else (in_features, 1),
            dtype=data_dtype,
            device=device,
        )
        sfa_tensor = torch.empty_strided(
            (sfa_leading_dim, 0),
            (16, 1),
            dtype=scale_view_dtype,
            device=device,
        )
        sfb_tensor = torch.empty_strided(
            (sfb_leading_dim, 0),
            (16, 1),
            dtype=scale_view_dtype,
            device=device,
        )
    elif use_nvfp4:
        # NVFP4 columnwise data is stored expert-major as per-expert
        # (logical_K, group_M / 2) chunks. cuDNN consumes that layout directly
        # with input_order="tensor_ragged".
        a_tensor = grouped_dy.columnwise_data.view(dtype=data_dtype).view(
            out_features,
            total_tokens // 2,
        )
        b_tensor = (
            grouped_x.columnwise_data.view(dtype=data_dtype)
            .view(
                in_features,
                total_tokens // 2,
            )
            .T
        )
    else:
        a_tensor = (
            grouped_dy.columnwise_data.view(dtype=data_dtype).view(total_tokens, out_features).T
        )
        b_tensor = grouped_x.columnwise_data.view(dtype=data_dtype).view(total_tokens, in_features)
    if total_tokens != 0:
        sfa_tensor = grouped_dy.columnwise_scale_inv.view(dtype=scale_view_dtype)
        sfb_tensor = grouped_x.columnwise_scale_inv.view(dtype=scale_view_dtype)
        if getattr(wgrad_kernel_fn, "supports_canonical_layouts", False):
            sfa_tensor = sfa_tensor.view(-1)
            sfb_tensor = sfb_tensor.view(-1)
        else:
            sfa_tensor = sfa_tensor.view(sfa_leading_dim, -1)
            sfb_tensor = sfb_tensor.view(sfb_leading_dim, -1)

    common_wgrad_kwargs = {
        "a_tensor": a_tensor,
        "b_tensor": b_tensor,
        "sfa_tensor": sfa_tensor,
        "sfb_tensor": sfb_tensor,
        "offsets_tensor": offsets,
        "acc_dtype": torch.float32,
        "sf_vec_size": sf_vec_size,
        "accumulate_on_output": accumulate,
        "current_stream": current_stream,
    }
    if use_nvfp4:
        num_groups = offsets.shape[0]
        if total_tokens == 0:
            global_scale_shape = (num_groups,)
            common_wgrad_kwargs["global_scale_a"] = torch.zeros(
                global_scale_shape,
                dtype=torch.float32,
                device=device,
            )
            common_wgrad_kwargs["global_scale_b"] = torch.zeros(
                global_scale_shape,
                dtype=torch.float32,
                device=device,
            )
        else:
            (
                common_wgrad_kwargs["global_scale_a"],
                common_wgrad_kwargs["global_scale_b"],
            ) = _nvfp4_global_scale_pair(
                grouped_dy,
                dy_quantizer,
                True,
                grouped_x,
                x_quantizer,
                True,
                num_groups=num_groups,
                device=device,
            )
        common_wgrad_kwargs["input_order"] = "tensor_ragged"
        wgrad_sf_dtype_override = _nvfp4_sf_dtype_override(dy_quantizer)
        if wgrad_sf_dtype_override is not None:
            common_wgrad_kwargs["sf_fp8_dtype_override"] = wgrad_sf_dtype_override

    # Prepare wgrad output
    if single_grouped_weight:
        # Dense mode: single (num_groups, out_features, in_features) tensor
        wgrad_tensor = wgrad_output.rowwise_data.view(offsets.shape[0], out_features, in_features)
        wgrad_kernel_fn(
            **common_wgrad_kwargs,
            output_mode="dense",
            wgrad_tensor=wgrad_tensor,
            wgrad_dtype=wgrad_tensor.dtype,
        )
    else:
        # Discrete mode: per-expert wgrad device pointers
        wgrad_ptrs = tex.copy_data_ptrs_to_device(wgrad_output, wgrad_output[0].device)
        wgrad_kernel_fn(
            **common_wgrad_kwargs,
            output_mode="discrete",
            wgrad_ptrs=wgrad_ptrs,
            wgrad_dtype=wgrad_output[0].dtype,
        )


def _compute_grad_params(
    fc_op,
    ctx,
    num_groups,
    weight_shape,
    grouped_x,
    grouped_dy,
    dtype,
    device,
    bias_grads,
    bias_grad_packed,
    label="",
    *,
    cudnn_wgrad_kernel_fn,
    use_nvfp4,
    data_dtype,
    scale_view_dtype,
    sf_vec_size,
    offsets,
    use_dense_single_group,
    wgrad_gemm_fn_factory=None,
):
    """Compute weight gradients and build grad_params for a GroupedLinear layer.
    Returns the grad_params list in parameter registration order.

    ``wgrad_gemm_fn_factory``, if given, replaces the wgrad GEMM chosen below. It is
    called as ``factory(accumulate)`` with the flag decided here and returns
    ``fn(grouped_x, grouped_dy, wgrad_output)``. The BF16 fused grouped MLP uses it
    for its unquantized cuDNN wgrad.
    """

    # Allocate grad buffers, determine accumulate flag.
    accumulate_into_main_grad = False
    grouped_wgrad = None
    wgrad_output = None
    op_label = f"Grouped MLP fused backward ({label})" if label else "Grouped MLP fused backward"
    weights = fc_op._get_weight_tensors()
    is_dist_weight = is_distributed_weight(weights[0])
    if fc_op.single_grouped_weight:
        w_list = [None]
        if ctx.weight_requires_grad:
            if fc_op._accumulate_into_main_grad:
                # Main-grad fusion: GEMM writes directly into ``main_grad``.
                # ``overwrite_main_grad`` only flips the GEMM's ``accumulate``
                # flag (overwrite vs. accumulate); it does not change the
                # output buffer.
                main_grad = get_main_grad_from_param(weights[0], op_label=op_label)
                main_grad = view_main_grad_as_grouped_buffer(
                    main_grad, num_groups, weight_shape, label=f"{op_label} weight"
                )
                grouped_wgrad = GroupedTensor.make_grouped_tensor_from_rowwise_data(
                    num_tensors=num_groups,
                    tensor_shape=weight_shape,
                    rowwise_data=main_grad,
                    dtype=main_grad.dtype,
                )
                accumulate_into_main_grad = get_accumulate_flag_in_param(weights[0])
            else:
                wgrad_dtype = weight_grad_dtype(weights, dtype)
                grouped_wgrad = GroupedTensor.make_grouped_tensor_from_rowwise_data(
                    num_tensors=num_groups,
                    tensor_shape=weight_shape,
                    rowwise_data=torch.empty(
                        (num_groups, *weight_shape), dtype=wgrad_dtype, device=device
                    ),
                    dtype=wgrad_dtype,
                )
            wgrad_output = grouped_wgrad
            w_list = [grouped_wgrad.rowwise_data.view(num_groups, *weight_shape)]
    else:
        w_list = [None] * num_groups
        if ctx.weight_requires_grad:
            # Distributed weight: the GEMM produces full-sized wgrads but main_grad is sharded,
            # so use a full-sized scratch buffer (the reduce-scatter below lands it in main_grad).
            if fc_op._accumulate_into_main_grad and not is_dist_weight:
                w_list = [get_main_grad_from_param(w, op_label=op_label) for w in weights]
                accumulate_into_main_grad = get_accumulate_flag_in_param(weights[0])
            else:
                wgrad_packed = torch.empty(
                    num_groups,
                    *weight_shape,
                    dtype=weight_grad_dtype(weights, dtype),
                    device=device,
                )
                w_list = [wgrad_packed[i] for i in range(num_groups)]
            wgrad_output = w_list

    if ctx.weight_requires_grad:
        # Launch or defer the GEMM
        delay_wgrad = fc_op.wgrad_store is not None and fc_op.wgrad_store.delay_wgrad_compute()
        if is_dist_weight and delay_wgrad:
            raise RuntimeError(
                "distributed-weight fused grouped-MLP requires delay_wgrad_compute=False."
            )
        if wgrad_gemm_fn_factory is not None:
            gemm_fn = wgrad_gemm_fn_factory(accumulate_into_main_grad)
        elif (
            use_dense_single_group
            and isinstance(grouped_x, (GroupedTensor, GroupedTensorStorage))
            and isinstance(grouped_dy, (GroupedTensor, GroupedTensorStorage))
            and isinstance(grouped_x.quantizer, (MXFP8Quantizer, NVFP4Quantizer))
            and isinstance(grouped_dy.quantizer, grouped_x.quantizer.__class__)
        ):
            gemm_fn = functools.partial(
                _single_group_wgrad_gemm,
                weight_shape=weight_shape,
                accumulate=accumulate_into_main_grad,
            )
        elif cudnn_wgrad_kernel_fn is not None:
            offsets = offsets if offsets.dtype == torch.int32 else offsets.to(dtype=torch.int32)
            gemm_fn = functools.partial(
                _cudnn_compute_wgrad,
                weight_shape=weight_shape,
                offsets=offsets,
                accumulate=accumulate_into_main_grad,
                wgrad_kernel_fn=cudnn_wgrad_kernel_fn,
                single_grouped_weight=fc_op.single_grouped_weight,
                use_nvfp4=use_nvfp4,
                data_dtype=data_dtype,
                scale_view_dtype=scale_view_dtype,
                sf_vec_size=sf_vec_size,
            )
        else:
            gemm_fn = functools.partial(
                general_grouped_gemm_for_grouped_tensor,
                layout="NT",
                accumulate=accumulate_into_main_grad,
                use_split_accumulator=_2X_ACC_WGRAD,
            )

        if delay_wgrad:
            fc_op.wgrad_store.put([grouped_x, grouped_dy, wgrad_output], gemm_fn)
        else:
            gemm_fn(grouped_x, grouped_dy, wgrad_output)
            # Distributed weight: reduce-scatter the wgrads into main_grad.
            # The returned grads are discarded after finalization writes main_grad.
            if is_dist_weight:
                finalize_weight_grads(weights, w_list)

        # Return None after wgrad fusion or distributed-weight reduce-scatter has
        # written main_grad, so autograd does not accumulate a second grad.
        if fc_op._accumulate_into_main_grad or is_dist_weight:
            w_list = mark_wgrads_accumulated(weights)
        elif delay_wgrad:
            w_list = [None] if fc_op.single_grouped_weight else [None] * num_groups

    # Assemble grad_params in parameter registration order.
    if not fc_op.has_bias:
        return w_list

    if fc_op.single_grouped_bias:
        return w_list + [bias_grad_packed]

    bias_list = bias_grads if bias_grads is not None else [None] * num_groups
    if fc_op.single_grouped_weight:
        return bias_list + w_list
    return w_list + bias_list


def is_glu_activation(activation_op) -> bool:
    """Whether an activation consumes a GLU-style doubled input."""
    return isinstance(activation_op, (ScaledSwiGLU, ScaledSiTUGLU, ScaledClampedQGeGLU))


def _cudnn_kernel_supports_gate_then_up(kernel, precision: str, sf_fp8_dtype_override=None) -> bool:
    """Require natural tensor layouts and explicit gate/up channel-order support."""
    tensor_layout_capability = (
        "supports_bf16_canonical_layouts" if precision == "bf16" else "supports_canonical_layouts"
    )
    return (
        getattr(kernel, tensor_layout_capability, False)
        and "gate_then_up" in getattr(kernel, "supports_glu_layouts", ())
        and precision in getattr(kernel, "supports_gate_then_up_precisions", ())
        and get_device_compute_capability()
        in getattr(kernel, "supports_gate_then_up_archs", ((10, 0), (10, 3)))
        and (
            sf_fp8_dtype_override is None
            or (
                precision == "nvfp4"
                and get_device_compute_capability() == (10, 7)
                and sf_fp8_dtype_override
                in getattr(kernel, "supports_gate_then_up_sf_fp8_dtype_overrides", ())
            )
        )
    )


def _cudnn_frontend_supports_gate_then_up(
    precision: str = "mxfp8", sf_fp8_dtype_override=None
) -> bool:
    """Whether both GLU kernels accept canonical gate/up storage in a precision.

    ``supports_canonical_layouts`` describes tensor ranks and strides, not GLU
    channel order. New gate/up fusion requires both capabilities; legacy
    interleave32 callers retain their existing tensor-layout compatibility.
    """
    if get_device_compute_capability() not in ((10, 0), (10, 3), (10, 7)):
        return False
    try:
        from cudnn import (  # pylint: disable=import-outside-toplevel,no-name-in-module
            grouped_gemm_glu_wrapper_sm100,
            grouped_gemm_dglu_wrapper_sm100,
        )
    except ImportError:
        return False
    return all(
        _cudnn_kernel_supports_gate_then_up(kernel, precision, sf_fp8_dtype_override)
        for kernel in (grouped_gemm_glu_wrapper_sm100, grouped_gemm_dglu_wrapper_sm100)
    )


def validate_grouped_mlp_dims(fc1, activation_op, fc2, *, allow_gate_then_up=False) -> None:
    """Validate FC1 / activation / FC2 dimensions for fused grouped MLP."""
    if fc1.in_features % 64 != 0 or fc1.out_features % 64 != 0:
        raise ValueError(
            f"Unsupported dims for FC1 (num_groups={fc1.num_groups}, "
            f"in_features={fc1.in_features}, out_features={fc1.out_features})."
        )
    if fc2.in_features % 64 != 0 or fc2.out_features % 64 != 0:
        raise ValueError(
            f"Unsupported dims for FC2 (num_groups={fc2.num_groups}, "
            f"in_features={fc2.in_features}, out_features={fc2.out_features})."
        )
    if is_glu_activation(activation_op):
        expected_fc1_out_features = 2 * fc2.in_features
    elif isinstance(activation_op, (ScaledSReLU, ScaledTanhSReLU)):
        expected_fc1_out_features = fc2.in_features
    else:
        raise TypeError(f"Unsupported grouped MLP activation ({activation_op.__class__.__name__}).")

    if fc1.out_features != expected_fc1_out_features or fc1.num_groups != fc2.num_groups:
        raise ValueError(
            f"FC1 (num_groups={fc1.num_groups}, in_features={fc1.in_features}, "
            f"out_features={fc1.out_features}) "
            f"and FC2 (num_groups={fc2.num_groups}, in_features={fc2.in_features}, "
            f"out_features={fc2.out_features}) do not match."
        )
    if (
        is_glu_activation(activation_op)
        and activation_op.glu_interleave_size != 32
        and not (
            allow_gate_then_up
            and isinstance(activation_op, ScaledSwiGLU)
            and activation_op.glu_interleave_size is None
        )
    ):
        raise ValueError(
            "Fused kernel requires 32-wide GLU interleaving or supported canonical SwiGLU storage, "
            f"but got glu_interleave_size={activation_op.glu_interleave_size}."
        )
    if (
        is_glu_activation(activation_op)
        and activation_op.glu_interleave_size is None
        and fc2.in_features % 128 != 0
    ):
        raise ValueError("Canonical fused GLU requires the FFN dimension to be divisible by 128.")


def _is_grouped_mlp_fusion_candidate(
    ops: list[FusibleOperation],
    recipe: Optional[Recipe],
    activation_op_types: tuple[type[FusibleOperation]],
) -> bool:
    """Check whether the recipe and operation pattern support grouped MLP fusion."""
    if len(ops) < 3 or recipe is None:
        return False
    if recipe.custom():
        if not getattr(recipe, "enable_cutedsl_fused_grouped_mlp", False):
            return False
    elif not (recipe.mxfp8() or recipe.nvfp4()):
        return False
    # NVFP4 graph-safe grouped quantize currently requires RHT.
    if recipe.nvfp4() and recipe.disable_rht:
        return False
    # The fused MXFP8 backward reinterprets grad-output storage as E4M3. It
    # cannot consume E5M2 gradients from Format.HYBRID. NVFP4 has separate formats.
    if recipe.mxfp8() and get_fp8_torch_dtype(recipe, fprop_tensor=False) != torch.float8_e4m3fn:
        return False
    return any(
        isinstance(fc1, GroupedLinear)
        and isinstance(activation, activation_op_types)
        and isinstance(fc2, GroupedLinear)
        for fc1, activation, fc2 in zip(ops, ops[1:], ops[2:])
    )


def fuse_grouped_mlp_ops(
    ops: list[FusibleOperation],
    *,
    recipe: Optional[Recipe],
    fused_op_cls: type[_GroupedMLP_CuTeGEMMBase],
    activation_op_types: tuple[type[FusibleOperation]],
):
    """Sliding-window fusion for GroupedLinear + activation + GroupedLinear.

    Parameters
    ----------
    ops : list of FusibleOperation
        Operations to scan.
    recipe : Recipe or None
        Quantization recipe.
    fused_op_cls : type
        Fused operation class with ``is_supported()`` classmethod and
        constructor accepting ``fc1``, ``activation``, and ``fc2`` keyword args.

    Returns
    -------
    list of FusibleOperation
        Updated operations with matched triples replaced by fused ops.
    """
    if not fused_op_cls.is_supported():
        return ops

    # Check for unsupported NVFP4 recipe configs
    if recipe.nvfp4():
        if recipe.disable_rht:
            # Graph-safe grouped quantize is only supported with RHT
            return ops
        if (
            recipe.row_scaled_activation
            or recipe.row_scaled_weight
            or recipe.nvfp4_4over6 != "none"
        ):
            # Row-scaled NVFP4 and 4over6 don't use fused kernels
            return ops
        if recipe.fp8_format == RecipeFormat.UE5M3:
            # cuDNN has no SReLU support for UE5M3 for now
            activation_op_types = tuple(
                filter(lambda t: t not in (ScaledSReLU, ScaledTanhSReLU), activation_op_types)
            )
            if not activation_op_types:
                return ops

    # Scan ops through with sliding window
    out = []
    window, ops = ops[:3], ops[3:]
    while len(window) == 3:

        matches_pattern = True
        if not (
            isinstance(window[0], GroupedLinear)
            and isinstance(window[1], activation_op_types)
            and isinstance(window[2], GroupedLinear)
        ):
            matches_pattern = False
        else:
            try:
                allow_gate_then_up = (
                    isinstance(window[1], ScaledSwiGLU) and window[1].glu_interleave_size is None
                )
                if allow_gate_then_up and recipe.nvfp4():
                    sf_override = "e5m3" if recipe.fp8_format == RecipeFormat.UE5M3 else None
                    allow_gate_then_up = _cudnn_frontend_supports_gate_then_up("nvfp4", sf_override)
                elif allow_gate_then_up and recipe.mxfp8():
                    allow_gate_then_up = _cudnn_frontend_supports_gate_then_up("mxfp8")
                elif allow_gate_then_up and recipe.custom():
                    # Opt-in trusts the quantizers, not the backend's layout support.
                    allow_gate_then_up = any(
                        _cudnn_frontend_supports_gate_then_up(p) for p in ("mxfp8", "nvfp4")
                    )
                validate_grouped_mlp_dims(
                    window[0], window[1], window[2], allow_gate_then_up=allow_gate_then_up
                )
            except (TypeError, ValueError):
                matches_pattern = False

        if matches_pattern:
            fc1_alignment = window[0]._resolve_split_alignment(recipe)
            fc2_alignment = window[2]._resolve_split_alignment(recipe)
            if fc1_alignment % 256 != 0 or fc2_alignment % 256 != 0:
                warnings.warn(
                    "Grouped MLP fusion was skipped because both GroupedLinear operations "
                    "require split_alignment to be divisible by 256 "
                    f"(got {fc1_alignment} and {fc2_alignment}).",
                    stacklevel=2,
                )
                matches_pattern = False

        if matches_pattern:
            op = fused_op_cls(
                fc1=window[0],
                activation=window[1],
                fc2=window[2],
            )
            window = [op]
        else:
            out.extend(window[:-2])
            window = window[-2:]

        out.extend(window[:-3])
        window = window[-3:]
        while ops and len(window) < 3:
            window.append(ops[0])
            ops = ops[1:]

    out.extend(window)
    return out


class _GroupedMLP_CuTeGEMMBase(FusedOperation):
    """Joint fused op for block-scaled GroupedLinear + activation + GroupedLinear.

    Supports MXFP8 and NVFP4 compute using fused grouped-GEMM CuTe DSL kernels
    from the cuDNN Frontend.
    """

    @classmethod
    def grouped_gemm_activation_kernel(cls) -> Callable:
        """Fused kernel for grouped GEMM, activation, and post-multiplication."""
        raise NotImplementedError

    @classmethod
    def grouped_gemm_dactivation_kernel(cls) -> Callable:
        """Fused kernel for grouped GEMM, activation backward, and scale grad."""
        raise NotImplementedError

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_dactivation_is_deterministic(cls) -> bool:
        """Whether this op's dactivation kernel supports deterministic dprob on this device."""
        return get_device_compute_capability() in ((10, 0), (10, 3))

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_quant_kernel(cls) -> Callable:
        """Grouped GEMM quant kernel for block-scaled inputs."""
        from cudnn import grouped_gemm_quant_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_quant_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_wgrad_kernel(cls) -> Callable:
        """CuTe DSL kernel for grouped GEMM wgrad on SM100+."""
        from cudnn import grouped_gemm_wgrad_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_wgrad_wrapper_sm100

    @classmethod
    def grouped_gemm_act_hadamard_kernel(cls) -> Optional[Callable]:
        """Fused grouped GEMM activation kernel that also emits NVFP4 RHT amaxes."""
        return None

    @classmethod
    def grouped_gemm_act_hadamard_quant_kernel(cls) -> Optional[Callable]:
        """Fused grouped GEMM activation kernel that also quantizes NVFP4 with RHT."""
        return None

    @classmethod
    @functools.lru_cache(maxsize=None)
    def is_supported(cls) -> bool:
        """Whether this fused operation is supported on the current system."""
        if get_device_compute_capability()[0] != 10:
            return False
        return _cudnn_frontend_version_supported()

    def __init__(
        self,
        *,
        fc1: GroupedLinear,
        activation: Optional[FusibleOperation],
        fc2: GroupedLinear,
    ) -> None:
        if activation is None:
            raise TypeError("Expected a grouped MLP activation op.")
        super().__init__((fc1, activation, fc2))
        if not self.is_supported():
            raise RuntimeError(f"{self.__class__.__name__} is not supported on this system.")
        self._gate_then_up = (
            is_glu_activation(activation) and activation.glu_interleave_size is None
        )
        validate_grouped_mlp_dims(
            fc1,
            activation,
            fc2,
            allow_gate_then_up=self._gate_then_up
            and any(_cudnn_frontend_supports_gate_then_up(p) for p in ("mxfp8", "nvfp4")),
        )
        if not is_glu_activation(activation):
            # grouped_gemm_srelu_wrapper_sm100 and grouped_gemm_dsrelu_wrapper_sm100 are
            # SReLU-specific and do not take GLU ``act_func`` selectors.
            self._cudnn_act_func: Optional[str] = None
            self._cudnn_dact_func: Optional[str] = None
        else:
            # The cuDNN geglu implementations correspond to ScaledClampedQGeGLU.
            # The act_func strings should be fixed on the cuDNN FE side.
            if isinstance(activation, ScaledClampedQGeGLU):
                self._cudnn_act_func = "geglu"
                self._cudnn_dact_func = "dgeglu"
            elif isinstance(activation, ScaledSiTUGLU):
                self._cudnn_act_func = "situglu"
                self._cudnn_dact_func = "dsituglu"
            else:
                self._cudnn_act_func = "swiglu"
                self._cudnn_dact_func = "dswiglu"

        self._pass_geglu_runtime_params: bool = isinstance(activation, ScaledClampedQGeGLU)
        if self._pass_geglu_runtime_params:
            self._cudnn_linear_offset: float = activation._clamped.glu_linear_offset
            self._cudnn_geglu_alpha: float = activation._clamped.alpha
            self._cudnn_glu_clamp_max: float = activation._clamped.limit
            self._cudnn_glu_clamp_min: float = -activation._clamped.limit

        self._pass_situglu_params: bool = isinstance(activation, ScaledSiTUGLU)
        if self._pass_situglu_params:
            self._cudnn_situ_beta1: float = activation.beta1
            self._cudnn_situ_beta2: float = activation.beta2

        self._pass_srelu_tanh_params: bool = isinstance(activation, ScaledTanhSReLU)
        if self._pass_srelu_tanh_params:
            self._cudnn_tanh_clamp_scale: float = activation.tanh_clamp_scale

    def fuser_forward(
        self,
        basic_op_ctxs: list[OperationContext],
        input_: torch.Tensor,
        *,
        basic_op_extra_inputs: list[tuple[torch.Tensor, ...]],
        prev_op_grad_output_quantizer: Optional[Quantizer],
        next_op_input_quantizer: Optional[Quantizer],
        basic_op_kwargs: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, Sequence[Sequence[torch.Tensor]]]:
        # Get basic operations
        fc1_op, activation_op, fc2_op = self.basic_ops
        fc1_ctx, _activation_ctx, fc2_ctx = basic_op_ctxs

        # Caller-provided buffers: FC2 forward output and FC1 backward grad-input. Guard against
        # a buffer routed to the wrong op (output belongs on FC2, grad-input on FC1).
        if OUTPUT_BUFFER_KEY in basic_op_kwargs[0]:
            raise ValueError(
                f"'{OUTPUT_BUFFER_KEY}' buffer can only be provided to FC2 (the last op) of "
                "the fused grouped MLP, not FC1."
            )
        if GRAD_INPUT_BUFFER_KEY in basic_op_kwargs[-1]:
            raise ValueError(
                f"'{GRAD_INPUT_BUFFER_KEY}' buffer can only be provided to FC1 (the first op) of "
                "the fused grouped MLP, not FC2."
            )
        output_buffer = basic_op_kwargs[-1].get(OUTPUT_BUFFER_KEY)
        fc1_ctx.dgrad_out = basic_op_kwargs[0].get(GRAD_INPUT_BUFFER_KEY)

        # Tensor properties
        fc1_weight_shape = (fc1_op.out_features, fc1_op.in_features)
        fc2_weight_shape = (fc2_op.out_features, fc2_op.in_features)
        if isinstance(input_, GroupedTensor):
            # GroupedTensor forbids reshape and is already in the canonical
            # (total_tokens, in_features) layout; just validate the shape.
            if input_.dim() != 2 or input_.size(-1) != fc1_weight_shape[1]:
                raise ValueError(
                    "GroupedTensor input must have shape (total_tokens, "
                    f"{fc1_weight_shape[1]}), but got {tuple(input_.size())}."
                )
        else:
            input_ = input_.reshape(-1, fc1_weight_shape[1])
        in_shape = list(input_.size())
        if in_shape[0] % 128 != 0:
            raise ValueError(f"Unsupported input shape for fused grouped MLP ({in_shape=}).")

        num_groups = fc1_op.num_groups
        use_dense_single_group = num_groups == 1 and (
            _cudnn_frontend_supports_single_group_runtime_offsets(type(activation_op))
        )
        fc1_weight_param = fc1_op.weight if fc1_op.single_grouped_weight else fc1_op.weight0
        fc2_weight_param = fc2_op.weight if fc2_op.single_grouped_weight else fc2_op.weight0

        # Distributed weight: expert weights are sharded 1/N along out_features; the fused kernels
        # read the full shape, so all-gather the full weight first. A plain weight is a no-op.
        fc1_is_dist = is_distributed_weight(fc1_weight_param)
        fc2_is_dist = is_distributed_weight(fc2_weight_param)
        if fc1_is_dist != fc2_is_dist:
            raise RuntimeError(
                "FC1/FC2 must both use distributed weights or both use plain weights."
            )
        if fc1_is_dist and (fc1_op.single_grouped_weight or fc2_op.single_grouped_weight):
            raise RuntimeError(
                "Distributed-weight fused grouped-MLP requires single_grouped_weight=False."
            )

        device = fc1_weight_param.device
        dtype = maybe_autocast_dtype(default_dtype=fc1_weight_param.dtype)

        # Check which grads are required
        requires_grad = any(ctx.requires_grad for ctx in basic_op_ctxs)
        input_requires_grad = requires_grad
        weight_requires_grad = requires_grad and (
            fc1_weight_param.requires_grad or fc2_weight_param.requires_grad
        )

        # Quantizers
        fc1_input_quantizer = fc1_op.get_quantizer("forward", 0)
        fc1_weight_quantizer = fc1_op.get_quantizer("forward", 1)
        fc1_grad_output_quantizer = fc1_op.get_quantizer("backward", 0)
        fc2_input_quantizer = fc2_op.get_quantizer("forward", 0)
        fc2_weight_quantizer = fc2_op.get_quantizer("forward", 1)
        fc2_grad_output_quantizer = fc2_op.get_quantizer("backward", 0)
        # Per-expert weight quantizer lists are built lazily, only on the discrete-weight and
        # distributed-weight paths that consume them.
        fc1_weight_quantizers = None
        fc2_weight_quantizers = None

        # Extract split sizes from extra input
        fc1_split_sizes = basic_op_extra_inputs[0][0]
        fc2_split_sizes = basic_op_extra_inputs[2][0]
        if (
            fc1_split_sizes.size() != fc2_split_sizes.size()
            or fc1_split_sizes.data_ptr() != fc2_split_sizes.data_ptr()
        ):
            raise RuntimeError(
                f"{self.__class__.__name__} got different split points for FC1 and FC2."
            )
        split_sizes = fc1_split_sizes
        if int(split_sizes.numel()) != num_groups:
            raise ValueError(f"Expected {num_groups} splits, but got {int(split_sizes.numel())}.")

        # Extract per-row activation probabilities from the middle op.
        scales = basic_op_extra_inputs[1][0]
        unit_activation_scale = bool(
            getattr(self.basic_ops[1], "_grouped_mlp_unit_activation_scale", False)
        )
        if unit_activation_scale and num_groups != 1:
            unit_activation_scale = False

        supports_single_group_runtime_offsets = (
            _cudnn_frontend_supports_single_group_runtime_offsets(type(activation_op))
        )

        # Shared experts have one dense group and all optimized kernels derive M
        # from their runtime tensor shapes. Reuse the caller-owned split tensor
        # as the ignored cuDNN padded-offset argument and omit tensor offsets
        # entirely. This avoids both splits_to_offsets and cached CUDA pointers.
        # Older cuDNN frontends do not expose this specialization, so use the
        # live generic offset calculation rather than caching CUDA metadata.
        use_offsetless_metadata = (
            use_dense_single_group
            and unit_activation_scale
            and isinstance(fc1_input_quantizer, MXFP8Quantizer)
            and supports_single_group_runtime_offsets
        )

        # Prepare split metadata
        if use_offsetless_metadata:
            # cuDNN requires an int32 tensor descriptor, although its
            # use_single_group_runtime_offsets specialization never loads the
            # pointer. This view aliases the live caller-owned [M] int64 tensor,
            # has value M, and requires no allocation or CUDA kernel.
            split_points = split_sizes.view(torch.int32)[:1]
            # Backward saves this slot for the generic path. The optimized
            # shared-expert path never consumes it.
            base_split_offsets = split_sizes
            fc1_x_tensor_offsets = None
            fc1_out_tensor_offsets = None
            fc2_x_tensor_offsets = None
            fc2_out_tensor_offsets = None
        else:
            # Bulk-allocate every grouped-tensor offset the forward and backward
            # passes need, so the backward can reuse them from the context
            # instead of recomputing offsets per GEMM.
            split_sizes, (
                split_points,
                base_split_offsets,
                fc1_x_tensor_offsets,
                fc1_out_tensor_offsets,
                fc2_x_tensor_offsets,
                fc2_out_tensor_offsets,
            ) = tex.splits_to_offsets_multi(
                split_sizes,
                device,
                strides=[
                    1,
                    1,
                    fc1_weight_shape[1],
                    fc1_weight_shape[0],
                    fc2_weight_shape[1],
                    fc2_weight_shape[0],
                ],
                include_leading_zero=[False, True, True, True, True, True],
                dtypes=[
                    torch.int32,
                    torch.int64,
                    torch.int64,
                    torch.int64,
                    torch.int64,
                    torch.int64,
                ],
                bulk_allocate=True,
                split_alignment=256,
            )

        # Prepare FC1 grouped weight tensor for fused kernels.
        #  - single_grouped_weight=True: op.weight is already a GroupedTensor
        #  - single_grouped_weight=False: cute DSL kernel works with discrete weight tensors
        #   as long as host pointers for addresses are packed as contiguous device tensor.
        if fc1_op.single_grouped_weight:
            if not isinstance(fc1_op.weight, GroupedTensor):
                raise RuntimeError(
                    "FC1 expected GroupedTensor weight with single_grouped_weight=True."
                )
            if fc1_op.weight.quantizer is not None:
                # Update param quantizer
                # Note: Only add usages, never drop. The same weight may be used in multiple steps.
                fc1_weight_quantizer = fc1_op.weight.quantizer
                fc1_weight_quantizer.set_usage(
                    rowwise=True,
                    columnwise=True if input_requires_grad else None,
                )
                grouped_fc1_weight = fc1_op.weight
            else:
                if fc1_op.weight.rowwise_data is None:
                    raise RuntimeError("FC1 grouped weight has no rowwise_data to quantize.")
                fc1_weight_quantizer.set_usage(rowwise=True, columnwise=input_requires_grad)
                grouped_fc1_weight = _group_quantize_for_grouped_mlp(
                    fc1_op.weight.rowwise_data.view(fc1_op.weight.logical_shape),
                    fc1_weight_quantizer,
                    num_groups,
                    None,
                    use_dense_single_group=use_dense_single_group,
                )
        else:
            fc1_weights = [getattr(fc1_op, f"weight{idx}") for idx in range(num_groups)]
            fc1_weight_quantizers = _weight_quantizers(fc1_op, num_groups)
            # Distributed weights gather first (native-quantized shards gather quantized, BF16
            # shards gather as BF16); anything still unquantized is quantized here. The
            # gathered copy is not saved (backward re-gathers and quantizes columnwise
            # itself), so its columnwise data would be thrown away: skip producing it.
            grouped_fc1_weight = _quantize_unquantized_weights(
                materialize_weight_for_forward(fc1_weights) if fc1_is_dist else fc1_weights,
                fc1_weight_quantizers,
                rowwise=True,
                columnwise=input_requires_grad and not fc1_is_dist,
                expected_shape=fc1_weight_shape if fc1_is_dist else None,
            )

        # Prepare FC2 grouped weight tensor for fused kernels.
        if fc2_op.single_grouped_weight:
            if not isinstance(fc2_op.weight, GroupedTensor):
                raise RuntimeError(
                    "FC2 expected GroupedTensor weight with single_grouped_weight=True."
                )
            if fc2_op.weight.quantizer is not None:
                fc2_weight_quantizer = fc2_op.weight.quantizer
                fc2_weight_quantizer.set_usage(
                    rowwise=True,
                    columnwise=True if requires_grad else None,
                )
                grouped_fc2_weight = fc2_op.weight
            else:
                if fc2_op.weight.rowwise_data is None:
                    raise RuntimeError("FC2 grouped weight has no rowwise_data to quantize.")
                fc2_weight_quantizer.set_usage(rowwise=True, columnwise=input_requires_grad)
                grouped_fc2_weight = _group_quantize_for_grouped_mlp(
                    fc2_op.weight.rowwise_data.view(fc2_op.weight.logical_shape),
                    fc2_weight_quantizer,
                    num_groups,
                    None,
                    use_dense_single_group=use_dense_single_group,
                )
        else:
            fc2_weights = [getattr(fc2_op, f"weight{idx}") for idx in range(num_groups)]
            # Distributed weights are gathered (and quantized if needed) after the FC1 kernel so
            # the gather overlaps FC1 compute.
            if fc2_is_dist:
                grouped_fc2_weight = fc2_weights
            else:
                fc2_weight_quantizers = _weight_quantizers(fc2_op, num_groups)
                grouped_fc2_weight = _quantize_unquantized_weights(
                    fc2_weights, fc2_weight_quantizers, rowwise=True, columnwise=input_requires_grad
                )

        # Some wrapper-copy paths may drop grouped storage metadata; enforce defaults.
        if isinstance(grouped_fc1_weight, GroupedTensor) and not hasattr(
            grouped_fc1_weight, "_with_gemm_swizzled_scales"
        ):
            grouped_fc1_weight._with_gemm_swizzled_scales = False

        # Group-quantize input tensor and convert dtypes if needed
        fc1_input_quantizer.set_usage(
            rowwise=True,
            columnwise=weight_requires_grad,
        )
        fc1_input_quantizer.optimize_for_gemm = True
        fc1_input_quantizer.internal = True
        if isinstance(input_, GroupedTensor):
            # Input arrived already quantized (e.g. FP8 token dispatch): reuse its rowwise data
            # for the GEMM and let the helper supply whatever else the GEMMs need. An input that
            # is already GEMM-ready in both directions passes through untouched.
            grouped_fc1_x = input_.copy()
            tex.group_requantize_inplace(
                grouped_fc1_x,
                fc1_input_quantizer,
                num_groups,
                split_sizes,
                TE_DType[dtype],
                tensor_offsets=fc1_x_tensor_offsets,
            )
        else:
            fc1_x = maybe_dequantize(input_, dtype)
            grouped_fc1_x = _group_quantize_for_grouped_mlp(
                fc1_x,
                fc1_input_quantizer,
                num_groups,
                split_sizes,
                tensor_offsets=fc1_x_tensor_offsets,
                use_dense_single_group=use_dense_single_group,
            )

        use_nvfp4 = isinstance(fc1_input_quantizer, NVFP4Quantizer) or isinstance(
            fc1_weight_param, NVFP4Tensor
        )
        if use_nvfp4 and (fc1_op.single_grouped_weight or fc2_op.single_grouped_weight):
            raise NotImplementedError(
                "The fused grouped MLP does not support NVFP4 with single_grouped_weight=True."
            )
        data_dtype = torch.float4_e2m1fn_x2 if use_nvfp4 else torch.float8_e4m3fn
        scale_view_dtype = torch.float8_e4m3fn if use_nvfp4 else torch.float8_e8m0fnu
        sf_vec_size = NVFP4_BLOCK_SCALING_SIZE if use_nvfp4 else MXFP8_BLOCK_SCALING_SIZE
        data_in_k = in_shape[1] // 2 if use_nvfp4 else in_shape[1]
        fc1_weight_k = fc1_weight_shape[1] // 2 if use_nvfp4 else fc1_weight_shape[1]
        k_sf_divisor = 2 * sf_vec_size if use_nvfp4 else 4 * sf_vec_size

        fc1_bias_packed = _pack_grouped_linear_bias_for_cudnn(fc1_op)
        fc2_bias_packed = _pack_grouped_linear_bias_for_cudnn(fc2_op)

        # Select FC1 fusion without changing the quantization recipe.
        kernel_impl = "gemm_act"
        fc1_kernel = self.grouped_gemm_activation_kernel()
        sf_override = _nvfp4_sf_dtype_override(fc1_input_quantizer) if use_nvfp4 else None
        if self._gate_then_up and not _cudnn_kernel_supports_gate_then_up(
            fc1_kernel, "nvfp4" if use_nvfp4 else "mxfp8", sf_override
        ):
            raise RuntimeError("cuDNN FE does not support gate_then_up with these scale factors.")
        if (
            use_nvfp4
            and isinstance(fc2_input_quantizer, NVFP4Quantizer)
            and fc2_input_quantizer.with_rht
        ):
            if fc2_input_quantizer.disable_second_level_scale:
                rht_kernel = self.grouped_gemm_act_hadamard_quant_kernel()
                supports_weight_layout = rht_kernel is not None and (
                    not self._gate_then_up
                    or _cudnn_kernel_supports_gate_then_up(rht_kernel, "nvfp4", sf_override)
                )
                if (
                    supports_weight_layout
                    and fc2_input_quantizer.rht_matrix_random_sign_mask_t == 0
                    and fc1_bias_packed is None
                    and self._cudnn_act_func == "swiglu"
                    and sf_override == _nvfp4_sf_dtype_override(fc2_input_quantizer)
                ):
                    kernel_impl, fc1_kernel = "gemm_act_rht_quant", rht_kernel
            elif fc2_input_quantizer.with_post_rht_amax and sf_override is None:
                # This wrapper has no scale-format override; UE5M3 uses separate RHT/quant.
                rht_kernel = self.grouped_gemm_act_hadamard_kernel()
                supports_weight_layout = rht_kernel is not None and (
                    not self._gate_then_up
                    or _cudnn_kernel_supports_gate_then_up(rht_kernel, "nvfp4")
                )
                supports_sign_mask = (
                    fc2_input_quantizer.rht_matrix_random_sign_mask_t == 0
                    or _cudnn_frontend_supports_grouped_gemm_hadamard_sign_mask()
                )
                supports_activation = (
                    self._cudnn_act_func in ("swiglu", "situglu")
                    or isinstance(activation_op, ScaledSReLU)
                    or (
                        isinstance(activation_op, ScaledTanhSReLU)
                        and _cudnn_frontend_supports_grouped_gemm_srelu_tanh_hadamard()
                    )
                )
                if supports_weight_layout and supports_sign_mask and supports_activation:
                    kernel_impl, fc1_kernel = "gemm_act_rht_amax", rht_kernel

        # Choose operand layouts
        # With canonical layouts, cuDNN takes A as (sum(m), k), B as
        # (num_groups, n, k), and scales as the packed buffers as-is.
        # The kernel has to accept them, and NVFP4 scales are packed
        # that way only when swizzled for GEMM.
        with_gemm_swizzled_scales = grouped_fc1_x._with_gemm_swizzled_scales
        use_natural_layouts = (
            is_glu_activation(activation_op)
            and getattr(fc1_kernel, "supports_canonical_layouts", False)
            and (not use_nvfp4 or with_gemm_swizzled_scales)
        )
        if self._gate_then_up and not use_natural_layouts:
            raise RuntimeError(
                "Gate/up SwiGLU requires natural tensor layouts and GEMM-packed scales."
            )

        # Pack data tensors
        fc1_x_data = grouped_fc1_x.rowwise_data.view(dtype=data_dtype)
        fc1_x_data = fc1_x_data.view(in_shape[0], data_in_k)
        fc1_x_scales = grouped_fc1_x.scale_inv
        fc1_x_scales = fc1_x_scales.view(dtype=scale_view_dtype)
        if not use_natural_layouts:
            # Note: Fused kernel expects tensor with non-contiguous
            # logical dims.
            # Data actual shape: (1, sum(m), k)
            # Scale actual shape: (1, sum(m)/128, k/128, 32 (block row),
            #  4 (block row), 4 (block col))
            # Data logical shape: (sum(m), k, 1)
            # Scale logical shape: (32 (block row), 4 (block row),
            #   sum(m)/128, 4 (block col), k/128, 1)
            fc1_x_data = fc1_x_data.unsqueeze(0).permute(1, 2, 0)
            if use_nvfp4 and with_gemm_swizzled_scales:
                fc1_x_scales = fc1_x_scales.view(
                    1,
                    ceil_div(in_shape[0], 128),
                    ceil_div(data_in_k, k_sf_divisor),
                    32,
                    4,
                    4,
                )
                fc1_x_scales = fc1_x_scales.permute(3, 4, 1, 5, 2, 0)
            elif use_nvfp4:
                fc1_x_scales = fc1_x_scales.view(
                    1,
                    ceil_div(in_shape[0], 128),
                    4,
                    32,
                    ceil_div(data_in_k, k_sf_divisor),
                    4,
                )
                fc1_x_scales = fc1_x_scales.permute(3, 2, 1, 5, 4, 0)
            else:
                fc1_x_scales = fc1_x_scales.view(
                    1,
                    ceil_div(in_shape[0], 128),
                    ceil_div(in_shape[1], k_sf_divisor),
                    32,
                    4,
                    4,
                )
                fc1_x_scales = fc1_x_scales.permute(3, 4, 1, 5, 2, 0)

        alpha_tensor = get_cached_ones_tensor(num_groups, dtype, device)
        norm_const_tensor = get_cached_ones_tensor(1, torch.float32, device)
        current_stream = torch.cuda.current_stream(device.index).cuda_stream

        fc1_prob_tensor = None
        if unit_activation_scale and kernel_impl != "gemm_act":
            # The specialized RHT wrappers require an explicit probability tensor.
            fc1_prob_tensor = get_cached_ones_tensor(in_shape[0], torch.float32, device)
            if not use_natural_layouts:
                fc1_prob_tensor = fc1_prob_tensor.view(-1, 1, 1)
        elif not unit_activation_scale:
            fc1_prob_tensor = scales.detach()
            if use_nvfp4:
                # The cuDNN NVFP4 kernel only accepts FP32 router probability scales.
                fc1_prob_tensor = fc1_prob_tensor.to(dtype=torch.float32)
            fc1_prob_tensor = fc1_prob_tensor.reshape((-1,) if use_natural_layouts else (-1, 1, 1))
        if use_nvfp4:
            # cuDNN receives NVFP4 block-scaled inputs without TE's per-group
            # global scale factors, so alpha supplies the product of the two
            # operand global scales.
            fc1_alpha_tensor = _nvfp4_global_scale_pair(
                grouped_fc1_x,
                fc1_input_quantizer,
                False,
                grouped_fc1_weight,
                fc1_weight_quantizer,
                False,
                num_groups=num_groups,
                device=device,
                combine="product",
            )
        else:
            fc1_alpha_tensor = alpha_tensor

        # Common kernel arguments
        fc1_activation_kwargs = {
            "a_tensor": fc1_x_data,
            "sfa_tensor": fc1_x_scales,
            "padded_offsets": split_points,
            "alpha_tensor": fc1_alpha_tensor,
            "bias_tensor": fc1_bias_packed,
            "prob_tensor": fc1_prob_tensor,
            "acc_dtype": torch.float32,
            "c_dtype": torch.bfloat16,
            "cd_major": "n",
            "sf_vec_size": sf_vec_size,
            "current_stream": current_stream,
            "use_dynamic_sched": True,
        }
        if (
            isinstance(fc1_input_quantizer, NVFP4Quantizer)
            and fc1_input_quantizer.scale_dtype == DType.kFloat8UE5M3
        ):
            # PyTorch does not have a UE5M3 dtype, so override the
            # tensor dtype when using UE5M3 scales
            fc1_activation_kwargs["sf_fp8_dtype_override"] = "e5m3"

        # Kernel arguments based on kernel implementation
        if kernel_impl == "gemm_act":
            fc1_activation_kwargs["norm_const_tensor"] = None if use_nvfp4 else norm_const_tensor
            fc1_activation_kwargs["d_dtype"] = torch.bfloat16 if use_nvfp4 else torch.float8_e4m3fn
            fc1_activation_kwargs["discrete_col_sfd"] = not use_nvfp4
            if supports_single_group_runtime_offsets:
                fc1_activation_kwargs["use_single_group_runtime_offsets"] = use_dense_single_group
        elif kernel_impl == "gemm_act_rht_amax":
            fc1_activation_kwargs["d_dtype"] = torch.bfloat16
            fc1_activation_kwargs["use_tmem_post_rht_amax"] = _use_tmem_post_rht_amax()
            if _cudnn_frontend_supports_grouped_gemm_hadamard_sign_mask():
                fc1_activation_kwargs["rht_sign_mask"] = (
                    fc2_input_quantizer.rht_matrix_random_sign_mask_t
                )
        elif kernel_impl == "gemm_act_rht_quant":
            fc1_activation_kwargs["d_dtype"] = torch.float4_e2m1fn_x2
            fc1_activation_kwargs["rht_colwise_dtype"] = torch.float4_e2m1fn_x2

        # Kernel arguments based on activation
        if isinstance(activation_op, (ScaledSReLU, ScaledTanhSReLU)):
            if kernel_impl in ("gemm_act_rht_amax", "gemm_act_rht_quant"):
                fc1_activation_kwargs["act_func"] = "srelu"
        elif self._cudnn_act_func is not None:
            fc1_activation_kwargs["act_func"] = self._cudnn_act_func
        if self._gate_then_up:
            fc1_activation_kwargs["glu_layout"] = "gate_then_up"
        if self._cudnn_act_func == "geglu" and self._pass_geglu_runtime_params:
            if kernel_impl == "gemm_act_rht_quant":
                fc1_activation_kwargs["glu_alpha"] = self._cudnn_geglu_alpha
                fc1_activation_kwargs["glu_limit"] = self._cudnn_glu_clamp_max
            else:
                fc1_activation_kwargs.update(
                    linear_offset=self._cudnn_linear_offset,
                    geglu_alpha=self._cudnn_geglu_alpha,
                    glu_clamp_max=self._cudnn_glu_clamp_max,
                    glu_clamp_min=self._cudnn_glu_clamp_min,
                )
        if self._cudnn_act_func == "situglu" and self._pass_situglu_params:
            fc1_activation_kwargs.update(
                situ_beta1=self._cudnn_situ_beta1,
                situ_beta2=self._cudnn_situ_beta2,
            )
        if self._pass_srelu_tanh_params:
            fc1_activation_kwargs.update(tanh_clamp_scale=self._cudnn_tanh_clamp_scale)

        if fc1_op.single_grouped_weight:
            # Clone and swizzle scales for GEMM.
            fc1_weight_for_gemm = grouped_fc1_weight.copy()
            use_single_group_weight_swizzle = use_dense_single_group
            if use_single_group_weight_swizzle:
                fc1_weight_single = _single_quantized_tensor_from_grouped(fc1_weight_for_gemm)
                fc1_weight_single._columnwise_data = None
                fc1_weight_single._columnwise_scale_inv = None
                tex.swizzle_scales_for_gemm_(fc1_weight_single)
                fc1_w_data = fc1_weight_single._rowwise_data
                fc1_w_scales = fc1_weight_single._rowwise_scale_inv
            else:
                tex.grouped_swizzle_for_gemm(
                    fc1_weight_for_gemm,
                    rowwise=True,
                    columnwise=False,
                )
                fc1_w_data = fc1_weight_for_gemm.rowwise_data
                fc1_w_scales = fc1_weight_for_gemm.scale_inv

            # Pack weight tensors for stacked kernel
            # Data actual shape: (num_groups, n, k)
            # Data logical shape: (n, k, num_groups)
            fc1_w_data = fc1_w_data.view(dtype=data_dtype)
            fc1_w_data = fc1_w_data.view(num_groups, fc1_weight_shape[0], fc1_weight_k)
            fc1_w_scales = fc1_w_scales.view(dtype=scale_view_dtype)
            if not use_natural_layouts:
                fc1_w_data = fc1_w_data.permute(1, 2, 0)
                fc1_w_scales = fc1_w_scales.view(
                    num_groups,
                    ceil_div(fc1_weight_shape[0], 128),
                    ceil_div(fc1_weight_shape[1], k_sf_divisor),
                    32,
                    4,
                    4,
                )
                fc1_w_scales = fc1_w_scales.permute(3, 4, 1, 5, 2, 0)

            fc1_activation_kwargs["b_tensor"] = fc1_w_data
            fc1_activation_kwargs["sfb_tensor"] = fc1_w_scales
        else:
            use_single_discrete_weight = use_dense_single_group
            if use_single_discrete_weight:
                fc1_weight_single = grouped_fc1_weight[0]
                original_rowwise_scale = fc1_weight_single._rowwise_scale_inv
                original_columnwise_data = fc1_weight_single._columnwise_data
                original_columnwise_scale = fc1_weight_single._columnwise_scale_inv
                original_swizzled = fc1_weight_single._with_gemm_swizzled_scales
                fc1_weight_single._columnwise_data = None
                fc1_weight_single._columnwise_scale_inv = None
                tex.swizzle_scales_for_gemm_(fc1_weight_single)
                swizzled_rowwise_scale = fc1_weight_single._rowwise_scale_inv
                fc1_weight_single._rowwise_scale_inv = original_rowwise_scale
                fc1_weight_single._columnwise_data = original_columnwise_data
                fc1_weight_single._columnwise_scale_inv = original_columnwise_scale
                fc1_weight_single._with_gemm_swizzled_scales = original_swizzled

                fc1_w_data = fc1_weight_single._rowwise_data.view(dtype=data_dtype)
                fc1_w_data = fc1_w_data.view(
                    1,
                    fc1_weight_shape[0],
                    fc1_weight_k,
                )
                fc1_w_scales = swizzled_rowwise_scale.view(dtype=scale_view_dtype)
                if not use_natural_layouts:
                    fc1_w_data = fc1_w_data.permute(1, 2, 0)
                    fc1_w_scales = fc1_w_scales.view(
                        1,
                        ceil_div(fc1_weight_shape[0], 128),
                        ceil_div(fc1_weight_k, k_sf_divisor),
                        32,
                        4,
                        4,
                    )
                    fc1_w_scales = fc1_w_scales.permute(3, 4, 1, 5, 2, 0)
                fc1_activation_kwargs["b_tensor"] = fc1_w_data
                fc1_activation_kwargs["sfb_tensor"] = fc1_w_scales
            else:
                # Discrete-weight kernel: per-expert data/scale pointers
                fc1_b_ptrs, fc1_sfb_ptrs, _fc1_sfb_buffer = (
                    tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
                        [w._rowwise_data for w in grouped_fc1_weight],
                        [w._rowwise_scale_inv for w in grouped_fc1_weight],
                        "nvfp4" if use_nvfp4 else "mxfp8_rowwise",
                        device,
                    )
                )
                fc1_activation_kwargs["b_ptrs"] = fc1_b_ptrs
                fc1_activation_kwargs["sfb_ptrs"] = fc1_sfb_ptrs
                fc1_activation_kwargs["n"] = fc1_weight_shape[0]
                fc1_activation_kwargs["b_dtype"] = data_dtype
                fc1_activation_kwargs["b_major"] = "k"

        # Launch FC1 + act kernel
        # pylint: disable-next=not-callable
        fc1_kernel_out = fc1_kernel(**fc1_activation_kwargs)

        activation_in = fc1_kernel_out["c_tensor"]
        if not use_natural_layouts:
            activation_in = activation_in.view(in_shape[0], fc1_weight_shape[0])

        if fc2_is_dist:
            fc2_weight_quantizers = _weight_quantizers(fc2_op, num_groups)
            grouped_fc2_weight = _quantize_unquantized_weights(
                materialize_weight_for_forward(grouped_fc2_weight),
                fc2_weight_quantizers,
                rowwise=True,
                columnwise=False,
                expected_shape=fc2_weight_shape,
            )
        if isinstance(grouped_fc2_weight, GroupedTensor) and not hasattr(
            grouped_fc2_weight, "_with_gemm_swizzled_scales"
        ):
            grouped_fc2_weight._with_gemm_swizzled_scales = False

        # Decide up front whether the backward rebuilds fc2_x from the activation
        # backward kernel. If so, no need to compute column-wise data in forward.
        recompute_fc2_x = (
            isinstance(activation_op, (ScaledSReLU, ScaledTanhSReLU))
            and bool(getattr(activation_op, "activation_recompute_in_mlp", False))
            and weight_requires_grad
        )
        # Forward (pre-RHT, post-RHT) amax of fc2_x. The dSReLU kernel regenerates fc2_x
        # bit-exactly, so the backward reuses this amax and its column-wise
        # re-quantization is a single cast kernel.
        fc2_x_amaxes_for_recompute = (None, None)

        # Unpack kernel outputs
        if use_nvfp4:
            fc2_input_quantizer.set_usage(
                rowwise=True,
                columnwise=weight_requires_grad and not recompute_fc2_x,
            )
            fc2_input_quantizer.optimize_for_gemm = True
            if kernel_impl == "gemm_act":
                # Quantize to NVFP4. When the backward rebuilds fc2_x, compute the amax
                # here with the kernel the row-wise quantization needs anyway and keep
                # it, so the backward re-quantization is only the column-wise cast.
                fc2_in = fc1_kernel_out["d_tensor"]
                fc2_in = fc2_in.view(in_shape[0], fc2_weight_shape[1]).contiguous()
                fc2_x_amaxes = None
                if recompute_fc2_x:
                    fc2_x_amaxes = _nvfp4_group_hadamard_amax(
                        fc2_in,
                        fc2_input_quantizer,
                        num_groups,
                        split_sizes,
                        tensor_offsets=fc2_x_tensor_offsets,
                    )
                if fc2_x_amaxes is not None:
                    grouped_fc2_x = _group_quantize_with_amax_for_grouped_mlp(
                        fc2_in,
                        fc2_input_quantizer,
                        num_groups,
                        split_sizes,
                        *fc2_x_amaxes,
                        tensor_offsets=fc2_x_tensor_offsets,
                        use_dense_single_group=use_dense_single_group,
                    )
                    fc2_x_amaxes_for_recompute = fc2_x_amaxes
                else:
                    grouped_fc2_x = _group_quantize_for_grouped_mlp(
                        fc2_in,
                        fc2_input_quantizer,
                        num_groups,
                        split_sizes,
                        tensor_offsets=fc2_x_tensor_offsets,
                        use_dense_single_group=use_dense_single_group,
                    )
            elif kernel_impl == "gemm_act_rht_amax":
                # Quantize to NVFP4 using the amax the fc1 kernel computed
                fc2_in = fc1_kernel_out["d_tensor"]
                fc2_in = fc2_in.view(in_shape[0], fc2_weight_shape[1]).contiguous()
                fc2_x_amaxes = (
                    fc1_kernel_out["amax_tensor"].view(-1),
                    fc1_kernel_out["post_rht_amax_tensor"].view(-1),
                )
                grouped_fc2_x = _group_quantize_with_amax_for_grouped_mlp(
                    fc2_in,
                    fc2_input_quantizer,
                    num_groups,
                    split_sizes,
                    *fc2_x_amaxes,
                    tensor_offsets=fc2_x_tensor_offsets,
                    use_dense_single_group=use_dense_single_group,
                )
                if recompute_fc2_x:
                    fc2_x_amaxes_for_recompute = fc2_x_amaxes
            elif kernel_impl == "gemm_act_rht_quant":
                # Unpack NVFP4 output
                fc2_in_row_data = fc1_kernel_out["d_tensor"]
                fc2_in_row_data = fc2_in_row_data.view(in_shape[0], fc2_weight_shape[1] // 2)
                fc2_in_row_scale = fc1_kernel_out["sfd_tensor"]
                if not use_natural_layouts:
                    fc2_in_row_scale = fc2_in_row_scale.permute(5, 2, 4, 0, 1, 3)
                fc2_in_col_data = fc1_kernel_out["rht_colwise_tensor"]
                fc2_in_col_scale = fc1_kernel_out["sfrht_colwise_tensor"]
                grouped_fc2_x = GroupedTensorStorage(
                    shape=(in_shape[0], fc2_weight_shape[1]),
                    dtype=dtype,
                    num_tensors=num_groups,
                    quantizer=fc2_input_quantizer,
                    data=fc2_in_row_data,
                    columnwise_data=fc2_in_col_data,
                    scale_inv=fc2_in_row_scale,
                    columnwise_scale_inv=fc2_in_col_scale,
                    first_dims=split_sizes,
                    tensor_offsets=fc2_x_tensor_offsets,
                    with_gemm_swizzled_scales=True,
                )
            else:
                raise RuntimeError(f"Unrecognized kernel variant ({kernel_impl})")
        else:
            # Unpack MXFP8 output
            fc2_in_row_data = fc1_kernel_out["d_tensor"]
            fc2_in_row_scale = fc1_kernel_out["sfd_row_tensor"]
            fc2_in_col_data = fc1_kernel_out["d_col_tensor"]
            fc2_in_col_scale = fc1_kernel_out["sfd_col_tensor"]
            if not use_natural_layouts:
                fc2_in_row_data = fc2_in_row_data.view(in_shape[0], fc2_weight_shape[1])
                fc2_in_row_scale = fc2_in_row_scale.permute(5, 2, 4, 0, 1, 3)
                fc2_in_col_data = fc2_in_col_data.view(in_shape[0], fc2_weight_shape[1])
                fc2_in_col_scale = fc2_in_col_scale.permute(5, 2, 4, 0, 1, 3)
            grouped_fc2_x = GroupedTensorStorage(
                shape=(in_shape[0], fc2_weight_shape[1]),
                dtype=dtype,
                num_tensors=num_groups,
                quantizer=fc2_input_quantizer,
                data=fc2_in_row_data,
                columnwise_data=fc2_in_col_data,
                scale_inv=fc2_in_row_scale,
                columnwise_scale_inv=fc2_in_col_scale,
                first_dims=split_sizes,
                tensor_offsets=fc2_x_tensor_offsets,
                with_gemm_swizzled_scales=True,
            )

        # FC2 GEMM
        fc2_out_shape = in_shape[:-1] + [fc2_weight_shape[0]]
        fc2_scales = basic_op_extra_inputs[2][1] if fc2_op._scale_bias else None
        # A single dense group keeps its dense GEMM.
        use_cutedsl_fc2_gemm = not use_dense_single_group and _use_cutedsl_fprop_dgrad_gemm(
            self.grouped_gemm_quant_kernel(), grouped_fc2_x, use_nvfp4=use_nvfp4
        )
        if not use_cutedsl_fc2_gemm:
            fc2_bias_for_gemm = None
            fc2_bias_scale = None
            if fc2_bias_packed is not None:
                fc2_bias_for_gemm = fc2_op._get_grouped_bias_for_gemm(dtype)
                if fc2_scales is not None:
                    fc2_bias_scale = fc2_scales.reshape(-1)
                    if fc2_bias_scale.dtype != torch.float32:
                        fc2_bias_scale = fc2_bias_scale.to(dtype=torch.float32)

            fc2_out_buf = validate_or_alloc_output(output_buffer, fc2_out_shape, dtype, device)
            if use_dense_single_group and (
                not weight_requires_grad
                or (
                    grouped_fc2_x.columnwise_data is not None
                    and grouped_fc2_x.columnwise_scale_inv is not None
                )
            ):
                fc2_out_buf = _single_group_fc2_gemm(
                    grouped_fc2_x,
                    grouped_fc2_weight,
                    fc2_input_quantizer,
                    fc2_out_buf,
                    single_grouped_weight=fc2_op.single_grouped_weight,
                    bias=fc2_bias_packed,
                    bias_scale=fc2_scales,
                    dtype=dtype,
                )
            else:
                fc2_out_grouped = GroupedTensorStorage(
                    shape=(in_shape[0], fc2_weight_shape[0]),
                    dtype=dtype,
                    num_tensors=num_groups,
                    quantizer=None,
                    data=fc2_out_buf,
                    first_dims=split_sizes,
                    tensor_offsets=fc2_out_tensor_offsets,
                )
                general_grouped_gemm_for_grouped_tensor(
                    grouped_fc2_weight,
                    grouped_fc2_x,
                    fc2_out_grouped,
                    layout="TN",
                    bias=fc2_bias_for_gemm,
                    bias_scale=fc2_bias_scale,
                )
            fc2_out = fc2_out_buf
        elif use_nvfp4:
            # Canonical layouts: A is (sum(m), k) and its scales are the packed buffer as-is.
            fc2_x_data = grouped_fc2_x.rowwise_data.view(dtype=data_dtype)
            fc2_x_data = fc2_x_data.view(in_shape[0], fc2_weight_shape[1] // 2)
            fc2_x_scales = grouped_fc2_x.scale_inv.view(dtype=scale_view_dtype)

            fc2_fwd_alpha_tensor = _nvfp4_global_scale_pair(
                grouped_fc2_x,
                fc2_input_quantizer,
                False,
                grouped_fc2_weight,
                fc2_weight_quantizer,
                False,
                num_groups=num_groups,
                device=device,
                combine="product",
            )

            fc2_scales_tensor = (
                fc2_scales.detach().to(dtype=torch.float32).reshape(-1)
                if fc2_scales is not None
                else torch.ones(in_shape[0], dtype=torch.float32, device=device)
            )
            fc2_quant_kwargs = {
                "a_tensor": fc2_x_data,
                "sfa_tensor": fc2_x_scales,
                "padded_offsets": split_points,
                "alpha_tensor": fc2_fwd_alpha_tensor,
                "bias_tensor": fc2_bias_packed,
                "norm_const_tensor": None,
                "prob_tensor": fc2_scales_tensor,
                "acc_dtype": torch.float32,
                "d_dtype": dtype,
                "cd_major": "n",
                "sf_vec_size": sf_vec_size,
                "sf_fp8_dtype_override": _nvfp4_sf_dtype_override(fc2_input_quantizer),
                "current_stream": current_stream,
                "use_dynamic_sched": True,
            }

            fc2_b_ptrs, fc2_sfb_ptrs, _fc2_sfb_buffer = (
                tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
                    [w._rowwise_data for w in grouped_fc2_weight],
                    [w._rowwise_scale_inv for w in grouped_fc2_weight],
                    "nvfp4",
                    device,
                )
            )
            fc2_quant_kwargs["b_ptrs"] = fc2_b_ptrs
            fc2_quant_kwargs["sfb_ptrs"] = fc2_sfb_ptrs
            fc2_quant_kwargs["n"] = fc2_weight_shape[0]
            fc2_quant_kwargs["b_dtype"] = data_dtype
            fc2_quant_kwargs["b_major"] = "k"

            fc2_out = validate_or_alloc_output(output_buffer, fc2_out_shape, dtype, device)
            fc2_quant_kwargs["d_tensor"] = fc2_out
            self.grouped_gemm_quant_kernel()(**fc2_quant_kwargs)
        else:
            fc2_out_buf = validate_or_alloc_output(output_buffer, fc2_out_shape, dtype, device)
            fc2_scales_tensor = None
            if fc2_scales is not None:
                fc2_scales_tensor = (
                    fc2_scales.detach()
                    .to(dtype=torch.float32)
                    .reshape((-1,) if use_natural_layouts else (-1, 1, 1))
                )
            fc2_quant_kwargs = {
                "a_tensor": fc1_kernel_out["d_tensor"],
                "sfa_tensor": fc1_kernel_out["sfd_row_tensor"],
                "padded_offsets": split_points,
                "alpha_tensor": alpha_tensor,
                "bias_tensor": fc2_bias_packed,
                "norm_const_tensor": None,
                "prob_tensor": fc2_scales_tensor,
                "acc_dtype": torch.float32,
                "d_dtype": dtype,
                "cd_major": "n",
                "sf_vec_size": MXFP8_BLOCK_SCALING_SIZE,
                "current_stream": current_stream,
                "use_dynamic_sched": True,
            }
            fc2_quant_kernel = self.grouped_gemm_quant_kernel()
            if getattr(fc2_quant_kernel, "supports_optional_amax", False):
                # The FC2 output amax is not used.
                fc2_quant_kwargs["generate_amax"] = False
            if supports_single_group_runtime_offsets:
                fc2_quant_kwargs["use_single_group_runtime_offsets"] = use_dense_single_group

            if fc2_op.single_grouped_weight:
                # Clone and swizzle scales for GEMM
                # (original stays unmodified for save_for_backward).
                fc2_weight_for_gemm = grouped_fc2_weight.copy()
                tex.grouped_swizzle_for_gemm(
                    fc2_weight_for_gemm,
                    rowwise=True,
                    columnwise=False,
                )

                fc2_w_data = fc2_weight_for_gemm.rowwise_data
                fc2_w_data = fc2_w_data.view(dtype=torch.float8_e4m3fn)
                fc2_w_data = fc2_w_data.view(
                    num_groups,
                    fc2_weight_shape[0],
                    fc2_weight_shape[1],
                )
                fc2_w_scales = fc2_weight_for_gemm.scale_inv.view(dtype=torch.float8_e8m0fnu)
                if not use_natural_layouts:
                    fc2_w_data = fc2_w_data.permute(1, 2, 0)
                    fc2_w_scales = fc2_w_scales.view(
                        num_groups,
                        ceil_div(fc2_weight_shape[0], 128),
                        ceil_div(fc2_weight_shape[1], 128),
                        MXFP8_BLOCK_SCALING_SIZE,
                        4,
                        4,
                    )
                    fc2_w_scales = fc2_w_scales.permute(3, 4, 1, 5, 2, 0)
                fc2_quant_kwargs["b_tensor"] = fc2_w_data
                fc2_quant_kwargs["sfb_tensor"] = fc2_w_scales
            else:
                fc2_b_ptrs, fc2_sfb_ptrs, _fc2_sfb_buffer = (
                    tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
                        [w._rowwise_data for w in grouped_fc2_weight],
                        [w._rowwise_scale_inv for w in grouped_fc2_weight],
                        "mxfp8_rowwise",
                        device,
                    )
                )
                fc2_quant_kwargs["b_ptrs"] = fc2_b_ptrs
                fc2_quant_kwargs["sfb_ptrs"] = fc2_sfb_ptrs
                fc2_quant_kwargs["n"] = fc2_weight_shape[0]
                fc2_quant_kwargs["b_dtype"] = torch.float8_e4m3fn
                fc2_quant_kwargs["b_major"] = "k"

            fc2_quant_kwargs["d_tensor"] = (
                fc2_out_buf
                if use_natural_layouts
                else fc2_out_buf.as_strided(
                    (in_shape[0], fc2_weight_shape[0], 1),
                    (fc2_weight_shape[0], 1, in_shape[0] * fc2_weight_shape[0]),
                )
            )
            fc2_quant_kernel(**fc2_quant_kwargs)
            fc2_out = fc2_out_buf

        # Save state for backward pass
        if requires_grad:
            saved_fc1_x = grouped_fc1_x
            cpu_offloading = is_cpu_offload_enabled()
            # recompute_fc2_x was decided before the fc2 input quantization above.
            # A recomputed fc2_x is row-wise only and is not saved, so only mark what
            # actually goes to save_for_backward.
            saved_grouped_fc2_x = None if recompute_fc2_x else grouped_fc2_x
            mark_grouped_tensor(saved_fc1_x, activation_in, scales, saved_grouped_fc2_x)

            # wgrad only needs column-wise data, so clear row-wise data
            for grouped_fc_x in (saved_fc1_x, saved_grouped_fc2_x):
                if isinstance(grouped_fc_x, (GroupedTensor, GroupedTensorStorage)):
                    grouped_fc_x.rowwise_data = None
                    grouped_fc_x.scale_inv = None

            if cpu_offloading:
                activation_tensors = [
                    t for t in (saved_fc1_x, activation_in, saved_grouped_fc2_x) if t is not None
                ]
                start_offload(*activation_tensors)
                mark_activation_offload(*activation_tensors)

            # Save an internal layout for this joint fused op. The saved state is
            # intentionally not compatible with the basic GroupedLinear backward.
            fc1_weight_tensors = (
                [grouped_fc1_weight] if fc1_op.single_grouped_weight else grouped_fc1_weight
            )
            fc2_weight_tensors = (
                [grouped_fc2_weight] if fc2_op.single_grouped_weight else grouped_fc2_weight
            )
            # Save the joint op's internal layout; distributed weights save the small shards.
            if fc1_is_dist:
                fc1_weight_tensors = fc1_weights
            if fc2_is_dist:
                fc2_weight_tensors = fc2_weights
            fc1_ctx.save_for_backward(
                split_sizes,
                base_split_offsets,
                split_points,
                fc1_x_tensor_offsets,
                fc1_out_tensor_offsets,
                fc2_x_tensor_offsets,
                fc2_out_tensor_offsets,
                saved_fc1_x,
                *fc1_weight_tensors,
                activation_in,
                scales,
                saved_grouped_fc2_x,
                *fc2_weight_tensors,
                *fc2_x_amaxes_for_recompute,
            )

            fc1_ctx.input_quantizers = [fc1_input_quantizer]
            # Backward re-quantizes re-gathered distributed weights with the quantizers saved
            # here; other paths only read the first expert's quantizer.
            fc1_ctx.weight_quantizers = (
                fc1_weight_quantizers if fc1_is_dist else [fc1_weight_quantizer]
            )
            fc1_ctx.grad_output_quantizers = [fc1_grad_output_quantizer]
            fc1_ctx.dtype = dtype
            fc1_ctx.input_requires_grad = input_requires_grad
            fc1_ctx.weight_requires_grad = weight_requires_grad
            fc1_ctx.unit_activation_scale = unit_activation_scale

            fc2_ctx.input_quantizers = [fc2_input_quantizer]
            fc2_ctx.grad_output_quantizers = [fc2_grad_output_quantizer]
            fc2_ctx.weight_quantizers = (
                fc2_weight_quantizers if fc2_is_dist else [fc2_weight_quantizer]
            )
            fc2_ctx.dtype = dtype
            fc2_ctx.input_requires_grad = input_requires_grad
            fc2_ctx.weight_requires_grad = weight_requires_grad
            fc2_ctx.recompute_input_from_dsrelu = recompute_fc2_x

        return fc2_out, [(), (), ()]

    def fuser_backward(
        self,
        basic_op_ctxs: list[OperationContext],
        grad_output: torch.Tensor,
        **_unused,
    ) -> tuple[
        torch.Tensor,
        list[tuple[Optional[torch.Tensor], ...]],
        list[tuple[()]],
    ]:

        # Get basic operations
        fc1_op, activation_op, fc2_op = self.basic_ops
        activation_is_srelu = isinstance(activation_op, (ScaledSReLU, ScaledTanhSReLU))
        fc1_ctx, _activation_ctx, fc2_ctx = basic_op_ctxs

        # Tensor properties
        fc1_weight_shape = (fc1_op.out_features, fc1_op.in_features)
        fc2_weight_shape = (fc2_op.out_features, fc2_op.in_features)
        if isinstance(grad_output, GroupedTensor):
            # GroupedTensor forbids reshape and is already in the canonical
            # (total_tokens, out_features) layout; just validate the shape.
            if grad_output.dim() != 2 or grad_output.size(-1) != fc2_weight_shape[0]:
                raise ValueError(
                    "GroupedTensor grad output must have shape (total_tokens, "
                    f"{fc2_weight_shape[0]}), but got {tuple(grad_output.size())}."
                )
        else:
            grad_output = grad_output.reshape(-1, fc2_weight_shape[0])
        out_shape = list(grad_output.size())
        num_groups = fc1_op.num_groups
        use_dense_single_group = num_groups == 1 and (
            _cudnn_frontend_supports_single_group_runtime_offsets(type(activation_op))
        )
        fc1_weight_param = fc1_op.weight if fc1_op.single_grouped_weight else fc1_op.weight0
        fc2_weight_param = fc2_op.weight if fc2_op.single_grouped_weight else fc2_op.weight0
        device = fc1_weight_param.device
        dtype = fc1_ctx.dtype

        # Saved tensors from the joint forward.
        # Layout: [split_sizes, base_split_offsets, split_points,
        #          fc1_x_tensor_offsets, fc1_out_tensor_offsets,
        #          fc2_x_tensor_offsets, fc2_out_tensor_offsets,
        #          grouped_fc1_x, *fc1_weights,
        #          activation_in, scales,
        #          grouped_fc2_x, *fc2_weights,
        #          fc2_x_amax, fc2_x_post_rht_amax]
        saved_tensors = fc1_ctx.saved_tensors
        (
            split_sizes,
            base_split_offsets,
            split_points,
            fc1_x_tensor_offsets,
            fc1_out_tensor_offsets,
            fc2_x_tensor_offsets,
            fc2_out_tensor_offsets,
        ) = saved_tensors[:7]
        saved_tensors = saved_tensors[7:]
        grouped_fc1_x, saved_tensors = saved_tensors[0], saved_tensors[1:]
        if fc1_op.single_grouped_weight:
            grouped_fc1_weight, saved_tensors = saved_tensors[0], saved_tensors[1:]
        else:
            grouped_fc1_weight, saved_tensors = (
                saved_tensors[:num_groups],
                saved_tensors[num_groups:],
            )

        activation_in, scales, saved_tensors = (
            saved_tensors[0],
            saved_tensors[1],
            saved_tensors[2:],
        )
        scale_bias = fc2_op._scale_bias and fc2_op.has_bias
        recompute_fc2_x_from_dsrelu = bool(
            getattr(fc2_ctx, "recompute_input_from_dsrelu", False)
        ) and bool(fc2_ctx.weight_requires_grad)

        grouped_fc2_x, saved_tensors = saved_tensors[0], saved_tensors[1:]
        if fc2_op.single_grouped_weight:
            grouped_fc2_weight, saved_tensors = saved_tensors[0], saved_tensors[1:]
        else:
            grouped_fc2_weight, saved_tensors = (
                saved_tensors[:num_groups],
                saved_tensors[num_groups:],
            )
        fc2_x_amax, fc2_x_post_rht_amax, saved_tensors = (
            saved_tensors[0],
            saved_tensors[1],
            saved_tensors[2:],
        )

        # Group splits
        if int(split_sizes.numel()) != num_groups:
            raise ValueError(f"Expected {num_groups} splits, but got {int(split_sizes.numel())}.")

        if not fc1_ctx.weight_requires_grad:
            grouped_fc1_x = None
        if not fc2_ctx.weight_requires_grad:
            grouped_fc2_x = None

        # Split grad output tensor and convert dtypes if needed
        fc2_grad_output_quantizer = fc2_ctx.grad_output_quantizers[0]
        fc2_weight_quantizer = fc2_ctx.weight_quantizers[0]
        fc2_grad_output_quantizer.set_usage(rowwise=True, columnwise=fc2_ctx.weight_requires_grad)
        fc2_grad_output_quantizer.optimize_for_gemm = True
        output_fc2_dbias = fc2_op.has_bias
        fc2_dbias_packed = None
        fc2_dy = None
        if isinstance(grad_output, GroupedTensor):
            # Grad output arrived already quantized (e.g. FP8 token dispatch): reuse its rowwise
            # data for the dgrad GEMM. Bias grads are reduced from the dequantized grad, which is
            # only materialized when one is needed. A grad that is already GEMM-ready in both
            # directions passes through untouched.
            grouped_fc2_dy = grad_output.copy()
            fc2_dy = tex.group_requantize_inplace(
                grouped_fc2_dy,
                fc2_grad_output_quantizer,
                num_groups,
                split_sizes,
                TE_DType[dtype],
                tensor_offsets=fc2_out_tensor_offsets,
                return_dequantized=output_fc2_dbias or scale_bias,
            )
            if output_fc2_dbias and not scale_bias:
                # This path has no quantize kernel to fuse dbias into, and the consumer below
                # has no fallback, so reduce it here.
                fc2_dbias_packed = compute_grouped_dbias(fc2_dy, base_split_offsets, num_groups)
                # scale_bias is the only later consumer of the dequantized grad; drop it so the
                # buffer is freed rather than held until backward ends.
                fc2_dy = None
        else:
            fc2_dy = maybe_dequantize(grad_output, dtype)
            if output_fc2_dbias and not scale_bias:
                grouped_fc2_dy, fc2_dbias_packed = tex.bgrad_group_quantize(
                    fc2_dy,
                    fc2_grad_output_quantizer,
                    num_groups,
                    split_sizes,
                    tensor_offsets=fc2_out_tensor_offsets,
                )
            else:
                grouped_fc2_dy = _group_quantize_for_grouped_mlp(
                    fc2_dy,
                    fc2_grad_output_quantizer,
                    num_groups,
                    split_sizes,
                    tensor_offsets=fc2_out_tensor_offsets,
                    use_dense_single_group=use_dense_single_group,
                )

        use_nvfp4 = (
            isinstance(fc2_grad_output_quantizer, NVFP4Quantizer)
            or isinstance(fc1_weight_param, NVFP4Tensor)
            or isinstance(fc2_weight_param, NVFP4Tensor)
        )
        if not use_nvfp4 and fc2_grad_output_quantizer.dtype != DType.kFloat8E4M3:
            # The pack below reinterprets the grad output's storage as E4M3 rather than
            # converting it, so anything else would be read as the wrong format.
            raise RuntimeError(
                "Fused grouped MLP backward requires an E4M3 grad output, but the recipe "
                f"produced {fc2_grad_output_quantizer.dtype}."
            )
        data_dtype = torch.float4_e2m1fn_x2 if use_nvfp4 else torch.float8_e4m3fn
        scale_view_dtype = torch.float8_e4m3fn if use_nvfp4 else torch.float8_e8m0fnu
        sf_vec_size = NVFP4_BLOCK_SCALING_SIZE if use_nvfp4 else MXFP8_BLOCK_SCALING_SIZE
        data_k = out_shape[1] // 2 if use_nvfp4 else out_shape[1]
        fc2_weight_k = fc2_weight_shape[1] // 2 if use_nvfp4 else fc2_weight_shape[1]
        k_sf_divisor = 2 * sf_vec_size if use_nvfp4 else 4 * sf_vec_size

        # Choose operand layouts
        # With canonical layouts, cuDNN takes the grad output as (sum(m), k)
        # and scales as the packed buffers as-is. The kernel has to accept
        # them, and NVFP4 scales are packed that way only when swizzled for
        # GEMM.
        dactivation_kernel = self.grouped_gemm_dactivation_kernel()
        with_gemm_swizzled_scales = grouped_fc2_dy._with_gemm_swizzled_scales
        use_natural_layouts = getattr(dactivation_kernel, "supports_canonical_layouts", False) and (
            not use_nvfp4 or with_gemm_swizzled_scales
        )
        if self._gate_then_up and not use_natural_layouts:
            raise RuntimeError(
                "Gate/up SwiGLU requires natural tensor layouts and GEMM-packed scales."
            )

        # Pack data tensors
        fc2_dy_data = grouped_fc2_dy.rowwise_data.view(dtype=data_dtype)
        fc2_dy_data = fc2_dy_data.view(out_shape[0], data_k)
        fc2_dy_scales = grouped_fc2_dy.scale_inv
        fc2_dy_scales = fc2_dy_scales.view(dtype=scale_view_dtype)
        if not use_natural_layouts:
            # Note: Fused kernel expects tensor with non-contiguous
            # logical dims.
            # Data actual shape: (1, sum(m), k)
            # Scale actual shape: (1, sum(m)/128, k/128, 32 (block row),
            #  4 (block row), 4 (block col))
            # Data logical shape: (sum(m), k, 1)
            # Scale logical shape: (32 (block row), 4 (block row),
            #   sum(m)/128, 4 (block col), k/128, 1)
            fc2_dy_data = fc2_dy_data.unsqueeze(0).permute(1, 2, 0)
            if use_nvfp4 and with_gemm_swizzled_scales:
                fc2_dy_scales = fc2_dy_scales.view(
                    1,
                    ceil_div(out_shape[0], 128),
                    ceil_div(data_k, k_sf_divisor),
                    32,
                    4,
                    4,
                )
                fc2_dy_scales = fc2_dy_scales.permute(3, 4, 1, 5, 2, 0)
            elif use_nvfp4:
                fc2_dy_scales = fc2_dy_scales.view(
                    1,
                    ceil_div(out_shape[0], 128),
                    4,
                    32,
                    ceil_div(data_k, k_sf_divisor),
                    4,
                )
                fc2_dy_scales = fc2_dy_scales.permute(3, 2, 1, 5, 4, 0)
            else:
                fc2_dy_scales = fc2_dy_scales.view(
                    1,
                    ceil_div(out_shape[0], 128),
                    ceil_div(out_shape[1], k_sf_divisor),
                    32,
                    4,
                    4,
                )
                fc2_dy_scales = fc2_dy_scales.permute(3, 4, 1, 5, 2, 0)

        # Kernel scaling factors
        alpha_tensor = get_cached_ones_tensor(num_groups, dtype, device)
        norm_const_tensor = get_cached_ones_tensor(1, torch.float32, device)
        current_stream = torch.cuda.current_stream(device.index).cuda_stream

        unit_activation_scale = bool(getattr(fc1_ctx, "unit_activation_scale", False))
        # A unit activation scale produces no dprob, so there is nothing to make deterministic.
        deterministic_dactivation = (
            not unit_activation_scale and _deterministic_algorithms_required()
        )
        if deterministic_dactivation:
            # Two kernels write dprob and both have to be exact. The cuDNN dactivation
            # epilogue produces it below; then, when scale_bias is set, it is passed to
            # compute_grouped_dbias_dscales as the ``dscales`` accumulator and atomically
            # added into (see triton/grouped_dbias_dscales.py). That Triton kernel is never
            # deterministic, so scale_bias rules out a bit-exact dprob on its own.
            dprob_is_deterministic = (
                self.grouped_gemm_dactivation_is_deterministic() and not scale_bias
            )
            if not dprob_is_deterministic:
                raise RuntimeError(
                    f"{_DETERMINISM_REQUESTED}, but the scale gradient (dprob) is accumulated"
                    " with nondeterministic atomics on this configuration. A bit-exact dprob"
                    " requires a cuDNN front-end whose dactivation wrapper accepts"
                    " `deterministic`, and an FC2 without scale_bias."
                )
        scales_f32 = None
        scales_tensor = None
        dscales_tensor = None
        if not unit_activation_scale:
            scales_f32 = scales.detach().to(dtype=torch.float32)
            scales_tensor = scales_f32.reshape((-1,) if use_natural_layouts else (-1, 1, 1))
            dscales_tensor = torch.zeros_like(scales_tensor)

        # Distributed weight (e.g. GTP): re-gather before any use (the NVFP4 global scale below
        # reads the weights). BF16 shards gather as BF16 and are quantized with the weight
        # quantizers saved in forward (the live op's may have been replaced or cleared since).
        fc2_leader = fc2_op.weight if fc2_op.single_grouped_weight else fc2_op.weight0
        if is_distributed_weight(fc2_leader):
            grouped_fc2_weight = _quantize_unquantized_weights(
                materialize_weight_for_backward(fc2_leader),
                fc2_ctx.weight_quantizers,
                rowwise=False,
                columnwise=True,
                expected_shape=fc2_weight_shape,
            )

        fc2_d_dtype = torch.bfloat16 if use_nvfp4 else torch.float8_e4m3fn
        if use_nvfp4:
            # DSReLU applies alpha once, so it takes the full product of the two
            # operand global scales. DGLU applies alpha to both gate branches, so
            # the wrapper expects sqrt(product) to recover the same factor.
            fc2_alpha_tensor = _nvfp4_global_scale_pair(
                grouped_fc2_dy,
                fc2_grad_output_quantizer,
                False,
                grouped_fc2_weight,
                fc2_weight_quantizer,
                True,
                num_groups=num_groups,
                device=device,
                combine="product" if activation_is_srelu else "sqrt_product",
            ).expand(num_groups)
            fc2_beta_tensor = get_cached_ones_tensor(num_groups, torch.float32, device)
            fc2_norm_const_tensor = None
        else:
            fc2_alpha_tensor = alpha_tensor
            fc2_beta_tensor = alpha_tensor
            fc2_norm_const_tensor = norm_const_tensor

        fc2_dactivation_kwargs = {
            "a_tensor": fc2_dy_data,
            "c_tensor": (
                activation_in
                if use_natural_layouts
                else activation_in.unsqueeze(0).permute(1, 2, 0)
            ),
            "sfa_tensor": fc2_dy_scales,
            "padded_offsets": split_points,
            "alpha_tensor": fc2_alpha_tensor,
            "prob_tensor": scales_tensor,
            "dprob_tensor": dscales_tensor,
            "generate_dbias": fc1_op.has_bias,
            "norm_const_tensor": fc2_norm_const_tensor,
            "d_dtype": fc2_d_dtype,
            "cd_major": "n",
            "sf_vec_size": sf_vec_size,
            "current_stream": current_stream,
            "discrete_col_sfd": not use_nvfp4,
            "use_dynamic_sched": True,
        }
        if deterministic_dactivation:
            # Never passed to a wrapper that would reject it -- the check above raises first.
            fc2_dactivation_kwargs["deterministic"] = True
        if _cudnn_frontend_supports_single_group_runtime_offsets(type(activation_op)):
            fc2_dactivation_kwargs["use_single_group_runtime_offsets"] = use_dense_single_group
        fc2_sf_dtype_override = _nvfp4_sf_dtype_override(fc2_grad_output_quantizer)
        if self._gate_then_up and not _cudnn_kernel_supports_gate_then_up(
            dactivation_kernel, "nvfp4" if use_nvfp4 else "mxfp8", fc2_sf_dtype_override
        ):
            raise RuntimeError("cuDNN FE does not support gate_then_up with these gradient scales.")
        if fc2_sf_dtype_override is not None:
            fc2_dactivation_kwargs["sf_fp8_dtype_override"] = fc2_sf_dtype_override
        if self._cudnn_dact_func is not None:
            fc2_dactivation_kwargs["beta_tensor"] = fc2_beta_tensor
            fc2_dactivation_kwargs["act_func"] = self._cudnn_dact_func
            if self._gate_then_up:
                fc2_dactivation_kwargs["glu_layout"] = "gate_then_up"
        else:
            fc2_dactivation_kwargs["use_dsrelu_reuse"] = recompute_fc2_x_from_dsrelu
        if self._pass_geglu_runtime_params:
            fc2_dactivation_kwargs.update(
                linear_offset=self._cudnn_linear_offset,
                geglu_alpha=self._cudnn_geglu_alpha,
                glu_clamp_max=self._cudnn_glu_clamp_max,
                glu_clamp_min=self._cudnn_glu_clamp_min,
            )
        if self._pass_situglu_params:
            fc2_dactivation_kwargs.update(
                situ_beta1=self._cudnn_situ_beta1,
                situ_beta2=self._cudnn_situ_beta2,
            )
        if self._pass_srelu_tanh_params:
            fc2_dactivation_kwargs.update(tanh_clamp_scale=self._cudnn_tanh_clamp_scale)

        if fc2_op.single_grouped_weight:
            # Clone and swizzle scales for GEMM
            fc2_weight_for_gemm = grouped_fc2_weight.copy()
            tex.grouped_swizzle_for_gemm(fc2_weight_for_gemm, rowwise=False, columnwise=True)
            # Pack weight tensors for stacked kernel
            # Data actual shape: (num_groups, k, n)
            # Data logical shape: (n, k, num_groups)
            fc2_w_data = fc2_weight_for_gemm.columnwise_data
            fc2_w_data = fc2_w_data.view(dtype=data_dtype)
            fc2_w_data = fc2_w_data.view(num_groups, fc2_weight_shape[0], fc2_weight_k)
            fc2_w_scales = fc2_weight_for_gemm.columnwise_scale_inv.view(dtype=scale_view_dtype)
            if use_natural_layouts and not use_nvfp4:
                # The column-wise weight is (num_groups, k, n): an n-major B for this GEMM.
                fc2_dactivation_kwargs["b_major"] = "n"
            else:
                fc2_w_data = (
                    fc2_w_data.permute(1, 2, 0) if use_nvfp4 else fc2_w_data.permute(2, 1, 0)
                )
                fc2_w_scales = fc2_w_scales.view(
                    num_groups,
                    ceil_div(fc2_weight_shape[1], k_sf_divisor),
                    ceil_div(fc2_weight_shape[0], 128),
                    32,
                    4,
                    4,
                )
                fc2_w_scales = (
                    fc2_w_scales.permute(3, 4, 2, 5, 1, 0)
                    if use_nvfp4
                    else fc2_w_scales.permute(3, 4, 1, 5, 2, 0)
                )

            fc2_dactivation_kwargs["b_tensor"] = fc2_w_data
            fc2_dactivation_kwargs["sfb_tensor"] = fc2_w_scales
        else:
            use_single_discrete_weight = use_dense_single_group
            if use_single_discrete_weight:
                # Convert data tensor to format expected by kernel
                fc2_weight_single = grouped_fc2_weight[0]
                fc2_w_data = fc2_weight_single._columnwise_data.view(dtype=data_dtype)
                if use_nvfp4:
                    # Columnwise FP4 is physically transposed and packed along GEMM K.
                    fc2_w_data = fc2_w_data.view(1, fc2_weight_shape[1], fc2_weight_shape[0] // 2)
                    if not use_natural_layouts:
                        fc2_w_data = fc2_w_data.permute(1, 2, 0)
                else:
                    fc2_w_data = fc2_w_data.view(1, fc2_weight_shape[0], fc2_weight_shape[1])
                    if use_natural_layouts:
                        fc2_dactivation_kwargs["b_major"] = "n"
                    else:
                        fc2_w_data = fc2_w_data.permute(2, 1, 0)

                # Swizzle scales for GEMM
                original_rowwise_data = fc2_weight_single._rowwise_data
                original_rowwise_scale = fc2_weight_single._rowwise_scale_inv
                original_columnwise_scale = fc2_weight_single._columnwise_scale_inv
                original_swizzled = fc2_weight_single._with_gemm_swizzled_scales
                fc2_weight_single._rowwise_data = None
                fc2_weight_single._rowwise_scale_inv = None
                tex.swizzle_scales_for_gemm_(fc2_weight_single)
                fc2_w_scales = fc2_weight_single._columnwise_scale_inv
                fc2_weight_single._rowwise_data = original_rowwise_data
                fc2_weight_single._rowwise_scale_inv = original_rowwise_scale
                fc2_weight_single._columnwise_scale_inv = original_columnwise_scale
                fc2_weight_single._with_gemm_swizzled_scales = original_swizzled

                fc2_w_scales = fc2_w_scales.view(dtype=scale_view_dtype)
                if not use_natural_layouts:
                    fc2_w_scales = fc2_w_scales.view(
                        1,
                        ceil_div(fc2_weight_shape[1], 128),
                        ceil_div(fc2_weight_shape[0], 4 * sf_vec_size),
                        32,
                        4,
                        4,
                    )
                    fc2_w_scales = fc2_w_scales.permute(3, 4, 1, 5, 2, 0)
                fc2_dactivation_kwargs["b_tensor"] = fc2_w_data
                fc2_dactivation_kwargs["sfb_tensor"] = fc2_w_scales
            else:
                fc2_b_ptrs, fc2_sfb_ptrs, _fc2_sfb_buffer = (
                    tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
                        [w._columnwise_data for w in grouped_fc2_weight],
                        [w._columnwise_scale_inv for w in grouped_fc2_weight],
                        "nvfp4" if use_nvfp4 else "mxfp8_columnwise",
                        device,
                    )
                )
                fc2_dactivation_kwargs["b_ptrs"] = fc2_b_ptrs
                fc2_dactivation_kwargs["sfb_ptrs"] = fc2_sfb_ptrs
                fc2_dactivation_kwargs["n"] = fc2_weight_shape[1]
                fc2_dactivation_kwargs["b_dtype"] = data_dtype
                fc2_dactivation_kwargs["b_major"] = "k" if use_nvfp4 else "n"

        fc2_dgrad_kernel_out = dactivation_kernel(**fc2_dactivation_kwargs)
        del fc2_dactivation_kwargs, fc2_dy_data, fc2_dy_scales
        clear_tensor_data(activation_in, activation_in._base)

        if use_nvfp4:
            fc1_dy_bf16 = fc2_dgrad_kernel_out["d_row_tensor"]
            fc1_dy_bf16 = fc1_dy_bf16.view(out_shape[0], fc1_weight_shape[0]).contiguous()
            fc1_dy_row_data = None
            fc1_dy_row_scale = None
            fc1_dy_col_data = None
            fc1_dy_col_scale = None
        else:
            fc1_dy_bf16 = None
            fc1_dy_row_data = fc2_dgrad_kernel_out["d_row_tensor"]
            fc1_dy_row_scale = fc2_dgrad_kernel_out["sfd_row_tensor"]
            fc1_dy_col_data = fc2_dgrad_kernel_out["d_col_tensor"]
            fc1_dy_col_scale = fc2_dgrad_kernel_out["sfd_col_tensor"]
            if not use_natural_layouts:
                fc1_dy_row_data = fc1_dy_row_data.view(out_shape[0], fc1_weight_shape[0])
                # View scale in their actual swizzled shape
                fc1_dy_row_scale = fc1_dy_row_scale.permute(5, 2, 4, 0, 1, 3)
                fc1_dy_col_data = fc1_dy_col_data.view(out_shape[0], fc1_weight_shape[0])
                # View scale in their actual swizzled shape
                fc1_dy_col_scale = fc1_dy_col_scale.permute(5, 2, 4, 0, 1, 3)
        grad_scales = fc2_dgrad_kernel_out["dprob_tensor"]
        if grad_scales is not None:
            grad_scales = grad_scales.view(-1)

        if recompute_fc2_x_from_dsrelu:
            d_srelu_tensor = fc2_dgrad_kernel_out.get("d_srelu_tensor")
            if d_srelu_tensor is None:
                raise RuntimeError(
                    "SReLU recompute is enabled, but the DSReLU kernel did not return "
                    "the recomputed FC2 input tensor."
                )

            if use_nvfp4:
                # cuDNN's grouped dSReLU FP4 path recomputes FC2 input in BF16.
                # Re-quantize to produce the columnwise FP4 data, scales, and
                # dSReLU-specific amax needed by the NVFP4 wgrad GEMM.
                fc2_x_bf16 = d_srelu_tensor.view(out_shape[0], fc2_weight_shape[1]).contiguous()
                fc2_input_quantizer = fc2_ctx.input_quantizers[0]
                fc2_input_quantizer.set_usage(rowwise=False, columnwise=True)
                fc2_input_quantizer.optimize_for_gemm = True
                if fc2_x_amax is not None:
                    # The regenerated fc2_x is bit-identical to the forward one, so its
                    # forward amax applies and the Hadamard amax pass is skipped.
                    grouped_fc2_x = _group_quantize_with_amax_for_grouped_mlp(
                        fc2_x_bf16,
                        fc2_input_quantizer,
                        num_groups,
                        split_sizes,
                        fc2_x_amax,
                        fc2_x_post_rht_amax,
                        tensor_offsets=fc2_x_tensor_offsets,
                        use_dense_single_group=use_dense_single_group,
                    )
                else:
                    grouped_fc2_x = _group_quantize_for_grouped_mlp(
                        fc2_x_bf16,
                        fc2_input_quantizer,
                        num_groups,
                        split_sizes,
                        tensor_offsets=fc2_x_tensor_offsets,
                        use_dense_single_group=use_dense_single_group,
                    )
            else:
                sfd_col_d_srelu_tensor = fc2_dgrad_kernel_out.get("sfd_col_d_srelu_tensor")
                if sfd_col_d_srelu_tensor is None:
                    raise RuntimeError(
                        "SReLU recompute is enabled, but the DSReLU kernel did not return "
                        "the recomputed FC2 input column scale tensor."
                    )

                fc2_x_col_data = d_srelu_tensor.view(out_shape[0], fc2_weight_shape[1])
                fc2_x_col_scale = sfd_col_d_srelu_tensor.permute(5, 2, 4, 0, 1, 3)
                grouped_fc2_x = GroupedTensor(
                    shape=(out_shape[0], fc2_weight_shape[1]),
                    dtype=dtype,
                    num_tensors=num_groups,
                    quantizer=fc2_ctx.input_quantizers[0],
                    data=None,
                    columnwise_data=fc2_x_col_data,
                    scale_inv=None,
                    columnwise_scale_inv=fc2_x_col_scale,
                    first_dims=split_sizes,
                    tensor_offsets=fc2_x_tensor_offsets,
                    with_gemm_swizzled_scales=True,
                )

        fc2_bias_grads: Optional[list[Optional[torch.Tensor]]] = None
        fc2_bias_grad_packed: Optional[torch.Tensor] = None
        if scale_bias:
            bias_packed = fc2_op._get_packed_bias_tensor(dtype)
            fc2_dbias_packed_result, grad_scales = compute_grouped_dbias_dscales(
                fc2_dy,
                scales_f32,
                bias_packed,
                offsets=base_split_offsets,
                dscales=grad_scales,
            )
            fc2_dbias_packed_result = fc2_dbias_packed_result.to(dtype=dtype)
            if fc2_op.single_grouped_bias:
                fc2_bias_grad_packed = fc2_dbias_packed_result
            else:
                fc2_bias_grads = [fc2_dbias_packed_result[idx] for idx in range(num_groups)]
        elif fc2_dbias_packed is not None:
            fc2_dbias_packed = fc2_dbias_packed.to(dtype=dtype)
            if fc2_op.single_grouped_bias:
                fc2_bias_grad_packed = fc2_dbias_packed
            else:
                fc2_bias_grads = [fc2_dbias_packed[idx] for idx in range(num_groups)]

        fc1_bias_grads: Optional[list[Optional[torch.Tensor]]] = None
        fc1_bias_grad_packed: Optional[torch.Tensor] = None
        if fc1_op.has_bias:
            dbias_t = fc2_dgrad_kernel_out["dbias_tensor"]
            if dbias_t is not None:
                dbias_2d = dbias_t.squeeze(-1).to(dtype=dtype)
                if fc1_op.single_grouped_bias:
                    fc1_bias_grad_packed = dbias_2d
                else:
                    fc1_bias_grads = [dbias_2d[group_idx] for group_idx in range(num_groups)]

        # FC1 grad output for dgrad and wgrad GEMMs
        fc1_dy_tensor_offsets = fc1_out_tensor_offsets
        fc1_grad_output_quantizer = fc1_ctx.grad_output_quantizers[0]
        if use_nvfp4:
            fc1_grad_output_quantizer.set_usage(
                rowwise=True,
                columnwise=fc1_ctx.weight_requires_grad,
            )
            fc1_grad_output_quantizer.optimize_for_gemm = True
            dglu_amax = fc2_dgrad_kernel_out.get("amax_tensor")
            if _use_fc1_dy_amax_from_dglu() and _can_quantize_with_dglu_amax(
                dglu_amax, fc1_grad_output_quantizer, num_groups
            ):
                # The dGLU epilogue already reduced |dy| per expert. Reuse it as the exact
                # rowwise amax and bound the post-RHT columnwise amax by it, skipping the
                # separate grouped amax pass over dy.
                fc1_dy_rowwise_amax, fc1_dy_columnwise_amax = nvfp4_amax_from_dglu_amax(
                    dglu_amax, num_groups, fc1_grad_output_quantizer.with_rht
                )
                grouped_fc1_dy = _group_quantize_with_amax_for_grouped_mlp(
                    fc1_dy_bf16,
                    fc1_grad_output_quantizer,
                    num_groups,
                    split_sizes,
                    fc1_dy_rowwise_amax,
                    fc1_dy_columnwise_amax,
                    tensor_offsets=fc1_dy_tensor_offsets,
                    use_dense_single_group=use_dense_single_group,
                )
            else:
                grouped_fc1_dy = _group_quantize_for_grouped_mlp(
                    fc1_dy_bf16,
                    fc1_grad_output_quantizer,
                    num_groups,
                    split_sizes,
                    tensor_offsets=fc1_dy_tensor_offsets,
                    use_dense_single_group=use_dense_single_group,
                )
        else:
            grouped_fc1_dy = GroupedTensor(
                shape=(out_shape[0], fc1_weight_shape[0]),
                dtype=dtype,
                num_tensors=num_groups,
                quantizer=fc1_grad_output_quantizer,
                data=fc1_dy_row_data,
                columnwise_data=fc1_dy_col_data,
                scale_inv=fc1_dy_row_scale,
                columnwise_scale_inv=fc1_dy_col_scale,
                first_dims=split_sizes,
                tensor_offsets=fc1_dy_tensor_offsets,
                with_gemm_swizzled_scales=True,
            )

        # FC2 wgrad GEMM
        wgrad_kernel_fn = (
            None if _cudnn_unfused_gemm_disabled() else self.grouped_gemm_wgrad_kernel()
        )
        fc2_grad_params = _compute_grad_params(
            fc_op=fc2_op,
            ctx=fc2_ctx,
            num_groups=num_groups,
            weight_shape=fc2_weight_shape,
            grouped_x=grouped_fc2_x,
            grouped_dy=grouped_fc2_dy,
            dtype=dtype,
            device=device,
            bias_grads=fc2_bias_grads,
            bias_grad_packed=fc2_bias_grad_packed,
            label="FC2",
            cudnn_wgrad_kernel_fn=wgrad_kernel_fn,
            use_nvfp4=use_nvfp4,
            data_dtype=data_dtype,
            scale_view_dtype=scale_view_dtype,
            sf_vec_size=sf_vec_size,
            offsets=split_points,
            use_dense_single_group=use_dense_single_group,
        )

        # Clear FC2 input and grad output tensors if possible
        if not (
            fc2_ctx.weight_requires_grad
            and fc2_op.wgrad_store is not None
            and fc2_op.wgrad_store.delay_wgrad_compute()
        ):
            if grouped_fc2_x is not None:
                clear_tensor_data(
                    grouped_fc2_x.rowwise_data,
                    grouped_fc2_x.columnwise_data,
                    grouped_fc2_x.scale_inv,
                    grouped_fc2_x.columnwise_scale_inv,
                )
            if isinstance(grad_output, GroupedTensor):
                clear_tensor_data(grouped_fc2_dy)
            else:
                clear_tensor_data(
                    grouped_fc2_dy.rowwise_data,
                    grouped_fc2_dy.columnwise_data,
                    grouped_fc2_dy.scale_inv,
                    grouped_fc2_dy.columnwise_scale_inv,
                )

        # FC1 dgrad GEMM
        grad_input = None
        grad_input_buffer = getattr(fc1_ctx, "dgrad_out", None)
        if fc1_ctx.input_requires_grad:
            in_shape = out_shape[:-1] + [fc1_weight_shape[1]]

            fc1_leader = fc1_op.weight if fc1_op.single_grouped_weight else fc1_op.weight0
            if is_distributed_weight(fc1_leader):
                # BF16 GTP shards gather as BF16: quantize with the weight quantizers saved in
                # forward (the live op's may have been replaced or cleared since).
                grouped_fc1_weight = _quantize_unquantized_weights(
                    materialize_weight_for_backward(fc1_leader),
                    fc1_ctx.weight_quantizers,
                    rowwise=False,
                    columnwise=True,
                    expected_shape=fc1_weight_shape,
                )

            use_single_group_dense_dgrad = use_dense_single_group
            if use_single_group_dense_dgrad:
                grad_input = validate_or_alloc_output(grad_input_buffer, in_shape, dtype, device)
                _single_group_dgrad_gemm(
                    grouped_fc1_dy,
                    grouped_fc1_weight,
                    grad_input,
                    single_grouped_weight=fc1_op.single_grouped_weight,
                    dtype=dtype,
                )
            elif not _use_cutedsl_fprop_dgrad_gemm(
                self.grouped_gemm_quant_kernel(), grouped_fc1_dy, use_nvfp4=use_nvfp4
            ):
                grad_input = validate_or_alloc_output(grad_input_buffer, in_shape, dtype, device)
                grouped_grad_input = GroupedTensor(
                    shape=(out_shape[0], fc1_weight_shape[1]),
                    dtype=dtype,
                    num_tensors=num_groups,
                    quantizer=None,
                    data=grad_input,
                    first_dims=split_sizes,
                    tensor_offsets=fc1_x_tensor_offsets,
                )
                general_grouped_gemm_for_grouped_tensor(
                    grouped_fc1_weight,
                    grouped_fc1_dy,
                    grouped_grad_input,
                    layout="NN",
                )
            elif use_nvfp4:
                # Canonical layouts: A is (sum(m), k) and its scales are the packed buffer as-is.
                fc1_dgrad_a_data = grouped_fc1_dy.rowwise_data.view(dtype=data_dtype)
                fc1_dgrad_a_data = fc1_dgrad_a_data.view(out_shape[0], fc1_weight_shape[0] // 2)
                fc1_dgrad_a_scales = grouped_fc1_dy.scale_inv.view(dtype=scale_view_dtype)

                fc1_dgrad_alpha = _nvfp4_global_scale_pair(
                    grouped_fc1_dy,
                    fc1_grad_output_quantizer,
                    False,
                    grouped_fc1_weight,
                    fc1_ctx.weight_quantizers[0],
                    True,
                    num_groups=num_groups,
                    device=device,
                    combine="product",
                )

                fc1_dgrad_kwargs = {
                    "a_tensor": fc1_dgrad_a_data,
                    "sfa_tensor": fc1_dgrad_a_scales,
                    "padded_offsets": split_points,
                    "alpha_tensor": fc1_dgrad_alpha,
                    "norm_const_tensor": None,  # must be None for FP4 inputs
                    "acc_dtype": torch.float32,
                    "d_dtype": dtype,  # high precision -> no output quantization
                    "cd_major": "n",
                    "sf_vec_size": sf_vec_size,
                    "sf_fp8_dtype_override": _nvfp4_sf_dtype_override(fc1_grad_output_quantizer),
                    "current_stream": current_stream,
                    "discrete_col_sfd": False,
                    "use_dynamic_sched": True,
                }

                fc1_b_ptrs, fc1_sfb_ptrs, _fc1_sfb_buffer = (
                    tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
                        [w._columnwise_data for w in grouped_fc1_weight],
                        [w._columnwise_scale_inv for w in grouped_fc1_weight],
                        "nvfp4",
                        device,
                    )
                )
                fc1_dgrad_kwargs["b_ptrs"] = fc1_b_ptrs
                fc1_dgrad_kwargs["sfb_ptrs"] = fc1_sfb_ptrs
                fc1_dgrad_kwargs["n"] = fc1_weight_shape[1]
                fc1_dgrad_kwargs["b_dtype"] = torch.float4_e2m1fn_x2
                # FP4 has no N-major operand support, and the column-wise buffer is
                # already transposed, so it is K-major.
                fc1_dgrad_kwargs["b_major"] = "k"

                grad_input = validate_or_alloc_output(grad_input_buffer, in_shape, dtype, device)
                fc1_dgrad_kwargs["d_tensor"] = grad_input
                self.grouped_gemm_quant_kernel()(**fc1_dgrad_kwargs)
            else:
                fc1_dgrad_a_data = fc2_dgrad_kernel_out["d_row_tensor"]
                fc1_dgrad_a_scales = fc2_dgrad_kernel_out["sfd_row_tensor"]

                fc1_dgrad_kwargs = {
                    "a_tensor": fc1_dgrad_a_data,
                    "sfa_tensor": fc1_dgrad_a_scales,
                    "padded_offsets": split_points,
                    "alpha_tensor": alpha_tensor,
                    "norm_const_tensor": None,
                    "prob_tensor": None,
                    "acc_dtype": torch.float32,
                    "d_dtype": dtype,
                    "cd_major": "n",
                    "sf_vec_size": MXFP8_BLOCK_SCALING_SIZE,
                    "current_stream": current_stream,
                    "discrete_col_sfd": True,
                    "use_dynamic_sched": True,
                }
                fc1_dgrad_kernel = self.grouped_gemm_quant_kernel()
                if _cudnn_frontend_supports_single_group_runtime_offsets(type(activation_op)):
                    fc1_dgrad_kwargs["use_single_group_runtime_offsets"] = use_dense_single_group

                if fc1_op.single_grouped_weight:
                    # Clone and swizzle scales for GEMM
                    fc1_weight_for_gemm = grouped_fc1_weight.copy()
                    tex.grouped_swizzle_for_gemm(
                        fc1_weight_for_gemm, rowwise=False, columnwise=True
                    )

                    fc1_w_data = fc1_weight_for_gemm.columnwise_data
                    fc1_w_data = fc1_w_data.view(dtype=torch.float8_e4m3fn)
                    fc1_w_data = fc1_w_data.view(
                        num_groups, fc1_weight_shape[0], fc1_weight_shape[1]
                    )
                    fc1_w_scales = fc1_weight_for_gemm.columnwise_scale_inv.view(
                        dtype=torch.float8_e8m0fnu
                    )
                    if use_natural_layouts:
                        # The column-wise weight is (num_groups, k, n): an n-major B for this GEMM.
                        fc1_dgrad_kwargs["b_major"] = "n"
                    else:
                        fc1_w_data = fc1_w_data.permute(2, 1, 0)
                        fc1_w_scales = fc1_w_scales.view(
                            num_groups,
                            ceil_div(fc1_weight_shape[1], 128),
                            ceil_div(fc1_weight_shape[0], 128),
                            MXFP8_BLOCK_SCALING_SIZE,
                            4,
                            4,
                        )
                        fc1_w_scales = fc1_w_scales.permute(3, 4, 1, 5, 2, 0)

                    fc1_dgrad_kwargs["b_tensor"] = fc1_w_data
                    fc1_dgrad_kwargs["sfb_tensor"] = fc1_w_scales
                else:
                    fc1_b_ptrs, fc1_sfb_ptrs, _fc1_sfb_buffer = (
                        tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
                            [w._columnwise_data for w in grouped_fc1_weight],
                            [w._columnwise_scale_inv for w in grouped_fc1_weight],
                            "nvfp4" if use_nvfp4 else "mxfp8_columnwise",
                            device,
                        )
                    )

                    fc1_dgrad_kwargs["b_ptrs"] = fc1_b_ptrs
                    fc1_dgrad_kwargs["sfb_ptrs"] = fc1_sfb_ptrs
                    fc1_dgrad_kwargs["n"] = fc1_weight_shape[1]
                    fc1_dgrad_kwargs["b_dtype"] = torch.float8_e4m3fn
                    fc1_dgrad_kwargs["b_major"] = "n"

                # Always allocate the grad-input (the caller's buffer if provided, else a fresh
                # one) and pass it as the kernel's d_tensor, decoupling it from the kernel call.
                grad_input_buffer = validate_or_alloc_output(
                    grad_input_buffer, in_shape, dtype, device
                )
                fc1_dgrad_kwargs["d_tensor"] = (
                    grad_input_buffer
                    if use_natural_layouts
                    else grad_input_buffer.as_strided(
                        (out_shape[0], fc1_weight_shape[1], 1),
                        (fc1_weight_shape[1], 1, out_shape[0] * fc1_weight_shape[1]),
                    )
                )
                fc1_dgrad_kernel(**fc1_dgrad_kwargs)
                grad_input = grad_input_buffer

        # FC1 wgrad GEMM
        fc1_grad_params = _compute_grad_params(
            fc_op=fc1_op,
            ctx=fc1_ctx,
            num_groups=num_groups,
            weight_shape=fc1_weight_shape,
            grouped_x=grouped_fc1_x,
            grouped_dy=grouped_fc1_dy,
            dtype=dtype,
            device=device,
            bias_grads=fc1_bias_grads,
            bias_grad_packed=fc1_bias_grad_packed,
            label="FC1",
            cudnn_wgrad_kernel_fn=wgrad_kernel_fn,
            use_nvfp4=use_nvfp4,
            data_dtype=data_dtype,
            scale_view_dtype=scale_view_dtype,
            sf_vec_size=sf_vec_size,
            offsets=split_points,
            use_dense_single_group=use_dense_single_group,
        )

        # Clear FC1 input tensor if possible
        if grouped_fc1_x is not None and not (
            fc1_ctx.weight_requires_grad
            and fc1_op.wgrad_store is not None
            and fc1_op.wgrad_store.delay_wgrad_compute()
        ):
            clear_tensor_data(
                grouped_fc1_x.rowwise_data,
                grouped_fc1_x.columnwise_data,
                grouped_fc1_x.scale_inv,
                grouped_fc1_x.columnwise_scale_inv,
            )

        fc2_grad_extra = (None, None) if fc2_op._scale_bias else (None,)
        if unit_activation_scale:
            activation_grad_extra = (None,)
        else:
            activation_grad_extra = (grad_scales,) if grad_scales is not None else ()
        return (
            grad_input,
            [fc1_grad_params, (), fc2_grad_params],
            [(None,), activation_grad_extra, fc2_grad_extra],
        )


class GroupedMLP_CuTeGEMMGLU(_GroupedMLP_CuTeGEMMBase):
    """Joint fused op for block-scaled GroupedLinear + scaled GLU + GroupedLinear."""

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_activation_kernel(cls) -> Callable:
        """Fused kernel for grouped GEMM, GLU activation, and post-multiplication."""
        from cudnn import grouped_gemm_glu_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_glu_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_act_hadamard_kernel(cls) -> Optional[Callable]:
        """Fused grouped GEMM activation kernel that also emits NVFP4 RHT amaxes."""
        from cudnn import (  # pylint: disable=no-name-in-module,import-outside-toplevel
            grouped_gemm_glu_hadamard_wrapper_sm100,
        )

        return grouped_gemm_glu_hadamard_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_act_hadamard_quant_kernel(cls) -> Optional[Callable]:
        """Fused grouped GEMM activation kernel that also NVFP4 with RHT."""
        # Older FE packs columnwise RHT scales incorrectly, corrupting wgrad in either layout.
        # Remove this guard when the overall minimum FE version reaches 1.33.0.
        if not _cudnn_frontend_version_at_least("1.33.0"):
            return None
        from cudnn import (  # pylint: disable=no-name-in-module,import-outside-toplevel
            grouped_gemm_glu_hadamard_quant_wrapper_sm100,
        )

        return grouped_gemm_glu_hadamard_quant_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_dactivation_kernel(cls) -> Callable:
        """Fused kernel for grouped GEMM, GLU activation backward, and scale grad."""
        from cudnn import grouped_gemm_dglu_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_dglu_wrapper_sm100


class GroupedMLP_CuTeGEMMUnary(_GroupedMLP_CuTeGEMMBase):
    """Joint fused op for block-scaled GroupedLinear + scaled unary activation + GroupedLinear."""

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_activation_kernel(cls) -> Callable:
        """Fused kernel for grouped GEMM, SReLU activation, and post-multiplication."""
        from cudnn import grouped_gemm_srelu_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_srelu_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_act_hadamard_kernel(cls) -> Optional[Callable]:
        """Fused grouped GEMM activation kernel that also emits NVFP4 RHT amaxes."""
        from cudnn import (  # pylint: disable=no-name-in-module,import-outside-toplevel
            grouped_gemm_glu_hadamard_wrapper_sm100,
        )

        return grouped_gemm_glu_hadamard_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_dactivation_kernel(cls) -> Callable:
        """Fused kernel for grouped GEMM and dSReLU activation backward."""
        from cudnn import grouped_gemm_dsrelu_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_dsrelu_wrapper_sm100


def fuse_glu_ops(
    ops: list[FusibleOperation],
    *,
    recipe: Optional[Recipe] = None,
    **_unused,
) -> list[FusibleOperation]:
    """Apply joint GroupedLinear + scaled GLU + GroupedLinear fusion."""

    # Keep capability probes out of tracing for unrelated operation sequences.
    if not _is_grouped_mlp_fusion_candidate(
        ops, recipe, (ScaledSwiGLU, ScaledClampedQGeGLU, ScaledSiTUGLU)
    ):
        return ops

    # Determine supported activations
    activation_op_types = []
    device_arch = get_device_compute_capability()
    if device_arch[0] == 10 and device_arch[1] < 7:  # Blackwell
        activation_op_types.extend((ScaledSwiGLU, ScaledClampedQGeGLU, ScaledSiTUGLU))
    elif device_arch[0] == 10 and device_arch[1] == 7:  # Rubin
        activation_op_types.extend((ScaledSwiGLU, ScaledClampedQGeGLU))
    else:
        # Unsupported device arch
        return ops

    return fuse_grouped_mlp_ops(
        ops,
        recipe=recipe,
        fused_op_cls=GroupedMLP_CuTeGEMMGLU,
        activation_op_types=tuple(activation_op_types),
    )


def fuse_unary_activation_ops(
    ops: list[FusibleOperation],
    *,
    recipe: Optional[Recipe] = None,
    **_unused,
) -> list[FusibleOperation]:
    """Apply joint GroupedLinear + scaled unary activation + GroupedLinear fusion."""

    # Keep capability probes out of tracing for unrelated operation sequences.
    if not _is_grouped_mlp_fusion_candidate(ops, recipe, (ScaledSReLU, ScaledTanhSReLU)):
        return ops

    if not GroupedMLP_CuTeGEMMUnary.is_supported():
        return ops

    return fuse_grouped_mlp_ops(
        ops,
        recipe=recipe,
        fused_op_cls=GroupedMLP_CuTeGEMMUnary,
        activation_op_types=(ScaledSReLU, ScaledTanhSReLU),
    )


# --------------------------------------------------------------------------- #
#  BF16 backend
# --------------------------------------------------------------------------- #
#
# Unquantized sibling of the block-scaled ops above: the same cuDNN CuTe DSL
# grouped-GEMM wrappers, called with ``sfa_tensor=None`` to select their BF16
# backend. It shares no base class with ``_GroupedMLP_CuTeGEMMBase``, which is
# built around block-scaled operands.
#
#     FC1 + SwiGLU/GeGLU   grouped_gemm_glu_wrapper_sm100
#     FC2, FC1 dgrad       grouped_gemm_wrapper_sm100
#     FC2 dgrad + dGLU     grouped_gemm_dglu_wrapper_sm100
#     FC1/FC2 wgrad        grouped_gemm_wgrad_wrapper_sm100
#
# Operands use cuDNN's canonical layouts (cuDNN frontend PR #1602), which keep
# offsets and pointer tables on the device, so this path never syncs the stream.
#
# Differences from the block-scaled contract:
# 1. The GLU wrapper returns the pre-activation only with ``generate_c=True``.
# 2. ``prob_tensor`` is mandatory and float32.
# 3. The GLU clamp (+/-7.0) and GeGLU alpha (1.702) are fixed in the kernel.
# 4. GLU ``dprob`` uses atomics; sReLU also offers a deterministic reduction.

# Fixed in the BF16 GLU/dGLU kernels; activations asking for other values decline.
_BF16_GEGLU_ALPHA: float = 1.702
_BF16_GLU_CLAMP_LIMIT: float = 7.0

# MoEGroupedGemmGluBiasBf16Kernel.FIX_PAD_SIZE: the total token count and every
# group must be a multiple of this.
_BF16_M_ALIGNMENT: int = 256

# Tolerance for matching activation constants, as in fuse_grouped_mlp_ops.
_BF16_FLOAT_MATCH_TOL: float = 1e-3

# First cuDNN frontend with canonical BF16 layouts (PR #1602). Develop builds reported
# 1.32.0 before it merged, so is_supported also checks supports_bf16_canonical_layouts.
_BF16_MIN_CUDNN_FRONTEND_VERSION: str = "1.32.0"


def _bf16_glu_act_funcs(activation_op) -> Optional[tuple[str, str, float]]:
    """Map an activation to BF16 cuDNN ``(act_func, dact_func, linear_offset)``, or ``None``.

    SwiGLU always maps. GeGLU maps when its limit and alpha match the kernel's fixed
    values; its linear offset is a runtime argument. Other activations are not served
    by the GLU backend. cuDNN frontend 1.30/1.31 have a wrong BF16 dGeGLU, but its fix (PR #1187)
    predates PR #1602, which ``is_supported`` requires.
    """
    if isinstance(activation_op, ScaledClampedQGeGLU):
        clamped = activation_op._clamped
        if abs(clamped.limit - _BF16_GLU_CLAMP_LIMIT) > _BF16_FLOAT_MATCH_TOL:
            return None
        if abs(clamped.alpha - _BF16_GEGLU_ALPHA) > _BF16_FLOAT_MATCH_TOL:
            return None
        return ("geglu", "dgeglu", float(clamped.glu_linear_offset))
    if isinstance(activation_op, ScaledSwiGLU):
        return ("swiglu", "dswiglu", 0.0)
    return None


def _bf16_aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Prepare a contiguous, 16-byte-aligned operand for cuDNN BF16 grouped GEMM."""
    tensor = tensor.contiguous()
    # A contiguous view can still start at a misaligned storage offset.
    if tensor.data_ptr() % 16 != 0:
        tensor = tensor.clone()
    return tensor


def _bf16_ones_prob(total_tokens: int, device: torch.device) -> torch.Tensor:
    """Unit float32 ``prob``, cached so its pointer is stable across CUDA graph replays."""
    return get_cached_ones_tensor(total_tokens, torch.float32, device)


@functools.lru_cache(maxsize=None)
def _bf16_weight_names(num_groups: int) -> tuple[str, ...]:
    return tuple(f"weight{idx}" for idx in range(num_groups))


def _bf16_per_expert_weights(fc_op: GroupedLinear, num_groups: int) -> list[torch.Tensor]:
    """Per-expert weights, read from ``_parameters`` to skip ``nn.Module.__getattr__``."""
    params = fc_op._parameters
    return [params[name] for name in _bf16_weight_names(num_groups)]


def _bf16_packed_weight(fc_op: GroupedLinear, num_groups: int) -> torch.Tensor:
    """Expert-major ``(num_groups, out_features, in_features)`` view of a packed weight."""
    weight = fc_op.weight
    if not isinstance(weight, GroupedTensor):
        raise RuntimeError(
            f"{fc_op.__class__.__name__} expected a GroupedTensor weight with "
            "single_grouped_weight=True."
        )
    data = weight.rowwise_data
    if data is None:
        raise RuntimeError("Grouped weight has no rowwise_data.")
    return data.view(num_groups, fc_op.out_features, fc_op.in_features)


def _bf16_materialize_distributed(
    fc_op: GroupedLinear, *, for_backward: bool
) -> Optional[list[torch.Tensor]]:
    """Gathered full weights of a distributed weight group, or ``None`` for plain weights.

    As in the block-scaled op, the leader ``weight0`` gathers the group for each GEMM,
    ``_compute_grad_params`` handles the wgrad side, and packed weights are rejected.
    """
    if fc_op.single_grouped_weight:
        if is_distributed_weight(fc_op.weight):
            raise RuntimeError(
                "The BF16 fused grouped MLP supports distributed weights only with "
                "single_grouped_weight=False."
            )
        return None
    leader = fc_op._parameters["weight0"]
    if not is_distributed_weight(leader):
        return None
    materialize = (
        materialize_weight_for_backward if for_backward else materialize_weight_for_forward
    )
    weights = materialize(leader)
    expected = (fc_op.out_features, fc_op.in_features)
    if len(weights) != fc_op.num_groups or any(
        tuple(w.shape) != expected or w.dtype != torch.bfloat16 for w in weights
    ):
        raise RuntimeError(
            f"Distributed weight group materialized {len(weights)} weights of shapes/dtypes "
            f"{[(tuple(w.shape), w.dtype) for w in weights]}, but the BF16 fused grouped MLP "
            f"needs {fc_op.num_groups} BF16 weights of shape {expected}."
        )
    return weights


def _bf16_weight_ptrs(
    fc_op: GroupedLinear,
    num_groups: int,
    device: torch.device,
    materialized: Optional[list[torch.Tensor]] = None,
) -> torch.Tensor:
    """Device table of per-expert weight pointers, cached until a weight is reallocated.

    The cache avoids a per-call upload and keeps the table's address stable for CUDA
    graphs. Gathered distributed weights (``materialized``) are new each call, so their
    table is not cached.
    """
    if materialized is not None:
        return tex.copy_data_ptrs_to_device(materialized, device)
    weights = _bf16_per_expert_weights(fc_op, num_groups)
    key = (device, tuple(w.data_ptr() for w in weights))
    cached = fc_op.__dict__.get("_bf16_weight_ptrs_cache")
    if cached is not None and cached[0] == key:
        return cached[1]
    ptrs = tex.copy_data_ptrs_to_device(weights, device)
    fc_op.__dict__["_bf16_weight_ptrs_cache"] = (key, ptrs)
    return ptrs


def _bf16_fprop_weight_kwargs(
    fc_op: GroupedLinear,
    num_groups: int,
    device: torch.device,
    materialized: Optional[list[torch.Tensor]] = None,
) -> dict[str, Any]:
    """Forward-GEMM B operand: the packed ``(experts, out, in)`` weight, or K-major pointers."""
    if fc_op.single_grouped_weight:
        return {"b_tensor": _bf16_packed_weight(fc_op, num_groups)}
    return {
        "b_ptrs": _bf16_weight_ptrs(fc_op, num_groups, device, materialized),
        "n": fc_op.out_features,
        "b_dtype": torch.bfloat16,
        "b_major": "k",
    }


def _bf16_dgrad_weight_kwargs(
    fc_op: GroupedLinear,
    num_groups: int,
    device: torch.device,
    materialized: Optional[list[torch.Tensor]] = None,
) -> dict[str, Any]:
    """Dgrad-GEMM B operand, read N-major so the weights need no transpose.

    A packed weight is cuDNN's canonical N-major ``(experts, K, N)`` (K = out, N = in)
    and goes as one dense tensor; per-expert weights use the pointer table.
    """
    if fc_op.single_grouped_weight:
        return {"b_tensor": _bf16_packed_weight(fc_op, num_groups), "b_major": "n"}
    return {
        "b_ptrs": _bf16_weight_ptrs(fc_op, num_groups, device, materialized),
        "n": fc_op.in_features,
        "b_dtype": torch.bfloat16,
        "b_major": "n",
    }


def _bf16_wgrad_fn_factory(
    *,
    weight_shape: tuple[int, int],
    offsets: torch.Tensor,
    wgrad_kernel_fn: Callable,
    single_grouped_weight: bool,
    num_groups: int,
    current_stream=None,
) -> Callable[[bool], Callable]:
    """Build the ``factory(accumulate) -> gemm_fn`` that ``_compute_grad_params`` expects.

    ``accumulate`` is decided by the shared main_grad logic, so it is not bound here.
    Leaving ``current_stream`` unset resolves the stream when the GEMM runs, as in
    ``_cudnn_compute_wgrad``, so a delayed wgrad runs on the ``backward_dw()`` stream.
    """

    def factory(accumulate: bool) -> Callable:
        return functools.partial(
            _bf16_cudnn_wgrad,
            weight_shape=weight_shape,
            offsets=offsets,
            accumulate=accumulate,
            wgrad_kernel_fn=wgrad_kernel_fn,
            single_grouped_weight=single_grouped_weight,
            num_groups=num_groups,
            current_stream=current_stream,
        )

    return factory


def _bf16_packed_wgrad_buffer(
    wgrad_output: list[torch.Tensor], num_groups: int, weight_shape: tuple[int, int]
) -> Optional[torch.Tensor]:
    """The contiguous ``(num_groups, out, in)`` buffer behind a per-expert wgrad list, if any.

    Writing it in dense mode needs no pointer table. Main_grad buffers are separate
    tensors and use discrete mode.
    """
    base = wgrad_output[0]._base
    if base is None or base.shape != (num_groups, *weight_shape) or not base.is_contiguous():
        return None
    base_ptr = base.data_ptr()
    stride_bytes = weight_shape[0] * weight_shape[1] * base.element_size()
    for idx, w in enumerate(wgrad_output):
        if w._base is not base or w.data_ptr() != base_ptr + idx * stride_bytes:
            return None
    return base


def _bf16_cudnn_wgrad(
    x_2d: Optional[torch.Tensor],
    dy_2d: Optional[torch.Tensor],
    wgrad_output,
    *,
    weight_shape: tuple[int, int],
    offsets: torch.Tensor,
    accumulate: bool,
    wgrad_kernel_fn: Callable,
    single_grouped_weight: bool,
    num_groups: int,
    current_stream=None,
) -> None:
    """BF16 wgrad ``wgrad[e] = dY[e]^T @ X[e]``, as called by ``_compute_grad_params``."""
    if x_2d is None or dy_2d is None:
        raise RuntimeError("BF16 grouped MLP wgrad requires both the input and grad output.")
    out_features, in_features = weight_shape
    total_tokens = x_2d.shape[0]
    if total_tokens == 0:
        # The wgrad is zero: overwrite fresh outputs, leave accumulating ones unchanged.
        if not accumulate:
            if single_grouped_weight:
                wgrad_output.rowwise_data.zero_()
            else:
                for wgrad in wgrad_output:
                    wgrad.zero_()
        return

    if current_stream is None:
        current_stream = torch.cuda.current_stream(x_2d.device.index).cuda_stream

    common_kwargs = {
        "a_tensor": dy_2d.view(total_tokens, out_features).T,
        "b_tensor": x_2d.view(total_tokens, in_features),
        "sfa_tensor": None,
        "sfb_tensor": None,
        "offsets_tensor": offsets,
        "acc_dtype": torch.float32,
        "accumulate_on_output": accumulate,
        "current_stream": current_stream,
    }
    # No ``descriptor_workspace``: cuDNN accepts it only for block-scaled wgrad.

    if single_grouped_weight:
        wgrad_tensor = wgrad_output.rowwise_data.view(num_groups, out_features, in_features)
    else:
        wgrad_tensor = _bf16_packed_wgrad_buffer(wgrad_output, num_groups, weight_shape)
    if wgrad_tensor is not None:
        wgrad_kernel_fn(
            **common_kwargs,
            output_mode="dense",
            wgrad_tensor=wgrad_tensor,
            wgrad_dtype=wgrad_tensor.dtype,
        )
    else:
        wgrad_ptrs = tex.copy_data_ptrs_to_device(wgrad_output, wgrad_output[0].device)
        wgrad_kernel_fn(
            **common_kwargs,
            output_mode="discrete",
            wgrad_ptrs=wgrad_ptrs,
            wgrad_dtype=wgrad_output[0].dtype,
        )


def fuse_bf16_grouped_mlp_ops(ops, *, recipe, fused_op_cls=None):
    """Fuse unquantized grouped MLP windows (``recipe is None`` only).

    Under a recipe the BF16 kernels would drop the quantization, and a custom recipe
    may enable the block-scaled fusion, so the two matchers never claim the same recipe.
    """
    if fused_op_cls is None:
        fused_op_cls = GroupedMLP_CuTeGEMMGLUBf16
    if recipe is not None:
        return ops
    if not any(
        isinstance(fc1, GroupedLinear)
        and isinstance(fc2, GroupedLinear)
        and fused_op_cls.supports_activation(fc1, activation, fc2)
        for fc1, activation, fc2 in zip(ops, ops[1:], ops[2:])
    ):
        return ops
    if not fused_op_cls.is_supported():
        return ops

    out = []
    window, ops = ops[:3], ops[3:]
    while len(window) == 3:
        matches_pattern = _bf16_window_matches(window, fused_op_cls=fused_op_cls)
        if matches_pattern:
            fc1_alignment = window[0]._resolve_split_alignment(recipe)
            fc2_alignment = window[2]._resolve_split_alignment(recipe)
            if fc1_alignment % _BF16_M_ALIGNMENT != 0 or fc2_alignment % _BF16_M_ALIGNMENT != 0:
                warnings.warn(
                    "BF16 grouped MLP fusion was skipped because both GroupedLinear operations "
                    f"require split_alignment to be divisible by {_BF16_M_ALIGNMENT} "
                    f"(got {fc1_alignment} and {fc2_alignment}).",
                    stacklevel=2,
                )
                matches_pattern = False
        if matches_pattern:
            out.append(fused_op_cls(fc1=window[0], activation=window[1], fc2=window[2]))
            window = ops[:3]
            ops = ops[3:]
            continue
        out.append(window[0])
        window = window[1:] + ops[:1]
        ops = ops[1:]
    out.extend(window)
    return out


def _bf16_window_matches(window, *, fused_op_cls=None) -> bool:
    """Whether a three-op window can be served by the BF16 fused kernels."""
    fc1, activation, fc2 = window
    if not (isinstance(fc1, GroupedLinear) and isinstance(fc2, GroupedLinear)):
        return False
    if fused_op_cls is None:
        fused_op_cls = GroupedMLP_CuTeGEMMGLUBf16
    if not fused_op_cls.supports_activation(fc1, activation, fc2):
        return False
    # Same check as the constructor, so an accepted window always builds.
    try:
        validate_grouped_mlp_dims(
            fc1,
            activation,
            fc2,
            allow_gate_then_up=isinstance(activation, ScaledSwiGLU)
            and activation.glu_interleave_size is None
            and _cudnn_frontend_supports_gate_then_up("bf16"),
        )
    except (TypeError, ValueError):
        return False
    # BF16 weights only.
    is_dist = []
    for fc in (fc1, fc2):
        weight = fc.weight if fc.single_grouped_weight else fc.weight0
        if weight.dtype != torch.bfloat16:
            return False
        is_dist.append(is_distributed_weight(weight))
    # Compute follows autocast. The fusion cache ignores autocast, so this only governs
    # the first selection; fuser_forward raises if the autocast dtype changes later.
    if torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return False
    # FC1 and FC2 are both distributed or neither, as the block-scaled op asserts.
    if any(is_dist) and not all(is_dist):
        return False
    # The fused FC1 kernel applies its per-token scale after GLU; it cannot
    # implement GroupedLinear(scale_bias=True), which scales bias before GLU.
    if fc1._scale_bias:
        return False
    return True


class _GroupedMLPBf16Base(FusedOperation):
    """BF16 grouped MLP with activation-specific forward and backward adapters."""

    supports_activation_recompute = False

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_kernel(cls) -> Callable:
        """Plain BF16 grouped GEMM (FC2 forward, FC1 dgrad)."""
        from cudnn import grouped_gemm_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_wgrad_kernel(cls) -> Callable:
        """BF16 grouped GEMM wgrad."""
        from cudnn import grouped_gemm_wgrad_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_wgrad_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def is_supported(cls) -> bool:
        """Whether this fused operation is supported on the current system."""
        device_arch = get_device_compute_capability()
        if device_arch not in ((10, 0), (10, 3), (10, 7)):
            return False
        # Canonical layouts and device-only offsets need cuDNN frontend PR #1602.
        if not _cudnn_frontend_version_at_least(_BF16_MIN_CUDNN_FRONTEND_VERSION):
            return False
        try:
            kernels = (cls.grouped_gemm_kernel(), cls.grouped_gemm_wgrad_kernel())
            activation_supported = cls.activation_kernels_supported()
        except ImportError:
            return False
        return activation_supported and all(
            getattr(k, "supports_bf16_canonical_layouts", False) for k in kernels
        )

    def __init__(
        self,
        *,
        fc1: GroupedLinear,
        activation: Optional[FusibleOperation],
        fc2: GroupedLinear,
    ) -> None:
        if activation is None:
            raise TypeError("Expected a grouped MLP activation op.")
        super().__init__((fc1, activation, fc2))
        if not self.is_supported():
            self.grouped_gemm_activation_kernel()  # Try triggering the import error
            self.grouped_gemm_dactivation_kernel()
            raise RuntimeError(f"{self.__class__.__name__} is not supported on this system.")
        self._gate_then_up = (
            is_glu_activation(activation) and activation.glu_interleave_size is None
        )
        validate_grouped_mlp_dims(
            fc1,
            activation,
            fc2,
            allow_gate_then_up=self._gate_then_up and _cudnn_frontend_supports_gate_then_up("bf16"),
        )
        self._glu_layout_kwargs = {"glu_layout": "gate_then_up"} if self._gate_then_up else {}
        if not self.supports_activation(fc1, activation, fc2):
            raise ValueError(
                f"{self.__class__.__name__} does not support this activation or bias configuration."
            )

    @classmethod
    def supports_activation(cls, fc1, activation, fc2) -> bool:
        """Whether this backend can implement the activation and bias configuration."""
        raise NotImplementedError

    @classmethod
    def activation_kernels_supported(cls) -> bool:
        """Whether the installed cuDNN frontend provides the activation kernels."""
        raise NotImplementedError

    def activation_options(self) -> dict[str, Any]:
        """Snapshot the numerical options for one forward/backward pair."""
        raise NotImplementedError

    def activation_forward(self, x, offsets, prob, weights, options, requires_grad, stream):
        """Return the saved pre-activation and the actual FC2 input."""
        raise NotImplementedError

    def activation_backward(self, dy, saved, offsets, prob, weights, options, recompute, stream):
        """Return dZ, dprob, optional recomputed FC2 input, and optional FC1 dbias."""
        raise NotImplementedError

    def _check_token_alignment(self, num_tokens: int) -> None:
        """The total token count must be 256-aligned; cuDNN checks each group's offsets."""
        if num_tokens % _BF16_M_ALIGNMENT != 0:
            raise ValueError(
                f"{self.__class__.__name__} requires the total token count to be a multiple "
                f"of {_BF16_M_ALIGNMENT}, but got {num_tokens}. Pad the routed tokens "
                "(e.g. with te.ops.FP8Padding) so every split honors the GroupedLinear "
                "split_alignment."
            )

    def fuser_forward(
        self,
        basic_op_ctxs: list[OperationContext],
        input_: torch.Tensor,
        *,
        basic_op_extra_inputs: list[tuple[torch.Tensor, ...]],
        prev_op_grad_output_quantizer,
        next_op_input_quantizer,
        basic_op_kwargs: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, Sequence[Sequence[torch.Tensor]]]:
        fc1_op, activation_op, fc2_op = self.basic_ops
        fc1_ctx, _activation_ctx, fc2_ctx = basic_op_ctxs

        # Caller-provided buffers: FC2 forward output and FC1 backward grad-input.
        if OUTPUT_BUFFER_KEY in basic_op_kwargs[0]:
            raise ValueError(
                f"'{OUTPUT_BUFFER_KEY}' buffer can only be provided to FC2 (the last op) of "
                "the fused grouped MLP, not FC1."
            )
        if GRAD_INPUT_BUFFER_KEY in basic_op_kwargs[-1]:
            raise ValueError(
                f"'{GRAD_INPUT_BUFFER_KEY}' buffer can only be provided to FC1 (the first op) of "
                "the fused grouped MLP, not FC2."
            )
        output_buffer = basic_op_kwargs[-1].get(OUTPUT_BUFFER_KEY)
        fc1_ctx.dgrad_out = basic_op_kwargs[0].get(GRAD_INPUT_BUFFER_KEY)

        fc1_weight_shape = (fc1_op.out_features, fc1_op.in_features)
        fc2_weight_shape = (fc2_op.out_features, fc2_op.in_features)
        if isinstance(input_, GroupedTensor):
            raise RuntimeError(
                "The BF16 fused grouped MLP does not accept a pre-quantized GroupedTensor "
                "input; that layout only arises on the block-scaled path."
            )
        # The kernels take 2-D (tokens, features) operands and 1-D per-token scales.
        if input_.dim() != 2 or input_.size(1) != fc1_weight_shape[1]:
            raise ValueError(
                f"{self.__class__.__name__} expects a 2-D (tokens, {fc1_weight_shape[1]}) input,"
                f" but got shape {tuple(input_.size())}. Flatten the leading dimensions."
            )
        scale_inputs = [("activation scales", basic_op_extra_inputs[1][0])]
        if fc2_op._scale_bias:
            scale_inputs.append(("FC2 bias scales", basic_op_extra_inputs[2][1]))
        for name, scale_input in scale_inputs:
            if scale_input.dim() != 1:
                raise ValueError(
                    f"{self.__class__.__name__} expects 1-D (tokens,) {name}, but got shape"
                    f" {tuple(scale_input.size())}. Flatten them."
                )
        in_shape = list(input_.size())
        total_tokens = in_shape[0]

        num_groups = fc1_op.num_groups
        fc1_weight_param = fc1_op.weight if fc1_op.single_grouped_weight else fc1_op.weight0
        device = fc1_weight_param.device
        if torch.is_autocast_enabled():
            dtype = torch.get_autocast_dtype("cuda")
        else:
            dtype = fc1_weight_param.dtype
        if dtype != torch.bfloat16:
            if torch.is_autocast_enabled():
                raise RuntimeError(
                    f"{self.__class__.__name__} computes in BF16, but this forward runs under"
                    f" a {dtype} autocast. The fused op was selected under BF16 autocast or"
                    " with autocast disabled, and fusion is not re-selected when the autocast"
                    " dtype changes;"
                    " keep the autocast dtype of this module consistent across steps."
                )
            raise RuntimeError(f"{self.__class__.__name__} requires BF16 compute, but got {dtype}.")
        self._check_token_alignment(total_tokens)

        requires_grad = any(ctx.requires_grad for ctx in basic_op_ctxs)
        input_requires_grad = requires_grad
        fc2_weight_param = fc2_op.weight if fc2_op.single_grouped_weight else fc2_op.weight0
        fc1_weight_requires_grad = requires_grad and fc1_weight_param.requires_grad
        fc2_weight_requires_grad = requires_grad and fc2_weight_param.requires_grad
        activation_options = self.activation_options()
        recompute_activation = (
            self.supports_activation_recompute and activation_op.activation_recompute_in_mlp
        )

        # cuDNN padded offsets (int32) and dbias offsets (int64, leading zero).
        fc1_split_sizes = basic_op_extra_inputs[0][0]
        fc2_split_sizes = basic_op_extra_inputs[2][0]
        if (
            fc1_split_sizes.size() != fc2_split_sizes.size()
            or fc1_split_sizes.data_ptr() != fc2_split_sizes.data_ptr()
        ):
            raise RuntimeError(
                f"{self.__class__.__name__} got different split points for FC1 and FC2."
            )
        split_sizes = fc1_split_sizes
        if int(split_sizes.numel()) != num_groups:
            raise ValueError(f"Expected {num_groups} splits, but got {int(split_sizes.numel())}.")
        split_sizes, (split_points, base_split_offsets) = tex.splits_to_offsets_multi(
            split_sizes,
            device,
            strides=[1, 1],
            include_leading_zero=[False, True],
            dtypes=[torch.int32, torch.int64],
            bulk_allocate=True,
            split_alignment=_BF16_M_ALIGNMENT,
        )

        # Routing probability as float32 (M,), saved for the dGLU.
        scales = basic_op_extra_inputs[1][0]
        unit_activation_scale = bool(
            getattr(activation_op, "_grouped_mlp_unit_activation_scale", False)
        )
        if unit_activation_scale and num_groups != 1:
            unit_activation_scale = False
        if unit_activation_scale:
            prob_tensor = _bf16_ones_prob(total_tokens, device)
        else:
            prob_tensor = _bf16_aligned_contiguous(
                scales.detach().reshape(total_tokens).to(dtype=torch.float32)
            )

        alpha_tensor = get_cached_ones_tensor(num_groups, torch.float32, device)
        current_stream = torch.cuda.current_stream(device.index).cuda_stream
        fc1_x = _bf16_aligned_contiguous(maybe_dequantize(input_, dtype))
        fc1_weights = _bf16_materialize_distributed(fc1_op, for_backward=False)

        # An empty batch (e.g. an expert-parallel rank that received no tokens) skips the
        # kernels, whose canonical layouts reject M = 0. Distributed weights are still
        # gathered, so the collectives stay in step with the other ranks.
        empty_batch = total_tokens == 0

        # FC1 GEMM + activation. Backward reloads the saved BF16 pre-activation.
        if empty_batch:
            activation_in = fc1_x.new_empty((0, fc1_weight_shape[0])) if requires_grad else None
            fc2_in = fc1_x.new_empty((0, fc2_weight_shape[1]))
        else:
            activation_in, fc2_in = self.activation_forward(
                fc1_x,
                split_points,
                prob_tensor,
                fc1_weights,
                activation_options,
                requires_grad,
                current_stream,
            )
            if requires_grad and activation_in is None:
                raise RuntimeError(
                    "The BF16 activation kernel did not return the pre-activation tensor."
                )

        # FC2 GEMM. A distributed FC2 is gathered after the FC1 launch, as in the
        # block-scaled op.
        fc2_weights = _bf16_materialize_distributed(fc2_op, for_backward=False)
        fc2_out = validate_or_alloc_output(
            output_buffer, in_shape[:-1] + [fc2_weight_shape[0]], dtype, device
        )
        # The kernel adds prob * bias, so FC2's scales as prob implement scale_bias.
        if fc2_op._scale_bias:
            fc2_prob = _bf16_aligned_contiguous(
                basic_op_extra_inputs[2][1].detach().reshape(total_tokens).float()
            )
        else:
            fc2_prob = _bf16_ones_prob(total_tokens, device)
        if not empty_batch:
            self.grouped_gemm_kernel()(
                a_tensor=fc2_in,
                padded_offsets=split_points,
                alpha_tensor=alpha_tensor,
                bias_tensor=_pack_grouped_linear_bias_for_cudnn(fc2_op),
                prob_tensor=fc2_prob,
                acc_dtype=torch.float32,
                c_dtype=dtype,
                d_dtype=dtype,
                d_tensor=fc2_out,
                cd_major="n",
                generate_c=False,
                use_dynamic_sched=True,
                current_stream=current_stream,
                **_bf16_fprop_weight_kwargs(fc2_op, num_groups, device, fc2_weights),
            )

        if requires_grad:
            saved_fc1_x = fc1_x if fc1_weight_requires_grad else None
            saved_fc2_x = fc2_in if fc2_weight_requires_grad and not recompute_activation else None
            if is_cpu_offload_enabled():
                offload_tensors = [
                    t for t in (saved_fc1_x, activation_in, saved_fc2_x) if t is not None
                ]
                start_offload(*offload_tensors)
                mark_activation_offload(*offload_tensors)

            fc1_ctx.save_for_backward(
                split_sizes,
                split_points,
                base_split_offsets,
                saved_fc1_x,
                activation_in,
                None if unit_activation_scale else prob_tensor,
                saved_fc2_x,
                fc2_prob if fc2_op._scale_bias else None,
            )
            fc1_ctx.dtype = dtype
            fc1_ctx.input_requires_grad = input_requires_grad
            fc1_ctx.weight_requires_grad = fc1_weight_requires_grad
            fc1_ctx.scales_dtype = scales.dtype
            fc1_ctx.unit_activation_scale = unit_activation_scale
            fc1_ctx.activation_options = activation_options
            fc1_ctx.recompute_activation = recompute_activation
            fc2_ctx.dtype = dtype
            fc2_ctx.input_requires_grad = input_requires_grad
            fc2_ctx.weight_requires_grad = fc2_weight_requires_grad

        return fc2_out, [(), (), ()]

    def fuser_backward(
        self,
        basic_op_ctxs: list[OperationContext],
        grad_output: torch.Tensor,
        **_unused,
    ) -> tuple[
        torch.Tensor,
        list[tuple[Optional[torch.Tensor], ...]],
        list[tuple[()]],
    ]:
        fc1_op, _activation_op, fc2_op = self.basic_ops
        fc1_ctx, _activation_ctx, fc2_ctx = basic_op_ctxs

        fc1_weight_shape = (fc1_op.out_features, fc1_op.in_features)
        fc2_weight_shape = (fc2_op.out_features, fc2_op.in_features)
        if isinstance(grad_output, GroupedTensor):
            raise RuntimeError(
                "The BF16 fused grouped MLP does not accept a pre-quantized GroupedTensor "
                "grad output."
            )
        grad_output = grad_output.reshape(-1, fc2_weight_shape[0])
        out_shape = list(grad_output.size())
        total_tokens = out_shape[0]
        num_groups = fc1_op.num_groups
        fc1_weight_param = fc1_op.weight if fc1_op.single_grouped_weight else fc1_op.weight0
        device = fc1_weight_param.device
        dtype = fc1_ctx.dtype

        (
            split_sizes,
            split_points,
            base_split_offsets,
            saved_fc1_x,
            activation_in,
            saved_prob,
            saved_fc2_x,
            saved_fc2_scales,
        ) = fc1_ctx.saved_tensors

        if int(split_sizes.numel()) != num_groups:
            raise ValueError(f"Expected {num_groups} splits, but got {int(split_sizes.numel())}.")

        current_stream = torch.cuda.current_stream(device.index).cuda_stream
        alpha_tensor = get_cached_ones_tensor(num_groups, torch.float32, device)
        fc2_dy = _bf16_aligned_contiguous(maybe_dequantize(grad_output, dtype))

        # An empty batch skips the kernels but still gathers distributed weights and runs
        # the shared wgrad code, so collectives and gradient finalization stay in step.
        empty_batch = total_tokens == 0

        # GLU dprob and FC2 scale_bias dscales use atomics; unary dprob has a
        # deterministic reduction. An empty batch launches neither.
        unit_activation_scale = bool(getattr(fc1_ctx, "unit_activation_scale", False))
        if (
            not empty_batch
            and (not unit_activation_scale or fc2_op._scale_bias)
            and _deterministic_algorithms_required()
            and not self.grouped_gemm_dactivation_is_deterministic()
        ):
            raise RuntimeError(
                f"{_DETERMINISM_REQUESTED}, but the BF16 fused grouped MLP accumulates the"
                " scale gradients (dprob, and dscales with FC2 scale_bias) with"
                " nondeterministic atomics."
            )

        # FC2 dbias. With scale_bias it is scale-weighted, and the scales get
        # dscales[t] = dY[t] . bias[group(t)].
        fc2_bias_grads: Optional[list[Optional[torch.Tensor]]] = None
        fc2_bias_grad_packed: Optional[torch.Tensor] = None
        fc2_grad_scales: Optional[torch.Tensor] = None
        if fc2_op.has_bias:
            if empty_batch:
                fc2_dbias_packed = fc2_dy.new_zeros((num_groups, fc2_weight_shape[0]))
                if fc2_op._scale_bias:
                    fc2_grad_scales = fc2_dy.new_zeros((0,), dtype=torch.float32)
            elif fc2_op._scale_bias:
                fc2_dbias_packed, fc2_grad_scales = compute_grouped_dbias_dscales(
                    fc2_dy,
                    saved_fc2_scales,
                    fc2_op._get_packed_bias_tensor(dtype),
                    offsets=base_split_offsets,
                )
            else:
                fc2_dbias_packed = compute_grouped_dbias(fc2_dy, base_split_offsets, num_groups)
            fc2_dbias_packed = fc2_dbias_packed.to(dtype=dtype)
            if fc2_op.single_grouped_bias:
                fc2_bias_grad_packed = fc2_dbias_packed
            else:
                fc2_bias_grads = [fc2_dbias_packed[idx] for idx in range(num_groups)]

        # FC2 dgrad + activation backward, including the router probability gradient.
        fc2_weights = _bf16_materialize_distributed(fc2_op, for_backward=True)
        if empty_batch:
            fc1_dy = fc2_dy.new_empty((0, fc1_weight_shape[0]))
            if fc1_ctx.recompute_activation and fc2_ctx.weight_requires_grad:
                saved_fc2_x = fc2_dy.new_empty((0, fc2_weight_shape[1]))
            grad_scales = None
            if not unit_activation_scale:
                grad_scales = fc2_dy.new_empty((0,), dtype=fc1_ctx.scales_dtype)
            fc1_dbias = (
                fc2_dy.new_zeros((num_groups, fc1_weight_shape[0])) if fc1_op.has_bias else None
            )
        else:
            if unit_activation_scale:
                prob_tensor = _bf16_ones_prob(total_tokens, device)
            else:
                prob_tensor = saved_prob
            fc2_dgrad_kernel_out = self.activation_backward(
                fc2_dy,
                activation_in,
                split_points,
                prob_tensor,
                fc2_weights,
                fc1_ctx.activation_options,
                fc1_ctx.recompute_activation and fc2_ctx.weight_requires_grad,
                current_stream,
            )
            fc1_dy = fc2_dgrad_kernel_out["d_row_tensor"]
            if fc1_ctx.recompute_activation and fc2_ctx.weight_requires_grad:
                saved_fc2_x = fc2_dgrad_kernel_out["d_srelu_tensor"]
            grad_scales = None
            if not unit_activation_scale:
                grad_scales = fc2_dgrad_kernel_out["dprob_tensor"]
                if grad_scales is not None:
                    grad_scales = grad_scales.to(dtype=fc1_ctx.scales_dtype)
            fc1_dbias = None
            if fc1_op.has_bias and fc2_dgrad_kernel_out["dbias_tensor"] is not None:
                fc1_dbias = fc2_dgrad_kernel_out["dbias_tensor"].squeeze(-1).to(dtype=dtype)

        fc1_bias_grads: Optional[list[Optional[torch.Tensor]]] = None
        fc1_bias_grad_packed: Optional[torch.Tensor] = None
        if fc1_dbias is not None:
            if fc1_op.single_grouped_bias:
                fc1_bias_grad_packed = fc1_dbias
            else:
                fc1_bias_grads = [fc1_dbias[idx] for idx in range(num_groups)]

        wgrad_kernel_fn = self.grouped_gemm_wgrad_kernel()
        wgrad_offsets = (
            split_points
            if split_points.dtype == torch.int32
            else split_points.to(dtype=torch.int32)
        )

        # FC2 wgrad.
        fc2_grad_params = _compute_grad_params(
            fc_op=fc2_op,
            ctx=fc2_ctx,
            num_groups=num_groups,
            weight_shape=fc2_weight_shape,
            grouped_x=saved_fc2_x,
            grouped_dy=fc2_dy,
            dtype=dtype,
            device=device,
            bias_grads=fc2_bias_grads,
            bias_grad_packed=fc2_bias_grad_packed,
            label="FC2",
            cudnn_wgrad_kernel_fn=wgrad_kernel_fn,
            use_nvfp4=False,
            data_dtype=torch.bfloat16,
            scale_view_dtype=None,
            sf_vec_size=None,
            offsets=wgrad_offsets,
            use_dense_single_group=False,
            wgrad_gemm_fn_factory=_bf16_wgrad_fn_factory(
                weight_shape=fc2_weight_shape,
                offsets=wgrad_offsets,
                wgrad_kernel_fn=wgrad_kernel_fn,
                single_grouped_weight=fc2_op.single_grouped_weight,
                num_groups=num_groups,
            ),
        )

        # FC1 dgrad.
        grad_input = None
        grad_input_buffer = getattr(fc1_ctx, "dgrad_out", None)
        if fc1_ctx.input_requires_grad:
            in_shape = out_shape[:-1] + [fc1_weight_shape[1]]
            grad_input = validate_or_alloc_output(grad_input_buffer, in_shape, dtype, device)
            fc1_weights = _bf16_materialize_distributed(fc1_op, for_backward=True)
            if not empty_batch:
                self.grouped_gemm_kernel()(
                    a_tensor=fc1_dy,
                    padded_offsets=split_points,
                    alpha_tensor=alpha_tensor,
                    prob_tensor=_bf16_ones_prob(total_tokens, device),
                    acc_dtype=torch.float32,
                    c_dtype=dtype,
                    d_dtype=dtype,
                    d_tensor=grad_input,
                    cd_major="n",
                    generate_c=False,
                    use_dynamic_sched=True,
                    current_stream=current_stream,
                    **_bf16_dgrad_weight_kwargs(fc1_op, num_groups, device, fc1_weights),
                )

        # FC1 wgrad.
        fc1_grad_params = _compute_grad_params(
            fc_op=fc1_op,
            ctx=fc1_ctx,
            num_groups=num_groups,
            weight_shape=fc1_weight_shape,
            grouped_x=saved_fc1_x,
            grouped_dy=fc1_dy,
            dtype=dtype,
            device=device,
            bias_grads=fc1_bias_grads,
            bias_grad_packed=fc1_bias_grad_packed,
            label="FC1",
            cudnn_wgrad_kernel_fn=wgrad_kernel_fn,
            use_nvfp4=False,
            data_dtype=torch.bfloat16,
            scale_view_dtype=None,
            sf_vec_size=None,
            offsets=wgrad_offsets,
            use_dense_single_group=False,
            wgrad_gemm_fn_factory=_bf16_wgrad_fn_factory(
                weight_shape=fc1_weight_shape,
                offsets=wgrad_offsets,
                wgrad_kernel_fn=wgrad_kernel_fn,
                single_grouped_weight=fc1_op.single_grouped_weight,
                num_groups=num_groups,
            ),
        )

        # Free saved activations unless a delayed wgrad still needs them.
        for fc_op, ctx, saved in (
            (fc1_op, fc1_ctx, saved_fc1_x),
            (fc2_op, fc2_ctx, saved_fc2_x),
        ):
            if saved is None:
                continue
            if (
                ctx.weight_requires_grad
                and fc_op.wgrad_store is not None
                and fc_op.wgrad_store.delay_wgrad_compute()
            ):
                continue
            clear_tensor_data(saved)

        if unit_activation_scale:
            activation_grad_extra = (None,)
        else:
            activation_grad_extra = (grad_scales,) if grad_scales is not None else ()
        # Autograd sums FC2's dscales with dprob when both use the same probs tensor.
        fc2_grad_extra = (None, fc2_grad_scales) if fc2_op._scale_bias else (None,)
        return (
            grad_input,
            [fc1_grad_params, (), fc2_grad_params],
            [(None,), activation_grad_extra, fc2_grad_extra],
        )


class GroupedMLP_CuTeGEMMGLUBf16(_GroupedMLPBf16Base):
    """BF16 GroupedLinear + GLU activation + GroupedLinear as one fused op."""

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_activation_kernel(cls) -> Callable:
        """Fused BF16 grouped GEMM + GLU activation."""
        from cudnn import grouped_gemm_glu_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_glu_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_dactivation_kernel(cls) -> Callable:
        """Fused BF16 grouped GEMM + GLU backward."""
        from cudnn import grouped_gemm_dglu_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_dglu_wrapper_sm100

    @classmethod
    def supports_activation(cls, fc1, activation, fc2) -> bool:
        return _bf16_glu_act_funcs(activation) is not None

    @classmethod
    def activation_kernels_supported(cls) -> bool:
        kernels = (cls.grouped_gemm_activation_kernel(), cls.grouped_gemm_dactivation_kernel())
        if get_device_compute_capability() == (10, 7) and not all(
            _cudnn_kernel_supports_gate_then_up(kernel, "bf16") for kernel in kernels
        ):
            return False
        return all(getattr(k, "supports_bf16_canonical_layouts", False) for k in kernels)

    @classmethod
    def grouped_gemm_dactivation_is_deterministic(cls) -> bool:
        """The BF16 dGLU reduces dprob with atomics."""
        return False

    def activation_options(self) -> dict[str, Any]:
        act_func, dact_func, linear_offset = _bf16_glu_act_funcs(self.basic_ops[1])
        return {"act_func": act_func, "dact_func": dact_func, "linear_offset": linear_offset}

    def activation_forward(self, x, offsets, prob, weights, options, requires_grad, stream):
        fc1, _, _ = self.basic_ops
        out = self.grouped_gemm_activation_kernel()(
            a_tensor=x,
            sfa_tensor=None,
            padded_offsets=offsets,
            alpha_tensor=get_cached_ones_tensor(fc1.num_groups, torch.float32, x.device),
            bias_tensor=_pack_grouped_linear_bias_for_cudnn(fc1),
            prob_tensor=prob,
            acc_dtype=torch.float32,
            c_dtype=x.dtype,
            d_dtype=x.dtype,
            cd_major="n",
            act_func=options["act_func"],
            linear_offset=options["linear_offset"],
            generate_c=requires_grad,
            use_dynamic_sched=True,
            current_stream=stream,
            **_bf16_fprop_weight_kwargs(fc1, fc1.num_groups, x.device, weights),
            **self._glu_layout_kwargs,
        )
        return out["c_tensor"] if requires_grad else None, out["d_tensor"]

    def activation_backward(self, dy, saved, offsets, prob, weights, options, recompute, stream):
        fc1, _, fc2 = self.basic_ops
        alpha = get_cached_ones_tensor(fc2.num_groups, torch.float32, dy.device)
        return self.grouped_gemm_dactivation_kernel()(
            a_tensor=dy,
            c_tensor=saved,
            sfa_tensor=None,
            padded_offsets=offsets,
            alpha_tensor=alpha,
            beta_tensor=alpha,
            prob_tensor=prob,
            dprob_tensor=torch.zeros(dy.size(0), dtype=torch.float32, device=dy.device),
            generate_dbias=fc1.has_bias,
            acc_dtype=torch.float32,
            d_dtype=dy.dtype,
            cd_major="n",
            act_func=options["dact_func"],
            linear_offset=options["linear_offset"],
            use_dynamic_sched=True,
            current_stream=stream,
            **_bf16_dgrad_weight_kwargs(fc2, fc2.num_groups, dy.device, weights),
            **self._glu_layout_kwargs,
        )


class GroupedMLP_CuTeGEMMUnaryBf16(_GroupedMLPBf16Base):
    """BF16 grouped MLP with weighted squared ReLU, optionally tanh-clamped."""

    supports_activation_recompute = True

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_activation_kernel(cls) -> Callable:
        """Fused BF16 grouped GEMM + sReLU forward."""
        from cudnn import grouped_gemm_srelu_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_srelu_wrapper_sm100

    @classmethod
    @functools.lru_cache(maxsize=None)
    def grouped_gemm_dactivation_kernel(cls) -> Callable:
        """Fused BF16 grouped GEMM + sReLU backward."""
        from cudnn import grouped_gemm_dsrelu_wrapper_sm100  # pylint: disable=no-name-in-module

        return grouped_gemm_dsrelu_wrapper_sm100

    @classmethod
    def supports_activation(cls, fc1, activation, fc2) -> bool:
        return (
            isinstance(activation, (ScaledSReLU, ScaledTanhSReLU))
            and not fc1.has_bias
            and not fc2.has_bias
        )

    @classmethod
    def activation_kernels_supported(cls) -> bool:
        if get_device_compute_capability() not in ((10, 0), (10, 3)):
            return False
        # Ask cuDNN Frontend which CuTe DSL is loaded: package metadata can name a stale public
        # wheel while an internal DSL distribution provides the ``cutlass`` actually imported.
        try:
            from cudnn.frost.buffers import cutedsl_requirement_error
        except ImportError:
            cutedsl_requirement_error = None
        if cutedsl_requirement_error is not None:
            if cutedsl_requirement_error("BF16 grouped sReLU", floor=(4, 8, 0)) is not None:
                return False
        else:
            try:
                if PkgVersion(get_pkg_version("nvidia-cutlass-dsl")) < PkgVersion("4.8.0"):
                    return False
            except PackageNotFoundError:
                return False
        # These appended options identify the BF16-capable sReLU facades. They use
        # kernel-facing layouts rather than the canonical-layout marker on GLU.
        try:
            forward = inspect.signature(cls.grouped_gemm_activation_kernel()).parameters
            backward = inspect.signature(cls.grouped_gemm_dactivation_kernel()).parameters
        except (TypeError, ValueError):
            return False
        return {"act_input", "tanh_mode"} <= forward.keys() and {
            "tanh_mode",
            "generate_d_srelu",
            "deterministic",
        } <= backward.keys()

    @classmethod
    def grouped_gemm_dactivation_is_deterministic(cls) -> bool:
        """BF16 dSReLU offers a fixed-order dprob reduction."""
        return True

    @classmethod
    @functools.lru_cache(maxsize=None)
    def activation_kernel_skips_preactivation(cls) -> bool:
        """Whether the sReLU forward can omit its pre-activation output (``generate_c``)."""
        try:
            return (
                "generate_c" in inspect.signature(cls.grouped_gemm_activation_kernel()).parameters
            )
        except (TypeError, ValueError):
            return False

    def activation_options(self) -> dict[str, Any]:
        activation = self.basic_ops[1]
        return {
            "act_input": activation.bf16_act_input,
            "tanh_mode": activation.bf16_tanh_mode,
            "tanh_clamp_scale": getattr(activation, "tanh_clamp_scale", None),
        }

    def activation_forward(self, x, offsets, prob, weights, options, requires_grad, stream):
        fc1, _, _ = self.basic_ops
        weight_kwargs = _bf16_fprop_weight_kwargs(fc1, fc1.num_groups, x.device, weights)
        if "b_tensor" in weight_kwargs:
            # (experts, N, K) -> (N, K, experts), without copying the weights.
            weight_kwargs["b_tensor"] = weight_kwargs["b_tensor"].permute(1, 2, 0)
        # Without autograd (e.g. the no-grad pass of a recomputed MLP) nothing reads the pre-activation,
        # so the kernel need not store it.
        skip_c = not requires_grad and self.activation_kernel_skips_preactivation()
        out = self.grouped_gemm_activation_kernel()(
            a_tensor=x.unsqueeze(-1),
            padded_offsets=offsets,
            prob_tensor=prob.view(-1, 1, 1),
            use_dynamic_sched=True,
            current_stream=stream,
            **options,
            **weight_kwargs,
            **({"generate_c": False} if skip_c else {}),
        )
        saved = out["c_tensor"].squeeze(-1) if requires_grad else None
        return saved, out["d_tensor"].squeeze(-1)

    def activation_backward(self, dy, saved, offsets, prob, weights, options, recompute, stream):
        _, _, fc2 = self.basic_ops
        weight_kwargs = _bf16_dgrad_weight_kwargs(fc2, fc2.num_groups, dy.device, weights)
        if "b_tensor" in weight_kwargs:
            # (experts, D, N) -> (N, D, experts); N-major reads the original FC2 weight.
            weight_kwargs["b_tensor"] = weight_kwargs["b_tensor"].permute(2, 1, 0)
        out = self.grouped_gemm_dactivation_kernel()(
            a_tensor=dy.unsqueeze(-1),
            c_tensor=saved.unsqueeze(-1),
            padded_offsets=offsets,
            prob_tensor=prob.view(-1, 1, 1),
            generate_d_srelu=recompute,
            tanh_clamp_scale=options["tanh_clamp_scale"],
            tanh_mode=options["tanh_mode"],
            deterministic=_deterministic_algorithms_required(),
            use_dynamic_sched=True,
            current_stream=stream,
            **weight_kwargs,
        )
        return {
            "d_row_tensor": out["d_row_tensor"].squeeze(-1),
            "dprob_tensor": out["dprob_tensor"].view(-1),
            "d_srelu_tensor": out["d_srelu_tensor"].squeeze(-1) if recompute else None,
            "dbias_tensor": None,
        }


def fuse_bf16_ops(
    ops: list[FusibleOperation],
    *,
    recipe: Optional[Recipe] = None,
    **_unused,
) -> list[FusibleOperation]:
    """Apply joint BF16 GroupedLinear + scaled activation + GroupedLinear fusion."""

    # Keep capability probes out of tracing for unrelated operation sequences.
    if recipe is not None:
        return ops
    if not any(
        isinstance(fc1, GroupedLinear)
        and (
            is_glu_activation(activation) or isinstance(activation, (ScaledSReLU, ScaledTanhSReLU))
        )
        and isinstance(fc2, GroupedLinear)
        for fc1, activation, fc2 in zip(ops, ops[1:], ops[2:])
    ):
        return ops

    for fused_op_cls in (GroupedMLP_CuTeGEMMGLUBf16, GroupedMLP_CuTeGEMMUnaryBf16):
        ops = fuse_bf16_grouped_mlp_ops(ops, recipe=recipe, fused_op_cls=fused_op_cls)
    return ops


register_forward_backward_fusion(fuse_glu_ops, prepend=True)
register_forward_backward_fusion(fuse_unary_activation_ops, prepend=True)
register_forward_backward_fusion(fuse_bf16_ops, prepend=True)
