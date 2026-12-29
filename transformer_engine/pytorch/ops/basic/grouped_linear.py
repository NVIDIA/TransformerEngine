# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fusible operation for grouped linear layer."""

from __future__ import annotations
from collections.abc import Callable, Iterable, Sequence
import contextlib
import functools
import math
import os
from typing import Any, Optional
import warnings

import torch

import transformer_engine_torch as tex
from transformer_engine.common.recipe import Recipe, Format as RecipeFormat
from ...constants import DType, TE_DType
from ...cpp_extensions import general_grouped_gemm, general_grouped_gemm_for_grouped_tensor
from ...distributed import CudaRNGStatesTracker
from ...module._common import WeightGradStore
from ...module.base import can_fuse_weight_swizzle
from ...module._split_quantization import _split_quantize
from ...cpu_offload import (
    is_cpu_offload_enabled,
    mark_activation_offload,
    mark_not_offload,
    start_offload,
)
from ...quantization import FP8GlobalStateManager, QuantizerRole
from ...quantized_tensor import QuantizedTensorStorage
from ...tensor import (
    Float8BlockQuantizer,
    MXFP8Quantizer,
    MXFP8Tensor,
    NVFP4Quantizer,
    Quantizer,
)
from ...tensor.utils import make_grouped_tensor_optimized_for_gemm, make_tensors_optimized_for_gemm
from ...utils import (
    canonicalize_device,
    canonicalize_dtype,
    clear_tensor_data,
    devices_match,
    get_device_compute_capability,
    round_up_to_nearest_multiple,
    warn_if_single_grouped_parameters,
)
from .._common import (
    get_accumulate_flag_in_param,
    get_main_grad_buffers_for_group,
    mark_wgrads_accumulated,
    is_quantized_tensor,
    maybe_autocast_dtype,
    maybe_dequantize,
    validate_or_alloc_output,
    view_main_grad_as_grouped_buffer,
)
from ..op import BasicOperation, OperationContext
from .._weight_cache import WeightCache
from ...distributed_weight import (
    finalize_weight_grads,
    is_distributed_weight,
    materialize_weight_for_backward,
    materialize_weight_for_forward,
    weight_grad_dtype,
)
from ...tensor import GroupedTensor, GroupedTensorStorage
from ...triton.grouped_dbias_dscales import (
    compute_grouped_dbias,
    compute_grouped_dbias_dscales,
)

# Keys for passing caller-provided output and grad-input buffers to a grouped
# linear (or fused grouped MLP) through Sequential's ``op_kwargs``.
OUTPUT_BUFFER_KEY = "output"
GRAD_INPUT_BUFFER_KEY = "grad_input"


def _default_split_alignment(
    recipe: Optional[Recipe], device: Optional[torch.device] = None
) -> int:
    """Choose the split-size alignment required by grouped quantization and GEMM."""
    if recipe is not None:
        if recipe.mxfp8() or recipe.nvfp4() or recipe.float8_block_scaling():
            return 128
        if recipe.float8_current_scaling():
            if device is None:
                device = torch.device("cuda", torch.cuda.current_device())
            if (9, 0) <= get_device_compute_capability(device) < (10, 0):
                # Hopper uses transposed FP8 columnwise data for wgrad, making each
                # split the cuBLASLt leading dimension (16-byte alignment required).
                return 16
    return 1


def is_op_fuser_grouped_tensor_path_supported(
    recipe: Optional[Recipe],
    dtype: torch.dtype,
    split_alignment: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> bool:
    """Whether the op-fuser grouped-tensor path supports this recipe and dtype.

    * The graph-safe path dispatches to ``general_grouped_gemm_for_grouped_tensor``,
      which is backed by ``nvte_grouped_gemm_with_discrete_inputA`` in the common
      library.
    * MXFP8 and NVFP4 are supported on Blackwell GPUs with Compute Capability
      (CC) 10.x and 11.0 when split alignment is divisible by 128. NVFP4
      with per-tensor activations requires RHT because graph-safe grouped
      quantization currently requires it. Row-scaled NVFP4 activations do not
      require RHT. Row-scaled NVFP4 requires cuBLASLt 13.4+, and row-scaled
      activations do not support 4over6.
    * FP8 per-tensor current scaling uses grouped current-scaling quantization
      through ``tex.group_quantize`` and cuBLASLt grouped GEMM with per-batch
      scalar FP8 scaling. It is supported on Hopper and Blackwell, with
      cuBLASLt 13.5+ required on Hopper.
    * FP8 block scaling uses the grouped-tensor path wherever MXFP8 does
      (power-of-2 scales only) and on Hopper with cuBLASLt 13.6+, in both
      cases with split alignment divisible by 128. Otherwise it falls back to
      the split-quantize path for discrete parameters.
    * Custom recipes are unsupported because they may assign different
      quantizers to input, weight, and grad-output roles. This predicate
      currently supports only built-in recipes with known uniform layouts.
    * Other quantization recipes, including FP8 delayed scaling, fall back to
      split quantization because their grouped quantization kernels are missing.
    * Unquantized BF16/FP16 compute is supported on Hopper and Blackwell. FP32
      is excluded because cuBLASLt grouped GEMM does not support it.
    * Single grouped parameters have no split-quantize fallback, so callers
      must reject them when this function returns ``False``.

    If device is omitted, the current CUDA device is used.
    """
    # Recipe objects are not hashable. Resolve the device before the cached call so
    # support results from different GPUs cannot share a cache entry.
    device_index = device.index if device is not None else None
    if device_index is None:
        device_index = torch.cuda.current_device()
    if split_alignment is None:
        split_alignment = _default_split_alignment(recipe, torch.device("cuda", device_index))
    return _is_op_fuser_grouped_tensor_path_supported(
        type(recipe) if recipe is not None else None,
        getattr(recipe, "disable_rht", None),
        getattr(recipe, "row_scaled_activation", None),
        getattr(recipe, "row_scaled_weight", None),
        getattr(recipe, "fp8_format", None),
        getattr(recipe, "nvfp4_4over6", None),
        dtype,
        split_alignment,
        device_index,
    )


@functools.lru_cache
def _is_op_fuser_grouped_tensor_path_supported(
    recipe_type: Optional[type[Recipe]],
    disable_rht: Optional[bool],
    row_scaled_activation: Optional[bool],
    row_scaled_weight: Optional[bool],
    fp8_format: Optional[RecipeFormat],
    nvfp4_4over6: Optional[str],
    dtype: torch.dtype,
    split_alignment: int,
    device_index: int,
) -> bool:
    """Cache routing for a recipe snapshot, dtype, alignment, and CUDA device."""
    if dtype not in (torch.bfloat16, torch.float16):
        return False

    device_capability = get_device_compute_capability(torch.device("cuda", device_index))
    if not (9, 0) <= device_capability <= (11, 0):
        return False
    cublaslt_version = tex.get_cublasLt_version()
    if cublaslt_version < 130300:
        return False
    if device_capability < (10, 0) and cublaslt_version < 130400:
        return False

    if recipe_type is None:
        return True
    if recipe_type.custom():
        return False
    if recipe_type.float8_current_scaling():
        return device_capability >= (10, 0) or cublaslt_version >= 130500
    if recipe_type.float8_block_scaling():
        # Blackwell and newer emulate FP8 block scaling with MXFP8 grouped GEMM, so it is
        # supported wherever MXFP8 is. On Hopper, cuBLASLt 13.6 fixes grouped GEMM algo
        # selection for block-scaled FP8.
        return (
            device_capability >= (10, 0) or cublaslt_version >= 130600
        ) and split_alignment % 128 == 0
    if recipe_type.mxfp8():
        return device_capability >= (10, 0) and split_alignment % 128 == 0
    if recipe_type.nvfp4():
        if device_capability < (10, 0) or split_alignment % 128 != 0:
            return False
        if fp8_format != RecipeFormat.E4M3:
            return False
        if row_scaled_activation:
            return cublaslt_version >= 130400 and nvfp4_4over6 == "none"
        return not disable_rht and (not row_scaled_weight or cublaslt_version >= 130400)
    return False


class GroupedLinear(BasicOperation):
    r"""Apply multiple linear transformations: :math:``y_i = x_i W_i^T + b_i``

    This feature is experimental and subject to change.

    This is equivalent to splitting the input tensor along its first
    dimension, applying a separate ``torch.nn.Linear`` to each split,
    and concatenating along the first dimension.

    The grouped-tensor path is selected automatically where it is
    supported (see ``is_op_fuser_grouped_tensor_path_supported``). With
    MXFP8, NVFP4, or FP8 block scaling, it relies on every split size being a
    multiple of 128, as ``split_alignment`` declares.

    For MXFP8 or NVFP4 training, pass ``is_first_microbatch=True`` after each weight
    update and ``False`` on later microbatches to reuse the quantized weights
    or the GEMM scales of primary quantized weights. Omitting the flag disables
    caching. This also applies to fused grouped MLPs and MXFP8 EP overlap.

    Parameters
    ----------
    num_groups : int
        Number of linear transformations.
    in_features : int
        Inner dimension of input tensor.
    out_features : int
        Inner dimension of output tensor.
    bias : bool, default = ``True``
        Apply additive bias.
    device : torch.device, default = default CUDA device
        Tensor device.
    dtype : torch.dtype, default = default dtype
        Tensor datatype.
    rng_state_tracker_function : callable
        Function that returns ``CudaRNGStatesTracker``, which is used
        for model-parallel weight initialization.
    accumulate_into_main_grad : bool, default = ``False``
        Whether to directly accumulate weight gradients into the
        weight's ``main_grad`` attribute instead of relying on PyTorch
        autograd. The weight's ``main_grad`` must be set externally
        and there is no guarantee that `grad` will be set or be
        meaningful. This is primarily intended to integrate with
        Megatron-LM. This argument along with weight tensor having
        attribute ``overwrite_main_grad`` set to True will overwrite
        ``main_grad`` instead of accumulating.
    single_grouped_weight : bool, default = ``False``
        Store all expert weights as one ``GroupedTensor`` parameter ``weight``.
        EXPERIMENTAL and subject to change. Requires the native grouped-tensor path
        for the current device, dtype, and quantization recipe.
    delay_wgrad_compute : bool, default = ``False``
        Whether to delay weight gradient computation
    single_grouped_bias : bool, default = ``False``
        If ``True`` (and ``bias=True``), store all expert biases as one ``GroupedTensor``
        parameter named ``bias`` instead of ``bias0``..``bias{N-1}``.
        EXPERIMENTAL and subject to change. Requires the native grouped-tensor path
        for the current device, dtype, and quantization recipe.
    scale_bias : bool, default = ``False``
        If ``True`` (and ``bias=True``), expects a probability tensor as an
        additional extra input and adds ``bias * scales`` instead of ``bias``
        in the forward pass. The scale tensor has shape
        ``(total_tokens,)`` and is split according to the split sizes.
    split_alignment : int or None, default = ``None``
        Expected alignment for input split sizes. If omitted, the alignment
        is 128 for MXFP8, NVFP4, and FP8 block scaling, 16 for FP8 current
        scaling on Hopper, and 1 otherwise.
    """

    # Operation expects input split sizes (and optionally scales tensor)
    num_extra_inputs: int = 1

    def __init__(
        self,
        num_groups: int,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        rng_state_tracker_function: Optional[Callable[[], CudaRNGStatesTracker]] = None,
        accumulate_into_main_grad: bool = False,
        single_grouped_weight: bool = False,
        single_grouped_bias: bool = False,
        delay_wgrad_compute: bool = False,
        scale_bias: bool = False,
        split_alignment: Optional[int] = None,
    ) -> None:
        # Decide before BasicOperation.__init__ sizes _extra_input_channels.
        self._scale_bias: bool = scale_bias and bias
        if self._scale_bias:
            self.num_extra_inputs = 2
        super().__init__()

        self._weight_cache = WeightCache()
        self.wgrad_store = WeightGradStore(delay_wgrad_compute)
        self.wgrad_accumulation_and_reduce_hooks: list = []

        # Weight tensor dimensions
        self.num_groups: int = num_groups
        self.in_features: int = in_features
        self.out_features: int = out_features
        warn_if_single_grouped_parameters(single_grouped_weight, single_grouped_bias)
        self.single_grouped_weight: bool = single_grouped_weight
        self.single_grouped_bias: bool = single_grouped_bias
        self.use_bias: bool = bias
        if split_alignment is not None:
            if not isinstance(split_alignment, int) or isinstance(split_alignment, bool):
                raise TypeError(
                    f"split_alignment must be an int (got {type(split_alignment).__name__})"
                )
            if split_alignment <= 0:
                raise ValueError(f"split_alignment must be positive (got {split_alignment})")
        if int(os.environ.get("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "0")) > 0:
            warnings.warn(
                "NVTE_CUTEDSL_FUSED_GROUPED_MLP is deprecated; pass "
                "split_alignment=256 to GroupedLinear instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            split_alignment = 256
        self.split_alignment: Optional[int] = split_alignment
        if self.num_groups <= 0:
            raise ValueError(f"Invalid number of groups ({self.num_groups})")
        if self.in_features <= 0:
            raise ValueError(f"Invalid input size ({self.in_features})")
        if self.out_features <= 0:
            raise ValueError(f"Invalid output size ({self.out_features})")

        # Weight tensor attributes
        device = canonicalize_device(device)
        dtype = canonicalize_dtype(dtype)
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"Supported dtypes are float32, float16, bfloat16 (got {dtype})")

        # Initialize recipe state if needed for natively quantized weight
        self._with_quantized_weight: bool = FP8GlobalStateManager.with_fp8_parameters()
        if self._with_quantized_weight:
            self.reset_recipe_state(recipe=FP8GlobalStateManager.get_fp8_recipe())

        # RNG state tracker
        self._rng_state_tracker_function: Optional[Callable[[], CudaRNGStatesTracker]]
        self._rng_state_tracker_function = rng_state_tracker_function

        # Register weights
        # TODO(ksivaman): Proper support for meta device.
        # We do not want to reset params later as it wipes off
        # main_grad and related attributes.
        self.weight0: torch.nn.Parameter
        for group_idx in range(self.num_groups):
            weight_tensor = torch.empty(
                self.out_features,
                self.in_features,
                device=device,
                dtype=dtype,
            )
            self.register_parameter(
                f"weight{group_idx}",
                torch.nn.Parameter(weight_tensor),
            )

        # Register biases
        self.bias0: Optional[torch.nn.Parameter]
        for group_idx in range(self.num_groups):
            bias_tensor = None
            if bias:
                bias_tensor = torch.empty(
                    self.out_features,
                    device=device,
                    dtype=dtype,
                )
                bias_tensor = torch.nn.Parameter(bias_tensor)
            self.register_parameter(f"bias{group_idx}", bias_tensor)

        # Initialize weights if needed
        if device.type != "meta":
            self.reset_parameters()

        # Whether to accumulate weight gradient into main_grad
        self._accumulate_into_main_grad: bool = accumulate_into_main_grad

        self._apply_delay_wgrad_param_hooks()

    def _resolve_split_alignment(
        self, recipe: Optional[Recipe], device: Optional[torch.device] = None
    ) -> int:
        """Resolve the declared alignment for the active compute recipe."""
        if self.split_alignment is not None:
            # The constructor has already applied any environment override.
            return self.split_alignment
        return _default_split_alignment(recipe, device)

    def register_parameter(
        self,
        name: str,
        param: Optional[torch.nn.Parameter],
    ) -> None:
        """Register a parameter and apply delayed-wgrad metadata when needed."""
        super().register_parameter(name, param)
        if name.startswith("weight"):
            self._weight_cache.clear()

        # A single-grouped-weight op may be constructed on the meta device and
        # receive its grouped parent later. Mark that parent at attachment time,
        # before DDP/FSDP inspects the parameter to install backward hooks.
        if name == "weight" and param is not None and getattr(self, "single_grouped_weight", False):
            wgrad_store = getattr(self, "wgrad_store", None)
            if wgrad_store is not None and wgrad_store.delay_wgrad_compute():
                param.skip_backward_post_hook = True

    def _apply_delay_wgrad_param_hooks(self) -> None:
        """Set ``skip_backward_post_hook`` on weights when delaying wgrad (bias uses main backward)."""
        if not self.wgrad_store.delay_wgrad_compute():
            return
        if self.single_grouped_weight:
            # A meta-device op may be created as a parameterless shell and have its
            # grouped parent attached after construction. In that case there is no
            # ``weight`` parameter to mark yet.
            weight = self._parameters.get("weight")
            if weight is not None:
                weight.skip_backward_post_hook = True
        else:
            for group_idx in range(self.num_groups):
                getattr(self, f"weight{group_idx}").skip_backward_post_hook = True

    def register_wgrad_accumulation_and_reduce_hooks(
        self, wgrad_accumulation_and_reduce_hook: Callable
    ) -> None:
        """Register a hook to run after delayed wgrad computation completes.

        Mirrors ``TransformerEngineBaseModule.register_wgrad_accumulation_and_reduce_hooks``
        so that DDP can wire its ``param.grad = None`` / reduce-scatter callback here
        instead of directly on the AccumulateGrad node (which is bypassed when
        ``skip_backward_post_hook`` is set).
        """
        self.wgrad_accumulation_and_reduce_hooks.append(wgrad_accumulation_and_reduce_hook)

    def _trigger_wgrad_accumulation_and_reduce_hooks(self) -> None:
        """Call all registered wgrad accumulation and reduce hooks."""
        for hook in self.wgrad_accumulation_and_reduce_hooks:
            hook()

    def need_backward_dw(self) -> bool:
        """Return whether :meth:`backward_dw` must run to finish weight gradients."""
        return self.wgrad_store is not None and self.wgrad_store.delay_wgrad_compute()

    def backward_dw(self) -> None:
        """Execute delayed weight gradient grouped GEMMs (see ``delay_wgrad_compute``)."""
        if not self.need_backward_dw():
            return
        if self.wgrad_store.context is None or self.wgrad_store.context.empty():
            return
        _, tensor_list = self.wgrad_store.pop()
        activations = tensor_list[0]
        grad_weights = tensor_list[2]
        if isinstance(activations, list):
            clear_tensor_data(*activations)
        elif isinstance(activations, (GroupedTensor, GroupedTensorStorage)):
            # Fused block-scaled grouped MLP saves `GroupedTensor` activations for wgrad.
            clear_tensor_data(
                activations.rowwise_data,
                activations.columnwise_data,
                activations.scale_inv,
                activations.columnwise_scale_inv,
            )
        else:
            # Fused BF16 grouped MLP saves plain activation tensors for wgrad.
            clear_tensor_data(activations)
        if self._accumulate_into_main_grad:
            self._trigger_wgrad_accumulation_and_reduce_hooks()
            return
        if self.single_grouped_weight:
            if isinstance(grad_weights, list):
                wgrad = torch.stack(grad_weights, dim=0).to(self.weight.dtype)
            else:
                wgrad = grad_weights.rowwise_data.view(
                    self.num_groups,
                    self.out_features,
                    self.in_features,
                ).to(self.weight.dtype)
            if self.weight.grad is None:
                self.weight.grad = wgrad
            else:
                self.weight.grad.add_(wgrad)
        else:
            for group_idx in range(self.num_groups):
                w = getattr(self, f"weight{group_idx}")
                wgrad = grad_weights[group_idx].to(w.dtype)
                if w.grad is None:
                    w.grad = wgrad
                else:
                    w.grad.add_(wgrad)
        self._trigger_wgrad_accumulation_and_reduce_hooks()

    def _get_discrete_bias_tensors(self, dtype: torch.dtype) -> list[torch.Tensor]:
        """Retrieve discrete per-group bias parameters in the given dtype."""
        if self.single_grouped_bias:
            raise RuntimeError(
                "Discrete bias tensors were requested for a single grouped bias parameter."
            )
        return [
            maybe_dequantize(getattr(self, f"bias{idx}"), dtype) for idx in range(self.num_groups)
        ]

    def _get_packed_bias_tensor(self, dtype: torch.dtype) -> torch.Tensor:
        """Return all per-group biases as one dense tensor with shape [num_groups, out_features].

        A single grouped bias is already stored in this layout, so return a view of the
        registered parent parameter instead of splitting it into members and stacking it again.
        Discrete biases require a stack because they are independent parameters.
        """
        if self.single_grouped_bias:
            bias_data = self.bias.rowwise_data.view(self.num_groups, self.out_features)
            return bias_data if bias_data.dtype == dtype else bias_data.to(dtype=dtype)
        return torch.stack(self._get_discrete_bias_tensors(dtype), dim=0)

    def num_quantizers(self, mode: str) -> int:
        if mode == "forward":
            return 2 * self.num_groups
        if mode == "backward":
            return self.num_groups
        return 0

    def get_quantizer_roles(self, mode: str) -> Optional[list[QuantizerRole]]:
        name = getattr(self, "name", "") or ""
        if mode == "forward":
            roles = []
            for _ in range(self.num_groups):
                roles.extend(
                    [
                        QuantizerRole(module_type="linear", tensor_type="input", name=name),
                        QuantizerRole(module_type="linear", tensor_type="weight", name=name),
                    ]
                )
            return roles
        if mode == "backward":
            return [
                QuantizerRole(module_type="linear", tensor_type="grad_output", name=name)
                for _ in range(self.num_groups)
            ]
        return None

    @property
    def has_bias(self) -> bool:
        """Whether an additive bias is being applied"""
        return self.use_bias

    def reset_parameters(self) -> None:
        """Initialize parameter buffers and values"""

        # Parameter device
        device = self.weight0.device
        if device.type == "meta":
            device = canonicalize_device(None)

        # Initialize weight values
        # Note: Allocate a single buffer in order to support grouped
        # GEMM kernels that expect a single weight buffer.
        packed_weights = torch.empty(
            self.num_groups,
            self.out_features,
            self.in_features,
            dtype=self.weight0.dtype,
            device=device,
        )
        weights = [packed_weights[idx] for idx in range(self.num_groups)]
        for weight in weights:
            init_context = contextlib.nullcontext()
            if self._rng_state_tracker_function is not None:
                init_context = self._rng_state_tracker_function().fork()
            with init_context:
                torch.nn.init.kaiming_uniform_(weight, a=math.sqrt(5))

        # Quantize weights if needed
        if self._with_quantized_weight:

            # Configure quantizers
            quantizers = [
                self.get_quantizer("forward", 2 * idx + 1) for idx in range(self.num_groups)
            ]
            with_rowwise_usage = True
            with_columnwise_usage = torch.is_grad_enabled()
            for quantizer in quantizers:
                if quantizer is None:
                    raise RuntimeError(
                        "Tried to quantize weight with deferred initialization "
                        "due to meta device, but no quantizer was available. "
                        "This is most likely because the weight was initialized "
                        "within quantized_model_init, but the forward pass was not "
                        "performed within autocast."
                    )
                quantizer.set_usage(
                    rowwise=with_rowwise_usage,
                    columnwise=with_columnwise_usage,
                )
                quantizer.internal = False

            # Quantize weights
            weights = self._quantize_weights(weights, quantizers)

        # Register weights
        for group_idx, weight in enumerate(weights):
            if not isinstance(weight, torch.nn.Parameter):
                weight = torch.nn.Parameter(weight)
            setattr(self, f"weight{group_idx}", weight)

        # Initialize biases if needed
        packed_biases: Optional[torch.Tensor] = None
        if self.use_bias:
            if self.bias0 is not None:
                bias_dtype = self.bias0.dtype
            elif getattr(self, "bias", None) is not None:
                bias_dtype = self.bias.dtype
            elif getattr(self, "weight", None) is not None:
                bias_dtype = self.weight.dtype
            else:
                bias_dtype = self.weight0.dtype
            packed_biases = torch.zeros(
                self.num_groups,
                self.out_features,
                dtype=bias_dtype,
                device=device,
            )
            if not self.single_grouped_bias:
                for group_idx in range(self.num_groups):
                    bias = torch.nn.Parameter(packed_biases[group_idx])
                    setattr(self, f"bias{group_idx}", bias)
        else:
            for group_idx in range(self.num_groups):
                self.register_parameter(f"bias{group_idx}", None)

        if self.single_grouped_weight:
            self.make_grouped_weights()
        if self.use_bias and self.single_grouped_bias:
            assert packed_biases is not None
            self._make_grouped_biases_from_packed(packed_biases)
        self._apply_delay_wgrad_param_hooks()

    def make_grouped_weights(self) -> None:
        """
        Convert parameters into a GroupedTensor and re-register them as parameters.
        """

        weights = [getattr(self, f"weight{idx}") for idx in range(self.num_groups)]
        quantizer = self.get_quantizer("forward", 1)

        recipe = None if quantizer is None else quantizer._get_compatible_recipe()
        if recipe is not None and recipe.delayed():
            raise RuntimeError("Delayed scaling is not supported with single_grouped_weight=True")

        grouped_weights = GroupedTensor.make_grouped_tensor_with_shapes(
            num_tensors=self.num_groups,
            shapes=[(self.out_features, self.in_features)] * self.num_groups,
            quantizer=quantizer.copy() if quantizer is not None else None,
            dtype=self.weight0.dtype,
            device=self.weight0.device,
        )

        # Copy existing params into storage.
        with torch.no_grad():
            for i in range(self.num_groups):
                if self._with_quantized_weight:
                    grouped_weights.quantized_tensors[i].copy_from_storage(weights[i])
                else:
                    grouped_weights.quantized_tensors[i].copy_(weights[i])

        assert isinstance(grouped_weights, torch.Tensor) and (
            quantizer is None or not quantizer.internal
        ), "Found internal quantizer with `single_grouped_weight=True`."

        # Re-register as a single grouped weight parameter.
        self.register_parameter("weight", torch.nn.Parameter(grouped_weights))
        for group_idx in range(self.num_groups):
            self.register_parameter(f"weight{group_idx}", None)

        self._apply_delay_wgrad_param_hooks()

    def _make_grouped_biases_from_packed(self, packed_biases: torch.Tensor) -> None:
        """Replace per-group bias parameters with one ``GroupedTensor`` (``single_grouped_bias``)."""
        bias_data = packed_biases.detach().clone().contiguous()
        grouped_bias = GroupedTensor.make_grouped_tensor_from_rowwise_data(
            num_tensors=self.num_groups,
            tensor_shape=(self.out_features,),
            rowwise_data=bias_data,
            dtype=bias_data.dtype,
        )
        grouped_bias.requires_grad_(True)
        self.register_parameter("bias", torch.nn.Parameter(grouped_bias))
        for group_idx in range(self.num_groups):
            self.register_parameter(f"bias{group_idx}", None)

    def _quantize_weights(
        self,
        weights: Sequence[torch.Tensor],
        quantizers: Sequence[Quantizer],
    ) -> Sequence[torch.Tensor]:
        """Construct quantized weight tensors."""

        # Manually construct MXFP8 weights
        if isinstance(quantizers[0], MXFP8Quantizer):
            return self._quantize_weights_mxfp8(weights, quantizers)

        # Use quantizers to construct quantized weights
        with torch.no_grad():
            return [quantizer(weight) for quantizer, weight in zip(quantizers, weights)]

    def _quantize_weights_mxfp8(
        self,
        weights: Sequence[torch.Tensor],
        quantizers: Sequence[Quantizer],
    ) -> Sequence[MXFP8Tensor]:
        """Construct MXFP8 weight tensors.

        Instead of allocating separate buffers for each weight tensor,
        this function constructs large buffers and assigns subviews to
        each tensor. This is intended to support grouped GEMM kernels
        that expect packed buffers.

        """

        # Tensor dimensions
        num_groups = len(weights)
        out_features, in_features = weights[0].size()
        packed_shape = (num_groups, out_features, in_features)
        unpacked_shape = (out_features, in_features)

        # Tensor attributes
        device = weights[0].device
        dtype = weights[0].dtype
        requires_grad = torch.is_grad_enabled()
        with_rowwise_usage = quantizers[0].rowwise_usage
        with_columnwise_usage = quantizers[0].columnwise_usage

        # Construct packed buffers
        rowwise_data = [None] * num_groups
        rowwise_scales = [None] * num_groups
        columnwise_data = [None] * num_groups
        columnwise_scales = [None] * num_groups
        if with_rowwise_usage:
            scale_shape = (
                num_groups,
                round_up_to_nearest_multiple(out_features, 128),
                round_up_to_nearest_multiple(in_features // 32, 4),
            )
            packed_data = torch.empty(packed_shape, dtype=torch.uint8, device=device)
            packed_scales = torch.empty(scale_shape, dtype=torch.uint8, device=device)
            rowwise_data = [packed_data[idx] for idx in range(num_groups)]
            rowwise_scales = [packed_scales[idx] for idx in range(num_groups)]
        if with_columnwise_usage:
            scale_shape = (
                num_groups,
                round_up_to_nearest_multiple(out_features // 32, 4),
                round_up_to_nearest_multiple(in_features, 128),
            )
            packed_data = torch.empty(packed_shape, dtype=torch.uint8, device=device)
            packed_scales = torch.empty(scale_shape, dtype=torch.uint8, device=device)
            columnwise_data = [packed_data[idx] for idx in range(num_groups)]
            columnwise_scales = [packed_scales[idx] for idx in range(num_groups)]

        # Construct MXFP8 tensors and cast to MXFP8
        out = []
        with torch.no_grad():
            for group_idx in range(num_groups):
                weight = MXFP8Tensor(
                    shape=unpacked_shape,
                    dtype=dtype,
                    fp8_dtype=DType.kFloat8E4M3,
                    rowwise_data=rowwise_data[group_idx],
                    rowwise_scale_inv=rowwise_scales[group_idx],
                    columnwise_data=columnwise_data[group_idx],
                    columnwise_scale_inv=columnwise_scales[group_idx],
                    quantizer=quantizers[group_idx],
                    requires_grad=requires_grad,
                    with_gemm_swizzled_scales=False,
                )
                weight.copy_(weights[group_idx])
                out.append(weight)

        return out

    def pre_first_fuser_forward(self) -> None:
        super().pre_first_fuser_forward()

        # Check that all weight params are consistent
        if not self.single_grouped_weight:
            dtype = self.weight0.dtype
            device = self.weight0.device
            weight_requires_grad = self.weight0.requires_grad
            weight_tensor_type = type(self.weight0.data)
            for group_idx in range(self.num_groups):
                weight = getattr(self, f"weight{group_idx}")
                if weight.dtype != dtype:
                    raise RuntimeError(
                        f"Weight {group_idx} has invalid dtype (expected {dtype}, got"
                        f" {weight.dtype})."
                    )
                if not devices_match(weight.device, device):
                    raise RuntimeError(
                        f"Weight {group_idx} has invalid device "
                        f"(expected {device}, got {weight.device})."
                    )
                if weight.requires_grad != weight_requires_grad:
                    raise RuntimeError(
                        f"Weight {group_idx} has requires_grad={weight.requires_grad}, "
                        f"but expected requires_grad={weight_requires_grad}."
                    )
                if type(weight.data) != weight_tensor_type:  # pylint: disable=unidiomatic-typecheck
                    raise RuntimeError(
                        f"Weight {group_idx} has invalid tensor type "
                        f"(expected {weight_tensor_type.__name__}, "
                        f"got {type(weight.data).__name__})."
                    )
        else:
            dtype = self.weight.dtype
            device = self.weight.device
            weight_requires_grad = self.weight.requires_grad
            weight_tensor_type = type(self.weight.data)

        # Check that biases are consistent
        if self.has_bias:
            if self.single_grouped_bias:
                bias = self.bias
                if bias.dtype != dtype:
                    raise RuntimeError(
                        f"Bias has invalid dtype (expected {dtype}, got {bias.dtype})."
                    )
                if not devices_match(bias.device, device):
                    raise RuntimeError(
                        f"Bias has invalid device (expected {device}, got {bias.device})."
                    )
                if bias.requires_grad != weight_requires_grad:
                    raise RuntimeError(
                        f"Bias has requires_grad={bias.requires_grad}, "
                        f"but expected requires_grad={weight_requires_grad}."
                    )
            else:
                for group_idx in range(self.num_groups):
                    bias = getattr(self, f"bias{group_idx}")
                    if bias is None:
                        raise RuntimeError(
                            f"Expected biases, but bias {group_idx} is uninitialized"
                        )
                    if bias.dtype != dtype:
                        raise RuntimeError(
                            f"Bias {group_idx} has invalid dtype (expected {dtype}, got"
                            f" {bias.dtype})."
                        )
                    if not devices_match(bias.device, device):
                        raise RuntimeError(
                            f"Bias {group_idx} has invalid device "
                            f"(expected {device}, got {bias.device})."
                        )
                    if bias.requires_grad != weight_requires_grad:
                        raise RuntimeError(
                            f"Bias {group_idx} has requires_grad={bias.requires_grad}, "
                            f"but expected requires_grad={weight_requires_grad}."
                        )
        else:
            if self.single_grouped_bias:
                if getattr(self, "bias", None) is not None:
                    raise RuntimeError("Expected no biases, but grouped `bias` is registered")
            else:
                for group_idx in range(self.num_groups):
                    bias = getattr(self, f"bias{group_idx}")
                    if bias is not None:
                        raise RuntimeError(
                            f"Expected no biases, but bias {group_idx} is initialized"
                        )

    def pre_fuser_forward(self, *, requires_grad: bool) -> None:
        super().pre_fuser_forward(requires_grad=requires_grad)
        if FP8GlobalStateManager.is_fp8_enabled():
            # Assume weights have consistent grad requirement
            weight_requires_grad = (
                self.weight.requires_grad
                if self.single_grouped_weight
                else self.weight0.requires_grad
            )
            weight_requires_grad = requires_grad and weight_requires_grad

            input_quantizer = self.get_quantizer("forward", 0)
            grad_output_quantizer = self.get_quantizer("backward", 0)
            input_quantizer.set_usage(rowwise=True, columnwise=weight_requires_grad)
            grad_output_quantizer.set_usage(rowwise=True, columnwise=weight_requires_grad)

    def reset_recipe_state(self, *, recipe: Optional[Recipe]) -> None:
        super().reset_recipe_state(recipe=recipe)

        for group_idx in range(self.num_groups):
            # Input/grad output quantizers use internal tensors
            input_quantizer = self.get_quantizer("forward", 2 * group_idx)
            grad_output_quantizer = self.get_quantizer("backward", group_idx)
            if input_quantizer is not None:
                input_quantizer.internal = True
            if grad_output_quantizer is not None:
                grad_output_quantizer.internal = True

            # Get weight tensor
            # Note: This function may be called in base class constructor,
            # before any grouped linear attrs have been set.
            weight = None
            weight_is_quantized = False
            if getattr(self, "single_grouped_weight", False):
                weight = getattr(self, "weight", None)
                weight_is_quantized = weight is not None and weight.quantizer is not None
            else:
                weight = getattr(self, f"weight{group_idx}", None)
                weight_is_quantized = is_quantized_tensor(weight)

            # Configure weight quantizer
            weight_quantizer = self.get_quantizer("forward", 2 * group_idx + 1)
            if weight_quantizer is not None:
                # Determine if quantized weight is exposed as parameter
                weight_quantizer.internal = not (
                    FP8GlobalStateManager.with_fp8_parameters()
                    or getattr(self, "_with_quantized_weight", False)
                    or weight_is_quantized
                )
                # Both ordinary GroupedLinear and fused MLP consume these quantizers
                # when caching is disabled. Keep primary weights in compact layout.
                if isinstance(weight_quantizer, (MXFP8Quantizer, NVFP4Quantizer)):
                    weight_quantizer.optimize_for_gemm = (
                        weight is not None
                        and weight_quantizer.internal
                        and recipe.backward_override is None
                        and not is_distributed_weight(weight)
                        and self._can_fuse_weight_swizzle(weight_quantizer, weight)
                    )

            # Recipe-specific configuration
            if recipe is not None:
                if recipe.float8_current_scaling():
                    input_quantizer.force_pow_2_scales = recipe.fp8_quant_fwd_inp.power_2_scale
                    input_quantizer.amax_epsilon_scales = recipe.fp8_quant_fwd_inp.amax_epsilon
                    weight_quantizer.force_pow_2_scales = recipe.fp8_quant_fwd_weight.power_2_scale
                    weight_quantizer.amax_epsilon_scales = recipe.fp8_quant_fwd_weight.amax_epsilon
                    grad_output_quantizer.force_pow_2_scales = (
                        recipe.fp8_quant_bwd_grad.power_2_scale
                    )
                    grad_output_quantizer.amax_epsilon_scales = (
                        recipe.fp8_quant_bwd_grad.amax_epsilon
                    )

            # Update quantizer in quantized weight tensor
            if weight_quantizer is not None and weight_is_quantized:
                # Get quantizer from weight tensor
                weight_tensor_quantizer = (
                    weight.quantizer if self.single_grouped_weight else weight._quantizer
                )

                # Preserve existing usages in weight tensor. Even if a
                # usage is currently unnecessary, the weight tensor
                # may be used elsewhere.
                if weight_tensor_quantizer is not None:
                    weight_quantizer.set_usage(
                        rowwise=weight_tensor_quantizer.rowwise_usage,
                        columnwise=weight_tensor_quantizer.columnwise_usage,
                    )

                # Update weight tensor
                if self.single_grouped_weight:
                    if group_idx == 0:
                        weight.quantizer = weight_quantizer.copy()
                else:
                    weight.update_quantizer(weight_quantizer.copy())

    def op_forward(self, *args, **kwargs):
        raise RuntimeError(
            f"{self.__class__.__name__} operation has "
            f"{self.num_extra_inputs} extra tensor inputs "
            f"and {self.num_extra_outputs} extra tensor outputs. "
            "It overrides `fuser_forward` instead of `op_forward`."
        )

    def op_backward(self, *args, **kwargs):
        raise RuntimeError(
            f"{self.__class__.__name__} operation has "
            f"{self.num_extra_inputs} extra tensor inputs "
            f"and {self.num_extra_outputs} extra tensor outputs. "
            "It overrides `fuser_backward` instead of `op_backward`."
        )

    def _can_fuse_weight_swizzle(self, quantizer, weight) -> bool:
        if not self.single_grouped_weight:
            return can_fuse_weight_swizzle(quantizer, weight)
        # Grouped casts need whole 128-row tiles per expert.
        return self.out_features % 128 == 0 and (
            isinstance(quantizer, MXFP8Quantizer)
            or (quantizer.row_scaled_nvfp4 and self.in_features % 128 == 0)
            or (not quantizer.with_rht and can_fuse_weight_swizzle(quantizer, weight))
        )

    def _get_cached_weight(
        self,
        is_first_microbatch: Optional[bool],
        columnwise: bool,
        dtype: torch.dtype,
        *,
        wrap_single: Optional[Callable] = None,
    ) -> Optional[GroupedTensor | list[torch.Tensor]]:
        """Prepare MXFP8 or NVFP4 weights for the basic op or a fused grouped MLP.

        Return None to leave preparation to the original path. Distributed
        weights must be gathered on every call and re-materialized in backward.
        """
        quantizer = self.get_quantizer("forward", 1)
        if (
            is_first_microbatch is None
            or not isinstance(quantizer, (MXFP8Quantizer, NVFP4Quantizer))
            or not FP8GlobalStateManager.is_fp8_enabled()
            or FP8GlobalStateManager.get_fp8_recipe().backward_override is not None
            or self._is_distributed_weight()
        ):
            self._weight_cache.clear()
            return None

        weights = self._get_weight_tensors()

        def prepare():
            # A persistent workspace must be a Tensor. Saving an internal
            # storage for backward temporarily removes its data buffers.
            if self.single_grouped_weight:
                weight = weights[0]
                if weight.quantizer is not None:
                    weight.quantizer.set_usage(
                        rowwise=True, columnwise=True if columnwise else None
                    )
                    return make_grouped_tensor_optimized_for_gemm(weight)
                q = quantizer.copy()
                q.set_usage(rowwise=True, columnwise=columnwise)
                q.internal = False
                data = weight.rowwise_data.view(weight.logical_shape)
                if wrap_single is not None:
                    # A one-expert fused MLP can use dense quantization even
                    # when the total rows do not fill a grouped 128-row tile.
                    q.optimize_for_gemm = True
                    return wrap_single(data, tex.quantize(data, q), q, None)
                q.optimize_for_gemm = self._can_fuse_weight_swizzle(q, weight)
                view = tex.group_quantize(data, q, self.num_groups, None)
                if not view._with_gemm_swizzled_scales:
                    tex.grouped_swizzle_for_gemm(view, rowwise=True, columnwise=columnwise)
                return view

            quantizers = [
                self.get_quantizer("forward", 2 * i + 1).copy() for i in range(self.num_groups)
            ]
            preswizzle = not is_quantized_tensor(weights[0]) and can_fuse_weight_swizzle(
                quantizer, weights[0]
            )
            for q in quantizers:
                q.internal = False
                q.optimize_for_gemm = preswizzle
            operands = self._get_discrete_weights_for_gemm(
                weights, quantizers, columnwise, True, dtype
            )
            if not operands[0]._with_gemm_swizzled_scales:
                return make_tensors_optimized_for_gemm(operands)
            return operands

        return self._weight_cache.get_or_create(
            is_first_microbatch,
            weights,
            (
                quantizer.dtype,
                quantizer.with_2d_quantization,
                self.num_groups,
                wrap_single is not None,
                columnwise,
                dtype,
                self.training,
            ),
            prepare,
        )

    def _get_grouped_weight_for_gemm(
        self,
        weight_param: GroupedTensor,
        weight_quantizers: Sequence[Optional[Quantizer]],
        columnwise_usage: bool,
        with_quantized_compute: bool,
        dtype: torch.dtype,
    ) -> GroupedTensorStorage:
        """Prepare weights for ``general_grouped_gemm_for_grouped_tensor``.
        Supports MXFP8/BF16/FP16 compute paths.
        """
        num_groups = self.num_groups
        is_weight_quantized = weight_param.quantizer is not None
        if is_weight_quantized and with_quantized_compute:
            weight_param.quantizer.set_usage(
                rowwise=True, columnwise=True if columnwise_usage else None
            )
            return weight_param
        if is_weight_quantized and not with_quantized_compute:
            # This use-case isnt optimized yet. Involves a per-group
            # dequantize loop and a torch.stack copy.
            weight_parts = weight_param.quantized_tensors
            if weight_parts is None:
                weight_parts = weight_param.split_into_quantized_tensors()
            dequantized = [maybe_dequantize(w, dtype) for w in weight_parts]
            weight_data = torch.stack(dequantized, dim=0).contiguous()
            return GroupedTensorStorage(
                shape=(num_groups * self.out_features, self.in_features),
                dtype=dtype,
                num_tensors=num_groups,
                shapes=[(self.out_features, self.in_features)] * num_groups,
                quantizer=None,
                data=weight_data.reshape(-1),
            )
        if not with_quantized_compute:
            # Make sure that weight param is the correct dtype,
            # otherwise cast it to the correct dtype.
            if weight_param.rowwise_data.dtype == dtype:
                return weight_param
            weight_data = weight_param.rowwise_data.to(dtype=dtype)
            return GroupedTensorStorage(
                shape=(num_groups * self.out_features, self.in_features),
                dtype=dtype,
                num_tensors=num_groups,
                shapes=[(self.out_features, self.in_features)] * num_groups,
                quantizer=None,
                data=weight_data.reshape(-1),
            )
        # Quantized compute path, use the fused group quantize kernel.
        weight_quantizer = weight_quantizers[0]
        weight_quantizer.set_usage(rowwise=True, columnwise=columnwise_usage)
        return tex.group_quantize(
            weight_param.rowwise_data.view(weight_param.logical_shape),
            weight_quantizer,
            num_groups,
            None,
        )

    def _get_discrete_weights_for_gemm(
        self,
        weight_params: Optional[GroupedTensor] | list[torch.Tensor],
        weight_quantizers: Sequence[Optional[Quantizer]],
        columnwise_usage: bool,
        with_quantized_compute: bool,
        dtype: torch.dtype,
    ) -> list[torch.Tensor]:
        """Prepare weights for ``general_grouped_gemm_for_grouped_tensor``.
        Returns a Python list, which dispatches the GEMM to ``discrete_in`` mode.
        """
        out: list[torch.Tensor] = []
        for w, quantizer in zip(weight_params, weight_quantizers):
            if not with_quantized_compute:
                w = maybe_dequantize(w, dtype)
            else:
                quantizer.set_usage(rowwise=True, columnwise=columnwise_usage)
                if is_quantized_tensor(w):
                    # Honor the op's requirements without disabling existing parameter usages.
                    required_columnwise = True if columnwise_usage else None
                    w.update_usage(rowwise_usage=True, columnwise_usage=required_columnwise)
                    if w._quantizer is not None:
                        w._quantizer.set_usage(rowwise=True, columnwise=required_columnwise)
                else:
                    w = quantizer(w)
            out.append(w)
        return out

    def _get_weight_tensors(self) -> list[torch.nn.Parameter]:
        """Return the weight parameters in registration order.

        Length is 1 when ``single_grouped_weight=True`` (one
        ``GroupedTensor`` parameter), otherwise ``num_groups``.
        """
        if self.single_grouped_weight:
            return [self.weight]
        return [getattr(self, f"weight{idx}") for idx in range(self.num_groups)]

    def _forward_weight_list(self) -> list[torch.Tensor]:
        """Per-expert forward weights, materialized (all-gathered) when distributed."""
        weights = [getattr(self, f"weight{idx}") for idx in range(self.num_groups)]
        if is_distributed_weight(weights[0]):
            weights = materialize_weight_for_forward(weights)
        return weights

    def _backward_weight_setup(self):
        """Return ``(origin_weights, is_dist_weight, dgrad_weights)``; dgrad weights are the
        re-materialized (all-gathered) weights when distributed, else ``None``."""
        origin_weights = self._get_weight_tensors()
        is_dist_weight = is_distributed_weight(origin_weights[0])
        dgrad_weights = materialize_weight_for_backward(origin_weights) if is_dist_weight else None
        return origin_weights, is_dist_weight, dgrad_weights

    def _is_distributed_weight(self) -> bool:
        """Whether this op's weights are distributed (materialized per fwd/bwd, not saved)."""
        leader = self.weight if self.single_grouped_weight else self.weight0
        return is_distributed_weight(leader)

    def _get_grouped_bias_for_gemm(
        self,
        dtype: torch.dtype,
    ) -> Optional[GroupedTensorStorage]:
        """Build a uniform GroupedTensorStorage of per-group biases for the cublas
        grouped GEMM.

        Each group expects a (1, out_features) bias vector. Returns ``None``
        when no additive bias is configured.
        """
        if not self.has_bias:
            return None
        num_groups = self.num_groups

        bias_data = self._get_packed_bias_tensor(dtype)

        return GroupedTensorStorage(
            shape=(num_groups, self.out_features),
            dtype=dtype,
            num_tensors=num_groups,
            shapes=[(1, self.out_features)] * num_groups,
            quantizer=None,
            data=bias_data.reshape(-1),
        )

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
        num_groups = self.num_groups
        weight_param = self.weight if self.single_grouped_weight else self.weight0
        device = weight_param.device

        if self._accumulate_into_main_grad:
            if not hasattr(weight_param, "main_grad"):
                raise RuntimeError("MAIN GRAD NOT FOUND")
            if weight_param.main_grad is None:
                raise RuntimeError("MAIN GRAD IS NONE")

        # Check which grads are required
        ctx = basic_op_ctxs[0]
        input_requires_grad = ctx.requires_grad
        weight_requires_grad = ctx.requires_grad and weight_param.requires_grad

        with_quantized_compute = FP8GlobalStateManager.is_fp8_enabled()

        # Get autocast dtype if needed
        dtype = maybe_autocast_dtype(default_dtype=weight_param.dtype)

        # Extract split sizes from extra input. Keep on GPU for graph safety.
        split_sizes = basic_op_extra_inputs[0][0]
        if int(split_sizes.numel()) != num_groups:
            raise ValueError(f"Expected {num_groups} splits, but got {int(split_sizes.numel())}.")
        if split_sizes.dtype != torch.int64:
            split_sizes = split_sizes.to(dtype=torch.int64)
        if split_sizes.device != device:
            split_sizes = split_sizes.to(device=device)

        # Extract scales tensor for bias scaling
        scales = None
        if self._scale_bias:
            scales = basic_op_extra_inputs[0][1]

        # Caller-provided output buffer (backward grad-input buffer is read in save_ctx).
        out_buffer = basic_op_kwargs[0].get(OUTPUT_BUFFER_KEY)

        # Dispatch: graph-safe GroupedTensor flow whenever it can be used.
        # See ``is_op_fuser_grouped_tensor_path_supported`` for the gating rationale --
        # in short it requires Hopper (SM90+) plus a supported dtype /
        # quantization recipe. Otherwise we fall back to the legacy
        # ``tex.split_quantize`` + ``general_grouped_gemm`` flow.
        recipe = FP8GlobalStateManager.get_fp8_recipe() if with_quantized_compute else None
        split_alignment = self._resolve_split_alignment(recipe, device)
        use_grouped_tensor_path = is_op_fuser_grouped_tensor_path_supported(
            recipe,
            dtype,
            split_alignment,
            device=device,
        )
        if (self.single_grouped_weight or self.single_grouped_bias) and not use_grouped_tensor_path:
            raise RuntimeError(
                "Single grouped parameters require the native grouped-tensor GroupedLinear path, "
                "which is unavailable for the current device, dtype, or quantization recipe. "
                "Disable single_grouped_weight/single_grouped_bias or use a supported grouped-"
                "tensor configuration."
            )

        cached_weight = self._get_cached_weight(
            basic_op_kwargs[0].get("is_first_microbatch"), input_requires_grad, dtype
        )
        if use_grouped_tensor_path:
            if self.single_grouped_weight:
                weight_quantizers = [self.get_quantizer("forward", 1)]
            else:
                weight_quantizers = [
                    self.get_quantizer("forward", 2 * group_idx + 1)
                    for group_idx in range(num_groups)
                ]
            out, tensors_to_save = self._fuser_forward_grouped_tensor(
                cached_weight=cached_weight,
                input_=input_,
                split_sizes=split_sizes,
                scales=scales,
                with_quantized_compute=with_quantized_compute,
                split_alignment=split_alignment,
                input_quantizer=self.get_quantizer("forward", 0),
                weight_quantizers=weight_quantizers,
                dtype=dtype,
                input_requires_grad=input_requires_grad,
                weight_requires_grad=weight_requires_grad,
                device=device,
                out_buffer=out_buffer,
            )
        else:
            input_quantizers = [
                self.get_quantizer("forward", 2 * group_idx) for group_idx in range(num_groups)
            ]
            weight_quantizers = [
                self.get_quantizer("forward", 2 * group_idx + 1) for group_idx in range(num_groups)
            ]
            out, tensors_to_save = self._fuser_forward_split_quantize(
                cached_weight=cached_weight,
                ctx=ctx,
                input_=input_,
                split_sizes=split_sizes,
                scales=scales,
                with_quantized_compute=with_quantized_compute,
                input_quantizers=input_quantizers,
                weight_quantizers=weight_quantizers,
                dtype=dtype,
                input_requires_grad=input_requires_grad,
                weight_requires_grad=weight_requires_grad,
                device=device,
                out_buffer=out_buffer,
            )

        # Save tensors and autograd metadata on the basic-op context.
        self.fuser_forward_save_ctx(
            basic_op_ctxs=basic_op_ctxs,
            input_=input_,
            tensors_to_save=[tensors_to_save],
            requires_grad=[ctx.requires_grad],
            basic_op_extra_inputs=basic_op_extra_inputs,
            prev_op_grad_output_quantizer=prev_op_grad_output_quantizer,
            next_op_input_quantizer=next_op_input_quantizer,
            basic_op_kwargs=basic_op_kwargs,
            use_grouped_tensor_path=use_grouped_tensor_path,
        )

        return out, [()]

    def fuser_forward_save_ctx(
        self,
        basic_op_ctxs: list[OperationContext],
        input_: torch.Tensor,  # pylint: disable=unused-argument
        tensors_to_save: list[
            tuple[Optional[torch.Tensor | QuantizedTensorStorage | GroupedTensorStorage], ...]
        ],
        *,
        requires_grad: list[bool],
        basic_op_extra_inputs: list[tuple[torch.Tensor, ...]],  # pylint: disable=unused-argument
        prev_op_grad_output_quantizer: Optional[Quantizer],  # pylint: disable=unused-argument
        next_op_input_quantizer: Optional[Quantizer],  # pylint: disable=unused-argument
        basic_op_kwargs: list[dict[str, Any]],  # pylint: disable=unused-argument
        use_grouped_tensor_path: bool,
    ) -> None:
        """
        Save tensors and autograd metadata in context.
        """
        if not requires_grad[0]:
            return

        ctx = basic_op_ctxs[0]

        # Activation CPU offloading
        # Only mark activations. The weight cache stays on the GPU.
        if is_cpu_offload_enabled():
            saved = tensors_to_save[0]
            # Metadata prefix:
            # [split_sizes, base_split_offsets, split_points,
            #  input_tensor_offsets, output_tensor_offsets, (scales?)]
            offset = 6 if self._scale_bias else 5
            if use_grouped_tensor_path:
                # Layout: [..., grouped_x, *weights]
                grouped_x = saved[offset]
                if grouped_x is not None:
                    mark_activation_offload(grouped_x)
            else:
                # Layout: [..., *xs, *ws]
                live_xs = [t for t in saved[offset : offset + self.num_groups] if t is not None]
                if live_xs:
                    mark_activation_offload(*live_xs)
            # Saved-tensor hooks may otherwise treat persistent weight wrappers as activations.
            weight_start = offset + (1 if use_grouped_tensor_path else self.num_groups)
            mark_not_offload(*saved[weight_start:])

        ctx.save_for_backward(*tensors_to_save[0])

        num_groups = self.num_groups
        weight_param = self.weight if self.single_grouped_weight else self.weight0

        if use_grouped_tensor_path:
            grad_output_quantizers = [self.get_quantizer("backward", 0)]
        else:
            grad_output_quantizers = [
                self.get_quantizer("backward", group_idx) for group_idx in range(num_groups)
            ]

        with_quantized_compute = FP8GlobalStateManager.is_fp8_enabled()
        ctx.use_grouped_tensor_path = use_grouped_tensor_path
        ctx.with_quantized_compute = with_quantized_compute
        ctx.grad_output_quantizers = grad_output_quantizers
        ctx.grad_input_quantizers = None
        # ``split_sizes``, offset metadata, and related tensors are routed
        # through ``save_for_backward`` (see ``_fuser_forward_split_quantize``
        # and ``_fuser_forward_grouped_tensor`` for the saved-tensor layout).
        ctx.dtype = maybe_autocast_dtype(default_dtype=weight_param.dtype)
        ctx.input_requires_grad = requires_grad[0]
        ctx.weight_requires_grad = requires_grad[0] and weight_param.requires_grad
        # Caller-provided backward grad-input buffer.
        ctx.dgrad_out = basic_op_kwargs[0].get(GRAD_INPUT_BUFFER_KEY)

    # ==================================================================
    # Legacy `tex.split_quantize` + `general_grouped_gemm` flow.
    # ``m_splits`` is needed on CPU here, so this flow is NOT cuda-graphable.
    # ==================================================================
    def _fuser_forward_split_quantize(
        self,
        *,
        cached_weight: Optional[GroupedTensor | list[torch.Tensor]] = None,
        ctx: OperationContext,
        input_: torch.Tensor,
        split_sizes: torch.Tensor,
        scales: Optional[torch.Tensor],
        with_quantized_compute: bool,
        input_quantizers: Sequence[Optional[Quantizer]],
        weight_quantizers: Sequence[Optional[Quantizer]],
        dtype: torch.dtype,
        input_requires_grad: bool,
        weight_requires_grad: bool,
        device: torch.device,
        out_buffer: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[Optional[torch.Tensor], ...]]:
        """Legacy ``tex.split_quantize`` + ``general_grouped_gemm`` flow."""
        if isinstance(input_, GroupedTensor):
            raise NotImplementedError(
                "Pre-quantized GroupedTensor input is only supported on the "
                "graph-safe grouped-tensor path."
            )
        num_groups = self.num_groups
        has_bias = self.has_bias
        ctx.host_split_sizes = None

        # Need CPU split sizes for split_quantize / general_grouped_gemm.
        split_sizes_int = [int(s) for s in split_sizes.tolist()]

        # Single grouped parameters are rejected before entering this legacy path.
        bs = None
        if has_bias:
            bs = self._get_discrete_bias_tensors(dtype)

        ws = cached_weight
        if ws is None:
            # Distributed weights are re-materialized in backward. Only the
            # rowwise form is available on a quantized forward gather.
            weights = self._forward_weight_list()
            ws = self._get_discrete_weights_for_gemm(
                weights,
                weight_quantizers,
                columnwise_usage=input_requires_grad and not self._is_distributed_weight(),
                with_quantized_compute=with_quantized_compute,
                dtype=dtype,
            )

        # Split input tensor and convert dtypes if needed
        x = maybe_dequantize(input_, dtype)
        xs = None
        if with_quantized_compute:
            for quantizer in input_quantizers:
                quantizer.set_usage(rowwise=True, columnwise=weight_requires_grad)
            xs, _ = _split_quantize(x, split_sizes_int, input_quantizers, dtype)
        else:
            xs = torch.split(x, split_sizes_int)
        if is_cpu_offload_enabled():
            live_xs = [t for t in xs if t is not None]
            if live_xs:
                start_offload(*live_xs)

        # Allocate output tensor
        in_shape = list(input_.size())
        out_shape = in_shape[:-1] + [self.out_features]
        out = validate_or_alloc_output(out_buffer, out_shape, dtype, device)

        # Perform GEMMs
        use_gemm_bias = has_bias and not self._scale_bias
        general_grouped_gemm(
            ws,
            xs,
            [out],
            [None] * num_groups,  # quantization_params
            dtype,
            m_splits=split_sizes_int,
            bias=bs if use_gemm_bias else None,
            use_bias=use_gemm_bias,
            single_output=True,
        )

        # Add bias * scales when scale_bias is enabled
        if self._scale_bias and has_bias:
            scales_splits = torch.split(scales, split_sizes_int)
            out_splits = torch.split(out, split_sizes_int)
            for i in range(num_groups):
                out_splits[i].add_(bs[i].unsqueeze(0) * scales_splits[i].unsqueeze(-1))

        # Prepare weight tensors for backward pass
        # Distributed weights are re-materialized in backward, so we never save the gathered weight
        if not input_requires_grad or self._is_distributed_weight():
            ws = [None] * num_groups
        elif with_quantized_compute and cached_weight is None:
            for w, weight_param in zip(ws, weights):
                if w is not weight_param:
                    w.update_usage(rowwise_usage=False, columnwise_usage=True)

        # Prepare input tensor for backward pass
        if not weight_requires_grad:
            xs = [None] * num_groups
        elif with_quantized_compute:
            for x in xs:
                x.update_usage(rowwise_usage=False, columnwise_usage=True)

        # Build the tuple of tensors to save for backward. Layout:
        #   [split_sizes, base_split_offsets, split_points,
        #    input_tensor_offsets, output_tensor_offsets,
        #    (scales if scale_bias), *xs, *ws]
        # Offset metadata slots are unused on the split-quantize backward path
        # but are included as ``None`` so the saved-tensor layout matches the
        # graph-safe ``_fuser_forward_grouped_tensor`` path.
        saved: list[Optional[torch.Tensor]] = [split_sizes, None, None, None, None]
        if self._scale_bias:
            saved.append(scales)
        saved.extend(xs)
        saved.extend(ws)
        # The list form is needed again by backward. Cache it on this invocation's
        # context so the device tensor is read back once per step instead of twice.
        ctx.host_split_sizes = split_sizes_int
        return out, tuple(saved)

    def _fuser_forward_grouped_tensor(
        self,
        *,
        cached_weight: Optional[GroupedTensor | list[torch.Tensor]] = None,
        input_: torch.Tensor,
        split_sizes: torch.Tensor,
        scales: Optional[torch.Tensor],
        with_quantized_compute: bool,
        split_alignment: int,
        input_quantizer: Optional[Quantizer],
        weight_quantizers: Sequence[Optional[Quantizer]],
        dtype: torch.dtype,
        input_requires_grad: bool,
        weight_requires_grad: bool,
        device: torch.device,
        out_buffer: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[Optional[torch.Tensor], ...]]:
        """Build graph-safe grouped input storage and run grouped GEMM."""
        num_groups = self.num_groups
        split_sizes, grouped_tensor_offsets = tex.splits_to_offsets_multi(
            split_sizes,
            device,
            strides=[1, 1, self.in_features, self.out_features],
            include_leading_zero=[False, True, True, True],
            dtypes=[torch.int32, torch.int64, torch.int64, torch.int64],
            bulk_allocate=True,
            split_alignment=split_alignment,
        )
        split_points = grouped_tensor_offsets[0]
        base_split_offsets = grouped_tensor_offsets[1]
        input_tensor_offsets = grouped_tensor_offsets[2]
        output_tensor_offsets = grouped_tensor_offsets[3]
        original_shape = list(input_.size())
        prequantized_input = with_quantized_compute and isinstance(input_, GroupedTensor)
        if with_quantized_compute:
            input_quantizer.optimize_for_gemm = True
        if prequantized_input:
            # GroupedTensor forbids reshape and is already in the canonical
            # (total_tokens, in_features) layout; just validate the shape.
            if input_.dim() != 2 or input_.size(-1) != self.in_features:
                raise ValueError(
                    "GroupedTensor input must have shape (total_tokens, "
                    f"{self.in_features}), but got {tuple(input_.size())}."
                )
            total_tokens = input_.size(0)
        else:
            # Flatten to 2D so the first dim is the total token count.
            x = maybe_dequantize(input_, dtype).reshape(-1, self.in_features)
            total_tokens = x.size(0)

        # Build the input GroupedTensorStorage for input.
        if prequantized_input:
            # Input arrived already quantized (e.g. FP8 token dispatch): reuse its rowwise data
            # for the GEMM and let the helper supply whatever else the GEMMs need.
            grouped_x = input_.copy()
            tex.group_requantize_inplace(
                grouped_x,
                input_quantizer,
                num_groups,
                split_sizes,
                TE_DType[dtype],
                tensor_offsets=input_tensor_offsets,
            )
        elif with_quantized_compute:
            grouped_x = tex.group_quantize(
                x,
                input_quantizer,
                num_groups,
                split_sizes,
                tensor_offsets=input_tensor_offsets,
            )
        else:
            # No quantize: wrap the contiguous high-precision buffer.
            grouped_x = GroupedTensorStorage(
                shape=(total_tokens, self.in_features),
                dtype=dtype,
                num_tensors=num_groups,
                quantizer=None,
                data=x,
                first_dims=split_sizes,
                tensor_offsets=input_tensor_offsets,
            )
        has_bias = self.has_bias

        if is_cpu_offload_enabled() and grouped_x is not None:
            start_offload(grouped_x)

        # Build the weight GroupedTensor / list.
        if cached_weight is not None:
            grouped_weights = cached_weight
        elif self.single_grouped_weight:
            # GroupedTensor
            grouped_weights = self._get_grouped_weight_for_gemm(
                self.weight,
                weight_quantizers,
                columnwise_usage=input_requires_grad,
                with_quantized_compute=with_quantized_compute,
                dtype=dtype,
            )
        else:
            # Discrete weights
            # A distributed weight is re-materialized in backward, so the weight gathered for
            # forward is never used for dgrad: it carries the rowwise form only when it
            # arrives already quantized, and must not be asked for the columnwise one.
            grouped_weights = self._get_discrete_weights_for_gemm(
                self._forward_weight_list(),
                weight_quantizers,
                columnwise_usage=input_requires_grad and not self._is_distributed_weight(),
                with_quantized_compute=with_quantized_compute,
                dtype=dtype,
            )

        # Allocate output buffer and wrap as a GroupedTensor view.
        out_shape = original_shape[:-1] + [self.out_features]
        out = validate_or_alloc_output(out_buffer, out_shape, dtype, device)
        grouped_out = GroupedTensorStorage(
            shape=(total_tokens, self.out_features),
            dtype=dtype,
            num_tensors=num_groups,
            quantizer=None,
            data=out,
            first_dims=split_sizes,
            tensor_offsets=output_tensor_offsets,
        )

        # Bias: hand off to the grouped GEMM (graph-safe, fused). Plain bias
        # uses ``bias=``; scaled bias also passes per-token ``bias_scale=``.
        grouped_bias = None
        bias_scale: Optional[torch.Tensor] = None
        if has_bias:
            # Bias always needs to be passed as a GroupedTensor for the grouped GEMM.
            grouped_bias = self._get_grouped_bias_for_gemm(dtype)
            if self._scale_bias:
                bias_scale = scales.reshape(-1)
                if bias_scale.dtype != torch.float32:
                    bias_scale = bias_scale.to(dtype=torch.float32)

        # Forward grouped GEMM.
        general_grouped_gemm_for_grouped_tensor(
            grouped_weights,
            grouped_x,
            grouped_out,
            layout="TN",
            bias=grouped_bias,
            bias_scale=bias_scale,
        )

        # Distributed weights are re-materialized in backward, so never save the gathered weight.
        if not input_requires_grad or self._is_distributed_weight():
            grouped_weights = None if self.single_grouped_weight else [None] * num_groups

        if not weight_requires_grad:
            grouped_x = None

        # Build the tuple of tensors to save for backward. Layout:
        #   [split_sizes, base_split_offsets, split_points,
        #    input_tensor_offsets, output_tensor_offsets,
        #    (scales if _scale_bias), grouped_x, *weights]
        # ``output_tensor_offsets`` matches the linear output row layout and is
        # reused as ``grad_output`` offsets in backward.
        if grouped_x is not None:
            # (For FP8 per tensor current scaling on Hopper --> Free Rowwise Data
            # in backward pass)
            if with_quantized_compute and grouped_x.columnwise_data is not None:
                grouped_x.rowwise_data = None
                grouped_x.scale_inv = None
        saved: list[Optional[torch.Tensor]] = [
            split_sizes,
            base_split_offsets,
            split_points,
            input_tensor_offsets,
            output_tensor_offsets,
        ]
        if self._scale_bias:
            saved.append(scales)
        saved.append(grouped_x)
        if self.single_grouped_weight:
            saved.append(grouped_weights)
        else:
            saved.extend(grouped_weights)
        return out, tuple(saved)

    def fuser_backward(
        self,
        basic_op_ctxs: list[OperationContext],
        grad_output: torch.Tensor,
        *,
        basic_op_grad_extra_outputs: list[tuple[torch.Tensor, ...]],
    ) -> tuple[
        torch.Tensor,
        Iterable[Iterable[Optional[torch.Tensor]]],
        Iterable[Iterable[Optional[torch.Tensor]]],
    ]:
        ctx = basic_op_ctxs[0]
        # Dispatch to the path used in forward (saved as ``ctx.use_grouped_tensor_path``).
        if getattr(ctx, "use_grouped_tensor_path", False):
            return self._fuser_backward_grouped_tensor(
                ctx=ctx,
                grad_output=grad_output,
            )
        return self._fuser_backward_split_quantize(
            ctx=ctx,
            grad_output=grad_output,
        )

    def _fuser_backward_split_quantize(
        self,
        *,
        ctx: OperationContext,
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        Iterable[Iterable[Optional[torch.Tensor]]],
        Iterable[Iterable[Optional[torch.Tensor]]],
    ]:
        num_groups = self.num_groups
        has_bias = self.has_bias
        weights, is_dist_weight, dist_dgrad_weights = self._backward_weight_setup()
        device = weights[0].device

        # Saved tensors from forward pass. Layout:
        #   [split_sizes, base_split_offsets, split_points,
        #    input_tensor_offsets, output_tensor_offsets,
        #    (scales if _scale_bias), *xs, *ws]
        # Offset metadata beyond ``split_sizes`` is unused on this path but is
        # present so the saved-tensor layout matches the graph-safe path.
        saved_tensors = ctx.saved_tensors
        split_sizes = saved_tensors[0]
        saved_tensors = saved_tensors[5:]
        scales = None
        if self._scale_bias:
            scales, saved_tensors = saved_tensors[0], saved_tensors[1:]
        xs, saved_tensors = saved_tensors[:num_groups], saved_tensors[num_groups:]
        ws, saved_tensors = saved_tensors[:num_groups], saved_tensors[num_groups:]

        # Split grad output tensor and convert dtypes if needed. The forward pass of
        # this same invocation always sets ``host_split_sizes`` on its own context, so
        # the device tensor is not read back a second time.
        split_sizes_int = ctx.host_split_sizes
        dy = maybe_dequantize(grad_output, ctx.dtype)
        dys = None
        grad_biases = [None] * num_groups
        grad_scales = None
        if ctx.with_quantized_compute:
            for quantizer in ctx.grad_output_quantizers:
                quantizer.set_usage(
                    rowwise=ctx.input_requires_grad,
                    columnwise=ctx.weight_requires_grad,
                )
            dys, _ = _split_quantize(dy, split_sizes_int, ctx.grad_output_quantizers, ctx.dtype)
        else:
            dys = torch.split(dy, split_sizes_int)

        if has_bias:
            dy_2d = dy.reshape(-1, dy.size(-1))
            offsets = torch.zeros(num_groups + 1, dtype=torch.int64, device=device)
            offsets[1:] = split_sizes.cumsum(0)
            if self._scale_bias:
                bias_packed = self._get_packed_bias_tensor(ctx.dtype)
                scales_f32 = scales.to(dtype=torch.float32)
                dbias_packed, grad_scales = compute_grouped_dbias_dscales(
                    dy_2d,
                    scales_f32,
                    bias_packed,
                    offsets=offsets,
                )
            else:
                dbias_packed = compute_grouped_dbias(dy_2d, offsets, num_groups)
            grad_biases = [dbias_packed[idx].to(dtype=ctx.dtype) for idx in range(num_groups)]

        # Initialize grad weight buffers.
        accumulate_into_main_grad = False
        grad_weights = [None] * num_groups
        final_weight_grads: list[Optional[torch.Tensor]] = (
            [None] if self.single_grouped_weight else [None] * num_groups
        )
        if ctx.weight_requires_grad:
            weight_shape = (self.out_features, self.in_features)
            grouped_shape = (num_groups, *weight_shape)
            main_grads = (
                get_main_grad_buffers_for_group(
                    weights, op_label="GroupedLinear", is_dist_weight=is_dist_weight
                )
                if self._accumulate_into_main_grad
                else None
            )
            if self.single_grouped_weight:
                if main_grads is not None:
                    # Megatron-LM wgrad fusion: GEMM writes directly into
                    # ``main_grad`` (or ``grad_buffer()`` for distributed weights).
                    main_grad = view_main_grad_as_grouped_buffer(
                        main_grads[0], num_groups, weight_shape, label="GroupedLinear weight"
                    )
                    final_weight_grads[0] = main_grad
                    grad_weights = [main_grad[idx] for idx in range(num_groups)]
                    accumulate_into_main_grad = get_accumulate_flag_in_param(weights[0])
                else:
                    final_weight_grads[0] = torch.empty(
                        grouped_shape, dtype=weight_grad_dtype(weights, ctx.dtype), device=device
                    )
                    grad_weights = [final_weight_grads[0][idx] for idx in range(num_groups)]
            else:
                if main_grads is not None:
                    grad_weights = main_grads
                    accumulate_into_main_grad = get_accumulate_flag_in_param(weights[0])
                else:
                    grad_weights_packed = torch.empty(
                        grouped_shape,
                        dtype=weight_grad_dtype(weights, ctx.dtype),
                        device=device,
                    )
                    grad_weights = [grad_weights_packed[i] for i in range(num_groups)]
                final_weight_grads = list(grad_weights)

        # Perform dgrad GEMMs
        grad_input = None
        if ctx.input_requires_grad:
            out_shape = list(grad_output.size())
            in_shape = out_shape[:-1] + [self.in_features]
            grad_input = validate_or_alloc_output(
                getattr(ctx, "dgrad_out", None), in_shape, ctx.dtype, device
            )
            general_grouped_gemm(
                dist_dgrad_weights if is_dist_weight else ws,
                dys,
                [grad_input],
                [None] * num_groups,  # quantization_params
                ctx.dtype,
                layout="NN",
                m_splits=split_sizes_int,
                single_output=True,
                grad=True,
            )

        # Perform wgrad GEMMs
        delay_wgrad = (
            ctx.weight_requires_grad
            and self.wgrad_store is not None
            and self.wgrad_store.delay_wgrad_compute()
        )
        if ctx.weight_requires_grad:
            if delay_wgrad:
                grouped_gemm_wgrad = functools.partial(
                    general_grouped_gemm,
                    quantization_params=[None] * num_groups,
                    out_dtype=ctx.dtype,
                    layout="NT",
                    m_splits=split_sizes_int,
                    accumulate=accumulate_into_main_grad,
                    grad=True,
                )
                self.wgrad_store.put([xs, dys, grad_weights], grouped_gemm_wgrad)
            else:
                general_grouped_gemm(
                    xs,
                    dys,
                    grad_weights,
                    [None] * num_groups,  # quantization_params
                    ctx.dtype,
                    layout="NT",
                    m_splits=split_sizes_int,
                    accumulate=accumulate_into_main_grad,
                    grad=True,
                )

        if not delay_wgrad:
            clear_tensor_data(*xs)

        # Distributed weights: finalize (e.g. reduce-scatter) the freshly computed wgrads per shard.
        # The fused path records the wgrad in main_grad and returns None to autograd.
        if ctx.weight_requires_grad and is_dist_weight:
            assert not delay_wgrad, "delayed wgrad unsupported with distributed weights."
            finalize_weight_grads(weights, grad_weights)
        # Megatron-LM wgrad fusion: regardless of overwrite vs. accumulate,
        # signal that ``main_grad`` already carries the wgrad and return None
        # so DDP/FSDP hooks do not add a parameter grad again.
        if ctx.weight_requires_grad and (is_dist_weight or self._accumulate_into_main_grad):
            final_weight_grads = mark_wgrads_accumulated(weights)
        elif ctx.weight_requires_grad and delay_wgrad:
            final_weight_grads = [None] if self.single_grouped_weight else [None] * num_groups

        if not has_bias:
            grad_params = list(final_weight_grads)
        elif self.single_grouped_bias:
            final_bias_grads = torch.stack(grad_biases, dim=0).to(ctx.dtype)
            grad_params = list(final_weight_grads) + [final_bias_grads]
        else:
            if self.single_grouped_weight:
                grad_params = list(grad_biases) + list(final_weight_grads)
            else:
                grad_params = list(final_weight_grads) + list(grad_biases)

        grad_extra = (None, grad_scales) if self._scale_bias else (None,)
        return grad_input, [grad_params], [grad_extra]

    # ==================================================================
    # Graph-safe backward: counterpart of `_fuser_forward_grouped_tensor`.
    # ==================================================================
    def _fuser_backward_grouped_tensor(
        self,
        *,
        ctx: OperationContext,
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        Iterable[Iterable[Optional[torch.Tensor]]],
        Iterable[Iterable[Optional[torch.Tensor]]],
    ]:
        """Graph-safe GroupedTensor backward path."""
        num_groups = self.num_groups
        has_bias = self.has_bias
        weights, is_dist_weight, dist_dgrad_weights = self._backward_weight_setup()
        device = weights[0].device
        dtype = ctx.dtype
        with_quantized_compute = bool(getattr(ctx, "with_quantized_compute", False))

        # Saved tensors from forward pass. Layout:
        # [split_sizes, base_split_offsets, split_points,
        #  input_tensor_offsets, output_tensor_offsets,
        #  (scales if _scale_bias), grouped_x, *weights]
        saved_tensors = ctx.saved_tensors
        split_sizes = saved_tensors[0]
        base_split_offsets = saved_tensors[1]
        input_tensor_offsets = saved_tensors[3]
        output_tensor_offsets = saved_tensors[4]
        saved_tensors = saved_tensors[5:]
        scales = None
        if self._scale_bias:
            scales, saved_tensors = saved_tensors[0], saved_tensors[1:]
        grouped_x, saved_tensors = saved_tensors[0], saved_tensors[1:]
        if self.single_grouped_weight:
            ws, saved_tensors = saved_tensors[0], saved_tensors[1:]
        else:
            ws, saved_tensors = saved_tensors[:num_groups], saved_tensors[num_groups:]

        # Flatten grad_output to 2D (total_tokens, out_features)
        # to figure out total tokens.
        prequantized_grad = with_quantized_compute and isinstance(grad_output, GroupedTensor)
        if prequantized_grad:
            # GroupedTensor forbids reshape and is already in the canonical
            # (total_tokens, out_features) layout; just validate the shape.
            if grad_output.dim() != 2 or grad_output.size(-1) != self.out_features:
                raise ValueError(
                    "GroupedTensor grad output must have shape (total_tokens, "
                    f"{self.out_features}), but got {tuple(grad_output.size())}."
                )
            dy_2d = None
            total_tokens = grad_output.size(0)
        else:
            dy_2d = grad_output.reshape(-1, self.out_features)
            total_tokens = dy_2d.size(0)
        grad_input_shape = list(grad_output.size())[:-1] + [self.in_features]

        # Build the grad_output GroupedTensor.
        # Optionally get dbias is fusion available with bgrad_group_quantize
        dbias_packed = None
        if with_quantized_compute:
            grad_output_quantizer = ctx.grad_output_quantizers[0]
            grad_output_quantizer.set_usage(
                rowwise=ctx.input_requires_grad,
                columnwise=ctx.weight_requires_grad,
            )
            grad_output_quantizer.optimize_for_gemm = True
            # FP8 block scaling computes dbias in the rowwise (dgrad) pass, so only fuse
            # when dgrad is required.
            fuse_bgrad = isinstance(grad_output_quantizer, MXFP8Quantizer) or (
                isinstance(grad_output_quantizer, Float8BlockQuantizer) and ctx.input_requires_grad
            )
            if prequantized_grad:
                # Grad output arrived already quantized (e.g. FP8 token dispatch): reuse its
                # rowwise data for the dgrad GEMM. Bias grads are reduced from the dequantized
                # grad below, which is only kept when there is a bias.
                grouped_dy = grad_output.copy()
                dy_2d = tex.group_requantize_inplace(
                    grouped_dy,
                    grad_output_quantizer,
                    num_groups,
                    split_sizes,
                    TE_DType[dtype],
                    tensor_offsets=output_tensor_offsets,
                    return_dequantized=has_bias,
                )
            elif has_bias and not self._scale_bias and fuse_bgrad:
                grouped_dy, dbias_packed = tex.bgrad_group_quantize(
                    dy_2d,
                    grad_output_quantizer,
                    num_groups,
                    split_sizes,
                    tensor_offsets=output_tensor_offsets,
                )
            else:
                grouped_dy = tex.group_quantize(
                    dy_2d,
                    grad_output_quantizer,
                    num_groups,
                    split_sizes,
                    tensor_offsets=output_tensor_offsets,
                )
        else:
            dy_2d = maybe_dequantize(dy_2d, dtype)
            grouped_dy = GroupedTensorStorage(
                shape=(total_tokens, self.out_features),
                dtype=dtype,
                num_tensors=num_groups,
                quantizer=None,
                data=dy_2d,
                first_dims=split_sizes,
                tensor_offsets=output_tensor_offsets,
            )

        # Bias Grads compute if not already computed in bgrad_group_quantize
        final_bias_grads: Optional[torch.Tensor] = None
        grad_scales: Optional[torch.Tensor] = None
        if has_bias:
            if self._scale_bias:
                bias_packed = self._get_packed_bias_tensor(dtype)
                scales_f32 = scales.to(dtype=torch.float32)
                dbias_packed, grad_scales = compute_grouped_dbias_dscales(
                    dy_2d,
                    scales_f32,
                    bias_packed,
                    offsets=base_split_offsets,
                )
            elif dbias_packed is None:
                # BF16/FP16 and pre-quantized MXFP8 paths, neither of which fuses dbias
                # into a quantize kernel.
                dbias_packed = compute_grouped_dbias(dy_2d, base_split_offsets, num_groups)
            if self.single_grouped_bias:
                final_bias_grads = [dbias_packed.to(dtype=dtype)]
            else:
                final_bias_grads = [dbias_packed[idx].to(dtype=dtype) for idx in range(num_groups)]

        # ---- dgrad GEMM ----------------------------------------------------
        grad_input = None
        if ctx.input_requires_grad:
            grad_input = validate_or_alloc_output(
                getattr(ctx, "dgrad_out", None), grad_input_shape, dtype, device
            )
            grouped_grad_input = GroupedTensorStorage(
                shape=(total_tokens, self.in_features),
                dtype=dtype,
                num_tensors=num_groups,
                quantizer=None,
                data=grad_input,
                first_dims=split_sizes,
                tensor_offsets=input_tensor_offsets,
            )
            general_grouped_gemm_for_grouped_tensor(
                dist_dgrad_weights if is_dist_weight else ws,
                grouped_dy,
                grouped_grad_input,
                layout="NN",
            )

        # params init for wgrad GEMM
        accumulate_into_main_grad = False
        weight_shape = (self.out_features, self.in_features)
        wgrad_output: Any = None
        grouped_wgrad: Optional[GroupedTensor] = None
        final_weight_grads: list[Optional[torch.Tensor]] = (
            [None] if self.single_grouped_weight else [None] * num_groups
        )

        # Get the right wgrad buffers for grouped gemm.
        # Can be a GroupedTensor or list of tensors based on single_grouped_weight.
        if ctx.weight_requires_grad:
            main_grads = (
                get_main_grad_buffers_for_group(
                    weights, op_label="GroupedLinear", is_dist_weight=is_dist_weight
                )
                if self._accumulate_into_main_grad
                else None
            )
            if self.single_grouped_weight:
                if main_grads is not None:
                    # Main-grad fusion: GEMM writes directly into ``main_grad``
                    # (or ``grad_buffer()`` for distributed weights).
                    # ``overwrite_main_grad`` / distributed weights flip the GEMM's
                    # ``accumulate`` flag to False.
                    main_grad = view_main_grad_as_grouped_buffer(
                        main_grads[0], num_groups, weight_shape, label="GroupedLinear weight"
                    )
                    grouped_wgrad = GroupedTensor.make_grouped_tensor_from_rowwise_data(
                        num_tensors=num_groups,
                        tensor_shape=weight_shape,
                        rowwise_data=main_grad.view(-1),
                        dtype=main_grad.dtype,
                    )
                    accumulate_into_main_grad = get_accumulate_flag_in_param(weights[0])
                else:
                    grouped_wgrad = GroupedTensor.make_grouped_tensor_with_shapes(
                        num_tensors=num_groups,
                        shapes=[weight_shape] * num_groups,
                        quantizer=None,
                        device=device,
                        dtype=weight_grad_dtype(weights, dtype),
                    )
                final_weight_grads[0] = grouped_wgrad.rowwise_data.view(num_groups, *weight_shape)
                wgrad_output = grouped_wgrad
            else:
                if main_grads is not None:
                    final_weight_grads = main_grads
                    accumulate_into_main_grad = get_accumulate_flag_in_param(weights[0])
                else:
                    final_weight_grads = [
                        torch.empty(
                            weight_shape, dtype=weight_grad_dtype(weights, dtype), device=device
                        )
                        for _ in range(num_groups)
                    ]
                wgrad_output = final_weight_grads

        # wgrad GEMM
        delay_wgrad = (
            ctx.weight_requires_grad
            and self.wgrad_store is not None
            and self.wgrad_store.delay_wgrad_compute()
        )
        if ctx.weight_requires_grad:
            wgrad_gemm = functools.partial(
                general_grouped_gemm_for_grouped_tensor,
                layout="NT",
                accumulate=accumulate_into_main_grad,
            )
            if delay_wgrad:
                self.wgrad_store.put([grouped_x, grouped_dy, wgrad_output], wgrad_gemm)
            else:
                wgrad_gemm(grouped_x, grouped_dy, wgrad_output)

        # Distributed weights: finalize (e.g. reduce-scatter) the freshly computed wgrads per shard.
        # The fused path records the wgrad in main_grad and returns None to autograd.
        if ctx.weight_requires_grad and is_dist_weight:
            assert not delay_wgrad, "delayed wgrad unsupported with distributed weights."
            finalize_weight_grads(weights, final_weight_grads)
        # Megatron-LM wgrad fusion: regardless of overwrite vs. accumulate,
        # signal that ``main_grad`` already carries the wgrad and return None
        # so DDP/FSDP hooks do not add a parameter grad again.
        if ctx.weight_requires_grad and (is_dist_weight or self._accumulate_into_main_grad):
            final_weight_grads = mark_wgrads_accumulated(weights)
        elif ctx.weight_requires_grad and delay_wgrad:
            final_weight_grads = [None] if self.single_grouped_weight else [None] * num_groups

        # Assemble grad params in parameter registration order and return.
        if not has_bias:
            grad_params = final_weight_grads
        elif self.single_grouped_bias:
            grad_params = final_weight_grads + final_bias_grads
        else:
            if self.single_grouped_weight:
                grad_params = final_bias_grads + final_weight_grads
            else:
                grad_params = final_weight_grads + final_bias_grads

        grad_extra = (None, grad_scales) if self._scale_bias else (None,)
        return grad_input, [grad_params], [grad_extra]
