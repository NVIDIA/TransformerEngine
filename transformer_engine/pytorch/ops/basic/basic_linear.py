# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fusible operation for linear layer without bias."""

from __future__ import annotations
from collections.abc import Callable
import contextlib
from dataclasses import dataclass
import math
from typing import Any, Optional

import torch

from ...cpp_extensions import general_gemm
from ...dynamo import TensorOrQuantized, TensorSpec
from ...cpu_offload import is_cpu_offload_enabled, mark_activation_offload
from ...distributed import (
    CudaRNGStatesTracker,
    gather_along_first_dim,
    reduce_scatter_along_first_dim,
)
from ...quantization import FP8GlobalStateManager, QuantizerRole, Recipe
from ...module._common import set_quantizer_amax_reduction_group
from ...module.base import can_fuse_weight_swizzle, quantize_weight
from ...tensor import Quantizer
from ...tensor.float8_tensor import Float8Quantizer
from ...tensor.mxfp8_tensor import MXFP8Quantizer
from ...tensor.nvfp4_tensor import NVFP4Quantizer
from ...tensor.utils import make_tensors_optimized_for_gemm
from ...tensor.storage.float8_tensor_storage import Float8TensorStorage
from ...utils import (
    canonicalize_device,
    canonicalize_dtype,
    clear_tensor_data,
    devices_match,
)
from ..op import BasicOperation
from .._weight_cache import WeightCache
from .._common import (
    get_accumulate_flag_in_param,
    mark_wgrads_accumulated,
    get_main_grad_from_param,
    is_quantized_tensor,
    maybe_autocast_dtype,
    maybe_dequantize,
)


@dataclass(slots=True)
class BasicLinearFwdArgs:
    """Tensor inputs and configuration for the linear forward custom op."""

    input_: TensorOrQuantized
    weight: TensorOrQuantized
    dtype: torch.dtype
    input_requires_grad: bool
    weight_requires_grad: bool
    with_quantized_compute: bool
    backward_override: Optional[str]
    input_quantizer: Optional[Quantizer]
    weight_quantizer: Optional[Quantizer]
    output_quantizer: Optional[Quantizer]
    grad_output_quantizer: Optional[Quantizer]
    grad_input_quantizer: Optional[Quantizer]
    tensor_parallel_mode: Optional[str]
    tensor_parallel_group: Optional[torch.distributed.ProcessGroup]
    tensor_parallel_size: int
    sequence_parallel: bool
    bias: Optional[torch.Tensor] = None


@dataclass(slots=True)
class BasicLinearBwdArgs:
    """Saved tensors and configuration for the linear backward custom op."""

    grad_output: TensorOrQuantized
    input_: Optional[TensorOrQuantized]
    weight: Optional[TensorOrQuantized]
    dtype: torch.dtype
    input_requires_grad: bool
    weight_requires_grad: bool
    with_quantized_compute: bool
    input_quantizer: Optional[Quantizer]
    weight_quantizer: Optional[Quantizer]
    grad_output_quantizer: Optional[Quantizer]
    grad_input_quantizer: Optional[Quantizer]
    tensor_parallel_mode: Optional[str]
    tensor_parallel_group: Optional[torch.distributed.ProcessGroup]
    tensor_parallel_size: int
    sequence_parallel: bool
    grad_weight: Optional[torch.Tensor]
    accumulate_into_grad_weight: bool
    # Original parameter for eager-only main_grad accumulation flags.
    weight_param: Optional[torch.Tensor] = None


def _save_quantized_input(args: BasicLinearFwdArgs) -> bool:
    return (
        args.with_quantized_compute
        and args.backward_override != "high_precision"
        and args.weight_requires_grad
        # Column SP gathers/quantizes a separate tensor; the saved local input
        # is still the caller's tensor and must not be returned as fresh FP8 aux.
        and not (args.tensor_parallel_mode == "column" and args.sequence_parallel)
        and not is_quantized_tensor(args.input_)
    )


def _save_quantized_weight(args: BasicLinearFwdArgs) -> bool:
    return (
        args.with_quantized_compute
        and args.backward_override != "high_precision"
        and args.input_requires_grad
        and not is_quantized_tensor(args.weight)
    )


def _wait_async(handle: Optional[Any]) -> None:
    """Wait for asynchronous communication to finish, if needed"""
    if handle is not None:
        handle.wait()


class BasicLinear(BasicOperation):
    """Apply linear transformation: :math:`y = x A^T`

    This is a drop-in replacement for ``torch.nn.Linear`` with
    ``bias=False``.

    During MXFP8 or NVFP4 training, pass ``is_first_microbatch=True`` to forward
    after each weight update and ``False`` on subsequent microbatches to
    reuse the quantized weight or the GEMM scales of a primary quantized
    weight. Omitting the flag disables caching.

    Parameters
    ----------
    in_features : int
        Inner dimension of input tensor
    out_features : int
        Inner dimension of output tensor
    device : torch.device, default = default CUDA device
        Tensor device
    dtype : torch.dtype, default = default dtype
        Tensor datatype
    tensor_parallel_mode : {None, "column", "row"}, default = None
        Mode for tensor parallelism
    tensor_parallel_group : torch.distributed.ProcessGroup, default = world group
        Process group for tensor parallelism
    sequence_parallel : bool, default = False
        Whether to apply sequence parallelism together with tensor
        parallelism, i.e. distributing input or output tensors along
        outer dimension (sequence or batch dim) when not distributing
        along inner dimension (embedding dim)
    rng_state_tracker_function : callable
        Function that returns ``CudaRNGStatesTracker``, which is used
        for model-parallel weight initialization
    accumulate_into_main_grad : bool, default = False
        Whether to directly accumulate weight gradients into the
        weight's ``main_grad`` attribute instead of relying on PyTorch
        autograd. The weight's ``main_grad`` must be set externally
        and there is no guarantee that ``grad`` will be set or be
        meaningful. This is primarily intended to integrate with
        Megatron-LM. This argument along with weight tensor having
        attribute ``overwrite_main_grad`` set to ``True`` will
        overwrite ``main_grad`` instead of accumulating.
    userbuffers_options, dict, optional
        Options for overlapping tensor-parallel communication with
        compute using Userbuffers. This feature is highly
        experimental.

    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        tensor_parallel_mode: Optional[str] = None,
        tensor_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
        sequence_parallel: bool = False,
        rng_state_tracker_function: Optional[Callable[[], CudaRNGStatesTracker]] = None,
        accumulate_into_main_grad: bool = False,
        userbuffers_options: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self._weight_cache = WeightCache()

        # Weight tensor dimensions
        self.in_features: int = in_features
        self.out_features: int = out_features

        # Weight tensor attributes
        device = canonicalize_device(device)
        dtype = canonicalize_dtype(dtype)
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"Supported dtypes are float32, float16, bfloat16 (got {dtype})")

        # Tensor parallel configuration
        self.tensor_parallel_mode: Optional[str]
        self.tensor_parallel_group: Optional[torch.distributed.ProcessGroup]
        self.tensor_parallel_size: int
        self.sequence_parallel: bool
        self.local_in_features: int
        self.local_out_features: int
        (
            self.tensor_parallel_mode,
            self.tensor_parallel_group,
            self.tensor_parallel_size,
            self.sequence_parallel,
            self.local_in_features,
            self.local_out_features,
        ) = self._canonicalize_tensor_parallelism(
            mode=tensor_parallel_mode,
            process_group=tensor_parallel_group,
            sequence_parallel=sequence_parallel,
            in_features=in_features,
            out_features=out_features,
        )

        # Initialize recipe state if needed for natively quantized weight
        self._with_quantized_weight: bool = FP8GlobalStateManager.with_fp8_parameters()
        if self._with_quantized_weight:
            self.reset_recipe_state(recipe=FP8GlobalStateManager.get_fp8_recipe())

        # Initialize parameters if needed
        weight = torch.empty(
            self.local_out_features,
            self.local_in_features,
            device=device,
            dtype=dtype,
        )
        weight = torch.nn.Parameter(weight)
        self.weight: torch.nn.Parameter
        self.register_parameter("weight", weight)
        self._rng_state_tracker_function: Optional[Callable[[], CudaRNGStatesTracker]]
        self._rng_state_tracker_function = rng_state_tracker_function
        if weight.device.type != "meta":
            self.reset_parameters()

        # Whether to accumulate weight gradient into main_grad
        self._accumulate_into_main_grad: bool = accumulate_into_main_grad

        # Userbuffers options
        self._userbuffers_options: Optional[dict[str, Any]] = userbuffers_options

    @classmethod
    def _canonicalize_tensor_parallelism(
        cls,
        *,
        mode: Optional[str],
        process_group: Optional[torch.distributed.ProcessGroup],
        sequence_parallel: bool,
        in_features: int,
        out_features: int,
    ) -> tuple[
        Optional[str],
        Optional[torch.distributed.ProcessGroup],
        int,
        bool,
        int,
        int,
    ]:
        """Check configuration for tensor parallelism

        Parameters
        ----------
        mode: {None, "column", "row"}
            Mode for tensor parallelism
        process_group: torch.distributed.ProcessGroup
            Process group for tensor parallelism
        sequence_parallel: bool
            Whether to apply sequence parallelism together with tensor
            parallelism, i.e. distributing input or output tensors
            along outer dimension (sequence or batch dim) when not
            distributing along inner dimension (embedding dim)
        in_features: int
            Inner dimension of global input tensor
        out_features: int
            Inner dimension of global output tensor

        Returns
        -------
        mode: {None, "column", "row"}
            Mode for tensor parallelism
        process_group: torch.distributed.ProcessGroup
            Process group for tensor parallelism
        group_size: int
            Size of tensor-parallel process group
        sequence_parallel: bool
            Whether to apply sequence parallelism
        local_in_features: int
            Inner dimension of local input tensor
        local_out_features: int
            Inner dimension of local output tensor

        """

        # Tensor-parallel group size
        if mode is None:
            group_size = 1
        else:
            group_size = torch.distributed.get_world_size(process_group)

        # Disable tensor parallelism if not needed
        if group_size == 1:
            mode = None
            process_group = None
            sequence_parallel = False

        # Determine local tensor dims
        local_in_features = in_features
        local_out_features = out_features
        if mode is None:
            pass
        elif mode == "column":
            # Distribute output tensor
            if out_features % group_size != 0:
                raise ValueError(
                    "Invalid configuration for tensor parallelism "
                    f"({mode=}, {out_features=}, {group_size=})"
                )
            local_out_features //= group_size
        elif mode == "row":
            # Distribute input tensor
            if in_features % group_size != 0:
                raise ValueError(
                    "Invalid configuration for tensor parallelism "
                    f"({mode=}, {in_features=}, {group_size=})"
                )
            local_in_features //= group_size
        else:
            raise ValueError(
                "Supported modes for tensor parallelism are "
                f'`None`, "row", and "column" (got {mode=})'
            )

        return (
            mode,
            process_group,
            group_size,
            sequence_parallel,
            local_in_features,
            local_out_features,
        )

    def num_quantizers(self, mode: str) -> int:
        if mode == "forward":
            return 2
        if mode == "backward":
            return 1
        return 0

    def get_input_quantizer(self) -> Optional[Quantizer]:
        return self.get_quantizer("forward", 0)

    def get_grad_output_quantizer(self) -> Optional[Quantizer]:
        return self.get_quantizer("backward", 0)

    def get_quantizer_roles(self, mode: str) -> Optional[list[QuantizerRole]]:
        name = getattr(self, "name", "") or ""
        if mode == "forward":
            # BasicLinear owns input and weight quantizers.
            # Output quantizer is provided by the next op (as its input quantizer).
            return [
                QuantizerRole(module_type="linear", tensor_type="input", name=name),
                QuantizerRole(module_type="linear", tensor_type="weight", name=name),
            ]
        if mode == "backward":
            # BasicLinear owns grad_output quantizer.
            # Grad_input quantizer is provided by the previous op (as its grad_output quantizer).
            return [QuantizerRole(module_type="linear", tensor_type="grad_output", name=name)]
        return None

    def reset_parameters(self) -> None:
        """Initialize parameter buffers and values"""
        self._weight_cache.clear()

        # Parameter device
        weight = self.weight
        device = weight.device
        if device.type == "meta":
            device = canonicalize_device(None)

        # Allocate buffer if needed
        if is_quantized_tensor(weight):
            weight = torch.empty(
                weight.size(),
                dtype=weight.dtype,
                device=device,
            )
        elif not devices_match(weight.device, device):
            weight = torch.empty_like(weight, device=device)

        # Initialize values
        init_context = contextlib.nullcontext()
        if self._rng_state_tracker_function is not None:
            init_context = self._rng_state_tracker_function().fork()
        with init_context:
            torch.nn.init.kaiming_uniform_(weight, a=math.sqrt(5))

        # Quantize if needed
        if self._with_quantized_weight:
            quantizer = self.get_quantizer("forward", 1)
            if quantizer is None:
                raise RuntimeError(
                    "Tried to quantize weight with deferred initialization "
                    "due to meta device, but no quantizer was available. "
                    "This is most likely because the weight was initialized "
                    "within quantized_model_init, but the forward pass was not "
                    "performed within autocast."
                )
            quantizer.set_usage(
                rowwise=True,
                columnwise=torch.is_grad_enabled(),
            )
            quantizer.internal = False
            with torch.no_grad():
                if is_quantized_tensor(self.weight):
                    # Keep param, which other modules may reference
                    self.weight.quantize_(weight)
                    return
                weight = quantizer(weight)

        # Save updated parameter
        if not isinstance(weight, torch.nn.Parameter):
            weight = torch.nn.Parameter(weight)
        self.weight = weight

    def _apply(self, *args, **kwargs):
        self._weight_cache.clear()
        return super()._apply(*args, **kwargs)

    def pre_fuser_forward(self, *, requires_grad: bool) -> None:
        super().pre_fuser_forward(requires_grad=requires_grad)
        if FP8GlobalStateManager.is_fp8_enabled():
            # Configure quantizer usages
            weight_requires_grad = requires_grad and self.weight.requires_grad
            columnwise_usage = weight_requires_grad
            if FP8GlobalStateManager.get_fp8_recipe().backward_override is not None:
                columnwise_usage = False
            input_quantizer = self.get_quantizer("forward", 0)
            weight_quantizer = self.get_quantizer("forward", 1)
            grad_output_quantizer = self.get_quantizer("backward", 0)
            input_quantizer.set_usage(rowwise=True, columnwise=columnwise_usage)
            weight_quantizer.set_usage(rowwise=True, columnwise=requires_grad)
            grad_output_quantizer.set_usage(rowwise=True, columnwise=columnwise_usage)

    def reset_recipe_state(self, *, recipe: Optional[Recipe]) -> None:
        super().reset_recipe_state(recipe=recipe)

        # Configure input/grad output quantizers
        # Note: These tensors are only used internally. If there is no
        # tensor-parallel communication, they are only used for GEMM.
        input_quantizer = self.get_quantizer("forward", 0)
        grad_output_quantizer = self.get_quantizer("backward", 0)
        if input_quantizer is not None:
            input_quantizer.internal = True
            if not (self.tensor_parallel_mode == "column" and self.sequence_parallel):
                input_quantizer.optimize_for_gemm = True
        if grad_output_quantizer is not None:
            grad_output_quantizer.internal = True
            if not (self.tensor_parallel_mode == "row" and self.sequence_parallel):
                grad_output_quantizer.optimize_for_gemm = True

        # Configure weight quantizer
        # Note: This function may be called in base class constructor,
        # before basic linear attrs have been set.
        weight_quantizer = self.get_quantizer("forward", 1)
        weight = getattr(self, "weight", None)
        if weight_quantizer is not None:
            # Determine if quantized weight is exposed as parameter
            weight_quantizer.internal = not (
                FP8GlobalStateManager.with_fp8_parameters()
                or getattr(self, "_with_quantized_weight", False)
                or is_quantized_tensor(weight)
            )
            # A temporary weight can emit GEMM-ready scales even without a cache.
            # Primary weights and backward overrides still need compact scales.
            if isinstance(weight_quantizer, (MXFP8Quantizer, NVFP4Quantizer)):
                weight_quantizer.optimize_for_gemm = (
                    weight is not None
                    and weight_quantizer.internal
                    and recipe.backward_override is None
                    and can_fuse_weight_swizzle(weight_quantizer, weight)
                )

        # Recipe-specific configuration
        # Note: This function may be called in base class constructor,
        # before any basic linear attrs have been set.
        if recipe is not None:
            if recipe.float8_current_scaling():
                input_quantizer.force_pow_2_scales = recipe.fp8_quant_fwd_inp.power_2_scale
                input_quantizer.amax_epsilon_scales = recipe.fp8_quant_fwd_inp.amax_epsilon
                weight_quantizer.force_pow_2_scales = recipe.fp8_quant_fwd_weight.power_2_scale
                weight_quantizer.amax_epsilon_scales = recipe.fp8_quant_fwd_weight.amax_epsilon
                grad_output_quantizer.force_pow_2_scales = recipe.fp8_quant_bwd_grad.power_2_scale
                grad_output_quantizer.amax_epsilon_scales = recipe.fp8_quant_bwd_grad.amax_epsilon

        # Update quantizer in quantized weight tensor
        if weight_quantizer is not None and is_quantized_tensor(weight):
            if weight._quantizer is not None:
                # Preserve existing usages in weight tensor. Even if a
                # usage is currently unnecessary, the weight tensor
                # may be used elsewhere.
                weight_quantizer.set_usage(
                    rowwise=weight._quantizer.rowwise_usage,
                    columnwise=weight._quantizer.columnwise_usage,
                )
            weight.update_quantizer(weight_quantizer.copy())

    @staticmethod
    def _functional_forward(
        input: torch.Tensor,  # pylint: disable=redefined-builtin
        weight: torch.Tensor,
        *,
        alpha: float = 1.0,
        bias: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,  # pylint: disable=unused-argument
        dtype: Optional[torch.dtype] = None,
        out: Optional[torch.Tensor] = None,
        beta: Optional[float] = None,
        accumulate_into_out: bool = False,
        tensor_parallel_mode: Optional[str] = None,
        tensor_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
        sequence_parallel: bool = False,
        with_quantized_compute: bool = False,
        backward_override: Optional[str] = None,
        input_quantizer: Optional[Quantizer] = None,
        weight_quantizer: Optional[Quantizer] = None,
        output_quantizer: Optional[Quantizer] = None,
        input_requires_grad: bool = True,
        weight_requires_grad: bool = True,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Functional API for forward pass

        Parameters
        ----------
        input: torch.Tensor
            Input tensor
        weight: torch.Tensor
            Weight tensor
        alpha: float, default = 1.0
            Scaling factor applied to the result of the GEMM
        bias: torch.Tensor, optional
            Bias tensor
        device: torch.device, default = default CUDA device
            Tensor device
        dtype: torch.dtype, default = infer from out or weight
            Tensor datatype
        out: torch.Tensor, optional
            Output tensor
        beta: float, optional
            Scaling factor applied to original value of out when accumulating into it
        accumulate_into_out: bool, default = False
            Add result to output tensor instead of overwriting
        tensor_parallel_mode: {None, "column", "row"}, default = None
            Mode for tensor parallelism
        tensor_parallel_group: torch.distributed.ProcessGroup, default = world group
            Process group for tensor parallelism
        sequence_parallel: bool, default = False
            Whether to apply sequence parallelism together with tensor
            parallelism, i.e. distributing input or output tensors
            along outer dimension (sequence or batch dim) when not
            distributing along inner dimension (embedding dim)
        with_quantized_compute: bool, default = False
            Whether to perform compute with quantized data.
        backward_override: {`None`, `"high_precision"`, `"dequantized"`}, default = `None`
            Backward-override policy for quantized compute.
        input_quantizer: Quantizer, optional
            Builder class for quantized input tensor.
        weight_quantizer: Quantizer, optional
            Builder class for quantized weight tensor.
        output_quantizer: Quantizer, optional
            Builder class for quantized output tensor.
        input_requires_grad: bool, default = True
            Whether the loss gradient w.r.t. the input tensor is
            required in the backward pass.
        weight_requires_grad: bool, default = True
            Whether the loss gradient w.r.t. the weight tensor is
            required in the backward pass.

        Returns
        -------
        torch.Tensor
            Output tensor
        torch.Tensor, optional
            Input tensor, ready for use in backward pass. ``None`` is
            returned if loss gradient w.r.t. the weight tensor is not
            required.
        torch.Tensor, optional
            Weight tensor, ready for use in backward pass. ``None`` is
            returned if loss gradient w.r.t. the input tensor is not
            required.

        """

        # Check datatype
        if dtype is None:
            if out is not None and isinstance(out, torch.Tensor):
                dtype = out.dtype
            elif weight is not None and isinstance(weight, torch.Tensor):
                dtype = weight.dtype
            else:
                raise ValueError(
                    "Could not infer dtype from weight nor out and dtype was not provided"
                )
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"Supported dtypes are float32, float16, bfloat16 (got {dtype})")
        if out is not None and out.dtype != dtype:
            raise ValueError(f"Output tensor has invalid dtype (expected {dtype}, got {out.dtype})")

        # Check input tensor
        x_local = input
        x = None
        x_async = None
        with_x_all_gather = tensor_parallel_mode == "column" and sequence_parallel
        if with_quantized_compute:
            if input_quantizer is None:
                raise ValueError("Missing quantizer for input tensor")
            input_quantizer.set_usage(
                rowwise=True,
                columnwise=weight_requires_grad and backward_override is None,
            )
            # Amax reduction group for the input quantizer (column-parallel sequence parallel)
            set_quantizer_amax_reduction_group(
                input_quantizer, tensor_parallel_group if with_x_all_gather else None
            )
            if with_x_all_gather:
                input_quantizer.set_usage(columnwise=False)
                x, x_async = gather_along_first_dim(
                    x_local,
                    tensor_parallel_group,
                    async_op=True,
                    quantizer=input_quantizer,
                )
            else:
                if not is_quantized_tensor(x_local):
                    x_local = input_quantizer(x_local)
                x = x_local
        else:
            x_local = maybe_dequantize(x_local, dtype)

            if with_x_all_gather:
                x, x_async = gather_along_first_dim(
                    x_local,
                    tensor_parallel_group,
                    async_op=True,
                )
            else:
                x = x_local

        # Check weight tensor
        w = weight
        if not with_quantized_compute:
            w = maybe_dequantize(w, dtype)
        elif with_quantized_compute and not is_quantized_tensor(w):
            if weight_quantizer is None:
                raise ValueError("Missing quantizer for weight tensor")
            weight_quantizer.set_usage(
                rowwise=True,
                columnwise=input_requires_grad and backward_override is None,
            )
            w = weight_quantizer(w)

        # Check output tensor
        y = out
        if y is None:
            if not with_quantized_compute:
                output_quantizer = None
            if tensor_parallel_mode == "row":
                output_quantizer = None
        elif is_quantized_tensor(y):
            if not with_quantized_compute:
                raise ValueError("Output tensor is quantized, but quantized compute is not enabled")
            if tensor_parallel_mode == "row":
                raise ValueError(
                    "Output tensor is quantized, "
                    "but row tensor parallelism does not support quantized output"
                )
            if output_quantizer is None:
                output_quantizer = getattr(y, "_quantizer", None)
            if output_quantizer is None:
                raise ValueError("Output tensor is quantized, but quantizer was not provided")
        else:
            output_quantizer = None
        if output_quantizer is not None:
            if not isinstance(output_quantizer, Float8Quantizer):
                raise RuntimeError(
                    "Attempting to generate quantized output tensor with unsupported quantizer"
                )
            output_quantizer.set_usage(rowwise=True, columnwise=False)

        # Check if accumulating into output tensor
        if accumulate_into_out:
            if y is None:
                raise ValueError(
                    "Attempted to accumulate into output tensor without providing output tensor"
                )
            if tensor_parallel_mode == "row":
                raise ValueError(
                    "Accumulating into output tensor is not supported with row tensor parallelism"
                )

        # Synchronize communication for input
        _wait_async(x_async)
        x_async = None

        # Perform GEMM
        y, *_ = general_gemm(
            w,
            x,
            out_dtype=dtype,
            quantization_params=output_quantizer,
            alpha=alpha,
            beta=beta,
            accumulate=accumulate_into_out,
            out=y,
            bias=bias,
        )

        # Reduce tensor-parallel output if needed
        if tensor_parallel_mode == "row":
            if sequence_parallel:
                y, _ = reduce_scatter_along_first_dim(y, tensor_parallel_group)
            else:
                torch.distributed.all_reduce(y, group=tensor_parallel_group)

        # Prepare weight tensor for backward pass
        if input_requires_grad:
            if (
                w is not weight
                and with_quantized_compute
                and is_quantized_tensor(w)
                and backward_override is None
            ):
                w.update_usage(rowwise_usage=False, columnwise_usage=True)
        else:
            w = None

        # Prepare input tensor for backward pass
        if weight_requires_grad:
            if (
                with_quantized_compute
                and is_quantized_tensor(x_local)
                and backward_override is None
            ):
                if not (isinstance(x_local, Float8TensorStorage) and with_x_all_gather):
                    # FP8 does not support all-gather of transpose data
                    x_local.update_usage(rowwise_usage=False, columnwise_usage=True)
        else:
            x_local = None

        return y, x_local, w

    @staticmethod
    def _functional_backward(
        grad_output: torch.Tensor,
        input: Optional[torch.Tensor],  # pylint: disable=redefined-builtin
        weight: Optional[torch.Tensor],
        *,
        grad_input_alpha: Optional[float] = None,
        input_requires_grad: bool = True,
        grad_weight_alpha: Optional[float] = None,
        weight_requires_grad: bool = True,
        device: Optional[torch.device] = None,  # pylint: disable=unused-argument
        dtype: Optional[torch.dtype] = None,
        grad_weight: Optional[torch.Tensor] = None,
        grad_weight_beta: Optional[float] = None,
        accumulate_into_grad_weight: bool = False,
        grad_input: Optional[torch.Tensor] = None,
        grad_input_beta: Optional[float] = None,
        accumulate_into_grad_input: bool = False,
        tensor_parallel_mode: Optional[str] = None,
        tensor_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
        sequence_parallel: bool = False,
        with_quantized_compute: bool = False,
        input_quantizer: Optional[Quantizer] = None,
        weight_quantizer: Optional[Quantizer] = None,
        grad_output_quantizer: Optional[Quantizer] = None,
        grad_input_quantizer: Optional[Quantizer] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Functional API for backward pass

        Parameters
        ----------
        grad_output: torch.Tensor
            Loss gradient w.r.t. output tensor
        input: torch.Tensor, optional
            Input tensor. Required to compute loss gradient w.r.t.
            weight.
        weight: torch.Tensor, optional
            Weight tensor. Required to compute loss gradient w.r.t.
            input.
        grad_input_alpha: float, optional
            Scaling factor applied to the result of the dgrad GEMM
        input_requires_grad: bool
            Whether to compute loss gradient w.r.t. input tensor
        grad_weight_alpha: float, optional
            Scaling factor applied to the result of the wgrad GEMM
        weight_requires_grad: bool
            Whether to compute loss gradient w.r.t. weight tensor
        device: torch.device, default = default CUDA device
            Tensor device
        dtype: torch.dtype, default = default dtype
            Tensor datatype
        grad_weight: torch.Tensor, optional
            Loss gradient w.r.t. weight tensor
        grad_weight_beta: float, optional
            Scaling factor applied to original value of grad_weight when accumulating into it
        accumulate_into_grad_weight: bool, default = False
            Add result to weight grad instead of overwriting
        grad_input: torch.Tensor, optional
            Loss gradient w.r.t. input tensor
        grad_input_beta: float, optional
            Scaling factor applied to original value of grad_input when accumulating into it
        accumulate_into_grad_input: bool, default = False
            Add result to input grad instead of overwriting
        tensor_parallel_mode: {None, "column", "row"}, default = None
            Mode for tensor parallelism
        tensor_parallel_group: torch.distributed.ProcessGroup, default = world group
            Process group for tensor parallelism
        sequence_parallel: bool, default = False
            Whether to apply sequence parallelism together with tensor
            parallelism, i.e. distributing input or output tensors
            along outer dimension (sequence or batch dim) when not
            distributing along inner dimension (embedding dim)
        with_quantized_compute: bool, default = False
            Whether to perform compute with quantized data.
        input_quantizer: Quantizer, optional
            Builder class for quantized input tensor.
        weight_quantizer: Quantizer, optional
            Builder class for quantized weight tensor.
        grad_output_quantizer: Quantizer, optional
            Builder class for quantized loss gradient w.r.t. output
            tensor.
        grad_input_quantizer: dict, optional
            Builder class for quantized loss gradient w.r.t. input
            tensor.

        Returns
        -------
        torch.Tensor
            Loss gradient w.r.t. input tensor
        torch.Tensor
            Loss gradient w.r.t. weight tensor

        """

        # Check datatype
        if dtype is None:
            if isinstance(weight, torch.Tensor):
                dtype = weight.dtype
            elif isinstance(grad_output, torch.Tensor):
                dtype = grad_output.dtype
        dtype = canonicalize_dtype(dtype)
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"Supported dtypes are float32, float16, bfloat16 (got {dtype})")

        # Check grad output tensor
        dy_local = grad_output
        dy = None
        dy_async = None
        with_dy_all_gather = tensor_parallel_mode == "row" and sequence_parallel
        if with_quantized_compute:
            if grad_output_quantizer is None:
                raise ValueError("Missing quantizer for grad output tensor")
            grad_output_quantizer.set_usage(
                rowwise=input_requires_grad,
                columnwise=weight_requires_grad,
            )
            # Amax reduction group for grad output (row-parallel sequence parallel)
            set_quantizer_amax_reduction_group(
                grad_output_quantizer, tensor_parallel_group if with_dy_all_gather else None
            )
            if with_dy_all_gather:
                dy, dy_async = gather_along_first_dim(
                    dy_local,
                    tensor_parallel_group,
                    async_op=True,
                    quantizer=grad_output_quantizer,
                )
            else:
                if not is_quantized_tensor(dy_local):
                    dy_local = grad_output_quantizer(dy_local)
                else:
                    dy_local.update_usage(
                        rowwise_usage=input_requires_grad,
                        columnwise_usage=weight_requires_grad,
                    )
                dy = dy_local
        else:
            dy_local = maybe_dequantize(dy_local, dtype)

            if with_dy_all_gather:
                dy, dy_async = gather_along_first_dim(
                    dy_local,
                    tensor_parallel_group,
                    async_op=True,
                )
            else:
                dy = dy_local

        # Check input tensor
        x = None
        x_async = None
        if weight_requires_grad:
            if input is None:
                raise ValueError("Input tensor is required to compute weight grad")
            x_local = input
            with_x_all_gather = tensor_parallel_mode == "column" and sequence_parallel
            if with_quantized_compute:
                if input_quantizer is None:
                    raise ValueError("Missing quantizer for input tensor")
                input_quantizer.set_usage(rowwise=False, columnwise=True)
                # Amax reduction group for the input quantizer (column-parallel sequence parallel)
                set_quantizer_amax_reduction_group(
                    input_quantizer, tensor_parallel_group if with_x_all_gather else None
                )
                if with_x_all_gather:
                    x, x_async = gather_along_first_dim(
                        x_local,
                        tensor_parallel_group,
                        async_op=True,
                        quantizer=input_quantizer,
                    )
                else:
                    if is_quantized_tensor(x_local):
                        x_local.update_usage(columnwise_usage=True)
                    else:
                        x_local = input_quantizer(x_local)
                    x = x_local
            else:
                x_local = maybe_dequantize(x_local, dtype)

                if with_x_all_gather:
                    x, x_async = gather_along_first_dim(
                        x_local,
                        tensor_parallel_group,
                        async_op=True,
                    )
                else:
                    x = x_local

        # Compute grad input
        dx = None
        dx_async = None
        if input_requires_grad:

            # Check weight tensor
            if weight is None:
                raise ValueError("Weight tensor is required to compute input grad")
            w = weight
            if with_quantized_compute:
                if is_quantized_tensor(w):
                    w.update_usage(columnwise_usage=True)
                else:
                    if weight_quantizer is None:
                        raise ValueError("Missing quantizer for weight tensor")
                    weight_quantizer.set_usage(columnwise=True)
                    w = weight_quantizer(w)
            else:
                w = maybe_dequantize(w, dtype)

            # Synchronize tensor-parallel communication
            _wait_async(dy_async)
            dy_async = None

            # Check grad input tensor
            dx = grad_input
            if dx is None:
                if not with_quantized_compute:
                    grad_input_quantizer = None
                if tensor_parallel_mode == "column":
                    grad_input_quantizer = None
            elif is_quantized_tensor(dx):
                if not with_quantized_compute:
                    raise ValueError(
                        "Grad input tensor is quantized, but quantized compute is not enabled"
                    )
                if tensor_parallel_mode == "column":
                    raise ValueError(
                        "Grad input tensor is quantized, "
                        "but column tensor parallelism does not support quantized grad input"
                    )
                if grad_input_quantizer is None:
                    grad_input_quantizer = getattr(dx, "_quantizer", None)
                if grad_input_quantizer is None:
                    raise ValueError(
                        "Grad input tensor is quantized, but quantizer was not provided"
                    )
            else:
                grad_input_quantizer = None
            if grad_input_quantizer is not None:
                if not isinstance(grad_input_quantizer, Float8Quantizer):
                    raise RuntimeError(
                        "Attempting to generate quantized grad input tensor "
                        "with unsupported quantizer"
                    )
                grad_input_quantizer = grad_input_quantizer.copy()
                grad_input_quantizer.set_usage(rowwise=True, columnwise=False)

            # Check if accumulating into grad input tensor
            if accumulate_into_grad_input:
                if dx is None:
                    raise ValueError(
                        "Attempted to accumulate into grad input tensor "
                        "without providing grad input tensor"
                    )
                if tensor_parallel_mode == "column":
                    raise ValueError(
                        "Accumulating into grad input tensor "
                        "is not supported with column tensor parallelism"
                    )

            # Perform dgrad GEMM
            dx, *_ = general_gemm(
                w,
                dy,
                out_dtype=dtype,
                quantization_params=grad_input_quantizer,
                alpha=grad_input_alpha,
                beta=grad_input_beta,
                accumulate=accumulate_into_grad_input,
                layout="NN",
                out=dx,
                grad=True,
            )

            # Reduce tensor-parallel grad input if needed
            if tensor_parallel_mode == "column":
                if sequence_parallel:
                    dx, dx_async = reduce_scatter_along_first_dim(
                        dx,
                        tensor_parallel_group,
                        async_op=True,
                    )
                else:
                    dx_async = torch.distributed.all_reduce(
                        dx,
                        group=tensor_parallel_group,
                        async_op=True,
                    )

        # Compute grad weight
        dw = None
        if weight_requires_grad:

            # Synchronize tensor-parallel communication
            _wait_async(x_async)
            _wait_async(dy_async)
            x_async = None
            dy_async = None

            # Check grad weight tensor
            dw = grad_weight
            dw_dtype = dtype
            if dw is None:
                if accumulate_into_grad_weight:
                    raise ValueError(
                        "Attempted to accumulate into grad weight tensor "
                        "without providing grad weight tensor"
                    )
            else:
                dw_dtype = dw.dtype

            # Perform wgrad GEMM
            dw, *_ = general_gemm(
                x,
                dy,
                out_dtype=dw_dtype,
                alpha=grad_weight_alpha,
                beta=grad_weight_beta,
                accumulate=accumulate_into_grad_weight,
                layout="NT",
                out=dw,
                grad=True,
            )

        # Clean up and return grads
        _wait_async(dy_async)
        _wait_async(x_async)
        _wait_async(dx_async)
        return dx, dw

    fwd_args_type = BasicLinearFwdArgs
    bwd_args_type = BasicLinearBwdArgs

    def compile_unsupported_reason(self, mode: str) -> Optional[str]:
        if self._accumulate_into_main_grad:
            return "accumulate_into_main_grad"
        if is_cpu_offload_enabled():
            return "CPU offloading"
        return super().compile_unsupported_reason(mode)

    def _get_weight_for_gemm(self, op_kwargs: dict[str, Any]) -> torch.Tensor:
        """Prepare the weight shared by the basic and fused linear forwards."""
        if op_kwargs and op_kwargs.keys() - {"is_first_microbatch"}:
            raise ValueError("BasicLinear forward only accepts is_first_microbatch")
        is_first_microbatch = op_kwargs.get("is_first_microbatch")
        weight = self.weight
        quantizer = self.get_quantizer("forward", 1)
        if (
            is_first_microbatch is None
            or not isinstance(quantizer, (MXFP8Quantizer, NVFP4Quantizer))
            or not FP8GlobalStateManager.is_fp8_enabled()
            or FP8GlobalStateManager.get_fp8_recipe().backward_override is not None
        ):
            self._weight_cache.clear()
            return weight

        def prepare_weight():
            # Fuse swizzling into a temporary weight's quantization. The
            # primary weight and its quantizer must keep compact scales.
            gemm_quantizer = quantizer.copy()
            gemm_quantizer.optimize_for_gemm = not is_quantized_tensor(
                weight
            ) and can_fuse_weight_swizzle(quantizer, weight)
            operand, _ = quantize_weight(tensor=weight, quantizer=gemm_quantizer, cache=True)
            if not operand._with_gemm_swizzled_scales:
                # NVFP4 1D and unaligned casts produce compact scales.
                operand = make_tensors_optimized_for_gemm([operand])[0]
            return operand

        cached = self._weight_cache.get_or_create(
            is_first_microbatch,
            [weight],
            (
                quantizer.dtype,
                quantizer.with_2d_quantization,
                quantizer.columnwise_usage,
                self.training,
            ),
            prepare_weight,
        )
        return weight if cached is None else cached

    def pack_forward_args(
        self,
        basic_op_ctxs,
        input_,
        *,
        prev_op_grad_output_quantizer,
        next_op_input_quantizer,
        basic_op_kwargs,
        **_unused,
    ) -> BasicLinearFwdArgs:
        with_quantized_compute = FP8GlobalStateManager.is_fp8_enabled()
        backward_override = (
            FP8GlobalStateManager.get_fp8_recipe().backward_override
            if with_quantized_compute
            else None
        )
        return BasicLinearFwdArgs(
            input_=input_,
            weight=self._get_weight_for_gemm(basic_op_kwargs[0]),
            dtype=maybe_autocast_dtype(default_dtype=self.weight.dtype),
            input_requires_grad=basic_op_ctxs[0].requires_grad,
            weight_requires_grad=basic_op_ctxs[0].requires_grad and self.weight.requires_grad,
            with_quantized_compute=with_quantized_compute,
            backward_override=backward_override,
            input_quantizer=self.get_quantizer("forward", 0),
            weight_quantizer=self.get_quantizer("forward", 1),
            output_quantizer=next_op_input_quantizer,
            grad_output_quantizer=self.get_quantizer("backward", 0),
            grad_input_quantizer=prev_op_grad_output_quantizer,
            tensor_parallel_mode=self.tensor_parallel_mode,
            tensor_parallel_group=self.tensor_parallel_group,
            tensor_parallel_size=self.tensor_parallel_size,
            sequence_parallel=self.sequence_parallel,
        )

    @classmethod
    def forward_compute(
        cls, args: BasicLinearFwdArgs, *, in_custom_op: bool = False
    ):  # pylint: disable=unused-argument
        """Shared GEMM and saved tensors, optionally with a fused bias epilogue."""
        output, saved_input, saved_weight = cls._functional_forward(
            input=args.input_,
            weight=args.weight,
            bias=args.bias,
            dtype=args.dtype,
            input_requires_grad=args.input_requires_grad,
            weight_requires_grad=args.weight_requires_grad,
            with_quantized_compute=args.with_quantized_compute,
            backward_override=args.backward_override,
            input_quantizer=args.input_quantizer,
            weight_quantizer=args.weight_quantizer,
            output_quantizer=args.output_quantizer,
            tensor_parallel_mode=args.tensor_parallel_mode,
            tensor_parallel_group=args.tensor_parallel_group,
            sequence_parallel=args.sequence_parallel,
        )
        return (
            output,
            [()],
            (
                saved_input if _save_quantized_input(args) else None,
                saved_weight if _save_quantized_weight(args) else None,
            ),
        )

    @classmethod
    def forward_compute_fake(cls, args: BasicLinearFwdArgs):
        shape = list(args.input_.shape)
        shape[-1] = args.weight.shape[0]
        if args.sequence_parallel:
            if args.tensor_parallel_mode == "column":
                shape[0] *= args.tensor_parallel_size
            elif args.tensor_parallel_mode == "row":
                shape[0] //= args.tensor_parallel_size
        output = TensorSpec(
            shape=tuple(shape),
            dtype=args.dtype,
            device=args.input_.device,
            quantizer=(
                args.output_quantizer
                if args.with_quantized_compute and args.tensor_parallel_mode != "row"
                else None
            ),
        )
        saved = []
        for needed, value, quantizer in (
            (_save_quantized_input(args), args.input_, args.input_quantizer),
            (_save_quantized_weight(args), args.weight, args.weight_quantizer),
        ):
            spec = None
            if needed:
                quantizer = quantizer.copy()
                quantizer.set_usage(
                    rowwise=args.backward_override is not None,
                    columnwise=args.backward_override is None,
                )
                spec = TensorSpec(
                    shape=value.shape, dtype=value.dtype, device=value.device, quantizer=quantizer
                )
            saved.append(spec)
        return output, [()], tuple(saved)

    def forward_setup_context(self, basic_op_ctxs, args, aux) -> None:
        ctx = basic_op_ctxs[0]
        if not ctx.requires_grad:
            return
        saved_input, saved_weight = aux
        if saved_input is None and args.weight_requires_grad:
            saved_input = args.input_
        if saved_weight is None and args.input_requires_grad:
            saved_weight = args.weight
        if is_cpu_offload_enabled():
            mark_activation_offload(saved_input)
        ctx.save_for_backward(saved_input, saved_weight)
        ctx.with_quantized_compute = args.with_quantized_compute and args.backward_override is None
        ctx.backward_override = args.backward_override
        ctx.input_quantizer = args.input_quantizer
        ctx.weight_quantizer = args.weight_quantizer
        ctx.grad_output_quantizer = args.grad_output_quantizer
        ctx.grad_input_quantizer = args.grad_input_quantizer
        ctx.dtype = args.dtype
        ctx.input_requires_grad = args.input_requires_grad
        ctx.weight_requires_grad = args.weight_requires_grad

    def pack_backward_args(
        self, basic_op_ctxs, grad_output, **unused  # pylint: disable=unused-argument
    ) -> BasicLinearBwdArgs:
        ctx = basic_op_ctxs[0]
        grad_weight = None
        accumulate_into_grad_weight = False
        if ctx.weight_requires_grad and self._accumulate_into_main_grad:
            grad_weight = get_main_grad_from_param(self.weight, op_label="BasicLinear").detach()
            accumulate_into_grad_weight = get_accumulate_flag_in_param(self.weight)
        return BasicLinearBwdArgs(
            grad_output=grad_output,
            input_=ctx.saved_tensors[0],
            weight=ctx.saved_tensors[1],
            dtype=ctx.dtype,
            input_requires_grad=ctx.input_requires_grad,
            weight_requires_grad=ctx.weight_requires_grad,
            with_quantized_compute=ctx.with_quantized_compute,
            input_quantizer=ctx.input_quantizer,
            weight_quantizer=ctx.weight_quantizer,
            grad_output_quantizer=ctx.grad_output_quantizer,
            grad_input_quantizer=ctx.grad_input_quantizer,
            tensor_parallel_mode=self.tensor_parallel_mode,
            tensor_parallel_group=self.tensor_parallel_group,
            tensor_parallel_size=self.tensor_parallel_size,
            sequence_parallel=self.sequence_parallel,
            grad_weight=grad_weight,
            accumulate_into_grad_weight=accumulate_into_grad_weight,
            weight_param=self.weight if accumulate_into_grad_weight else None,
        )

    @classmethod
    def backward_compute(cls, args: BasicLinearBwdArgs, *, in_custom_op: bool = False):
        dx, dw = cls._functional_backward(
            grad_output=args.grad_output,
            input=args.input_,
            weight=args.weight,
            dtype=args.dtype,
            input_requires_grad=args.input_requires_grad,
            weight_requires_grad=args.weight_requires_grad,
            with_quantized_compute=args.with_quantized_compute,
            input_quantizer=args.input_quantizer,
            weight_quantizer=args.weight_quantizer,
            grad_output_quantizer=args.grad_output_quantizer,
            grad_input_quantizer=args.grad_input_quantizer,
            tensor_parallel_mode=args.tensor_parallel_mode,
            tensor_parallel_group=args.tensor_parallel_group,
            sequence_parallel=args.sequence_parallel,
            grad_weight=args.grad_weight,
            accumulate_into_grad_weight=args.accumulate_into_grad_weight,
        )
        if not in_custom_op:
            clear_tensor_data(args.input_)
            if args.accumulate_into_grad_weight:
                dw = mark_wgrads_accumulated([args.weight_param])[0]
        return dx, [(dw,)], [()]

    @classmethod
    def backward_compute_fake(cls, args: BasicLinearBwdArgs):
        dx = None
        if args.input_requires_grad:
            shape = list(args.grad_output.shape)
            shape[-1] = args.weight.shape[-1]
            if args.sequence_parallel:
                if args.tensor_parallel_mode == "column":
                    shape[0] //= args.tensor_parallel_size
                elif args.tensor_parallel_mode == "row":
                    shape[0] *= args.tensor_parallel_size
            dx = TensorSpec(
                shape=tuple(shape),
                dtype=args.dtype,
                device=args.grad_output.device,
                quantizer=(
                    args.grad_input_quantizer
                    if args.with_quantized_compute and args.tensor_parallel_mode != "column"
                    else None
                ),
            )
            if dx.is_quantized:
                dx.update_usage(rowwise_usage=True, columnwise_usage=False)
        dw = None
        if args.weight_requires_grad:
            dw = TensorSpec(
                shape=(args.grad_output.shape[-1], args.input_.shape[-1]),
                dtype=args.dtype,
                device=args.grad_output.device,
            )
        return dx, [(dw,)], [()]
