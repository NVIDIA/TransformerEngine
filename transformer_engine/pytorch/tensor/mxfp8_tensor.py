# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Tensor class with MXFP8 data"""

from __future__ import annotations
from collections.abc import Iterable
import math
from typing import Optional, Tuple, Union, Any, Dict
import warnings

import torch
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
import transformer_engine_torch as tex

from transformer_engine.pytorch.device import te_device_type
from transformer_engine.common.recipe import MXFP8BlockScaling, Recipe
from ..constants import MXFP8_BLOCK_SCALING_SIZE, DType
from ..utils import ceil_div, devices_match, round_up_to_nearest_multiple
from .storage.mxfp8_tensor_storage import MXFP8TensorStorage, _FromMXFP8Func
from ..quantized_tensor import QuantizedTensor, Quantizer
from ..dynamo import register_value_opaque_quantizer
from ._quantization_helpers import safe_quantized_repr

aten = torch.ops.aten


class MXFP8Quantizer(Quantizer):
    """Builder class for FP8 tensors with MX block scaling

    High-precision tensors (e.g. in FP32 or BF16) are quantized by
    dividing them into groups of 32 elements, each scaled and cast
    separately using current data.

    """

    dtype: DType
    with_2d_quantization: bool

    def __init__(
        self,
        fp8_dtype: Union[DType, tex.DType],
        *,
        rowwise: bool = True,
        columnwise: bool = True,
        with_2d_quantization: bool = False,
    ) -> None:
        super().__init__(rowwise=rowwise, columnwise=columnwise)
        self.dtype = DType.cast(fp8_dtype)
        self.with_2d_quantization = with_2d_quantization

    def copy(self) -> MXFP8Quantizer:
        """Create shallow copy"""

        quantizer = MXFP8Quantizer(
            fp8_dtype=self.dtype,
            rowwise=self.rowwise_usage,
            columnwise=self.columnwise_usage,
            with_2d_quantization=self.with_2d_quantization,
        )
        quantizer.internal = self.internal
        quantizer.optimize_for_gemm = self.optimize_for_gemm

        return quantizer

    # ----- TensorSpec / pure-Python allocation -----

    def storage_metadata(self, fake_dtype: torch.dtype) -> Dict[str, Any]:
        return {
            "cls": MXFP8TensorStorage if self.internal else MXFP8Tensor,
            "nontensor_kwargs": {
                "fp8_dtype": self.dtype,
                "quantizer": self,
                "with_gemm_swizzled_scales": self.optimize_for_gemm,
                "fake_dtype": fake_dtype,
            },
        }

    def inner_tensor_specs(
        self, shape: Tuple[int, ...]
    ) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        shape = tuple(shape)
        specs: Dict[str, Tuple[Tuple[int, ...], torch.dtype]] = {}
        if self.rowwise_usage:
            specs["_rowwise_data"] = (shape, torch.uint8)
            specs["_rowwise_scale_inv"] = (
                tuple(self.get_scale_shape(shape, columnwise=False)),
                torch.uint8,
            )
        if self.columnwise_usage:
            specs["_columnwise_data"] = (shape, torch.uint8)
            specs["_columnwise_scale_inv"] = (
                tuple(self.get_scale_shape(shape, columnwise=True)),
                torch.uint8,
            )
        return specs

    def update_quantized(
        self,
        src: torch.Tensor,
        dst: QuantizedTensor,
        *,
        noop_flag: Optional[torch.Tensor] = None,
    ) -> QuantizedTensor:

        assert isinstance(dst, MXFP8Tensor), f"Cannot store quantized MXFP8 in {type(dst)} type."

        # Make sure input is in expected format
        if not devices_match(src.device, dst.device):
            src = src.to(device=dst.device)
        if not src.is_contiguous():
            src = src.contiguous()

        # Launch cast kernel
        tex.quantize(src, self, dst, noop_flag)

        # Update FP8 dtype
        dst._fp8_dtype = self.dtype

        return dst

    def quantize_impl(self, tensor: torch.Tensor) -> QuantizedTensor:
        """Quantize tensor implementation"""
        return tex.quantize(tensor, self)

    def supports_quantized_allgather(self, inp: torch.Tensor) -> bool:
        """Whether tensor shape supports quantized all-gather.

        For distributed all-gather with columnwise scaling, the first
        dimension must be aligned to the block size so that no scaling
        block spans across GPU boundaries.
        """
        if len(inp.shape) < 2:
            return False
        if inp.shape[-1] % 16 != 0:
            return False
        if self.columnwise_usage and math.prod(inp.shape[:-1]) % MXFP8_BLOCK_SCALING_SIZE != 0:
            return False
        return True

    def calibrate(self, tensor: torch.Tensor) -> None:
        # TODO(ksivamani): No calibration needed for mxfp8?
        pass

    def get_scale_shape(
        self,
        shape: Iterable[int],
        columnwise: bool,
    ) -> Tuple[int, int]:
        """Calculate the shape of the scaling tensor for MXFP8 1D blockwise quantization.

        This method determines the shape of the scaling tensor needed for blockwise quantization,
        taking into account the input tensor shape and whether columnwise scaling is used.

        Parameters
        ----------
        shape : Iterable[int]
            Shape of the input tensor to be quantized
        columnwise : bool
            Whether to use columnwise scaling (True) or rowwise scaling (False)

        Returns
        -------
        Tuple[int, int]
            Shape of the scaling tensor as (outer_dim, inner_dim)
            For MXFP8 1D blockwise quantization, blocksize is 32
        Swizzle kernel will be performed before GEMM to suit the need of CuBLAS.
        CuBLAS doc: https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout
        """
        if columnwise:
            # Columnwise: scale_inv shape is [ceildiv(prod(shape[:-1]), BLOCK_SIZE), shape[-1]]
            # with padding to multiples of [4, 128]
            return (
                round_up_to_nearest_multiple(
                    ceil_div(math.prod(shape[:-1]), MXFP8_BLOCK_SCALING_SIZE), 4
                ),
                round_up_to_nearest_multiple(shape[-1], 128),
            )
        # Rowwise: scale_inv shape is [prod(shape[:-1]), ceildiv(shape[-1], BLOCK_SIZE)]
        # with padding to multiples of [128, 4]
        return (
            round_up_to_nearest_multiple(math.prod(shape[:-1]), 128),
            round_up_to_nearest_multiple(ceil_div(shape[-1], MXFP8_BLOCK_SCALING_SIZE), 4),
        )

    def get_columnwise_shape(self, rowwise_data_shape: Tuple[int, ...]) -> Tuple[int, ...]:
        """Calculate the shape of the columnwise data for MXFP8 1D blockwise quantization."""
        return rowwise_data_shape

    def create_tensor_from_data(
        self,
        data: torch.Tensor,
        scale_inv: torch.Tensor,
        fake_dtype: torch.dtype,
        fp8_dtype: DType = DType.kFloat8E4M3,
    ) -> MXFP8Tensor:
        """Create a new MXFP8Tensor from data and scale_inv."""
        return MXFP8Tensor(
            shape=data.shape,
            dtype=fake_dtype,
            rowwise_data=data,
            rowwise_scale_inv=scale_inv,
            columnwise_data=None,
            columnwise_scale_inv=None,
            fp8_dtype=fp8_dtype,
            quantizer=self,
            with_gemm_swizzled_scales=False,
            device=data.device,
        )

    def onnx_quantize(self, tensor: torch.Tensor) -> QuantizedTensor:
        if tensor.dtype != torch.float32:
            tensor = tensor.to(dtype=torch.float32)
        data, scale_inv = torch.ops.tex.mxfp8_quantize(tensor)
        return self.create_tensor_from_data(data, scale_inv, fake_dtype=torch.float32)

    def onnx_dequantize(self, tensor: Union[MXFP8TensorStorage, MXFP8Tensor]) -> torch.Tensor:
        if tensor._with_gemm_swizzled_scales:
            raise NotImplementedError(
                "ONNX MXFP8 dequantization is only supported with scales in compact format."
            )
        return torch.ops.tex.mxfp8_dequantize(tensor._rowwise_data, tensor._rowwise_scale_inv)

    def _get_compatible_recipe(self) -> Union[type[Recipe], None]:
        return MXFP8BlockScaling

    def is_requantization_safe(self) -> bool:
        """MXFP8 block scales are derived deterministically from each input."""
        return True


register_value_opaque_quantizer(MXFP8Quantizer)


class MXFP8Tensor(MXFP8TensorStorage, QuantizedTensor):
    """Experimental tensor class with FP8 data

    The tensor presents as having a standard, higher-precision dtype,
    but the data itself is (scaled) FP8. For most tensor operations,
    the data will be cast to the nominal dtype before performing the
    operation.

    Parameters
    ----------
    data : torch.Tensor
          Raw FP8 data in a uint8 tensor
    fp8_dtype : transformer_engine.pytorch.DType or transformer_engine_torch.DType,
                optional, default = kFloat8E4M3 FP8 format. transformer_engine_torch.DType
                is accepted for backward compatibility.
    fp8_scale_inv : torch.Tensor
                   Reciprocal of the scaling factor applied when
                   casting to FP8, i.e. the scaling factor that must
                   be applied when casting from FP8 to higher
                   precision.
    dtype : torch.dtype, default = torch.float32
           Nominal tensor datatype.

    """

    # NOTE: We reorder the *args so that we can instantiate a MXFP8TensorStorage with positional args,
    # which significantly reduces the Pybind11 overhead when calling the constructor from C++.
    def __new__(
        cls,
        *args,
        rowwise_data: Optional[torch.Tensor],
        rowwise_scale_inv: Optional[torch.Tensor],
        columnwise_data: Optional[torch.Tensor],
        columnwise_scale_inv: Optional[torch.Tensor],
        fp8_dtype: DType,
        quantizer: Optional[Quantizer],
        with_gemm_swizzled_scales: bool,
        **kwargs,
    ):
        return super().__new__(
            cls,
            rowwise_data,
            rowwise_scale_inv,
            columnwise_data,
            columnwise_scale_inv,
            fp8_dtype,
            quantizer,
            with_gemm_swizzled_scales,
            *args,
            **kwargs,
        )

    def __repr__(self, *, tensor_contents=None):
        try:
            return f"MXFP8Tensor(fp8_dtype={self._fp8_dtype}, data={self.dequantize()})"
        except Exception as exc:  # pylint: disable=broad-except
            return safe_quantized_repr(self, "MXFP8Tensor", error=exc)

    def dequantize(self, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """
        Construct plain PyTorch tensor from MXFP8Tensor

        By default the resulting tensor's dtype is the
        MXFP8Tensor's nominal dtype.
        """
        # Convert PyTorch dtype to TE dtype
        if dtype is None:
            dtype = self.dtype

        if torch.is_grad_enabled():
            return _FromMXFP8Func.apply(self, dtype)
        return _FromMXFP8Func.forward(None, self, dtype)

    def _build_default_quantizer(self) -> Optional[Quantizer]:
        """Build default quantizer for the tensor"""
        return MXFP8Quantizer(fp8_dtype=self._fp8_dtype)

    def quantize_(
        self,
        tensor: torch.Tensor,
        *,
        noop_flag: Optional[torch.Tensor] = None,
    ) -> MXFP8Tensor:
        """Update FP8 data

        Parameters
        ----------
        tensor: torch.Tensor
            Tensor to copy from
        noop_flag: torch.Tensor, optional
            float32 flag indicating whether to avoid performing update

        """
        if isinstance(tensor, QuantizedTensor):
            return self.quantize_(tensor.dequantize())
        return super().quantize_(tensor, noop_flag=noop_flag)

    def view(self, *shape: Tuple[int]) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring
        return _ViewFunc.apply(self, shape)

    def reshape(self, *shape: Tuple[int]) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring
        return _ReshapeFunc.apply(self, shape)

    def contiguous(
        self,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> MXFP8Tensor:
        """Returns tensor with data in provided memory format
        Returns `self` if data is already in correct memory format.

        """
        if self._rowwise_data is not None and self._rowwise_data.is_contiguous(
            memory_format=memory_format
        ):
            return self
        if self._columnwise_data is not None and self._columnwise_data.is_contiguous(
            memory_format=memory_format
        ):
            return self
        raise ValueError("MXFP8Tensor does not support different memory formats!")

    @staticmethod
    def _can_copy_unswizzled_scale_rows(
        dst_scale: torch.Tensor, src_scale: torch.Tensor, active_rows: int
    ) -> bool:
        """Return whether both scales contain a compatible active row prefix."""
        return (
            dst_scale.ndim == src_scale.ndim == 2
            and dst_scale.shape[1] == src_scale.shape[1]
            and dst_scale.shape[0] >= active_rows
            and src_scale.shape[0] >= active_rows
        )

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func == aten.view.default:
            tensor = args[0]
            shape = args[1]
            if len(shape) < 2 or shape[-1] != tensor.size(-1):
                raise ValueError(
                    f"Attempted to make view with size={tuple(shape)} "
                    f"from MXFP8 tensor with shape={tuple(tensor.size())}."
                )
            rowwise_data_view = None
            columnwise_data_view = None
            if tensor._rowwise_data is not None:
                rowwise_data_view = tensor._rowwise_data.view(shape)
            if tensor._columnwise_data is not None:
                columnwise_data_view = tensor._columnwise_data.view(shape)
            return MXFP8Tensor(
                shape=shape,
                dtype=tensor.dtype,
                rowwise_data=rowwise_data_view,
                rowwise_scale_inv=tensor._rowwise_scale_inv,
                columnwise_data=columnwise_data_view,
                columnwise_scale_inv=tensor._columnwise_scale_inv,
                quantizer=tensor._quantizer,
                requires_grad=False,
                fp8_dtype=tensor._fp8_dtype,
                with_gemm_swizzled_scales=tensor._with_gemm_swizzled_scales,
                device=tensor.device,
            )

        if func == torch.ops.aten.copy_.default:
            dst, src = args[0], args[1]
            if isinstance(src, MXFP8Tensor) and isinstance(dst, MXFP8Tensor):
                if src._rowwise_data is None and dst._rowwise_data is not None:
                    pass
                elif src._columnwise_data is None and dst._columnwise_data is not None:
                    pass
                elif src._with_gemm_swizzled_scales != dst._with_gemm_swizzled_scales:
                    pass
                elif src._fp8_dtype != dst._fp8_dtype or src.shape != dst.shape:
                    src_hp = src.dequantize()
                    if src_hp.shape != dst.shape:
                        src_hp = src_hp.expand_as(dst)
                    return dst.quantize_(src_hp)
                else:
                    copy_args = args[2:]
                    copy_kwargs = kwargs or {}
                    rowwise_rows = math.prod(dst.shape[:-1]) if dst.ndim >= 2 else None
                    columnwise_rows = (
                        ceil_div(rowwise_rows, MXFP8_BLOCK_SCALING_SIZE)
                        if rowwise_rows is not None
                        else None
                    )

                    # Validate both scale pairs before copying any buffers.
                    scale_copies = []
                    for dst_data, dst_scale, src_scale, active_rows in (
                        (
                            dst._rowwise_data,
                            dst._rowwise_scale_inv,
                            src._rowwise_scale_inv,
                            rowwise_rows,
                        ),
                        (
                            dst._columnwise_data,
                            dst._columnwise_scale_inv,
                            src._columnwise_scale_inv,
                            columnwise_rows,
                        ),
                    ):
                        if dst_data is None:
                            continue
                        if dst_scale.shape == src_scale.shape:
                            scale_copies.append((dst_scale, src_scale, None))
                        elif (
                            not dst._with_gemm_swizzled_scales
                            and active_rows is not None
                            and cls._can_copy_unswizzled_scale_rows(
                                dst_scale, src_scale, active_rows
                            )
                        ):
                            scale_copies.append((dst_scale, src_scale, active_rows))
                        else:
                            raise RuntimeError(
                                "Incompatible MXFP8 scale_inv shapes in copy_: "
                                f"dst {tuple(dst_scale.shape)} vs src {tuple(src_scale.shape)} "
                                f"for tensor shape {tuple(dst.shape)}"
                            )

                    if dst._rowwise_data is not None:
                        dst._rowwise_data.copy_(
                            src._rowwise_data.detach(), *copy_args, **copy_kwargs
                        )
                    if dst._columnwise_data is not None:
                        dst._columnwise_data.copy_(
                            src._columnwise_data.detach(), *copy_args, **copy_kwargs
                        )
                    for dst_scale, src_scale, active_rows in scale_copies:
                        src_scale = src_scale.detach()
                        if active_rows is None:
                            dst_scale.copy_(src_scale, *copy_args, **copy_kwargs)
                        else:
                            dst_scale[:active_rows].copy_(
                                src_scale[:active_rows], *copy_args, **copy_kwargs
                            )
                            if dst_scale.shape[0] > active_rows:
                                dst_scale[active_rows:].zero_()
                    return dst

        if func == aten.split.Tensor:
            # With FSDP2, this is called if entire model is
            # initialized on CUDA device and then splitted. Finally
            # the shard needed by the process is used and other
            # splitted shards are discarded.
            tensor = args[0]
            split_size = args[1]
            if "dim" in kwargs:
                dim_to_split = kwargs["dim"]
            else:
                dim_to_split = args[2] if len(args) > 2 else 0

            # Fall back to high-precision if split is non-trivial
            if (
                dim_to_split != 0
                or tensor.size(0) % split_size != 0
                or split_size % MXFP8_BLOCK_SCALING_SIZE != 0
                or tensor._with_gemm_swizzled_scales
            ):
                return super().__torch_dispatch__(func, types, args, kwargs)

            def _split_data(data):
                if data is None:
                    return None
                return data.__torch_dispatch__(
                    func,
                    types,
                    [data] + list(args[1:]),
                    kwargs,
                )

            row_data_splits = _split_data(tensor._rowwise_data)
            col_data_splits = _split_data(tensor._columnwise_data)

            def _split_scale_inv(scale_inv, scale_split_size, pad_multiple):
                if scale_inv is None:
                    return None
                scale_inv_out = list(
                    scale_inv.__torch_dispatch__(
                        func,
                        types,
                        [scale_inv, scale_split_size] + list(args[2:]),
                        kwargs,
                    )
                )
                for idx, split_scale_inv_out in enumerate(scale_inv_out):
                    current_shape = split_scale_inv_out.shape
                    pad_dim0 = (pad_multiple - current_shape[0] % pad_multiple) % pad_multiple
                    if pad_dim0 > 0:
                        scale_inv_out[idx] = torch.nn.functional.pad(
                            split_scale_inv_out, (0, 0, 0, pad_dim0)
                        )
                return scale_inv_out

            row_scale_splits = _split_scale_inv(
                tensor._rowwise_scale_inv,
                split_size,
                128,
            )
            col_scale_splits = _split_scale_inv(
                tensor._columnwise_scale_inv,
                split_size // MXFP8_BLOCK_SCALING_SIZE,
                4,
            )

            ref_splits = row_data_splits if row_data_splits is not None else col_data_splits
            num_splits = len(ref_splits)
            return [
                MXFP8Tensor(
                    shape=(
                        row_data_splits[i].size()
                        if row_data_splits is not None
                        else col_data_splits[i].size()
                    ),
                    dtype=tensor.dtype,
                    rowwise_data=row_data_splits[i] if row_data_splits is not None else None,
                    rowwise_scale_inv=row_scale_splits[i] if row_scale_splits is not None else None,
                    columnwise_data=col_data_splits[i] if col_data_splits is not None else None,
                    columnwise_scale_inv=(
                        col_scale_splits[i] if col_scale_splits is not None else None
                    ),
                    quantizer=tensor._quantizer,
                    requires_grad=False,
                    fp8_dtype=tensor._fp8_dtype,
                    with_gemm_swizzled_scales=False,
                    device=tensor.device,
                )
                for i in range(num_splits)
            ]

        if func == torch.ops.aten.as_strided.default:
            # Applied on unsharded param in FSDP2. In our case, this should be a no-op
            # This is needed for the case where some MXFP8 shards need padding i.e dimension 0
            # of the unsharded param is not a multiple of the world size. If that is the case,
            # we down the dequantization route and weights are allgathered in high precision.
            # If weight doesnt need padding, this is just a no-op.
            tensor = args[0]
            shape = args[1]
            strides = args[2]
            if (
                len(shape) == len(strides) == 2
                and tuple(strides) == (shape[-1], 1)
                and tuple(shape) == tuple(tensor.size())
            ):
                return MXFP8Tensor.make_like(tensor)

        if func == aten.slice.Tensor:
            # FSDP2 needed function.
            # We need slicing for the case where some MXFP8 weight shards need padding i.e dimension 0
            # of the unsharded param is not a multiple of the world size. If that is the case,
            # we down the dequantization route and weights are allgathered in high precision instead.
            # If sharded weight doesnt have padding, this is just a no-op.
            tensor = args[0]
            dim = args[1]
            start = args[2]
            length = args[3]
            if start == 0 and length == tensor.size(dim):
                return MXFP8Tensor.make_like(tensor)

        if func == aten.new_zeros.default:
            rowwise_data = None
            columnwise_data = None
            rowwise_scale_inv = None
            columnwise_scale_inv = None
            tensor = args[0]
            shape = args[1]
            first_dim = math.prod(shape[:-1])
            last_dim = shape[-1]
            # Fall back to high-precision for shapes the quantizer cannot
            # represent. Only last_dim % 16 is required (matches the relaxed
            # C++ quantizer); partial trailing blocks use ceildiv.
            if last_dim % 16 != 0:
                return super().__torch_dispatch__(func, types, args, kwargs)
            rowwise_scale_inv_shape = [
                first_dim,
                round_up_to_nearest_multiple(ceil_div(last_dim, MXFP8_BLOCK_SCALING_SIZE), 4),
            ]
            columnwise_scale_inv_shape = [
                ceil_div(first_dim, MXFP8_BLOCK_SCALING_SIZE),
                round_up_to_nearest_multiple(last_dim, 128),
            ]
            if tensor._rowwise_data is not None:
                rowwise_data = tensor._rowwise_data.__torch_dispatch__(
                    func,
                    types,
                    [tensor._rowwise_data] + list(args[1:]),
                    kwargs,
                )
                rowwise_scale_inv = tensor._rowwise_scale_inv.__torch_dispatch__(
                    func,
                    types,
                    [tensor._rowwise_scale_inv, rowwise_scale_inv_shape] + list(args[2:]),
                    kwargs,
                )
            if tensor._columnwise_data is not None:
                columnwise_data = tensor._columnwise_data.__torch_dispatch__(
                    func,
                    types,
                    [tensor._columnwise_data] + list(args[1:]),
                    kwargs,
                )
                columnwise_scale_inv = tensor._columnwise_scale_inv.__torch_dispatch__(
                    func,
                    types,
                    [tensor._columnwise_scale_inv, columnwise_scale_inv_shape] + list(args[2:]),
                    kwargs,
                )
            return MXFP8Tensor(
                shape=args[1],
                dtype=tensor.dtype,
                rowwise_data=rowwise_data,
                rowwise_scale_inv=rowwise_scale_inv,
                columnwise_data=columnwise_data,
                columnwise_scale_inv=columnwise_scale_inv,
                quantizer=tensor._quantizer,
                requires_grad=False,
                fp8_dtype=tensor._fp8_dtype,
                with_gemm_swizzled_scales=tensor._with_gemm_swizzled_scales,
                device=tensor.device,
            )

        # Default case
        return super().__torch_dispatch__(func, types, args, kwargs)

    def fsdp_pre_all_gather(self, mesh, orig_size, contiguous_orig_stride, module, mp_policy):
        """Functions FSDP2 calls before all-gather of the
        weights for both forward and backward passes.
        Args:
            mesh (torch.distributed.DeviceMesh): DeviceMesh used by FSDP2
            to shard the weights.
            orig_size (torch.Size): Original size of the weight tensor.(For us same as self.shape)
            contiguous_orig_stride (Tuple[int]): Original stride of the weight tensor
            (For us same as self.stride()).
            module (FSDPModule): FSDP module. FSDP wrapped module wrapped using fully_shard
            that contains this MXFP8 tensor.
            mp_policy (MixedPrecisionPolicy): Mixed precision policy used by FSDP2.

        Returns:
            sharded_tensors: Tuple[torch.Tensor, ...]: Tuple of tensors
            that need to be all-gathered.
            metadata: Tuple[Any]: Metadata needed for reconstructing the
            MXFP8Tensor after all-gather.
        """
        # pylint: disable=unused-argument
        from transformer_engine.pytorch.distributed import _get_module_fsdp_state

        # Get FSDP state
        fsdp_state = _get_module_fsdp_state(module)
        param_group = fsdp_state._fsdp_param_group
        if param_group is None:
            raise RuntimeError(
                "FSDP state for this module has no parameter group; "
                "cannot determine reshard_after_forward."
            )
        reshard_after_forward = param_group._reshard_after_forward

        # Remove padding from scale inverses before allgather
        # Rowwise scale_inv should be divisible by [128,4], columnwise by [4, 128]
        rowwise_scale_inv = self._rowwise_scale_inv
        columnwise_scale_inv = self._columnwise_scale_inv
        shape = self.shape
        if self._with_gemm_swizzled_scales:
            raise NotImplementedError(
                "FSDP2 is only supported for MXFP8Tensors with compact scales."
            )
        flattened_in_shape0 = math.prod(shape[:-1])
        if rowwise_scale_inv is not None:
            # Remove padding from rowwise scale_inv
            if rowwise_scale_inv.size(0) != flattened_in_shape0:
                rowwise_scale_inv = rowwise_scale_inv[:flattened_in_shape0]
        if columnwise_scale_inv is not None:
            # Remove padding from columnwise scale_inv
            if flattened_in_shape0 % MXFP8_BLOCK_SCALING_SIZE != 0:
                raise NotImplementedError(
                    "FSDP2 during the backward pass is only supported for MXFP8Tensors with "
                    f"the flattened first dimension divisible by {MXFP8_BLOCK_SCALING_SIZE} "
                    f"and got tensor with shape {shape} with flattened first dimension "
                    f"{flattened_in_shape0}."
                )
            flattened_in_shape0 = math.prod(shape[:-1]) // MXFP8_BLOCK_SCALING_SIZE
            if columnwise_scale_inv.size(0) != flattened_in_shape0:
                columnwise_scale_inv = columnwise_scale_inv[:flattened_in_shape0]

        # If weights are resharded after forward pass, then its enough to send one row/col
        # usage based on whether its forward or backward pass for the allgathered weights.
        # If not resharded after forward pass, the same weights allgathered in forward
        # are used again in backward. And hence if we need the columnwise data/scale_inv,
        # we need to send them as well for allgather in forward pass itself.
        if reshard_after_forward:
            training_state = param_group._training_state
            is_backward_pass = training_state == TrainingState.PRE_BACKWARD
            # Allgather only the necessary tensors based on forward/backward pass
            rowwise_usage = not is_backward_pass
            columnwise_usage = is_backward_pass
            sharded_tensors = (
                (self._columnwise_data, columnwise_scale_inv)
                if is_backward_pass
                else (self._rowwise_data, rowwise_scale_inv)
            )
        else:
            # rowwise usage is always needed for forward pass.
            rowwise_usage = True
            sharded_tensors = (self._rowwise_data, rowwise_scale_inv)
            columnwise_usage = self._quantizer.columnwise_usage
            if columnwise_usage:
                # If weights are not resharded after forward, then both
                # rowwise and columnwise data/scale_inv need to be allgathered.
                sharded_tensors += (self._columnwise_data, columnwise_scale_inv)

        metadata = (self._fp8_dtype, rowwise_usage, columnwise_usage)
        return sharded_tensors, metadata

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: Tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: Optional[MXFP8Tensor] = None,
    ):
        """Functions FSDP2 calls after all-gather of the
        weights for both forward and backward passes.
        Args:
            all_gather_outputs (Tuple[torch.Tensor, ...]): sharded_tensors sent out in fsdp_pre_all_gather from each rank
            are all-gathered and received here as a tuple.
            metadata (Any): metadata sent out in fsdp_pre_all_gather used for reconstructing the MXFP8Tensor.
            param_dtype (torch.dtype): high precision dtype of the MXFP8Tensor.
            out (Optional[torch.Tensor], optional): _description_. Defaults to None.
        Returns:
            Tuple[MXFP8Tensor, Tuple[torch.Tensor, ...]]: Allgathered MXFP8Tensor and tuple of internal tensors
            used by the MXFP8Tensor that was being computed after allgather.
        """
        fp8_dtype, rowwise_usage, columnwise_usage = metadata
        rowwise_data, rowwise_scale_inv = all_gather_outputs[:2] if rowwise_usage else (None, None)
        columnwise_data, columnwise_scale_inv = (
            all_gather_outputs[-2:] if columnwise_usage else (None, None)
        )

        # Add padding to scale_inv tensors to be multiples of [128, 4]for rowwise and [4, 128] for columnwise
        if rowwise_scale_inv is not None:
            # Pad rowwise_scale_inv to be a multiple of [128, 4]
            current_shape = rowwise_scale_inv.shape
            pad_dim0 = (128 - current_shape[0] % 128) % 128
            if pad_dim0 > 0:
                rowwise_scale_inv = torch.nn.functional.pad(rowwise_scale_inv, (0, 0, 0, pad_dim0))

        if columnwise_scale_inv is not None:
            # Pad columnwise_scale_inv to be a multiple of [4, 128]
            current_shape = columnwise_scale_inv.shape
            pad_dim0 = (4 - current_shape[0] % 4) % 4
            if pad_dim0 > 0:
                columnwise_scale_inv = torch.nn.functional.pad(
                    columnwise_scale_inv, (0, 0, 0, pad_dim0)
                )

        if out is not None:
            out._rowwise_data = rowwise_data
            out._rowwise_scale_inv = rowwise_scale_inv
            out._columnwise_data = columnwise_data
            out._columnwise_scale_inv = columnwise_scale_inv
        else:
            # We'll be here when post all gather is called the first time.
            # MXFP8Tensor constructor makes a copy of the quantizer to
            # save as its own quantizer. For the consequent iterations,
            # the same quantizer is used. Copy is needed in the first iteration,
            # since we need different quantizers for sharded and allgathered tensors.
            # and self._quantizer belongs to the sharded parameter.
            out = MXFP8Tensor(
                rowwise_data=rowwise_data,
                rowwise_scale_inv=rowwise_scale_inv,
                columnwise_data=columnwise_data,
                columnwise_scale_inv=columnwise_scale_inv,
                fp8_dtype=fp8_dtype,
                dtype=param_dtype,
                shape=(rowwise_data.shape if rowwise_data is not None else columnwise_data.shape),
                quantizer=self._quantizer,
                with_gemm_swizzled_scales=False,
                device=(
                    rowwise_data.device if rowwise_data is not None else columnwise_data.device
                ),
            )
        out._quantizer.set_usage(rowwise=rowwise_usage, columnwise=columnwise_usage)
        return out, all_gather_outputs

    def __reduce_ex__(self, protocol: int) -> tuple:
        """Custom pickling"""
        return (
            _make_mxfp8_tensor_in_reduce_ex,
            (
                self._rowwise_data,
                self._rowwise_scale_inv,
                self._columnwise_data,
                self._columnwise_scale_inv,
                self._fp8_dtype,
                self.dtype,
                self.shape,
                self._quantizer,
                self._with_gemm_swizzled_scales,
            ),
        )

    @classmethod
    def _make_in_reduce_ex(
        cls,
        rowwise_data: torch.Tensor,
        rowwise_scale_inv: torch.Tensor,
        columnwise_data: torch.Tensor,
        columnwise_scale_inv: torch.Tensor,
        fp8_dtype: DType,
        dtype: torch.dtype,
        shape: torch.Size,
        quantizer: Optional[Quantizer] = None,
        with_gemm_swizzled_scales: bool = False,
    ) -> MXFP8Tensor:
        """This classmethod is kept for backward compatibility only.
        ``__reduce_ex__`` used to point at this classmethod, but bound
        classmethods pickle as ``(getattr, (cls, name))`` which adds an
        extra reduction step to the pickle stream. The current
        ``__reduce_ex__`` references the module-level
        ``_make_mxfp8_tensor_in_reduce_ex`` instead so the pickle stream
        uses a single ``GLOBAL`` opcode. This classmethod is retained so
        that previously pickled ``MXFP8Tensor`` payloads (which still
        reference ``MXFP8Tensor._make_in_reduce_ex``) can still be
        unpickled.
        """
        return _make_mxfp8_tensor_in_reduce_ex(
            rowwise_data,
            rowwise_scale_inv,
            columnwise_data,
            columnwise_scale_inv,
            fp8_dtype,
            dtype,
            shape,
            quantizer,
            with_gemm_swizzled_scales,
        )

    def _get_data(self) -> MXFP8Tensor:
        """Get tensor data property"""
        return super().data

    @torch.no_grad()
    def _set_data(self, tensor: torch.Tensor) -> None:
        """Set tensor data property

        Just takes FP8 data if setting from a MXFP8Tensor. Otherwise
        casts to FP8.

        """

        # Tensor device
        new_device = tensor.device if tensor.device.type == te_device_type() else self.device
        if not devices_match(new_device, tensor.device):
            tensor = tensor.to(device=new_device)

        # Just copy data if other tensor is MXFP8Tensor
        if isinstance(tensor, MXFP8Tensor):
            if (  # pylint: disable=too-many-boolean-expressions
                self.size() != tensor.size()
                or self.stride() != tensor.stride()
                or self.storage_offset() != tensor.storage_offset()
                or self.dtype != tensor.dtype
                or self.layout != tensor.layout
                or not devices_match(self.device, new_device)
            ):
                dummy_tensor = torch.Tensor._make_wrapper_subclass(
                    MXFP8Tensor,
                    tensor.size(),
                    strides=tensor.stride(),
                    storage_offset=tensor.storage_offset(),
                    dtype=tensor.dtype,
                    layout=tensor.layout,
                    requires_grad=tensor.requires_grad,
                    device=new_device,
                )
                # pylint: disable=unnecessary-dunder-call
                super(MXFP8Tensor, type(self)).data.__set__(self, dummy_tensor)

            self._rowwise_data = tensor._rowwise_data
            self._columnwise_data = tensor._columnwise_data
            self._quantizer = tensor._quantizer.copy()
            self._fp8_dtype = tensor._fp8_dtype
            self._rowwise_scale_inv = tensor._rowwise_scale_inv
            self._columnwise_scale_inv = tensor._columnwise_scale_inv
            self._with_gemm_swizzled_scales = tensor._with_gemm_swizzled_scales
            return

        # Quantize to FP8
        assert self._quantizer is not None, "Can't quantize without a quantizer"
        self._quantizer.internal = False
        self.data = self._quantizer.quantize(tensor)
        if self.requires_grad != tensor.requires_grad:
            self.requires_grad_(requires_grad=tensor.requires_grad)

    # Cast to FP8 when setting MXFP8Tensor.data
    data = property(_get_data, _set_data)

    @property
    def device(self):
        """Return the device of the tensor. Define this to avoid expensive PyObject lookups."""
        if self._rowwise_data is not None:
            return self._rowwise_data.device
        if self._columnwise_data is not None:
            return self._columnwise_data.device
        raise RuntimeError("MXFP8Tensor has no data!")

    @property
    def shape(self):
        """Return the shape of the tensor. Define this to avoid expensive PyObject lookups."""
        if self._rowwise_data is not None:
            return self._rowwise_data.shape
        if self._columnwise_data is not None:
            return self._columnwise_data.shape
        return torch.Tensor.size(self)

    @property
    def is_cuda(self):
        """Return whether the tensor is on a CUDA device."""
        if self._rowwise_data is not None:
            return self._rowwise_data.is_cuda
        if self._columnwise_data is not None:
            return self._columnwise_data.is_cuda
        raise RuntimeError("MXFP8Tensor has no data!")


def _make_mxfp8_tensor_in_reduce_ex(
    rowwise_data: torch.Tensor,
    rowwise_scale_inv: torch.Tensor,
    columnwise_data: torch.Tensor,
    columnwise_scale_inv: torch.Tensor,
    fp8_dtype: DType,
    dtype: torch.dtype,
    shape: torch.Size,
    quantizer: Optional[Quantizer] = None,
    with_gemm_swizzled_scales: bool = False,
) -> MXFP8Tensor:
    """Reconstruct an ``MXFP8Tensor`` from its ``__reduce_ex__`` payload."""
    # Infer device from inner buffers so the wrapper subclass stays
    # consistent with its data (CPU after DCP staging deserialize,
    # CUDA after the usual quantize path).
    device = None
    if rowwise_data is not None:
        device = rowwise_data.device
    elif columnwise_data is not None:
        device = columnwise_data.device
    return MXFP8Tensor(
        rowwise_data=rowwise_data,
        rowwise_scale_inv=rowwise_scale_inv,
        fp8_dtype=fp8_dtype,
        columnwise_data=columnwise_data,
        columnwise_scale_inv=columnwise_scale_inv,
        dtype=dtype,
        shape=shape,
        quantizer=quantizer,
        with_gemm_swizzled_scales=with_gemm_swizzled_scales,
        device=device,
    )


class _ViewFunc(torch.autograd.Function):
    """View function

    View the MXFP8Tensor using the provided shape.

    """

    @staticmethod
    def forward(
        ctx,
        tensor: MXFP8Tensor,
        shape: Optional[list[int]] = None,
    ) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring

        # Return input tensor if shape is not provided
        ctx.shape = tensor.shape
        if shape is None:
            return tensor

        # Canonicalize shape
        if not isinstance(shape, Iterable):
            shape = [shape]
        elif len(shape) == 1 and isinstance(shape[0], Iterable):
            shape = shape[0]
        if -1 in shape:
            shape = list(shape)
            d_inferred = -math.prod(ctx.shape) // math.prod(shape)
            for i, d in enumerate(shape):
                if d == -1:
                    shape[i] = d_inferred
                    break
        if shape[-1] != ctx.shape[-1]:
            warnings.warn(
                "MXFP8Tensor does not support reshaping inner dimension. "
                f"(attempted to reshape dims={tuple(tensor.shape)} to {tuple(shape)})"
                "If you are using this for FSDP2 without compiled_autograd_enabled,"
                "then ignore this warning. Since this view is not going to be used anywhere. ",
                stacklevel=2,
            )
            return tensor.dequantize().view(*shape)

        # Construct new tensor if shape is provided
        new_rowwise_data = None
        new_columnwise_data = None
        if tensor._rowwise_data is not None:
            new_rowwise_data = tensor._rowwise_data.view(*shape)
        if tensor._columnwise_data is not None:
            new_columnwise_data = tensor._columnwise_data.view(*shape)
        return MXFP8Tensor(
            shape,
            tensor.dtype,
            rowwise_data=new_rowwise_data,
            rowwise_scale_inv=tensor._rowwise_scale_inv,
            columnwise_data=new_columnwise_data,
            columnwise_scale_inv=tensor._columnwise_scale_inv,
            fp8_dtype=tensor._fp8_dtype,
            quantizer=tensor._quantizer,
            with_gemm_swizzled_scales=tensor._with_gemm_swizzled_scales,
            device=tensor.device,
        )

    @staticmethod
    def backward(
        ctx,
        grad: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], ...]:
        # pylint: disable=missing-function-docstring

        if isinstance(grad, MXFP8Tensor):
            new_data = (
                grad._rowwise_data.view(*ctx.shape) if grad._rowwise_data is not None else None
            )
            if grad._columnwise_data is not None:
                new_columnwise_data = grad._columnwise_data.view(*ctx.shape)
            else:
                new_columnwise_data = None
            dgrad = MXFP8Tensor(
                ctx.shape,
                grad.dtype,
                rowwise_data=new_data,
                rowwise_scale_inv=grad._rowwise_scale_inv,
                columnwise_data=new_columnwise_data,
                columnwise_scale_inv=grad._columnwise_scale_inv,
                fp8_dtype=grad._fp8_dtype,
                quantizer=grad._quantizer,
                with_gemm_swizzled_scales=grad._with_gemm_swizzled_scales,
                device=grad.device,
            )
            return dgrad, None
        return grad.view(ctx.shape), None


class _ReshapeFunc(torch.autograd.Function):
    """Reshape function

    Reshape the MXFP8Tensor using the provided shape.

    """

    @staticmethod
    def forward(
        ctx,
        tensor: MXFP8Tensor,
        shape: Optional[list[int]] = None,
    ) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring

        # Return input tensor if shape is not provided
        ctx.shape = tensor.shape
        if shape is None:
            return tensor

        # Canonicalize shape
        if not isinstance(shape, Iterable):
            shape = [shape]
        elif len(shape) == 1 and isinstance(shape[0], Iterable):
            shape = shape[0]
        if -1 in shape:
            shape = list(shape)
            d_inferred = -math.prod(ctx.shape) // math.prod(shape)
            for i, d in enumerate(shape):
                if d == -1:
                    shape[i] = d_inferred
                    break
        if shape[-1] != ctx.shape[-1]:
            raise RuntimeError(
                "MXFP8Tensor does not support reshaping inner dimension "
                f"(attempted to reshape dims={tuple(tensor.shape)} to {tuple(shape)})"
            )

        # Construct new tensor if shape is provided
        new_rowwise_data = None
        new_columnwise_data = None
        if tensor._rowwise_data is not None:
            new_rowwise_data = tensor._rowwise_data.reshape(*shape)
        if tensor._columnwise_data is not None:
            new_columnwise_data = tensor._columnwise_data.view(*shape)

        return MXFP8Tensor(
            shape,
            tensor.dtype,
            rowwise_data=new_rowwise_data,
            rowwise_scale_inv=tensor._rowwise_scale_inv,
            columnwise_data=new_columnwise_data,
            columnwise_scale_inv=tensor._columnwise_scale_inv,
            fp8_dtype=tensor._fp8_dtype,
            quantizer=tensor._quantizer,
            with_gemm_swizzled_scales=tensor._with_gemm_swizzled_scales,
            device=tensor.device,
        )

    @staticmethod
    def backward(
        ctx,
        grad: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], ...]:
        # pylint: disable=missing-function-docstring

        if isinstance(grad, MXFP8Tensor):
            new_rowwise_data = None
            new_columnwise_data = None
            if grad._rowwise_data is not None:
                new_rowwise_data = grad._rowwise_data.view(*ctx.shape)
            if grad._columnwise_data is not None:
                new_columnwise_data = grad._columnwise_data.view(*ctx.shape)
            dgrad = MXFP8Tensor(
                ctx.shape,
                grad.dtype,
                rowwise_data=new_rowwise_data,
                rowwise_scale_inv=grad._rowwise_scale_inv,
                columnwise_data=new_columnwise_data,
                columnwise_scale_inv=grad._columnwise_scale_inv,
                fp8_dtype=grad._fp8_dtype,
                quantizer=grad._quantizer,
                device=grad.device,
                with_gemm_swizzled_scales=grad._with_gemm_swizzled_scales,
            )
            return dgrad, None
        return grad.view(ctx.shape), None
