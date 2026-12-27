# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Mixin class holding data specific for Float8BlockwiseQTensor"""

from __future__ import annotations
from collections.abc import Iterable
import math
from typing import Annotated, Optional, Dict, Any, Tuple
import torch

import transformer_engine_torch as tex

from ...quantized_tensor import InnerTensor, QuantizedTensorStorage, Quantizer
from .._quantization_helpers import safe_quantized_repr

from ...constants import TE_DType_To_Torch, DType

from ...utils import _empty_tensor, round_up_to_nearest_multiple


class _FromFloat8BlockwiseFunc(torch.autograd.Function):
    """Cast from Float8 blockwise to other dtype"""

    @staticmethod
    def forward(
        _ctx: Optional[torch.autograd.function.FunctionCtx],  # unused
        tensor: Float8BlockwiseQTensorStorage,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        # pylint: disable=missing-function-docstring
        if dtype is None:
            dtype = tensor._dtype

        if tensor._rowwise_data is not None and tensor._rowwise_data.numel() == 0:
            return torch.empty(tensor.size(), dtype=dtype, device=tensor.device)

        block_len = 128
        if not tensor._is_2D_scaled:
            return tensor._dequantize_vectorwise(dtype=dtype)

        def format_scale_as_logical_shape(q_K, scales, block_len):
            # The GEMM for 2D blocks required padding in the scales.
            derived_scale_k_shape = math.ceil(q_K / block_len)
            _, scale_K = scales.shape
            if derived_scale_k_shape == scale_K:
                return scales
            return scales[:, :derived_scale_k_shape].contiguous()

        q_M, q_K = 1, 1
        if tensor._rowwise_data is not None:
            q = tensor._rowwise_data
            scale_inv = tensor._rowwise_scale_inv
            transpose_output = False
            if len(q.shape) >= 1:
                q_K = q.shape[-1]
            for i in range(len(q.shape) - 1):
                q_M *= q.shape[i]
        else:
            assert tensor._columnwise_data is not None, "No data to dequantize"
            q = tensor._columnwise_data
            scale_inv = tensor._columnwise_scale_inv
            transpose_output = True
            if len(q.shape) >= 1:
                q_M = q.shape[0]
            for i in range(1, len(q.shape)):
                q_K *= q.shape[i]

        orig_shape = q.shape
        q = q.reshape(q_M, q_K)
        formatted_scales = format_scale_as_logical_shape(q_K, scale_inv, block_len)
        assert len(formatted_scales.shape) == 2
        m_tiles, k_tiles = formatted_scales.shape
        unpadded_m, unpadded_k = q_M, q_K
        m_block_len = block_len
        k_block_len = block_len
        if q_M % m_block_len != 0 or q_K % k_block_len != 0:
            m_pad_amount = (m_block_len - (q_M % m_block_len)) % m_block_len
            k_pad_amount = (k_block_len - (q_K % k_block_len)) % k_block_len
            q = torch.nn.functional.pad(
                q, (0, k_pad_amount, 0, m_pad_amount), mode="constant", value=0
            ).contiguous()
        padded_M, padded_K = q.shape
        q_tiled = q.reshape(m_tiles, m_block_len, k_tiles, k_block_len)

        torch_q_dtype = TE_DType_To_Torch[tensor._fp8_dtype]

        result = q_tiled.view(torch_q_dtype).to(torch.float32) * formatted_scales.view(
            m_tiles, 1, k_tiles, 1
        )
        result = result.view(padded_M, padded_K).to(dtype)
        if padded_M != unpadded_m or padded_K != unpadded_k:
            result = result[:unpadded_m, :unpadded_k]
        if len(orig_shape) == 0:
            result = result.reshape([])
        else:
            result = result.reshape(*orig_shape).contiguous()
        if transpose_output:
            return tensor._transpose_dq_columnwise_output(result)
        return result

    @staticmethod
    def backward(
        _ctx: torch.autograd.function.FunctionCtx,  # unused
        grad: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], ...]:
        # pylint: disable=missing-function-docstring
        # Assume that we want gradients in full precision
        return grad, None


class Float8BlockwiseQTensorStorage(QuantizedTensorStorage):
    """Mixin class that holds data attributes of Float8BlockwiseQTensor.

    Float8BlockwiseQTensor inherits from the PyTorch tensor class and this
    mixin class. If this class is instantiated directly, it has the same
    data, lower CPU overhead, and less functionality. It should only
    be instantiated directly for performance-critical internal usage.
    """

    _rowwise_data: Annotated[Optional[torch.Tensor], InnerTensor("rowwise_data")]
    _rowwise_scale_inv: Annotated[Optional[torch.Tensor], InnerTensor("rowwise_scale_inv")]
    _columnwise_data: Annotated[Optional[torch.Tensor], InnerTensor("columnwise_data")]
    _columnwise_scale_inv: Annotated[Optional[torch.Tensor], InnerTensor("columnwise_scale_inv")]
    _quantizer: Quantizer
    _fp8_dtype: DType
    _is_2D_scaled: bool

    def __new__(
        cls,
        rowwise_data: Optional[torch.Tensor],
        rowwise_scale_inv: Optional[torch.Tensor],
        columnwise_data: Optional[torch.Tensor],
        columnwise_scale_inv: Optional[torch.Tensor],
        fp8_dtype: DType,
        quantizer: Quantizer,
        is_2D_scaled: bool,
        *args,
        fake_dtype: Optional[torch.dtype] = None,
        **kwargs,
    ):
        if cls is Float8BlockwiseQTensorStorage:
            instance = object.__new__(cls)
            instance._dtype = fake_dtype if fake_dtype is not None else torch.float32
        else:
            instance = super().__new__(cls, *args, fake_dtype=fake_dtype, **kwargs)
        instance._rowwise_data = rowwise_data
        instance._columnwise_data = columnwise_data
        instance._quantizer = quantizer.copy() if quantizer is not None else None
        instance._fp8_dtype = DType(fp8_dtype)
        instance._rowwise_scale_inv = rowwise_scale_inv
        instance._columnwise_scale_inv = columnwise_scale_inv
        instance._is_2D_scaled = is_2D_scaled

        return instance

    def clear(self):
        """Deallocate this tensor's memory. Typically not needed and must be used carefully."""
        for t in (
            self._rowwise_data,
            self._columnwise_data,
            self._rowwise_scale_inv,
            self._columnwise_scale_inv,
        ):
            if t is not None:
                t.data = _empty_tensor()

    def copy_from_storage(self, src: QuantizedTensorStorage) -> None:
        """Copy data buffers from another Float8BlockwiseQTensorStorage."""
        if not isinstance(src, Float8BlockwiseQTensorStorage):
            raise TypeError("copy_from_storage expects Float8BlockwiseQTensorStorage")
        if self._fp8_dtype != src._fp8_dtype:
            raise RuntimeError("FP8 dtype mismatch in copy_from_storage")
        if self._is_2D_scaled != src._is_2D_scaled:
            raise RuntimeError("Scale layout mismatch in copy_from_storage")

        def _copy_optional(dst: Optional[torch.Tensor], src_tensor: Optional[torch.Tensor]):
            if dst is not None and src_tensor is not None:
                dst.copy_(src_tensor)

        _copy_optional(self._rowwise_data, src._rowwise_data)
        _copy_optional(self._columnwise_data, src._columnwise_data)
        _copy_optional(self._rowwise_scale_inv, src._rowwise_scale_inv)
        _copy_optional(self._columnwise_scale_inv, src._columnwise_scale_inv)

    def get_metadata(self) -> Dict[str, Any]:
        """Get this tensor's metadata."""
        return {
            "rowwise_data": self._rowwise_data,
            "rowwise_scale_inv": self._rowwise_scale_inv,
            "columnwise_data": self._columnwise_data,
            "columnwise_scale_inv": self._columnwise_scale_inv,
            "fp8_dtype": self._fp8_dtype,
            "quantizer": self._quantizer,
            "is_2D_scaled": self._is_2D_scaled,
            "fake_dtype": self._dtype,
        }

    def prepare_for_saving(
        self,
    ) -> Tuple[list[Optional[torch.Tensor]], Float8BlockwiseQTensorStorage]:
        """
        Prepare the tensor base for saving for backward
        """
        tensors = [
            self._rowwise_data,
            self._columnwise_data,
            self._rowwise_scale_inv,
            self._columnwise_scale_inv,
        ]
        self._rowwise_data = None
        self._columnwise_data = None
        self._rowwise_scale_inv = None
        self._columnwise_scale_inv = None
        return tensors, self

    def restore_from_saved(
        self, tensors: list[Optional[torch.Tensor]]
    ) -> list[Optional[torch.Tensor]]:
        """Restore the tensor base data from the saved tensors list."""
        self._rowwise_data = tensors[0]
        self._columnwise_data = tensors[1]
        self._rowwise_scale_inv = tensors[2]
        self._columnwise_scale_inv = tensors[3]
        return tensors[4:]

    def get_data_tensors(self, rowwise_data: bool = True, columnwise_data: bool = True):
        """Get this Tensor's data."""
        if rowwise_data and columnwise_data:
            return self._rowwise_data, self._columnwise_data
        if rowwise_data:
            return self._rowwise_data
        if columnwise_data:
            return self._columnwise_data
        raise ValueError("No data to get, both rowwise_data and columnwise_data are False")

    def _transpose_dq_columnwise_output(self, columnwise_dq: torch.Tensor) -> torch.Tensor:
        """Takes dequantized columnwise data and permutes to a rowwise shape"""
        if columnwise_dq.dim() < 2:
            return columnwise_dq
        permute_dims = list(range(1, columnwise_dq.dim()))
        permute_dims.append(0)
        return torch.permute(columnwise_dq, tuple(permute_dims)).contiguous()

    def _dequantize_vectorwise(self, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        if dtype is None:
            dtype = self._dtype
        block_len = 128

        q_M, q_K = 1, 1
        if self._rowwise_data is not None:
            q = self._rowwise_data
            scale_inv = self._rowwise_scale_inv
            transpose_output = False
            if len(q.shape) >= 1:
                q_K = q.shape[-1]
            for i in range(len(q.shape) - 1):
                q_M *= q.shape[i]
            inner_q_dimension_tiled = True
            scales_tiled_dim, scales_untiled_dim = scale_inv.shape
        else:
            assert self._columnwise_data is not None, "No data to dequantize"
            q = self._columnwise_data
            scale_inv = self._columnwise_scale_inv
            scales_tiled_dim, scales_untiled_dim = scale_inv.shape
            inner_q_dimension_tiled = True
            transpose_output = True
            if len(q.shape) >= 1:
                q_M = q.shape[0]
            for i in range(1, len(q.shape)):
                q_K *= q.shape[i]

        orig_shape = q.shape
        q = q.reshape(q_M, q_K)
        if inner_q_dimension_tiled:
            if q_K % block_len != 0:
                k_pad_amount = (block_len - (q_K % block_len)) % block_len
                q = torch.nn.functional.pad(
                    q, (0, k_pad_amount, 0, 0), mode="constant", value=0
                ).contiguous()
            padded_M, padded_K = q.shape
            q_tiled = q.reshape(q_M, scales_tiled_dim, block_len)
        else:
            if q_M % block_len != 0:
                m_pad_amount = (block_len - (q_M % block_len)) % block_len
                q = torch.nn.functional.pad(
                    q, (0, 0, 0, m_pad_amount), mode="constant", value=0
                ).contiguous()
            padded_M, padded_K = q.shape
            q_tiled = q.reshape(scales_tiled_dim, block_len, q_K)
        if scales_untiled_dim > q_M:
            # untiled scale dimension is 4 element aligned.
            scale_inv = scale_inv[:, :q_M].contiguous()
        dq_scale = scale_inv.transpose(-2, -1).contiguous().reshape(q_M, scales_tiled_dim, 1)
        torch_q_dtype = TE_DType_To_Torch[self._fp8_dtype]
        result = q_tiled.view(torch_q_dtype).to(torch.float32) * dq_scale
        if padded_M != q_M or padded_K != q_K:
            result = result.reshape(padded_M, padded_K)[:q_M, :q_K]
        result = result.to(dtype)
        if len(orig_shape) == 0:
            result = result.reshape([])
        else:
            result = result.reshape(*orig_shape).contiguous()

        if transpose_output:
            return self._transpose_dq_columnwise_output(result)
        return result

    def dequantize(self, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """
        Construct plain PyTorch tensor from Float8BlockwiseQTensor
        """
        return _FromFloat8BlockwiseFunc.forward(None, self, dtype)

    def size(self, *args, **kwargs):
        # pylint: disable=missing-function-docstring
        if self._rowwise_data is not None:
            return self._rowwise_data.size(*args, **kwargs)
        # Columnwise data is stored transposed, so a dim argument cannot be
        # forwarded to it: rebuild the logical shape first, then index into it.
        dims = self._columnwise_data.shape
        if len(dims) == 2:
            shape = torch.Size((dims[1], dims[0]))
        else:
            shape = torch.Size(tuple(dims[1:]) + (dims[0],))
        dim = args[0] if args else kwargs.get("dim")
        return shape if dim is None else shape[dim]

    def view(self, shape):
        """Reshape the leading (token) dims without dequantizing.

        Mirrors ``MXFP8TensorStorage.view``. Only leading dims may change: block tiling fixes
        the inner dim (1D) or inner two (2D), so scale-inv stays valid. Columnwise data is
        stored transposed, viewed as ``[inner, *leading]``.
        """
        cur_shape = self.size()
        if shape is None or shape == cur_shape:
            return self
        # Canonicalize shape
        if not isinstance(shape, Iterable):
            shape = [shape]
        elif len(shape) == 1 and isinstance(shape[0], Iterable):
            shape = shape[0]
        shape = list(shape)
        if -1 in shape:
            d_inferred = -math.prod(cur_shape) // math.prod(shape)
            for i, d in enumerate(shape):
                if d == -1:
                    shape[i] = d_inferred
                    break
        if shape == list(cur_shape):
            return self

        if self._is_2D_scaled:
            if shape[-2:] != list(cur_shape)[-2:]:
                raise RuntimeError(
                    "Float8BlockwiseQTensorStorage (2D block scaling) cannot reshape the inner "
                    f"two dimensions (attempted {tuple(cur_shape)} -> {tuple(shape)})"
                )
        elif shape[-1] != cur_shape[-1]:
            raise RuntimeError(
                "Float8BlockwiseQTensorStorage (1D block scaling) cannot reshape the inner "
                f"dimension (attempted {tuple(cur_shape)} -> {tuple(shape)})"
            )

        new_rowwise_data = None
        if self._rowwise_data is not None:
            new_rowwise_data = self._rowwise_data.view(*shape)
        new_columnwise_data = None
        if self._columnwise_data is not None:
            new_columnwise_data = self._columnwise_data.view([shape[-1], *shape[:-1]])

        return Float8BlockwiseQTensorStorage(
            new_rowwise_data,
            self._rowwise_scale_inv,
            new_columnwise_data,
            self._columnwise_scale_inv,
            self._fp8_dtype,
            self._quantizer,
            self._is_2D_scaled,
            fake_dtype=self._dtype,
        )

    @property
    def device(self):
        """Return the device of the tensor. Define this to avoid expensive PyObject lookups."""
        if self._rowwise_data is not None:
            return self._rowwise_data.device
        if self._columnwise_data is not None:
            return self._columnwise_data.device
        raise RuntimeError("Float8BlockwiseQTensorStorage has no data!")

    def _create_columnwise(self):
        """
        Update columnwise data and columnwise scale inv. Can only be used when using 2D scaling.
        """
        assert self._is_2D_scaled, "Cannot create columnwise data when not using 2D scaling."

        rowwise_data = self._rowwise_data
        if not rowwise_data.is_contiguous():
            rowwise_data = rowwise_data.contiguous()
        self._columnwise_data = tex.fp8_transpose(
            rowwise_data, self._fp8_dtype, out=self._columnwise_data
        )

        if self._columnwise_scale_inv is None:
            assert self._quantizer is not None, (
                "._quantizer of Float8BlockwiseQTensor cannot be None because all the blockwise "
                "quantized tensors are supposed to be generated from the quantizer."
            )
            columnwise_scale_inv_shape = self._quantizer.get_scale_shape(rowwise_data.shape, True)
            self._columnwise_scale_inv = torch.empty(
                columnwise_scale_inv_shape,
                dtype=self._rowwise_scale_inv.dtype,
                device=self._rowwise_scale_inv.device,
            )
        assert len(self._rowwise_scale_inv.shape) == 2
        assert len(self._columnwise_scale_inv.shape) == 2
        rowwise_scale_inv = self._rowwise_scale_inv
        columnwise_scale_inv = rowwise_scale_inv.transpose(-2, -1)
        h = min(self._columnwise_scale_inv.shape[0], columnwise_scale_inv.shape[0])
        w = min(self._columnwise_scale_inv.shape[1], columnwise_scale_inv.shape[1])
        self._columnwise_scale_inv[0:h, 0:w].copy_(columnwise_scale_inv[0:h, 0:w])

    def _transpose_columnwise_data(self):
        """Plainly transpose the columnwise data and scale inv."""
        if self._columnwise_data is not None:
            # TODO(yuzhongw, tmoon): Figure out why _old_data is not automatically
            # deallocated by GC. Manually deallocating is a temporary hack.
            _old_data = self._columnwise_data
            self._columnwise_data = tex.fp8_transpose(
                self._columnwise_data, self._fp8_dtype, out=None
            )
            _old_data.data = _empty_tensor()
            del _old_data

    def __repr__(self):
        try:
            if self._rowwise_data is not None:
                data = self.dequantize()
                descriptor = "rowwise"
            else:
                data = self.dequantize()
                descriptor = "columnwise"
            return (
                "Float8BlockwiseQTensorStorage("
                f"fp8_dtype={self._fp8_dtype}, "
                f"{descriptor}_scaled_data={data})"
            )
        except Exception as exc:  # pylint: disable=broad-except
            return safe_quantized_repr(
                self,
                "Float8BlockwiseQTensorStorage",
                extras={"is_2D_scaled": self._is_2D_scaled},
                error=exc,
            )

    def update_usage(
        self, rowwise_usage: Optional[bool] = None, columnwise_usage: Optional[bool] = None
    ):
        """
        update_usage can be used to clear out one of two possible copies of the data.
        """

        if rowwise_usage is None:
            rowwise_usage = self._rowwise_data is not None
        if columnwise_usage is None:
            columnwise_usage = self._columnwise_data is not None
        assert (
            columnwise_usage or rowwise_usage
        ), "Must retain some data either columnwise or rowwise"

        if columnwise_usage and rowwise_usage:
            if not self._is_2D_scaled:
                # For 1D scaling, we cannot create columnwise data/scale_inv from rowwise
                # data/scale_inv because their scale values are different.
                assert (
                    self._rowwise_data is not None
                    and self._rowwise_scale_inv is not None
                    and self._columnwise_data is not None
                    and self._columnwise_scale_inv is not None
                ), "Cannot update to rowwise and columnwise usage."
            else:
                # For 2D scaling, if columnwise data/scale_inv is None, we can create them from
                # rowwise data/scale_inv.
                assert (
                    self._rowwise_data is not None and self._rowwise_scale_inv is not None
                ), "Cannot update to rowwise and columnwise usage because rowwise data is None."
                if self._columnwise_data is None or self._columnwise_scale_inv is None:
                    self._create_columnwise()
            return

        if rowwise_usage:
            assert (
                self._rowwise_data is not None and self._rowwise_scale_inv is not None
            ), "Cannot update to rowwise usage."
            self._columnwise_data = None
            self._columnwise_scale_inv = None
            return
        if columnwise_usage:
            assert (
                self._columnwise_data is not None and self._columnwise_scale_inv is not None
            ), "Cannot update to columnwise usage."
            self._rowwise_data = None
            self._rowwise_scale_inv = None
            return

        return

    def get_usages(self) -> Dict[str, bool]:
        """Get the usage of the tensor"""
        return {
            "rowwise": self._rowwise_data is not None,
            "columnwise": self._columnwise_data is not None,
        }

    # ── FSDP2 sub-storage buffer protocol ────────────────────────────
    #
    # Float8Block stores columnwise data N-major (transposed) for the GEMM, so
    # it cannot be dim-0 all-gathered directly. Each direction is made
    # self-contained: the columnwise direction fp8-transposes its own data to
    # M-major for the gather and back on assign, using only its own buffers (no
    # dependency on a rowwise sibling, which in a hybrid tensor may be a
    # different format). Block-scale GEMM alignment padding (round-up-to-4) is
    # stripped before the gather and re-applied after. Only 2D block scaling is
    # supported -- the 1D scale layout has M in dim1, incompatible with FSDP2's
    # dim-0 all-gather.

    _FSDP_BLOCK_LEN = 128

    def _fsdp_logical_mn(self) -> Tuple[int, int]:
        """Flattened ``(M, N)`` of this sub-storage's logical shape."""
        shape = self.size()
        last_dim = shape[-1] if len(shape) > 0 else 1
        leading = 1
        for dim in shape[:-1]:
            leading *= dim
        return leading, last_dim

    def fsdp_buffer_fields(self) -> Tuple[str, ...]:
        """Fields gathered by FSDP2 for Float8 block scaling (2D scaling only)."""
        if not self._is_2D_scaled:
            raise NotImplementedError(
                "FSDP2 for Float8BlockwiseQTensor requires 2D block scaling "
                "(block_scaling_dim=2). 1D block scaling is not supported because "
                "its scale layout has M in dim1, which is incompatible with FSDP2 "
                "dim-0 all-gather."
            )
        fields = []
        if self._rowwise_data is not None:
            fields.extend(("_rowwise_data", "_rowwise_scale_inv"))
        if self._columnwise_data is not None:
            fields.extend(("_columnwise_data", "_columnwise_scale_inv"))
        return tuple(fields)

    def fsdp_extract_buffers(
        self,
    ) -> Tuple[Tuple[Optional[torch.Tensor], ...], Dict[str, Any]]:
        """Extract M-major, alignment-stripped buffers for dim-0 all-gather.

        Rowwise data is already M-major; columnwise data is N-major and is
        fp8-transposed to M-major here (and transposed back in
        :meth:`fsdp_assign_gathered`). The block-scale round-up-to-4 alignment
        padding is stripped so dim-0 concatenation across shards is well-defined.
        """
        names = self.fsdp_buffer_fields()
        has_rowwise = self._rowwise_data is not None
        has_columnwise = self._columnwise_data is not None
        if not has_rowwise and not has_columnwise:
            raise RuntimeError(
                "Float8BlockwiseQTensorStorage has no data buffers to extract for FSDP2."
            )

        block_len = self._FSDP_BLOCK_LEN
        logical_shape = self.size()
        m, n = self._fsdp_logical_mn()
        if m % block_len != 0:
            raise RuntimeError(
                "FSDP2 cannot all-gather a 2-D Float8BlockwiseQTensor whose "
                f"local flattened M dimension ({m}) is not a multiple of {block_len}; "
                "the shard boundary splits a block-scale tile. Choose aligned shard "
                "boundaries or use a supported non-blockwise recipe."
            )
        m_tiles = (m + block_len - 1) // block_len
        last_tiles = (n + block_len - 1) // block_len

        extracted = []
        if has_rowwise:
            # Rowwise scale is (m_tiles, round_up(last_tiles, 4)); m_tiles sits in
            # dim-0 (sharded/gathered) unpadded, the round-up padding is on dim-1
            # (not sharded). Strip dim-1 to the compact tile count.
            row_scale = self._rowwise_scale_inv
            if row_scale is not None and row_scale.size(1) > last_tiles:
                row_scale = row_scale[:, :last_tiles].contiguous()
            extracted.extend((self._rowwise_data, row_scale))

        if has_columnwise:
            # Columnwise data is N-major (N, *leading); flatten to (N, M) before
            # transposing so tex.fp8_transpose (which moves the last dim first)
            # restores M-major (*leading, N) for tensors of any rank >= 2.
            col_data = self._columnwise_data
            if not col_data.is_contiguous():
                col_data = col_data.contiguous()
            data_m = tex.fp8_transpose(col_data.reshape(n, m), self._fp8_dtype, out=None)
            data_m = data_m.reshape(logical_shape)
            # Columnwise scale is (last_tiles, round_up(m_tiles, 4)); transpose to
            # (round_up(m_tiles, 4), last_tiles) and strip dim-0 to m_tiles so the
            # gathered (dim-0) axis is the M-tiles, matching the rowwise layout.
            col_scale = self._columnwise_scale_inv
            if col_scale is not None:
                col_scale = col_scale.transpose(0, 1).contiguous()
                if col_scale.size(0) > m_tiles:
                    col_scale = col_scale[:m_tiles].contiguous()
            extracted.extend((data_m, col_scale))

        if has_rowwise and has_columnwise:
            direction = "both"
        elif has_rowwise:
            direction = "rowwise"
        else:
            direction = "columnwise"

        return tuple(extracted), {"direction": direction, "field_names": names}

    def fsdp_assign_gathered(
        self,
        gathered: Tuple[Optional[torch.Tensor], ...],
        meta: Dict[str, Any],
    ) -> None:
        """Write gathered buffers back, re-applying transpose + scale padding.

        Inverse of :meth:`fsdp_extract_buffers`: rowwise re-pads the scale's
        last-dim alignment; columnwise transposes the M-major gathered data back
        to N-major and re-pads/transposes the scale to the GEMM scale layout
        produced by ``get_scale_shape(..., columnwise=True)``.
        """
        block_len = self._FSDP_BLOCK_LEN
        direction = meta["direction"]
        if direction not in ("rowwise", "columnwise", "both"):
            raise RuntimeError(f"Invalid Float8Block FSDP gather direction: {direction!r}")

        expected_count = 4 if direction == "both" else 2
        if len(gathered) != expected_count:
            raise RuntimeError(
                f"Float8Block FSDP gather direction {direction!r} expects "
                f"{expected_count} buffers, got {len(gathered)}."
            )

        def _validate_pair(data: Optional[torch.Tensor], scale: Optional[torch.Tensor]) -> int:
            """Validate one gathered (data, scale) pair and return flattened M."""
            if data is None or scale is None:
                raise RuntimeError(
                    "Float8Block FSDP gathered data and scale buffers must both be present."
                )
            m_full = 1
            for dim in data.shape[:-1]:
                m_full *= dim
            last_dim = data.size(-1) if data.dim() > 0 else 1
            expected_scale_shape = (
                (m_full + block_len - 1) // block_len,
                (last_dim + block_len - 1) // block_len,
            )
            if tuple(scale.shape) != expected_scale_shape:
                raise RuntimeError(
                    "Float8Block FSDP gathered scale geometry does not match gathered data: "
                    f"got scale shape {tuple(scale.shape)}, expected {expected_scale_shape} "
                    f"for gathered data shape {tuple(data.shape)}."
                )
            return m_full

        row_pair = None
        col_pair = None
        idx = 0
        if direction in ("rowwise", "both"):
            row_data, row_scale = gathered[idx], gathered[idx + 1]
            idx += 2
            _validate_pair(row_data, row_scale)
            row_pair = (row_data, row_scale)

        if direction in ("columnwise", "both"):
            col_data, col_scale = gathered[idx], gathered[idx + 1]
            m_full = _validate_pair(col_data, col_scale)
            col_pair = (col_data, col_scale, m_full)

        if row_pair is not None and col_pair is not None and row_pair[0].shape != col_pair[0].shape:
            raise RuntimeError(
                "Float8Block FSDP gathered rowwise and columnwise data shapes must match: "
                f"got {tuple(row_pair[0].shape)} and {tuple(col_pair[0].shape)}."
            )

        new_row = None
        if row_pair is not None:
            row_data, row_scale = row_pair
            last_dim = row_data.size(-1) if row_data.dim() > 0 else 1
            last_tiles = (last_dim + block_len - 1) // block_len
            pad = round_up_to_nearest_multiple(last_tiles, 4) - last_tiles
            if pad > 0:
                row_scale = torch.nn.functional.pad(row_scale, (0, pad))
            new_row = (row_data, row_scale)

        new_col = None
        if col_pair is not None:
            col_data, col_scale, m_full = col_pair
            # Columnwise: gathered data is M-major (M_full, N); transpose to N-major.
            data_m = col_data if col_data.is_contiguous() else col_data.contiguous()
            col_data_n = tex.fp8_transpose(data_m, self._fp8_dtype, out=None)
            m_tiles_full = (m_full + block_len - 1) // block_len
            # Gathered scale is compact (m_tiles_full, last_tiles); transpose to
            # (last_tiles, m_tiles_full) and re-pad the M-tile dim to multiple of 4.
            scale_t = col_scale.transpose(0, 1).contiguous()
            pad = round_up_to_nearest_multiple(m_tiles_full, 4) - m_tiles_full
            if pad > 0:
                scale_t = torch.nn.functional.pad(scale_t, (0, pad))
            new_col = (col_data_n, scale_t.contiguous())

        if new_row is not None:
            self._rowwise_data, self._rowwise_scale_inv = new_row
        if new_col is not None:
            self._columnwise_data, self._columnwise_scale_inv = new_col
