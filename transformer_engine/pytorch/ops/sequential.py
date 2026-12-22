# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Sequential container for fusible operations."""

from __future__ import annotations
from collections.abc import Iterable, Iterator
from typing import Any, Optional

import torch

from transformer_engine.pytorch.ops.basic import BasicLinear, GroupedLinear
from transformer_engine.pytorch.ops.op import BasicOperation, FusibleOperation
from transformer_engine.pytorch.ops.fuser import OperationFuser


class Sequential(torch.nn.Module):
    """Sequential container for fusible operations.

    This is a drop-in replacement for ``torch.nn.Sequential`` with
    support for fusing ``FusibleOperation`` s.

    Parameters
    ----------
    *args: FusibleOperation or torch.nn.Module
        Neural network modules

    """

    def __init__(
        self,
        *args: FusibleOperation | torch.nn.Module,
    ) -> None:
        super().__init__()

        # List of modules, with fusible operations grouped together
        self._module_groups: Optional[list[OperationFuser | torch.nn.Module]]
        self._module_groups = None

        # Global state of last iteration
        self._last_global_state = None

        # Add modules
        if len(args) == 1 and isinstance(args[0], dict):
            for key, module in args[0].items():
                self.add_module(key, module)
        else:
            for module in args:
                self.append(module)

    def add_module(self, name: str, module: Optional[torch.nn.Module]) -> None:
        # pylint: disable=missing-function-docstring
        self._module_groups = None
        super().add_module(name, module)

    def _get_keys_by_idx(self, idx: int | slice) -> list[str]:
        """Get module keys corresponding to indices"""
        if isinstance(idx, slice):
            return list(self._modules.keys())[idx]
        size = len(self._modules)
        if not -size <= idx < size:
            raise IndexError(f"Attempted to access index {idx}, but there are {size} entries")
        if idx < 0:
            idx += size
        for i, key in enumerate(self._modules.keys()):
            if i == idx:
                return [key]
        raise RuntimeError(f"Could not access index {idx}")

    def _next_key(self) -> str:
        """Key for a newly added module"""
        idx = 0
        for key in self._modules.keys():
            try:
                key_idx = int(key)
            except (ValueError, TypeError):
                pass
            else:
                idx = max(idx, key_idx + 1)
        return str(idx)

    def __getitem__(
        self,
        idx: slice | int,
    ) -> Sequential | torch.nn.Module:
        keys = self._get_keys_by_idx(idx)
        if isinstance(idx, slice):
            out = Sequential()
            out.extend(self._modules[key] for key in keys)
            return out
        return self._modules[keys[0]]

    def __setitem__(self, idx: int, module: torch.nn.Module) -> None:
        self._module_groups = None
        key = self._get_keys_by_idx(idx)[0]
        self._modules[key] = module

    def __delitem__(self, idx: slice | int) -> None:
        self._module_groups = None
        for key in self._get_keys_by_idx(idx):
            del self._modules[key]

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[torch.nn.Module]:
        return iter(self._modules.values())

    def append(self, module: torch.nn.Module) -> Sequential:
        """Add module at the end of the container"""
        self.add_module(self._next_key(), module)
        return self

    def extend(self, modules: Iterable[torch.nn.Module]) -> Sequential:
        """Add modules at the end of the container"""
        for module in modules:
            self.append(module)
        return self

    def insert(self, idx: int, module: torch.nn.Module) -> Sequential:
        """Add modules at a position in the container"""
        self._module_groups = None
        keys = self._get_keys_by_idx(slice(idx, None))
        keys.append(self._next_key())
        for i in reversed(range(1, len(keys))):
            self._modules[keys[i]] = self._modules[keys[i - 1]]
        self._modules[keys[0]] = module
        return self

    def pop(self, idx: slice | int) -> torch.nn.Module:
        """Remove module at a position in the container"""
        out = self[idx]
        del self[idx]
        return out

    def __iadd__(self, modules: Iterable[torch.nn.Modules]) -> Sequential:
        return self.extend(modules)

    def __add__(self, modules: Iterable[torch.nn.Modules]) -> Sequential:
        out = Sequential()
        out.extend(self)
        out.extend(modules)
        return out

    def reset_parameters(self) -> None:
        """Initialize parameter buffers and values"""
        # Fusers cache params, which ops may replace
        self._module_groups = None
        for module in self:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

    @classmethod
    def _make_module_groups(
        cls,
        modules: Iterable[torch.nn.Module],
    ) -> list[OperationFuser | torch.nn.Module]:
        """Make list of modules, with fusible operations grouped together"""

        # Group fusible operations together
        groups = []
        for module in modules:
            if isinstance(module, FusibleOperation):
                if not groups or not isinstance(groups[-1], list):
                    groups.append([])
                groups[-1].append(module)
            else:
                groups.append(module)
        for idx, group in enumerate(groups):
            if isinstance(group, list):
                groups[idx] = OperationFuser(group)

        return groups

    def forward(
        self,
        input: torch.Tensor,  # pylint: disable=redefined-builtin
        *extra_inputs: torch.Tensor,
        op_kwargs: Optional[dict[torch.nn.Module | int, dict[str, Any]]] = None,
        is_first_microbatch: Optional[bool] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Forward pass.

        op_kwargs : optional mapping from a contained op, keyed by module
            or index, to extra keyword arguments forwarded to that op.
            Only fusible operations can be targeted, for example to pass
            preallocated output or grad input buffers to a grouped linear
            or grouped MLP.
        is_first_microbatch : bool, optional
            Enable MXFP8 or NVFP4 weight caching for BasicLinear and GroupedLinear,
            including their fused implementations. Pass True on the first
            microbatch after a weight update or rematerialization and False
            for later microbatches with the same weights. High-precision
            weights cache their quantization. Primary quantized weights retain
            compact scales and cache separate GEMM-swizzled scales. The
            default (None) disables caching. Per-op values in op_kwargs
            override this default, including an explicit None. This does
            not change gradient accumulation. During CUDA graph capture,
            the first use records weight preparation for every replay. With
            CUDA Python bindings, later microbatches on the same stream in
            that capture can reuse the result. Separate captures never share
            operands. Compilation disables caching.
        """

        if is_first_microbatch is not None and not isinstance(is_first_microbatch, bool):
            raise TypeError("is_first_microbatch must be a bool or None")

        # Create module groups if needed
        if self._module_groups is None:
            self._module_groups = self._make_module_groups(self._modules.values())

        # Route op kwargs to each module group's basic ops
        group_op_kwargs = self._resolve_op_kwargs(op_kwargs, is_first_microbatch)

        # Forward pass for each module group
        x = input
        extra_outputs: list[torch.Tensor] = []
        for group_idx, module_group in enumerate(self._module_groups):
            if isinstance(module_group, OperationFuser):
                xs, extra_inputs = (
                    (x,) + extra_inputs[: module_group.num_extra_inputs],
                    extra_inputs[module_group.num_extra_inputs :],
                )
                xs = module_group(*xs, basic_op_kwargs=group_op_kwargs[group_idx])
                if isinstance(xs, tuple):
                    x, ys = xs[0], xs[1:]
                    extra_outputs.extend(ys)
                else:
                    x = xs
            else:
                x = module_group(x)

        if extra_outputs:
            return (x,) + tuple(extra_outputs)
        return x

    def _resolve_op_kwargs(
        self,
        op_kwargs: Optional[dict[torch.nn.Module | int, dict[str, Any]]],
        is_first_microbatch: Optional[bool] = None,
    ) -> list[Optional[list[dict[str, Any]]]]:
        """Map per-op kwargs onto each module group's basic-op kwargs list."""
        group_kwargs: list[Optional[list[dict[str, Any]]]] = [None] * len(self._module_groups)
        if not op_kwargs and is_first_microbatch is None:
            return group_kwargs

        # Construct map from basic-op id to its kwarg dict
        resolved: dict[int, dict[str, Any]] = {}
        for key, kwargs in (op_kwargs or {}).items():
            module = self[key] if isinstance(key, int) else key
            if not isinstance(module, BasicOperation):
                raise ValueError(
                    f"Attempted to provide forward kwargs to {type(module).__name__}, but "
                    "Sequential only allows providing forward kwargs to a BasicOperation."
                )
            resolved[id(module)] = kwargs

        # Slot each op's kwargs into its module group by matching basic-op identity
        for group_idx, module_group in enumerate(self._module_groups):
            if not isinstance(module_group, OperationFuser):
                continue
            # pylint: disable-next=protected-access
            group_kwargs[group_idx] = [{} for _ in module_group._basic_ops]
            # pylint: disable-next=protected-access
            for idx, op in enumerate(module_group._basic_ops):
                kwargs = resolved.pop(id(op), {})
                if is_first_microbatch is not None and isinstance(op, (BasicLinear, GroupedLinear)):
                    kwargs = {"is_first_microbatch": is_first_microbatch, **kwargs}
                group_kwargs[group_idx][idx] = kwargs

        # Any keys left over target an op that is not in this Sequential
        if resolved:
            raise ValueError("op_kwargs contains keys that are not in this Sequential")
        return group_kwargs
