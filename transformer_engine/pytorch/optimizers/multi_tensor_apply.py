# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Multi-tensor apply entry."""
import torch
from torch.distributed._tensor import DTensor


class MultiTensorApply:  # pylint: disable=too-few-public-methods
    """Multi-tensor apply entry."""

    def __init__(self, chunk_size):
        self.chunk_size = chunk_size

    def __call__(self, op, noop_flag_buffer, tensor_lists, *args):
        tensor_cls = torch.Tensor
        for ts in tensor_lists:
            for j, t in enumerate(ts):
                if type(t) is not tensor_cls and isinstance(t, DTensor):
                    ts[j] = t._local_tensor

        first_list = tensor_lists[0]
        expected_len = len(first_list)
        if any(len(tensors) != expected_len for tensors in tensor_lists):
            raise RuntimeError("Expected aligned multi-tensor lists.")
        if expected_len == 0:
            return None

        has_empty = False
        for tensor in first_list:
            if tensor.numel() == 0:
                has_empty = True
                break
        if has_empty:
            keep_slot = [tensor.numel() > 0 for tensor in first_list]
            for i, tensors in enumerate(tensor_lists):
                tensor_lists[i] = [tensor for tensor, keep in zip(tensors, keep_slot) if keep]
            if not tensor_lists[0]:
                return None

        return op(self.chunk_size, noop_flag_buffer, tensor_lists, *args)


multi_tensor_applier = MultiTensorApply(2048 * 32)
