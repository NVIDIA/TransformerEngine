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
        num_tensors = len(tensor_lists[0])
        if any(len(tensors) != num_tensors for tensors in tensor_lists):
            raise RuntimeError("Expected aligned multi-tensor lists.")

        for ts in tensor_lists:
            for j, t in enumerate(ts):
                if type(t) is not torch.Tensor and isinstance(t, DTensor):
                    ts[j] = t._local_tensor

        first_list = tensor_lists[0]
        if any(tensor.numel() == 0 for tensor in first_list):
            keep_slot = [tensor.numel() > 0 for tensor in first_list]
            for i, tensors in enumerate(tensor_lists):
                tensor_lists[i] = [tensor for tensor, keep in zip(tensors, keep_slot) if keep]

        if not tensor_lists[0]:
            return None

        return op(self.chunk_size, noop_flag_buffer, tensor_lists, *args)


multi_tensor_applier = MultiTensorApply(2048 * 32)
