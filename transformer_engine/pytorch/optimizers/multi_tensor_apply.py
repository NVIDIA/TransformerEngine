# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Multi-tensor apply entry."""
from torch.distributed._tensor import DTensor


def _unwrap(tensor):
    return tensor._local_tensor if isinstance(tensor, DTensor) else tensor


def _is_linearly_traversable(tensors):
    """Whether the i-th element in memory is the same logical element in every tensor."""
    if all(tensor.is_contiguous() for tensor in tensors):
        return True

    # Otherwise (e.g. channels_last), require one shared layout without gaps or overlaps.
    # Strides of size-1 dimensions are ignored as they never affect addressing.
    layouts = [
        [(stride, size) for size, stride in zip(tensor.shape, tensor.stride()) if size != 1]
        for tensor in tensors
    ]
    if any(layout != layouts[0] for layout in layouts):
        return False
    expected_stride = 1
    for stride, size in sorted(layouts[0]):
        if stride != expected_stride:
            return False
        expected_stride *= size
    return True


def check_multi_tensor_layouts(optimizer_name, tensor_lists):
    """Reject tensors that the multi-tensor kernels would read or write incorrectly.

    The kernels access each tensor linearly from its data pointer, ignoring strides, so
    a view such as a column slice would update memory outside of the view.

    Args:
        optimizer_name (str): Name used in the error message.
        tensor_lists (Sequence[list]): Aligned lists of gradients, parameters and states.
            Empty lists are ignored.
    """
    for tensors in zip(*(tensors for tensors in tensor_lists if tensors)):
        tensors = [_unwrap(tensor) for tensor in tensors]
        if tensors[0].numel() > 0 and not _is_linearly_traversable(tensors):
            layouts = ", ".join(
                f"(shape={tuple(tensor.shape)}, stride={tensor.stride()})" for tensor in tensors
            )
            raise ValueError(
                f"{optimizer_name} does not support non-contiguous parameters, gradients or "
                "optimizer states. Each parameter's tensors must all be contiguous, or be "
                "dense with an identical memory layout. Got the gradient, parameter and state "
                f"layouts {layouts}."
            )


class MultiTensorApply:  # pylint: disable=too-few-public-methods
    """Multi-tensor apply entry."""

    def __init__(self, chunk_size):
        self.chunk_size = chunk_size

    def __call__(self, op, noop_flag_buffer, tensor_lists, *args):
        for i, ts in enumerate(tensor_lists):
            for j, t in enumerate(ts):
                if isinstance(t, DTensor):
                    tensor_lists[i][j] = t._local_tensor

        if any(len(tensors) != len(tensor_lists[0]) for tensors in tensor_lists):
            raise RuntimeError("Expected aligned multi-tensor lists.")

        keep_slot = [tensor.numel() > 0 for tensor in tensor_lists[0]]
        for i, tensors in enumerate(tensor_lists):
            tensor_lists[i] = [tensor for tensor, keep in zip(tensors, keep_slot) if keep]

        if not tensor_lists[0]:
            return None

        return op(self.chunk_size, noop_flag_buffer, tensor_lists, *args)


multi_tensor_applier = MultiTensorApply(2048 * 32)
