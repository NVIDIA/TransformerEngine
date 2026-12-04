..
    Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

    See LICENSE for license information.

activation.h
============

Grouped activation workspace
----------------------------

Grouped GeLU, SiLU, ReLU, Quick GeLU, and Squared ReLU provide workspace-enabled
``_v2`` entry points for forward and backward. These entry points retain the
supported data formats of the corresponding operations and follow the
query/allocate/execute protocol of ``nvte_group_quantize_v2`` (see :doc:`cast`).

.. doxygenfile:: activation.h
