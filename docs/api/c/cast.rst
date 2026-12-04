..
    Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

    See LICENSE for license information.

cast.h
======

Grouped quantization workspace
------------------------------

``nvte_group_quantize_v2``, ``nvte_group_dequantize_v2``, and
``nvte_group_requantize_v2`` accept a workspace tensor. Call the operation with a
null workspace data pointer to query its required shape and dtype without
executing. Allocate the buffer, set its data pointer, and call the operation again.

.. code-block:: cpp

   transformer_engine::TensorWrapper workspace;
   nvte_group_quantize_v2(input, output, workspace.data(), config, stream);
   void *buffer = framework_allocate(workspace.shape(), workspace.dtype(), 128);
   workspace.set_rowwise_data(buffer, workspace.dtype(), workspace.shape());
   nvte_group_quantize_v2(input, output, workspace.data(), config, stream);

``framework_allocate`` represents allocation through the application or
framework. This example uses 128-byte alignment. See the workspace contract
of ``nvte_group_quantize_v2`` for alignment, reuse, and lifetime requirements.

.. doxygenfile:: cast.h
