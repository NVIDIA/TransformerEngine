..
    Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

    See LICENSE for license information.

PyTorch
=======

.. autoapiclass:: transformer_engine.pytorch.Linear(in_features, out_features, **kwargs)
  :members: forward, set_tensor_parallel_group

.. autoapiclass:: transformer_engine.pytorch.GroupedLinear(in_features, out_features, bias=True, **kwargs)
  :members: forward, set_tensor_parallel_group

.. autoapiclass:: transformer_engine.pytorch.LayerNorm(hidden_size, eps=1e-5, **kwargs)

.. autoapiclass:: transformer_engine.pytorch.RMSNorm(hidden_size, eps=1e-5, **kwargs)

.. autoapiclass:: transformer_engine.pytorch.LayerNormLinear(in_features, out_features, eps=1e-5, bias=True, **kwargs)
  :members: forward, set_tensor_parallel_group

.. autoapiclass:: transformer_engine.pytorch.LayerNormMLP(hidden_size, ffn_hidden_size, eps=1e-5, bias=True, **kwargs)
  :members: forward, set_tensor_parallel_group

.. autoapiclass:: transformer_engine.pytorch.DotProductAttention(num_attention_heads, kv_channels, **kwargs)
  :members: forward, set_context_parallel_group

.. autoapiclass:: transformer_engine.pytorch.DSv4Attention(hidden_size, q_lora_rank, **kwargs)
  :members: forward

.. autoapiclass:: transformer_engine.pytorch.Compressor(hidden_size, width, ratio, overlap, eps, device, params_dtype, **kwargs)
  :members: forward

.. autoapiclass:: transformer_engine.pytorch.Indexer(hidden_size, q_lora_rank, head_dim, n_heads, top_k, ratio, eps, device, params_dtype, **kwargs)
  :members: forward

.. autoapifunction:: transformer_engine.pytorch.dense_indexer_loss_scores

.. autoapifunction:: transformer_engine.pytorch.dense_indexer_loss_backward

.. autoapiclass:: transformer_engine.pytorch.GatedDeltaNetAttention(num_attention_heads, kv_channels, **kwargs)
  :members: forward, set_context_parallel_group

.. autoapiclass:: transformer_engine.pytorch.GatedDeltaNet2Attention(num_attention_heads, kv_channels, **kwargs)
  :members: forward

.. autoapiclass:: transformer_engine.pytorch.GatedDeltaProductAttention(num_attention_heads, kv_channels, num_householder=1, **kwargs)
  :members: forward

.. autoapiclass:: transformer_engine.pytorch.KimiDeltaAttention(num_attention_heads, kv_channels, **kwargs)
  :members: forward

.. autoapiclass:: transformer_engine.pytorch.MultiheadAttention(hidden_size, num_attention_heads, **kwargs)
  :members: forward, set_context_parallel_group, set_tensor_parallel_group

.. autoapiclass:: transformer_engine.pytorch.TransformerLayer(hidden_size, ffn_hidden_size, num_attention_heads, **kwargs)
  :members: forward, set_context_parallel_group, set_tensor_parallel_group

.. autoapiclass:: transformer_engine.pytorch.dot_product_attention.inference.InferenceParams(max_batch_size, max_sequence_length)
  :members: reset, allocate_memory, pre_step, get_seqlens_pre_step, convert_paged_to_nonpaged, step

.. autoapiclass:: transformer_engine.pytorch.CudaRNGStatesTracker()
  :members: reset, get_states, set_states, add, fork


.. autoapiclass:: transformer_engine.pytorch.autocast(enabled=True, calibrating=False, recipe=None, amax_reduction_group=None)

.. autoapifunction:: transformer_engine.pytorch.quantized_model_init

.. autoapifunction:: transformer_engine.pytorch.checkpoint


.. autoapifunction:: transformer_engine.pytorch.make_graphed_callables

.. autoapifunction:: transformer_engine.pytorch.get_cpu_offload_context

.. autoapifunction:: transformer_engine.pytorch.mark_not_offload

.. autoapiclass:: transformer_engine.pytorch.ManualOffloadSynchronizer

.. autoapifunction:: transformer_engine.pytorch.parallel_cross_entropy

.. autoapifunction:: transformer_engine.pytorch.get_cross_entropy_grad_quantizer

.. autoapifunction:: transformer_engine.pytorch.interleave_glu_tensor

.. autoapifunction:: transformer_engine.pytorch.deinterleave_glu_tensor

Data types
----------

.. autoapiclass:: transformer_engine.pytorch.DType()
  :members: kByte, kInt16, kInt32, kInt64, kFloat32, kFloat16, kBFloat16, kFloat8E4M3, kFloat8E5M2, kFloat8E8M0, kFloat4E2M1, kFloat8UE5M3

Recipe availability
-------------------

.. autoapifunction:: transformer_engine.pytorch.is_fp8_available

.. autoapifunction:: transformer_engine.pytorch.is_mxfp8_available

.. autoapifunction:: transformer_engine.pytorch.is_mxfp4_available

.. autoapifunction:: transformer_engine.pytorch.is_fp8_block_scaling_available

.. autoapifunction:: transformer_engine.pytorch.is_nvfp4_available

.. autoapifunction:: transformer_engine.pytorch.is_bf16_available

.. autoapifunction:: transformer_engine.pytorch.get_cudnn_version

.. autoapifunction:: transformer_engine.pytorch.get_device_compute_capability

.. autoapifunction:: transformer_engine.pytorch.get_default_recipe

Mixture of Experts (MoE) functions
----------------------------------

See :doc:`Mixture of Experts <../features/mixture_of_experts/mixture_of_experts>` for an overview of
how these functions fit together. ``GroupedLinear`` (the grouped GEMM used for the
expert layers) is documented above with the other modules.

.. autoapifunction:: transformer_engine.pytorch.moe_permute

.. autoapifunction:: transformer_engine.pytorch.moe_permute_with_probs

.. autoapifunction:: transformer_engine.pytorch.moe_permute_and_pad_with_probs

.. autoapifunction:: transformer_engine.pytorch.moe_unpermute

.. autoapifunction:: transformer_engine.pytorch.moe_sort_chunks_by_index

.. autoapifunction:: transformer_engine.pytorch.moe_sort_chunks_by_index_with_probs

.. autoapifunction:: transformer_engine.pytorch.router.fused_topk_with_score_function

.. autoapifunction:: transformer_engine.pytorch.router.fused_compute_score_for_moe_aux_loss

.. autoapifunction:: transformer_engine.pytorch.router.fused_topk_with_aux_loss_scores

.. autoapifunction:: transformer_engine.pytorch.router.fused_moe_aux_loss

Expert parallelism
~~~~~~~~~~~~~~~~~~

NCCL-based dispatch and combine for experts sharded across ranks. See
:doc:`Expert parallelism <../features/mixture_of_experts/mixture_of_experts>`.

``MoeDispatch`` and ``MoeCombine`` can wrap the local expert operations in a
``transformer_engine.pytorch.ops.Sequential``. They share an ``EpConfig`` and
an ``EpBuffer``.

.. autoapiclass:: transformer_engine.pytorch.ops.MoeDispatch

.. autoapiclass:: transformer_engine.pytorch.ops.MoeCombine

.. autoapiclass:: transformer_engine.pytorch.ep.EpConfig

.. autoapiclass:: transformer_engine.pytorch.ep.EpSmConfig

.. currentmodule:: transformer_engine.pytorch.ep

.. autoapifunction:: ep_bootstrap

.. currentmodule:: None

.. autoapifunction:: transformer_engine.pytorch.ep.ep_finalize

.. autoapiclass:: transformer_engine.pytorch.ep.EpBuffer

.. autoapifunction:: transformer_engine.pytorch.ep.ep_dispatch

.. autoapifunction:: transformer_engine.pytorch.ep.ep_combine


Communication-computation overlap
---------------------------------

.. autoapifunction:: transformer_engine.pytorch.initialize_ub

.. autoapifunction:: transformer_engine.pytorch.destroy_ub

.. autoapiclass:: transformer_engine.pytorch.UserBufferQuantizationMode
  :members: FP8, NONE


Fine-grained quantization recipes
---------------------------------

.. autoapiclass:: transformer_engine.pytorch.QuantizerRole(module_type="", tensor_type="", name="")


Quantized tensors
-----------------

.. autoapiclass:: transformer_engine.pytorch.QuantizedTensorStorage
   :members: update_usage, prepare_for_saving, restore_from_saved

.. autoapiclass:: transformer_engine.pytorch.QuantizedTensor(shape, dtype, *, requires_grad=False, device=None)
   :members: dequantize, quantize_

.. autoapiclass:: transformer_engine.pytorch.Float8TensorStorage(data, fp8_scale_inv, fp8_dtype, data_transpose=None, quantizer=None)

.. autoapiclass:: transformer_engine.pytorch.MXFP8TensorStorage(rowwise_data, rowwise_scale_inv, columnwise_data, columnwise_scale_inv, fp8_dtype, quantizer)

.. autoapiclass:: transformer_engine.pytorch.Float8BlockwiseQTensorStorage(rowwise_data, rowwise_scale_inv, columnwise_data, columnwise_scale_inv, fp8_dtype, quantizer, is_2D_scaled, data_format)

.. autoapiclass:: transformer_engine.pytorch.NVFP4TensorStorage(rowwise_data, rowwise_scale_inv, columnwise_data, columnwise_scale_inv, amax_rowwise, amax_columnwise, fp4_dtype, quantizer)

.. autoapiclass:: transformer_engine.pytorch.HybridQuantizedTensorStorage(*, rowwise_storage, columnwise_storage, quantizer, fake_dtype=None)

.. autoapiclass:: transformer_engine.pytorch.IdentityTensorStorage(*, hp_data, fake_dtype=None, quantizer=None)

.. autoapiclass:: transformer_engine.pytorch.Float8Tensor(shape, dtype, data, fp8_scale_inv, fp8_dtype, requires_grad=False, data_transpose=None, quantizer=None)

.. autoapiclass:: transformer_engine.pytorch.MXFP8Tensor(rowwise_data, rowwise_scale_inv, columnwise_data, columnwise_scale_inv, fp8_dtype, quantizer)

.. autoapiclass:: transformer_engine.pytorch.Float8BlockwiseQTensor(rowwise_data, rowwise_scale_inv, columnwise_data, columnwise_scale_inv, fp8_dtype, quantizer, is_2D_scaled, data_format)

.. autoapiclass:: transformer_engine.pytorch.NVFP4Tensor(rowwise_data, rowwise_scale_inv, columnwise_data, columnwise_scale_inv, amax_rowwise, amax_columnwise, fp4_dtype, quantizer)

.. autoapiclass:: transformer_engine.pytorch.HybridQuantizedTensor(shape, dtype, *, rowwise_storage, columnwise_storage, quantizer, requires_grad=False, device=None)

.. autoapiclass:: transformer_engine.pytorch.IdentityTensor(shape, dtype, *, hp_data, quantizer=None, requires_grad=False, device=None)

Quantizers
----------

.. autoapiclass:: transformer_engine.pytorch.Quantizer(rowwise, columnwise)
   :members: update_quantized, quantize

.. autoapiclass:: transformer_engine.pytorch.Float8Quantizer(scale, amax, fp8_dtype, *, rowwise=True, columnwise=True)

.. autoapiclass:: transformer_engine.pytorch.Float8CurrentScalingQuantizer(fp8_dtype, device, *, rowwise=True, columnwise=True, **kwargs)

.. autoapiclass:: transformer_engine.pytorch.MXFP8Quantizer(fp8_dtype, *, rowwise=True, columnwise=True)

.. autoapiclass:: transformer_engine.pytorch.Float8BlockQuantizer(fp8_dtype, *, rowwise, columnwise, **kwargs)

.. autoapiclass:: transformer_engine.pytorch.NVFP4Quantizer(fp4_dtype, *, rowwise=True, columnwise=True, **kwargs)

.. autoapiclass:: transformer_engine.pytorch.HybridQuantizer(*, rowwise_quantizer, columnwise_quantizer, columnwise_source="original")

.. autoapiclass:: transformer_engine.pytorch.IdentityQuantizer(*, dtype=None, rowwise=True, columnwise=True)

Tensor saving and restoring functions
-------------------------------------

.. autoapifunction:: transformer_engine.pytorch.prepare_for_saving

.. autoapifunction:: transformer_engine.pytorch.restore_from_saved

Operation fuser
---------------

.. autoapiclass:: transformer_engine.pytorch.ops.Sequential
   :members: forward

.. autoapiclass:: transformer_engine.pytorch.ops.FusibleOperation
   :members: fuser_forward, fuser_backward

.. autoapiclass:: transformer_engine.pytorch.ops.BasicOperation
   :members: op_forward, op_backward

.. autoapiclass:: transformer_engine.pytorch.ops.FusedOperation
   :members: fuser_forward, fuser_backward

.. autoapifunction:: transformer_engine.pytorch.ops.register_forward_fusion

.. autoapifunction:: transformer_engine.pytorch.ops.register_backward_fusion

.. autoapifunction:: transformer_engine.pytorch.ops.register_forward_backward_fusion

.. autoapiclass:: transformer_engine.pytorch.ops.Linear

.. autoapiclass:: transformer_engine.pytorch.ops.AddExtraInput

.. autoapiclass:: transformer_engine.pytorch.ops.AllGather

.. autoapiclass:: transformer_engine.pytorch.ops.AllReduce

.. autoapiclass:: transformer_engine.pytorch.ops.BasicLinear
   :members: _functional_forward, _functional_backward

.. autoapiclass:: transformer_engine.pytorch.ops.BatchedLinear

.. autoapiclass:: transformer_engine.pytorch.ops.Bias

.. autoapiclass:: transformer_engine.pytorch.ops.ClampedSwiGLU

.. autoapiclass:: transformer_engine.pytorch.ops.ConstantScale

.. autoapiclass:: transformer_engine.pytorch.ops.Dropout

.. autoapiclass:: transformer_engine.pytorch.ops.GEGLU

.. autoapiclass:: transformer_engine.pytorch.ops.GELU

.. autoapiclass:: transformer_engine.pytorch.ops.GLU

.. autoapiclass:: transformer_engine.pytorch.ops.GroupedLinear

.. autoapiclass:: transformer_engine.pytorch.ops.Identity

.. autoapiclass:: transformer_engine.pytorch.ops.L2Normalization

.. autoapiclass:: transformer_engine.pytorch.ops.LayerNorm

.. autoapiclass:: transformer_engine.pytorch.ops.MakeExtraOutput

.. autoapiclass:: transformer_engine.pytorch.ops.QGELU

.. autoapiclass:: transformer_engine.pytorch.ops.QGEGLU

.. autoapiclass:: transformer_engine.pytorch.ops.Quantize

.. autoapiclass:: transformer_engine.pytorch.ops.ReGLU

.. autoapiclass:: transformer_engine.pytorch.ops.ReLU

.. autoapiclass:: transformer_engine.pytorch.ops.ReduceScatter

.. autoapiclass:: transformer_engine.pytorch.ops.Reshape

.. autoapiclass:: transformer_engine.pytorch.ops.RMSNorm

.. autoapiclass:: transformer_engine.pytorch.ops.SiLUGate

.. autoapiclass:: transformer_engine.pytorch.ops.SReGLU

.. autoapiclass:: transformer_engine.pytorch.ops.SReLU

.. autoapiclass:: transformer_engine.pytorch.ops.ScaledClampedQGeGLU

.. autoapiclass:: transformer_engine.pytorch.ops.ScaledSwiGLU

.. autoapiclass:: transformer_engine.pytorch.ops.SiLU

.. autoapiclass:: transformer_engine.pytorch.ops.SwiGLU

.. autoapifunction:: transformer_engine.pytorch.triton.mhc.mhc_fused_sinkhorn

.. autoapifunction:: transformer_engine.pytorch.triton.mhc.mhc_fused_scale

.. autoapifunction:: transformer_engine.pytorch.triton.mhc.mhc_fused_aggregate

.. autoapifunction:: transformer_engine.pytorch.triton.mhc.mhc_fused_expand_combine

.. autoapifunction:: transformer_engine.pytorch.triton.mhc.mhc_fused_projection

Optimizers
----------

.. autoapiclass:: transformer_engine.pytorch.optimizers.FusedAdam
  :members: update_param

Batch-invariant GEMM
--------------------

.. autoapifunction:: transformer_engine.pytorch.cpp_extensions.general_gemm

Pass ``batch_invariant=True`` to :class:`transformer_engine.pytorch.Linear` or
:class:`transformer_engine.pytorch.ops.Linear` to select the same cuDNN forward
GEMM. Both layers provide backward. Callers that manage their own gradients
can call the low-level forward directly:

.. code-block:: python

    from transformer_engine.pytorch.cpp_extensions import general_gemm

    output, *_ = general_gemm(weight, inputs, layout="TN", bias=bias, batch_invariant=True)

Dense BF16 accepts an optional bias. Block-scaled GEMM takes rowwise quantized
TE operands and returns BF16 or FP16. Use the same call with ``bias=None``
and an explicit ``out_dtype``. Supported activation and weight pairs are MXFP8
with MXFP8 or MXFP4, MXFP4 with MXFP4, NVFP4 with NVFP4 (per-tensor global
scales), and E4M3 FP8 with 1x128 activation scales and 128x128 weight scales.
Support depends on the GPU and cuDNN Frontend. Pre-swizzled MX and NV scales
bind directly. Other supported scale layouts are converted when needed.

To reuse buffers, pass a contiguous, 16-byte-aligned ``out`` with the result
shape, dtype and device. The first return value is this tensor.
An optional ``workspace`` supplies scratch space for plans that need it.
Use a contiguous, 16-byte-aligned FP32 tensor on the input device. cuDNN
uses only the required prefix. The output and this prefix must be disjoint
from each other and from the inputs. Omit either buffer to let TE
allocate it as needed.

TE reuses validated operand geometry across allocations with matching tensor
types, shapes, strides, dtypes, devices and base alignment. Dense inputs
with non-unit inner strides, overlapping rows or unaligned rows
are prepared on each call. Block-scaled inputs with plain scales are reordered
on each call. The dense and block-scaled layout caches each hold up to 512
metadata entries. Each result uses the caller's current buffers.

Both paths use the input's exact row count. cuDNN Frontend's graph cache
reuses plans for the same GPU, geometry and format across PyTorch streams
and threads. On a cache miss, TE requests a batch-invariant plan using cuDNN's
A and fallback heuristics. Each call binds its current tensors by UID.
Warm up each shape before CUDA Graph capture. TE retains captured plans for
the life of the process so that replay remains valid after cache eviction.

The numerical guarantee applies to the GEMM with fixed quantized values and
scales. A quantizer that derives a global scale from the current batch can
change the values presented to GEMM when the batch changes.

Deprecated functions
--------------------

.. autoapifunction:: transformer_engine.pytorch.fp8_autocast

.. autoapifunction:: transformer_engine.pytorch.fp8_model_init
