/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file cast.h
 *  \brief Functions to cast to/from quantized formats.
 */

#ifndef TRANSFORMER_ENGINE_CAST_H_
#define TRANSFORMER_ENGINE_CAST_H_

#include "transformer_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/*  Quantize the tensor
 *
 *  The type of quantized tensor in the output depends on the scaling mode of the output
 *  tensor.
 *
 *  Supported formats are:
 *
 *  1) MXFP8 scaling (for compute capability 10.0 or newer)
 *
 *  The MXFP8 implementation is per the microscaling format MXFP8 defined by the OCP specification:
 *  https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
 *
 *
 *  Supported modes of MXFP8 scaling (live scaling) for scaling mode NVTE_MXFP8_1D_SCALING
 *      a) Rowwise scaling (along the dim=0) computes one set of the output data, which includes:
 *          - the scaled output tensor
 *          - the corresponding scaling factors
 *         The scaling factors are computed for blocks of the shape [1,32]
 *         (i.e., each scaling factor spans 32 contiguous elements along rows).
 *
 *      b) Columwise scaling (along the dim=1) computes one set of the output data.
 *         The scaling factors are computed for blocks of the shape [32,1]
 *         (i.e., each scaling factor spans 32 contiguous elements along columns).
 *
 *      c) Both rowwise AND columnwise scaling (along the dim=0 and the dim=1)
 *         computes two sets of the output data: both 1) and 2).
 *
 *  The shape of the MX block must be specified in the 'output' argument,
 *  and can be either [1,32] or [32,1] as no other shapes are currently supported.
 *
 *  To cast the input tensor to the MXFP8, the scaling_mode.delayed_scaling parameter
 *  of the output tensor should be set to 0.
 *
 *  For an input flattened to [rows, cols], unswizzled MXFP8 scales must be 2D.
 *  Rowwise scales require at least rows rows and exactly ceil(cols / 128) * 4 columns.
 *  Columnwise scales require at least ceil(rows / 32) rows and exactly
 *  ceil(cols / 128) * 128 columns. Outer-dimension padding is optional; inner-dimension
 *  padding must match these canonical widths, with no additional columns.
 *
 *  2) NVTE_DELAYED_TENSOR_SCALING that quantize the entire tensor
 *  using a single scaling factor. The absolute maximum value of the tensor should
 *  be precalculated either online (current scaling) or based on a tensor history
 *  (delayed scaling). The calls to nvte_quantize scale based on that data value.
 *  Note the NVTE_DELAYED_TENSOR_SCALING NVTEScalingMode is reused for online
 *  per tensor scaling.
 *
 *
 *  3) FP8 block scaling formats NVTE_BLOCK_SCALING_1D and NVTE_BLOCK_SCALING_2D
 *  for compute capability of at least 9.0. These modes quantize the tensor by blocks
 *  of size 1x128 (with columnwise mode of 128x1) and 128x128 respectively.
 *
 *  The supported modes are:
 *      a) Rowwise scaling yields output data:
 *          - the scaled output tensor in fp8 coefficients with identical shape to the
 *            input tensor.
 *          - Scale factors which are computed for either 1D 1x128 or 2D 128x128 blocks.
 *      b) Columnwise scaling yields output data:
 *          - the scaled output tensor in fp8 coefficients with a shape equivalent to
 *            the transpose of the input tensor.
 *          - Scale factors which are calculated for either 1D 128x1 or 2D 128x128 blocks
 *            of the input tensor.
 *      c) Both: In which both tensors and both scales are calculated.
 *
 *  This quantization mode includes both the calculation of the scaling factors
 *  per-tile and quantization of the row and/or columnwise tiles. No precalculated
 *  absolute max is required. The scaling factors are also rounded to powers of 2.
 *
 *  4) MXFP4 scaling, NVTE_MXFP4_1D_SCALING, stores FP4 E2M1 data with an E8M0
 *  scale per block of 32 elements. Rowwise and columnwise MXFP4 scales support
 *  compact and GEMM-swizzled layouts. Both data directions
 *  retain the logical orientation, packing two adjacent columns per byte.
 *  Quantization requires CUDA 12.8 or newer. MXFP4 does not support grouped
 *  quantization, fused activations, fused bias gradients, or 2D quantization.
 */

/*! \brief Casts input tensor to a quantized format.
 *         The type of quantized tensor in the output depends on the scaling mode of the output
 *         tensor. See file level comments.
 *
 *  \param[in]     input            Input tensor to be cast.
 *  \param[in,out] output           Output quantized tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_quantize(const NVTETensor input, NVTETensor output, cudaStream_t stream);

/*! \brief Casts input grouped tensor.
 *         The type of quantized tensor in the output depends on the scaling mode of the output
 *         tensor. See file level comments.
 *         For grouped tensors with a varying last dimension, the last dimension must be a multiple of 128.
 *         NVFP4 output requires row scaling, BF16 input, and dimensions that are multiples of 128.
 *
 *  \param[in]     input            Input grouped tensor to be cast.
 *  \param[in,out] output           Output grouped tensor.
 *  \param[in]     quant_config     Quantization configuration.
 *  \param[in]     stream           CUDA stream used for the operation.
 *  MXFP8 groups with varying last dimensions require caller-owned descriptor storage.
 *  This entry point rejects those layouts; use nvte_group_quantize_v2 instead.
 */
void nvte_group_quantize(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                         const NVTEQuantizationConfig quant_config, cudaStream_t stream);

/*! \brief Casts an input grouped tensor using caller-owned workspace.
 *
 *  Supports the same scaling modes as nvte_group_quantize. Calling with an empty workspace
 *  tensor (a tensor with a NULL data pointer) sets its required shape and dtype without
 *  performing quantization. Allocate that workspace and call again to execute the operation.
 *  Query and execution reconstruct the same TMA-specific layout from the group count.
 *  They may use different tensor handles; no persistent host metadata is attached to either.
 *  The workspace is a one-dimensional byte tensor and requires at least one byte even when
 *  the selected kernel does not need temporary storage.
 *  Execution validates the tensor's declared byte capacity and base alignment.
 *  The caller is responsible for the actual allocation behind the supplied pointer.
 *
 *  MXFP8 groups with varying last dimensions use the workspace for TMA descriptors and
 *  metadata, without a fixed group-count limit. Its data pointer must be 128-byte aligned.
 *  Contents are rebuilt on every invocation; no initialization is required. Keep the memory
 *  alive until submitted work completes, and for the lifetime of captured graphs that use it.
 *  Each workspace is used by one CUDA stream. The caller supplies separate allocations
 *  for independently executing streams and serializes complete host submissions using the same buffer.
 *  Independent graphs require separate mutable storage, even if captured on the same stream.
 *  Query and allocate the workspace before CUDA graph capture.
 *
 *  \param[in]     input            Input grouped tensor to be cast.
 *  \param[in,out] output           Output grouped tensor.
 *  \param[in,out] workspace        Workspace tensor, or an empty tensor to query requirements.
 *  \param[in]     quant_config     Quantization configuration.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_group_quantize_v2(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                            NVTETensor workspace, const NVTEQuantizationConfig quant_config,
                            cudaStream_t stream);

/*! \brief Casts input tensor to FP8/MXFP8/BlockwiseFP8, providing the option to immediately exit the kernel
 *         based on the value of the 'noop' tensor.
 *         The type of quantized tensor in the output depends on the scaling mode of the output
 *         tensor. See file level comments.
 *
 *  \param[in]      input            Input tensor to be cast.
 *  \param[in,out]  output           Output quantized tensor.
 *  \param[out]     noop             Noop tensor.
 *  \param[in]      stream           CUDA stream used for the operation.
 */
void nvte_quantize_noop(const NVTETensor input, NVTETensor output, NVTETensor noop,
                        cudaStream_t stream);

/*! \brief Casts input tensor to quantized output tensor, with advanced quantization options.
 *
 *  \param[in]      input            Input tensor to be cast.
 *  \param[in,out]  output           Output quantized tensor.
 *  \param[in]      quant_config     Quantization configuration.
 *  \param[in]      stream           CUDA stream used for the operation.
 */
void nvte_quantize_v2(const NVTETensor input, NVTETensor output,
                      const NVTEQuantizationConfig quant_config, cudaStream_t stream);

/*! \brief Casts input tensor to MXFP8. Additionally, reduces the input along columns.
 *         If the scaling mode of the output tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input tensor to be cast.
 *  \param[in,out] output           Output FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_quantize_dbias(const NVTETensor input, NVTETensor output, NVTETensor dbias,
                         NVTETensor workspace, cudaStream_t stream);

/*! \brief Casts input grouped tensor to MXFP8. Additionally, reduces the input along columns.
 *         If the scaling mode of the output tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *         Grouped dbias is not yet supported for grouped tensors with a varying last dimension.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input grouped tensor to be cast.
 *  \param[in,out] output           Output grouped FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     quant_config     Quantization configuration.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_group_quantize_dbias(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                               NVTEGroupedTensor dbias, NVTETensor workspace,
                               const NVTEQuantizationConfig quant_config, cudaStream_t stream);

/*! \brief Computes backward of GeLU operation on the input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the GeLU backward along columns.
 *         If the scaling mode of the output tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input tensor to be cast.
 *  \param[in]     act_input        Activation input tensor.
 *  \param[in,out] output           Output FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_quantize_dbias_dgelu(const NVTETensor input, const NVTETensor act_input,
                               NVTETensor output, NVTETensor dbias, NVTETensor workspace,
                               cudaStream_t stream);

/*! \brief Computes backward of GeLU operation on the grouped input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the GeLU backward along columns.
 *         If the scaling mode of the output grouped tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *         Grouped dbias is not yet supported for grouped tensors with a varying last dimension.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input grouped tensor to be cast.
 *  \param[in]     act_input        Activation input grouped tensor.
 *  \param[in,out] output           Output grouped FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_group_quantize_dbias_dgelu(const NVTEGroupedTensor input,
                                     const NVTEGroupedTensor act_input, NVTEGroupedTensor output,
                                     NVTEGroupedTensor dbias, NVTETensor workspace,
                                     cudaStream_t stream);

/*! \brief Computes backward of SiLU operation on the input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the SiLU backward along columns.
 *         If the scaling mode of the output tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input tensor to be cast.
 *  \param[in]     act_input        Activation input tensor.
 *  \param[in,out] output           Output FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_quantize_dbias_dsilu(const NVTETensor input, const NVTETensor act_input,
                               NVTETensor output, NVTETensor dbias, NVTETensor workspace,
                               cudaStream_t stream);

/*! \brief Computes backward of SiLU operation on the grouped input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the SiLU backward along columns.
 *         If the scaling mode of the output grouped tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *         Grouped dbias is not yet supported for grouped tensors with a varying last dimension.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input grouped tensor to be cast.
 *  \param[in]     act_input        Activation input grouped tensor.
 *  \param[in,out] output           Output grouped FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_group_quantize_dbias_dsilu(const NVTEGroupedTensor input,
                                     const NVTEGroupedTensor act_input, NVTEGroupedTensor output,
                                     NVTEGroupedTensor dbias, NVTETensor workspace,
                                     cudaStream_t stream);

/*! \brief Computes backward of ReLU operation on the input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the ReLU backward along columns.
 *         If the scaling mode of the output tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input tensor to be cast.
 *  \param[in]     act_input        Activation input tensor.
 *  \param[in,out] output           Output FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_quantize_dbias_drelu(const NVTETensor input, const NVTETensor act_input,
                               NVTETensor output, NVTETensor dbias, NVTETensor workspace,
                               cudaStream_t stream);

/*! \brief Computes backward of ReLU operation on the grouped input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the ReLU backward along columns.
 *         If the scaling mode of the output grouped tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *         Grouped dbias is not yet supported for grouped tensors with a varying last dimension.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input grouped tensor to be cast.
 *  \param[in]     act_input        Activation input grouped tensor.
 *  \param[in,out] output           Output grouped FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_group_quantize_dbias_drelu(const NVTEGroupedTensor input,
                                     const NVTEGroupedTensor act_input, NVTEGroupedTensor output,
                                     NVTEGroupedTensor dbias, NVTETensor workspace,
                                     cudaStream_t stream);

/*! \brief Computes backward of Quick GeLU operation on the input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the Quick GeLU backward along columns.
 *         If the scaling mode of the output tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input tensor to be cast.
 *  \param[in]     act_input        Activation input tensor.
 *  \param[in,out] output           Output FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_quantize_dbias_dqgelu(const NVTETensor input, const NVTETensor act_input,
                                NVTETensor output, NVTETensor dbias, NVTETensor workspace,
                                cudaStream_t stream);

/*! \brief Computes backward of Quick GeLU operation on the grouped input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the Quick GeLU backward along columns.
 *         If the scaling mode of the output grouped tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *         Grouped dbias is not yet supported for grouped tensors with a varying last dimension.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input grouped tensor to be cast.
 *  \param[in]     act_input        Activation input grouped tensor.
 *  \param[in,out] output           Output grouped FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_group_quantize_dbias_dqgelu(const NVTEGroupedTensor input,
                                      const NVTEGroupedTensor act_input, NVTEGroupedTensor output,
                                      NVTEGroupedTensor dbias, NVTETensor workspace,
                                      cudaStream_t stream);

/*! \brief Computes backward of Squared ReLU operation on the input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the Squared ReLU backward along columns.
 *         If the scaling mode of the output tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input tensor to be cast.
 *  \param[in]     act_input        Activation input tensor.
 *  \param[in,out] output           Output FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_quantize_dbias_dsrelu(const NVTETensor input, const NVTETensor act_input,
                                NVTETensor output, NVTETensor dbias, NVTETensor workspace,
                                cudaStream_t stream);

/*! \brief Computes backward of Squared ReLU operation on the grouped input, then casts to FP8/MXFP8.
 *         Additionally, reduces the result of the Squared ReLU backward along columns.
 *         If the scaling mode of the output grouped tensor is set to NVTE_MXFP8_1D_SCALING,
 *         the block quantization (MXFP8) of the specified shape of the block will be used.
 *         Grouped dbias is not yet supported for grouped tensors with a varying last dimension.
 *
 * This function produces 2 results:
 *  - `output` is equal to `cast(dact(input))`
 *  - `dbias` is equal to `reduce(dact(input), dim=1)`
 *
 *  Calling this function with the workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input            Input grouped tensor to be cast.
 *  \param[in]     act_input        Activation input grouped tensor.
 *  \param[in,out] output           Output grouped FP8/MXFP8 tensor.
 *  \param[out]    dbias            Result of the reduction of the input along columns.
 *  \param[out]    workspace        Workspace tensor.
 *  \param[in]     stream           CUDA stream used for the operation.
 */
void nvte_group_quantize_dbias_dsrelu(const NVTEGroupedTensor input,
                                      const NVTEGroupedTensor act_input, NVTEGroupedTensor output,
                                      NVTEGroupedTensor dbias, NVTETensor workspace,
                                      cudaStream_t stream);

/*! \brief Casts input tensor from reduced to higher precision.
 *         In case of MXFP8 or MXFP4 dequantization, the values are stored to the rowwise
 *         data of the output tensor, regardless of whether the row- or columnwise scaling is used.
 *
 *  \param[in]     input     Input quantized tensor to be cast.
 *  \param[in,out] output    Output tensor.
 *  \param[in]     stream    CUDA stream used for the operation.
 */
void nvte_dequantize(const NVTETensor input, NVTETensor output, cudaStream_t stream);

/*! \brief Casts input grouped tensor from reduced to higher precision.
 *         In case of the MXFP8 dequantization, the dequantized values are stored to the rowwise
 *         data of the output tensor, regardless of whether the row- or columnwise scaling is used.
 *         MXFP8 groups with varying last dimensions require nvte_group_dequantize_v2.
 *
 *  \param[in]     input     Input grouped FP8/MXFP8 tensor to be cast.
 *  \param[in,out] output    Output grouped tensor.
 *  \param[in]     stream    CUDA stream used for the operation.
 */
void nvte_group_dequantize(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                           cudaStream_t stream);

/*! \brief Dequantizes grouped tensors using caller-owned workspace.
 *
 *  Uses the query/allocate/execute protocol and single-stream lifetime contract of
 *  nvte_group_quantize_v2. MXFP8 groups with varying last dimensions keep their
 *  TMA descriptors in the workspace; no descriptor-count limit is imposed.
 *  \param[in] input Input grouped tensor.
 *  \param[in,out] output Output grouped tensor.
 *  \param[in,out] workspace Workspace tensor, or an empty tensor to query requirements.
 *  \param[in] stream CUDA stream used for the operation.
 */
void nvte_group_dequantize_v2(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                              NVTETensor workspace, cudaStream_t stream);

/*! \brief Requantizes a grouped tensor. Currently supports MXFP8 1D scaling only.
 *
 * Equivalent to grouped MXFP8 dequantization followed by columnwise quantization,
 * using BF16 intermediates, with optional BF16 dequantized output.
 *
 * Input and output must describe the same grouped shapes. Input must contain
 * rowwise FP8 data with compact E8M0 scales. Output must contain columnwise E4M3
 * data with compact or GEMM-swizzled E8M0 scales. Optional output rowwise data
 * must alias the input. Optional output rowwise scales must alias the input
 * scales for matching layouts, or use separate storage for different layouts.
 * Each group's row and column counts must be divisible by 128.
 * Groups with varying last dimensions require nvte_group_requantize_v2.
 *
 *  \param[in]     input          Compact rowwise MXFP8 grouped tensor.
 *  \param[in,out] output         Columnwise MXFP8 E4M3 grouped tensor with
 *                                optional rowwise data and scales.
 *  \param[out]    dequantized    Optional BF16 tensor with the input logical shape;
 *                                pass NULL or an unallocated tensor to skip it.
 *  \param[in]     quant_config   Unused; may be NULL.
 *  \param[in]     stream         CUDA stream used for the operation.
 */
void nvte_group_requantize(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                           NVTETensor dequantized, const NVTEQuantizationConfig quant_config,
                           cudaStream_t stream);

/*! \brief Requantizes grouped MXFP8 tensors using caller-owned workspace.
 *
 *  Uses the query/allocate/execute protocol and single-stream lifetime contract of
 *  nvte_group_quantize_v2. Supports the same inputs and outputs as nvte_group_requantize,
 *  including groups with varying last dimensions. No workspace initialization is required.
 *
 *  \param[in] input Compact rowwise MXFP8 grouped tensor.
 *  \param[in,out] output Columnwise MXFP8 grouped tensor with optional rowwise fields.
 *  \param[out] dequantized Optional BF16 output; pass NULL or an unallocated tensor to skip it.
 *  \param[in,out] workspace Workspace tensor, or an empty tensor to query requirements.
 *  \param[in] quant_config Unused; may be NULL.
 *  \param[in] stream CUDA stream used for the operation.
 */
void nvte_group_requantize_v2(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                              NVTETensor dequantized, NVTETensor workspace,
                              const NVTEQuantizationConfig quant_config, cudaStream_t stream);

/*! \brief Casts multiple input tensors to quantized output tensors.
 *
 *  \param[in]      inputs          List of input tensors to be cast.
 *  \param[in,out]  outputs         List of output quantized tensors.
 *  \param[in]      quant_config    (Optional) Quantization configurations.
 *  \param[in]      num_tensors     Number of input and output tensors.
 *  \param[in]      stream          CUDA stream used for the operation.
 */
void nvte_multi_tensor_quantize(const NVTETensor *inputs, NVTETensor *outputs,
                                const NVTEQuantizationConfig quant_config, const size_t num_tensors,
                                cudaStream_t stream);

/*! \brief Casts grouped input tensor to quantized output tensors.
 *
 *  \deprecated Legacy host-split rowwise-only NVFP4 quantization with supplied amax.
 *              Retained for compatibility. Use single-tensor nvte_quantize_v2 for ordinary
 *              1D quantization; ordinary grouped 2D quantization is not a replacement.
 *
 *  \param[in]      input           Input tensor to be cast.
 *  \param[in,out]  outputs         Output quantized tensors.
 *  \param[in]      split_sections  Split sections of the input tensor.
 *  \param[in]      num_tensors     Number of output tensors.
 *  \param[in]      quant_config    (Optional) Quantization configurations.
 *  \param[in]      stream          CUDA stream used for the operation.
 */
void nvte_group_nvfp4_quantize_with_amax(const NVTETensor input, NVTETensor *outputs,
                                         const size_t *split_sections, size_t num_tensors,
                                         const NVTEQuantizationConfig quant_config,
                                         cudaStream_t stream);

/*! \deprecated Use nvte_group_amax_host_split instead. */
void nvte_group_nvfp4_compute_amax(const NVTETensor input, NVTETensor *outputs,
                                   const size_t *split_sections, size_t num_tensors,
                                   cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRANSFORMER_ENGINE_CAST_H_
