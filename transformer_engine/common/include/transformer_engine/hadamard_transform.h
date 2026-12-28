/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file hadamard_transform.h
 *  \brief Functions for Hadamard transforms.
 */

#ifndef TRANSFORMER_ENGINE_HADAMARD_TRANSFORM_H_
#define TRANSFORMER_ENGINE_HADAMARD_TRANSFORM_H_

#include <cuda_runtime_api.h>
#include <stddef.h>

#include "transformer_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Perform a randomized Hadamard transform on the input tensor.
 *
 *  This function is experimental and the API is not stable.
 *
 *  \param[in]      input              Input tensor to apply Hadamard transform.
 *  \param[in,out]  output             Output tensor.
 *  \param[in]      random_sign_mask   16-bit sign mask.
 *  \param[in]      random_sign_mask_t 16-bit sign mask.
 *  \param[in]      stream             CUDA stream used for the operation.
 */
void nvte_hadamard_transform(const NVTETensor input, NVTETensor output, int random_sign_mask,
                             int random_sign_mask_t, cudaStream_t stream);

/*! \brief Perform the absolute maximum reduction on the input tensor with/without
 *         randomized hadamard transform. The rowwise result is the absolute maximum
 *         of the input tensor. The columnwise result is the absolute maximum of the
 *         input tensor transposed and applied randomized hadamard transformation.
 *
 *  This function is experimental and the API is not stable.
 *
 *  \param[in]      input              Input tensor to apply Hadamard transform.
 *  \param[in,out]  output             Output tensor.
 *  \param[in]      random_sign_mask   16-bit sign mask.
 *  \param[in]      random_sign_mask_t 16-bit sign mask.
 *  \param[in]      stream             CUDA stream used for the operation.
 */
void nvte_hadamard_transform_amax(const NVTETensor input, NVTETensor output, int random_sign_mask,
                                  int random_sign_mask_t, cudaStream_t stream);

/*! \brief Perform the columnwise hadamard transform cast fusion.
 *
 *  \deprecated Use nvte_quantize_with_hadamard_transform instead.
 *
 *  \param[in]      input           Input tensor to apply Hadamard transform.
 *  \param[in,out]  output          Output tensor.
 *  \param[in]      hadamard_matrix Hadamard matrix.
 *  \param[in]      quant_config    Quantization configuration.
 *  \param[in]      stream          CUDA stream used for the operation.
 */
void nvte_hadamard_transform_cast_fusion_columnwise(const NVTETensor input, NVTETensor output,
                                                    const NVTETensor hadamard_matrix,
                                                    const NVTEQuantizationConfig quant_config,
                                                    cudaStream_t stream);

/*! \brief Perform the regular rowwise cast and columnwise hadamard transform cast fusion.
 *
 *  This function is experimental and the API is not stable.
 *
 *  \param[in]      input           Input tensor to apply Hadamard transform.
 *  \param[in,out]  output          Output tensor.
 *  \param[in]      hadamard_matrix Hadamard matrix.
 *  \param[in]      quant_config    Quantization configuration.
 *  \param[in]      stream          CUDA stream used for the operation.
 */
void nvte_quantize_with_hadamard_transform(const NVTETensor input, NVTETensor output,
                                           const NVTETensor hadamard_matrix,
                                           const NVTEQuantizationConfig quant_config,
                                           cudaStream_t stream);

/*! \brief Split a tensor along dimension 0 and compute RHT amaxes for each split.
 *
 *  This function is experimental and the API is not stable.
 *
 *  This is intended for quantizing to NVFP4 with random Hadamard
 *  transforms (RHT). For each tensor split, compute the maximum
 *  absolute value (amax) and populate the row-wise amax of the
 *  corresponding output tensor. Also, compute the amax after a
 *  transposed RHT and populate the column-wise amax of the
 *  corresponding output tensor.
 *
 *  \param[in]      input               Input tensor.
 *  \param[in,out]  outputs             Array of NVFP4 output tensors. Only the row-wise and
 *                                      column-wise amaxes are updated.
 *  \param[in]      split_sections      Size of each tensor split along dimension 0.
 *  \param[in]      num_tensors         Number of tensor splits.
 *  \param[in]      random_sign_mask    16-bit sign mask for RHT.
 *  \param[in]      random_sign_mask_t  16-bit sign mask for transposed RHT.
 *  \param[in]      stream              CUDA stream used for the operation.
 */
void nvte_group_hadamard_transform_amax_host_split(const NVTETensor input, NVTETensor* outputs,
                                                   const size_t* split_sections, size_t num_tensors,
                                                   int random_sign_mask, int random_sign_mask_t,
                                                   cudaStream_t stream);

/*! \brief Deprecated alias for nvte_group_hadamard_transform_amax_host_split.
 *
 *  \deprecated Use nvte_group_hadamard_transform_amax_host_split instead.
 */
static inline void nvte_group_hadamard_transform_amax(const NVTETensor input, NVTETensor* outputs,
                                                      const size_t* split_sections,
                                                      size_t num_tensors, int random_sign_mask,
                                                      int random_sign_mask_t, cudaStream_t stream) {
  nvte_group_hadamard_transform_amax_host_split(input, outputs, split_sections, num_tensors,
                                                random_sign_mask, random_sign_mask_t, stream);
}

/*! \brief Grouped-tensor amax with Hadamard transform (graph safe, device-managed grouping).
 *
 *  This function is experimental and the API is not stable.
 *
 *  This API assumes that the split info (grouping of tensors) is on device and unknown to the host;
 *  therefore, this is a graph safe API and the grouped-tensor argument is passed as a single device structure.
 *
 *  \param[in]      input               NVTEGroupedTensor representing grouped input tensors.
 *  \param[in,out]  output              NVTEGroupedTensor for output amax (row/col). Only the row-wise and
 *                                      column-wise amaxes are updated.
 *  \param[in]      random_sign_mask    16-bit sign mask for RHT.
 *  \param[in]      random_sign_mask_t  16-bit sign mask for transposed RHT.
 *  \param[in]      stream              CUDA stream used for the operation.
 */
void nvte_group_hadamard_transform_amax_graph_safe(const NVTEGroupedTensor input,
                                                   NVTEGroupedTensor output, int random_sign_mask,
                                                   int random_sign_mask_t, cudaStream_t stream);

/*!
 * \brief Perform the grouped-tensor columnwise Hadamard transform cast fusion operation.
 *
 * \deprecated Legacy host-split columnwise-only quantization. Use
 *             nvte_group_hadamard_transform_cast_fusion_host_split instead for eligible shapes
 *             or nvte_quantize_with_hadamard_transform otherwise; their alignment requirements
 *             differ.
 *
 *  This function is experimental and the API is not stable. Group_ prefix means contiguous input concatenated
 *
 *  \param[in]      input             Input tensor to apply Hadamard transform.
 *  \param[in,out]  outputs           Array of output tensors.
 *  \param[in]      hadamard_matrix   Hadamard matrix to use for transformation.
 *  \param[in]      split_sections    Array specifying splits in dimension 0 for each output tensor.
 *  \param[in]      num_tensors       Number of output tensors, must be > 0.
 *  \param[in]      quant_config      Quantization configuration.
 *  \param[in]      stream            CUDA stream used for the operation.
 */
void nvte_group_hadamard_transform_cast_fusion_columnwise(
    const NVTETensor input, NVTETensor* outputs, const NVTETensor hadamard_matrix,
    const size_t* split_sections, size_t num_tensors, const NVTEQuantizationConfig quant_config,
    cudaStream_t stream);

/*!
 * \brief Perform the grouped-tensor row quantize (without Hadamard) and columnwise Hadamard transform cast fusion operation.
 *
 *  This function is experimental and the API is not stable. Group_ prefix means contiguous input concatenated
 *
 *  \param[in]      input             Input tensor to apply Hadamard transform.
 *  \param[in,out]  outputs           Array of output tensors.
 *  \param[in]      hadamard_matrix   Hadamard matrix to use for transformation.
 *  \param[in]      split_sections    Array specifying splits in dimension 0 for each output tensor.
 *  \param[in]      num_tensors       Number of output tensors, must be > 0.
 *  \param[in]      quant_config      Quantization configuration.
 *  \param[in]      quant_workspace   Workspace buffer. Must be at least 4 bytes.
 *  \param[in]      stream            CUDA stream used for the operation.
 */
void nvte_group_hadamard_transform_cast_fusion_host_split(
    const NVTETensor input, NVTETensor* outputs, const NVTETensor hadamard_matrix,
    const size_t* split_sections, size_t num_tensors, const NVTEQuantizationConfig quant_config,
    NVTETensor quant_workspace, cudaStream_t stream);

/*! \brief Deprecated alias for nvte_group_hadamard_transform_cast_fusion_host_split.
 *
 *  \deprecated Use nvte_group_hadamard_transform_cast_fusion_host_split instead.
 */
static inline void nvte_group_hadamard_transform_cast_fusion(
    const NVTETensor input, NVTETensor* outputs, const NVTETensor hadamard_matrix,
    const size_t* split_sections, size_t num_tensors, const NVTEQuantizationConfig quant_config,
    NVTETensor quant_workspace, cudaStream_t stream) {
  nvte_group_hadamard_transform_cast_fusion_host_split(input, outputs, hadamard_matrix,
                                                       split_sections, num_tensors, quant_config,
                                                       quant_workspace, stream);
}

/*!
 * \brief Perform the grouped-tensor Hadamard transform cast fusion operation in graph-safe mode.
 *
 *  This function is experimental and the API is not stable. Group_ prefix means contiguous input concatenated.
 *
 *  \param[in]      input             NVTEGroupedTensor representing grouped input tensors.
 *  \param[in,out]  output            NVTEGroupedTensor for output (row/column-wise quantized results).
 *  \param[in]      hadamard_matrix   Hadamard matrix to use for transformation.
 *  \param[in]      quant_config      Quantization configuration.
 *  \param[in]      quant_workspace   Workspace buffer. Must be at least 4 bytes.
 *  \param[in]      stream            CUDA stream used for the operation.
 */
void nvte_group_hadamard_transform_cast_fusion_graph_safe(
    const NVTEGroupedTensor input, NVTEGroupedTensor output, const NVTETensor hadamard_matrix,
    const NVTEQuantizationConfig quant_config, NVTETensor quant_workspace, cudaStream_t stream);

/*! \brief Fused row-wise cast and column-wise RHT cast to NVFP4 without a precomputed amax.
 *
 *  Same as nvte_quantize_with_hadamard_transform, but the amaxes of the output are computed
 *  by the kernel instead of read. Block scales are written in BF16, rounded to E4M3
 *  precision, to rowwise_scale_tmp and columnwise_scale_tmp, which have the shapes of the
 *  output's scale tensors. nvte_nvfp4_finalize_deferred_scale must run afterwards (after any
 *  amax reduction) to write the E4M3 scales. The result equals quantizing with the global
 *  scale rounded down to a power of two.
 *
 *  This function is experimental and the API is not stable.
 *
 *  \param[in]      input                 Input tensor (BF16).
 *  \param[in,out]  output                NVFP4 output tensor. Its amaxes are overwritten with the
 *                                        computed amaxes; its scale tensors are not written.
 *  \param[in]      hadamard_matrix       16x16 RHT matrix.
 *  \param[in]      quant_config          Quantization configuration (fast math not supported).
 *  \param[out]     rowwise_scale_tmp     BF16 buffer for the row-wise block scales, or null if
 *                                        the output has no row-wise data.
 *  \param[out]     columnwise_scale_tmp  BF16 buffer for the column-wise block scales, or null
 *                                        if the output has no column-wise data.
 *  \param[in]      stream                CUDA stream used for the operation.
 */
void nvte_quantize_with_hadamard_transform_deferred_scale(const NVTETensor input, NVTETensor output,
                                                          const NVTETensor hadamard_matrix,
                                                          const NVTEQuantizationConfig quant_config,
                                                          void* rowwise_scale_tmp,
                                                          void* columnwise_scale_tmp,
                                                          cudaStream_t stream);

/*! \brief Write the E4M3 block scales of a deferred-scale NVFP4 quantization.
 *
 *  Picks the power-of-two global scale from the amaxes in output, rescales the BF16 block
 *  scales to E4M3, and replaces each amax with the amax that represents the chosen scale.
 *
 *  This function is experimental and the API is not stable.
 *
 *  \param[in,out]  output                NVFP4 output tensor of
 *                                        nvte_quantize_with_hadamard_transform_deferred_scale.
 *  \param[in]      rowwise_scale_tmp     BF16 row-wise block scales, or null.
 *  \param[in]      columnwise_scale_tmp  BF16 column-wise block scales, or null.
 *  \param[in]      stream                CUDA stream used for the operation.
 */
void nvte_nvfp4_finalize_deferred_scale(NVTETensor output, const void* rowwise_scale_tmp,
                                        const void* columnwise_scale_tmp, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRANSFORMER_ENGINE_HADAMARD_TRANSFORM_H_
