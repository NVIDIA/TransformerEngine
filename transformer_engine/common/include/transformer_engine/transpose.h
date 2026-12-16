/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file transpose.h
 *  \brief Functions handling transposes.
 */

#ifndef TRANSFORMER_ENGINE_TRANSPOSE_H_
#define TRANSFORMER_ENGINE_TRANSPOSE_H_

#include <cuda_runtime_api.h>
#include <stddef.h>

#include "transformer_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Transpose the input.
 *
 *  Leading input dimensions are flattened for the transpose. The output
 *  may retain them after its first dimension: [..., H] -> [H, ...].
 *
 *  \param[in]     input               Input tensor of shape [..., H].
 *  \param[out]    transposed_output   Result of the transpose. Shape: [H, ...].
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_transpose(const NVTETensor input, NVTETensor transposed_output, cudaStream_t stream);

/*! \brief Transpose the input, skipping the operation based on a no-op flag.
 *
 *  \param[in]     input     Input tensor to be transposed.
 *  \param[in]     noop      If this single element tensor has non-zero value, kernel will exit
 *                           immediately.
 *  \param[in,out] output    Output tensor.
 *  \param[in]     stream    CUDA stream used for the operation.
 */
void nvte_transpose_with_noop(const NVTETensor input, const NVTETensor noop, NVTETensor output,
                              cudaStream_t stream);

/*! \brief Transpose the FP8 input. Additionally, reduce the input along the first dimension.
 *
 * This function takes FP8 input and produces 2 results:
 *  - `transposed_output` is the transposed result of the input.
 *  - `dbias` is the result of the reduction of the input along the first dimension.
 *
 *  Calling this function with workspace being an empty tensor will not perform the operation,
 *  but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     input               Input tensor of shape [N, H].
 *  \param[in,out] transposed_output   Result of the transpose. Shape: [H, N].
 *  \param[out]    dbias               Result of the reduction of the input along the
 *                                     first dimension. Shape: [H].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_fp8_transpose_dbias(const NVTETensor input, NVTETensor transposed_output,
                              NVTETensor dbias, NVTETensor workspace, cudaStream_t stream);

/*! \brief Cast and transpose multiple tensors.
 *
 *  \param[in]     num_tensors         Number of tensors.
 *  \param[in]     input_list          List of 2D input tensors.
 *  \param[in,out] output_list         List of casted tensors. Dimensions
 *                                     of their rowwise data members match
 *                                     tensors in input_list. Dimensions of
 *                                     their columnwise data members are
 *                                     transposed.
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_multi_cast_transpose(size_t num_tensors, const NVTETensor* input_list,
                               NVTETensor* output_list, cudaStream_t stream);

/*! \brief Computes the gated GeLU activation of the input, additionally casts and transposes
 *         the output.
 *
 * This function produces 2 results:
 *  - rowwise data of `output` is equal to `cast(dact(input))`
 *  - columnwise data of `output` is equal to `transpose(cast(dact(input)))`
 *
 *  \param[in]     input               Input tensor of shape [N, H].
 *  \param[in]     act_input           Tensor used as input to the forward of
 *                                     gated activation operation.
 *                                     Shape [N, H * 2].
 *  \param[in,out] output              Result of the cast.
 *                                     Shape of rowwise data: [N, H * 2].
 *                                     Shape of columnwise data: [H * 2, N].
 *  \param[in]     stream              CUDA stream used for the operation.
*/
void nvte_dgeglu_cast_transpose(const NVTETensor input, const NVTETensor act_input,
                                NVTETensor output, cudaStream_t stream);

/*! \brief Computes the gated Swish activation of the input,
 *         additionally casts and transposes the output.
 *
 * This function produces 2 results:
 *  - rowwise data of `output` is equal to `cast(dact(input))`
 *  - columnwise data of `output` is equal to `transpose(cast(dact(input)))`
 *
 *  \param[in]     input               Input tensor of shape [N, H].
 *  \param[in]     act_input           Tensor used as input to the forward of
 *                                     gated activation operation.
 *                                     Shape [N, H * 2].
 *  \param[in,out] output              Result of the cast.
 *                                     Shape of rowwise data: [N, H * 2].
 *                                     Shape of columnwise data: [H * 2, N].
 *  \param[in]     stream              CUDA stream used for the operation.
*/
void nvte_dswiglu_cast_transpose(const NVTETensor input, const NVTETensor act_input,
                                 NVTETensor output, cudaStream_t stream);

/*! \brief Computes the gated ReLU activation of the input,
 *         additionally casts and transposes the output.
 *
 * This function produces 2 results:
 *  - rowwise data of `output` is equal to `cast(dact(input))`
 *  - columnwise data of `output` is equal to `transpose(cast(dact(input)))`
 *
 *  \param[in]     input               Input tensor of shape [N, H].
 *  \param[in]     act_input           Tensor used as input to the forward of
 *                                     gated activation operation.
 *                                     Shape [N, H * 2].
 *  \param[in,out] output              Result of the cast.
 *                                     Shape of rowwise data: [N, H * 2].
 *                                     Shape of columnwise data: [H * 2, N].
 *  \param[in]     stream              CUDA stream used for the operation.
*/
void nvte_dreglu_cast_transpose(const NVTETensor input, const NVTETensor act_input,
                                NVTETensor output, cudaStream_t stream);

/*! \brief Computes the gated Quick GeLU activation of the input,
 *         additionally casts and transposes the output.
 *
 * This function produces 2 results:
 *  - rowwise data of `output` is equal to `cast(dact(input))`
 *  - columnwise data of `output` is equal to `transpose(cast(dact(input)))`
 *
 *  \param[in]     input               Input tensor of shape [N, H].
 *  \param[in]     act_input           Tensor used as input to the forward of
 *                                     gated activation operation.
 *                                     Shape [N, H * 2].
 *  \param[in,out] output              Result of the cast.
 *                                     Shape of rowwise data: [N, H * 2].
 *                                     Shape of columnwise data: [H * 2, N].
 *  \param[in]     stream              CUDA stream used for the operation.
*/
void nvte_dqgeglu_cast_transpose(const NVTETensor input, const NVTETensor act_input,
                                 NVTETensor output, cudaStream_t stream);

/*! \brief Computes the gated Squared ReLU activation of the input,
 *         additionally casts and transposes the output.
 *
 * This function produces 2 results:
 *  - rowwise data of `output` is equal to `cast(dact(input))`
 *  - columnwise data of `output` is equal to `transpose(cast(dact(input)))`
 *
 *  \param[in]     input               Input tensor of shape [N, H].
 *  \param[in]     act_input           Tensor used as input to the forward of
 *                                     gated activation operation.
 *                                     Shape [N, H * 2].
 *  \param[in,out] output              Result of the cast.
 *                                     Shape of rowwise data: [N, H * 2].
 *                                     Shape of columnwise data: [H * 2, N].
 *  \param[in]     stream              CUDA stream used for the operation.
*/
void nvte_dsreglu_cast_transpose(const NVTETensor input, const NVTETensor act_input,
                                 NVTETensor output, cudaStream_t stream);

/*! \brief Swap the first two tensor dimensions.
 *
 *  \param[in]     input               Input tensor of shape [M, N, ...].
 *  \param[out]    output              Output tensor of shape [N, M, ...].
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_swap_first_dims(const NVTETensor input, NVTETensor output, cudaStream_t stream);

/*! \brief Transpose NVFP4 packed data.
 *
 *  Unlike FP8, NVFP4 packs two 4-bit values per byte. This function correctly
 *  handles the nibble repacking during transpose.
 *
 *  \param[in]  input   Input tensor with packed FP4 data. Shape: [M, K/2] bytes.
 *  \param[out] output  Output tensor with transposed packed data. Shape: [K, M/2] bytes.
 *  \param[in]  stream  CUDA stream.
 */
void nvte_nvfp4_data_transpose(const NVTETensor input, NVTETensor output, cudaStream_t stream);

/*! \brief Transpose NVFP4 tile-level scales from rowwise to columnwise format.
 *
 * Takes rowwise_scale_inv where scales are stored at every 16th row (tile boundaries)
 * and produces columnwise_scale_inv where scales are repeated 16 times per tile row.
 * Scale values are stored as E4M3 (fp8) in uint8 tensors.
 *
 *  \param[in]     input       Input tensor with rowwise scales [M_padded, K_tiles], uint8 (E4M3).
 *  \param[out]    output      Output tensor with columnwise scales [K_padded, M_tiles], uint8 (E4M3).
 *  \param[in]     M_tiles     Number of tiles in M dimension.
 *  \param[in]     K_tiles     Number of tiles in K dimension.
 *  \param[in]     stream      CUDA stream.
 */
void nvte_nvfp4_scale_transpose(const NVTETensor input, NVTETensor output, size_t M_tiles,
                                size_t K_tiles, cudaStream_t stream);

/*! \brief Multi-tensor fused NVFP4 2D transpose of packed data, scales, and optional amaxes.
 *
 *  Transposes packed 2D NVFP4 rowwise data ([M, K/2] -> [K, M/2]) and 16x16 tile scales
 *  ([M_padded, scale_in_stride] -> [K_padded, scale_out_stride]), and optionally copies each
 *  tensor's scalar rowwise amax to its columnwise amax, in batched multi-tensor kernel launches.
 *  Per-tensor metadata is passed as kernel parameters so calls are CUDA-graph capturable without
 *  device workspace allocations.
 *
 *  \param[in]     rowwise_data          Packed rowwise FP4 data [M, K/2], uint8.
 *  \param[out]    columnwise_data       Packed columnwise FP4 data [K, M/2], uint8.
 *  \param[in]     rowwise_scale_inv     Rowwise scale inverse [M_padded, scale_in_stride], uint8.
 *  \param[out]    columnwise_scale_inv  Columnwise scale inverse [K_padded, scale_out_stride], uint8.
 *  \param[in]     amax_rowwise          Optional rowwise scalar amaxes [1], float32 (array or
 *                                       individual entries may be NULL).
 *  \param[out]    amax_columnwise       Optional columnwise scalar amaxes [1], float32 (required
 *                                       where corresponding amax_rowwise entry is non-NULL).
 *  \param[in]     M                     Logical row counts for each tensor (even).
 *  \param[in]     K                     Logical column counts for each tensor (even).
 *  \param[in]     num_tensors           Number of tensors.
 *  \param[in]     stream                CUDA stream.
 */
void nvte_nvfp4_2d_multi_tensor_transpose(const NVTETensor* rowwise_data,
                                          NVTETensor* columnwise_data,
                                          const NVTETensor* rowwise_scale_inv,
                                          NVTETensor* columnwise_scale_inv,
                                          const NVTETensor* amax_rowwise,
                                          NVTETensor* amax_columnwise, const size_t* M,
                                          const size_t* K, size_t num_tensors, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRANSFORMER_ENGINE_TRANSPOSE_H_
