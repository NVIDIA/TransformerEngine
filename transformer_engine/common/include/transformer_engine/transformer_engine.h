/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file transformer_engine.h
 *  \brief Base classes and functions of Transformer Engine API.
 */

#ifndef TRANSFORMER_ENGINE_TRANSFORMER_ENGINE_H_
#define TRANSFORMER_ENGINE_TRANSFORMER_ENGINE_H_

#include <cuda_runtime_api.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <transformer_engine/nvfp4/4over6.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! \enum NVTEDType
 *  \brief TE datatype.
 */
typedef enum NVTEDType {
  kNVTEByte = 0,         /*!< Byte */
  kNVTEInt16 = 1,        /*!< 16-bit integer */
  kNVTEInt32 = 2,        /*!< 32-bit integer */
  kNVTEInt64 = 3,        /*!< 64-bit integer */
  kNVTEFloat32 = 4,      /*!< 32-bit float */
  kNVTEFloat16 = 5,      /*!< 16-bit float (E5M10) */
  kNVTEBFloat16 = 6,     /*!< 16-bit bfloat (E8M7) */
  kNVTEFloat8E4M3 = 7,   /*!< 8-bit float (E4M3) */
  kNVTEFloat8E5M2 = 8,   /*!< 8-bit float (E5M2) */
  kNVTEFloat8E8M0 = 9,   /*!< 8-bit float (E8M0) */
  kNVTEFloat4E2M1 = 10,  /*!< 4-bit float (E2M1) */
  kNVTEFloat8UE5M3 = 11, /*!< 8-bit float (UE5M3) */
  kNVTENumTypes          /*!< Number of supported types */
} NVTEDType;

/*! \struct NVTEShape
 *  \brief Shape of the tensor.
 */
typedef struct NVTEShape {
  /*! \brief Shape data, with ndim valid elements. */
  size_t data[15];
  /*! \brief Number of dimensions. */
  size_t ndim;
} NVTEShape;

/*! \struct NVTEBasicTensor
 *  \brief A basic tensor type used to populate parameters of NVTETensor.
 *  It does not own the memory it points to.
 */
typedef struct NVTEBasicTensor {
  /*! Pointer to data buffer. */
  void *data_ptr;
  /*! Data type. */
  NVTEDType dtype;
  /*! Tensor shape. */
  NVTEShape shape;
} NVTEBasicTensor;

/*! \enum NVTETensorParam
 *  \brief Indicates the kind of the tensor parameter to set/get.
 */
typedef enum NVTETensorParam {
  kNVTERowwiseData = 0,            /*!< Data usable in rowwise manner */
  kNVTEColumnwiseData = 1,         /*!< Data usable in columnwise manner */
  kNVTEScale = 2,                  /*!< Scale tensor */
  kNVTEAmax = 3,                   /*!< Amax tensor */
  kNVTERowwiseScaleInv = 4,        /*!< Scale inverse tensor for decoding Rowwise Data */
  kNVTEColumnwiseScaleInv = 5,     /*!< Scale inverse tensor for decoding Columnwise Data */
  kNVTEColumnwiseAmax = 6,         /*!< Columnwise Amax tensor */
  kNVTEWithGEMMSwizzledScales = 7, /*!< Whether scaling factors are in format expected by GEMM */
  /*! Whether an NVFP4 tensor uses row scaling instead of tensor scaling.
   *
   *  Column-wise data is not supported with row scaling.
   *
   *  Row scaling affects the interpretation of the amax tensor. With
   *  tensor scaling, the amax tensor is a single FP32 that must be
   *  computed prior to quantization. With row scaling, the amax
   *  tensor size is the number of tensor rows (flattened to 2D), and
   *  its values are populated during quantization.
   */
  kNVTERowScaledNVFP4 = 8,
  /*! Global scale bound used by an NVFP4 tensor.
   *
   *  When non-zero, this overrides the maximum value of the scaling
   *  factors. This affects downstream consumers (like GEMM or
   *  dequantization) because the maximum values of the FP4 type and
   *  scale type are used to convert amax values to tensor scales.
   *
   *  Standard NVFP4 uses the maximum value of the scale type (448 for
   *  E4M3). 4over6 may use 256 for map-to-4 headroom.
   */
  kNVTENVFP4E4M3Max = 9,
  kNVTENumTensorParams
} NVTETensorParam;

/*! \enum NVTEScalingMode
 * \brief Tensor data format.
 */
typedef enum NVTEScalingMode {
  /*! Either an unquantized tensor or an FP8 tensor with per-tensor scaling
   *
   * Not necessary used for delayed tensor scaling. The unintuitive
   * name reflects legacy usage.
   */
  NVTE_DELAYED_TENSOR_SCALING = 0,
  /*! Single scale per block of 32 elements consecutive in either
      rowwise or columnwise direction */
  NVTE_MXFP8_1D_SCALING = 1,
  /*! Tensor is split into NxN quantization tiles or 1xN quantization tiles,
    which each yield a scale. The block_scaling_dim property of the quantizer
    selects the granularity.
   */
  NVTE_BLOCK_SCALING_1D = 2,
  NVTE_BLOCK_SCALING_2D = 3,
  /*! Single scale per block of 16 elements consecutive in either
   * rowwise or columnwise direction */
  NVTE_NVFP4_1D_SCALING = 4,
  /*! Single E8M0 scale per block of 32 elements
   * in either rowwise or columnwise direction. */
  NVTE_MXFP4_1D_SCALING = 5,
  NVTE_INVALID_SCALING = 100
} NVTEScalingMode;

/*! \brief TE Tensor type
 *
 * NVTETensor is a contiguous tensor type storing a pointer
 * to data of a given shape and type. It does not own the
 * memory it points to.
 */
typedef void *NVTETensor;

/*! \brief Create a new TE tensor.
 *
 * Create a new TE tensor. Before use its parameters need to be set.
 * TE tensors are just wrappers on top of raw data and do not
 * own memory.
 *
 *  \param[in] scaling_mode    Scaling mode of the tensor.
 *
 *  \return A new TE tensor.
 */
NVTETensor nvte_create_tensor(NVTEScalingMode scaling_mode);

/*! \brief Create a batch of new TE tensors.
 *
 * Equivalent to calling nvte_create_tensor N times with the same
 * scaling mode. Before use, each tensor's parameters need to be set.
 * TE tensors are just wrappers on top of raw data and do not own
 * memory.
 *
 *  \param[in]  scaling_mode  Scaling mode shared by all tensors.
 *  \param[out] tensors       Caller-allocated array of length N to
 *                            receive the new tensors.
 *  \param[in]  N             Number of tensors to create.
 */
void nvte_create_tensors(NVTEScalingMode scaling_mode, NVTETensor *tensors, size_t N);

/*! \brief Destroy a TE tensor.
 *
 * Since the TE tensor does not own memory, the underlying
 * data is not freed during this operation.
 *
 *  \param[in] tensor Tensor to be destroyed.
 */
void nvte_destroy_tensor(NVTETensor tensor);

/*! \brief Destroy a batch of TE tensors.
 *
 * Equivalent to calling nvte_destroy_tensor N times. Since TE tensors
 * do not own memory, the underlying data is not freed during this
 * operation. Null entries are ignored.
 *
 *  \param[in] tensors  Array of tensors to be destroyed.
 *  \param[in] N        Number of tensors in the array.
 */
void nvte_destroy_tensors(NVTETensor *tensors, size_t N);

/*! \brief Get a raw pointer to the tensor's rowwise data.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A raw pointer to tensor's rowwise data.
 */
void *nvte_tensor_data(const NVTETensor tensor);

/*! \brief Get a raw pointer to the tensor's columnwise data.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A raw pointer to tensor's columnwise data.
 */
void *nvte_tensor_columnwise_data(const NVTETensor tensor);

/*! \brief Construct a shape from an array of dimension sizes.
 *
 *  \param[data] Pointer to start of shape array. If NULL, the shape
 *               will be filled with zeros.
 *  \param[ndim] Number of dimensions (must be <= 14)
 *
 *  \return A shape. The shape will own its own copy of the data.
 */
NVTEShape nvte_make_shape(const size_t *data, size_t ndim);

/*! \brief Get a tensor's data shape.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A shape of the input tensor.
 */
NVTEShape nvte_tensor_shape(const NVTETensor tensor);

/*! \brief Get a tensor's data shape.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A shape of the input tensor.
 */
NVTEShape nvte_tensor_columnwise_shape(const NVTETensor tensor);

/*! \brief Get a tensor's number of dimensions.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return Number of tensor dimensions.
 */
size_t nvte_tensor_ndims(const NVTETensor tensor);

/*! \brief Get the size of a specific tensor dimension.
 *
 *  \param[in] tensor Tensor.
 *  \param[in] dim    Dimension index.
 *
 *  \return Size of the tensor at the specified dimension.
 */
size_t nvte_tensor_size(const NVTETensor tensor, const size_t dim);

/*! \brief Get the byte size for the tensor.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return Byte size of the tensor.
 */
size_t nvte_tensor_size_bytes(const NVTETensor tensor);

/*! \brief Get a tensor's total number of elements.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return Number of elements in the tensor.
 */
size_t nvte_tensor_numel(const NVTETensor tensor);

/*! \brief Get the byte size for the tensor's data type.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return Byte size of the tensor's data type.
 */
size_t nvte_tensor_element_size(const NVTETensor tensor);

/*! \brief Get the bit size for the tensor's data type.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return Bit size of the tensor's data type.
 */
size_t nvte_tensor_element_size_bits(const NVTETensor tensor);

/*! \brief Get a tensor's data type.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A data type of the input tensor.
 */
NVTEDType nvte_tensor_type(const NVTETensor tensor);

/*! \brief Get a pointer to the tensor's amax data.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A pointer to tensor's amax data.
 */
float *nvte_tensor_amax(const NVTETensor tensor);

/*! \brief Get a pointer to the tensor's scale data.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A pointer to tensor's scale data.
 */
float *nvte_tensor_scale(const NVTETensor tensor);

/*! \brief Get a pointer to the tensor's inverse of scale data.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A pointer to tensor's inverse of scale data.
 */
float *nvte_tensor_scale_inv(const NVTETensor tensor);

/*! \brief Get a tensor's scale_inv shape.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A scale_inv shape of the input tensor.
 */
NVTEShape nvte_tensor_scale_inv_shape(const NVTETensor tensor);

/*! \brief Reset tensor value to zero.
 *
 *  \param[in] tensor Tensor.
 *  \param[in] stream CUDA stream to use for the operation.
 */
void nvte_zero_tensor(const NVTETensor tensor, cudaStream_t stream);

/*! \brief Set a tensor parameter.
 *
 *  \param[in,out] tensor        Tensor.
 *  \param[in]     param         Tensor parameter type.
 *  \param[in]     buf           Memory address to read parameter value.
 *  \param[in]     size_in_bytes Size of buf.
 */
void nvte_set_tensor_param(NVTETensor tensor, NVTETensorParam param, const void *buf,
                           size_t size_in_bytes);

/*! \brief Deprecated alias for nvte_set_tensor_param.
 *
 *  \deprecated Use nvte_set_tensor_param instead.
 */
static inline void nvte_set_tensor_param_v2(NVTETensor tensor, NVTETensorParam param,
                                            const void *buf, size_t size_in_bytes) {
  nvte_set_tensor_param(tensor, param, buf, size_in_bytes);
}

/*! \brief Query a tensor parameter.
 *
 *  \param[in]  tensor        Tensor.
 *  \param[in]  param         Tensor parameter type.
 *  \param[out] buf           Memory address to write parameter value.
 *                            Ignored if NULL.
 *  \param[in]  size_in_bytes Size of buf.
 *  \param[out] size_written  Number of bytes that have been written to
 *                            buf. If buf is NULL, then the number of
 *                            bytes that would have been written.
 */
void nvte_get_tensor_param(const NVTETensor tensor, NVTETensorParam param, void *buf,
                           size_t size_in_bytes, size_t *size_written);

/*! \brief Deprecated alias for nvte_get_tensor_param.
 *
 *  \deprecated Use nvte_get_tensor_param instead.
 */
static inline void nvte_get_tensor_param_v2(const NVTETensor tensor, NVTETensorParam param,
                                            void *buf, size_t size_in_bytes, size_t *size_written) {
  nvte_get_tensor_param(tensor, param, buf, size_in_bytes, size_written);
}

/*! \brief Get the granularity of scaling of this tensor.
 *
 *  \param[in] tensor Tensor.
 *
 *  \return A struct containing the granularity of tensor's scaling.
 */
NVTEScalingMode nvte_tensor_scaling_mode(const NVTETensor tensor);

/*! Max number of tensors in an NVTETensorPack. */
#define NVTE_TENSOR_PACK_MAX_SIZE 10

/*! \struct NVTETensorPack
    \brief Pack of tensors, generally used for auxiliary outputs.
 */
typedef struct NVTETensorPack {
  /*! Wrappers of tensors. They do not hold the associated memory. */
  NVTETensor tensors[NVTE_TENSOR_PACK_MAX_SIZE];
  /*! Actual number of tensors in the pack, 0 <= size <= NVTE_TENSOR_PACK_MAX_SIZE. */
  size_t size;
} NVTETensorPack;

/*! \brief Create `tensors` in NVTETensorPack and set its size to 0.
 */
void nvte_tensor_pack_create(NVTETensorPack *pack);

/*! \brief Destroy `tensors` in NVTETensorPack.
 */
void nvte_tensor_pack_destroy(NVTETensorPack *pack);

/*! \brief Configuration for tensor quantization. */
typedef void *NVTEQuantizationConfig;

/*! \struct NVTEPhiloxState
 *  \brief Philox RNG seed and offset, in the form nvte_extract_seed_and_offset takes them.
 *
 *  If captured is false, the seed is seed_val and the offset is offset_val. Otherwise both are
 *  read on the device when the work runs, as when a CUDA graph is replayed: the seed is
 *  *seed_ptr and the offset is *offset_ptr + offset_intragraph.
 */
typedef struct NVTEPhiloxState {
  bool captured;              /*!< Whether the state was taken during CUDA graph capture */
  int64_t *seed_ptr;          /*!< Device pointer to the seed, if captured */
  uint64_t seed_val;          /*!< Seed, if not captured */
  int64_t *offset_ptr;        /*!< Device pointer to the base offset, if captured */
  uint64_t offset_val;        /*!< Offset, if not captured */
  uint32_t offset_intragraph; /*!< Offset added to *offset_ptr, if captured */
} NVTEPhiloxState;

/*! \enum NVTEQuantizationConfigAttribute
 * \brief Type of option for tensor quantization.
 */
typedef enum NVTEQuantizationConfigAttribute {
  /*! Whether to force power of 2 scales */
  kNVTEQuantizationConfigForcePow2Scales = 0,
  /*! Small value to add to amax for numerical stability */
  kNVTEQuantizationConfigAmaxEpsilon = 1,
  /*! Noop tensor (containing a scalar).
   If the scalar element value = 1, quantization kernel will early exit.
   This is a tensor because the flag must be on GPU in order to enable
   conditional early even when captured in a static CUDA graph.
  */
  kNVTEQuantizationConfigNoopTensor = 2,
  /*! RNG state (NVTETensor with 2 elements - seed and offset */
  kNVTEQuantizationConfigRNGState = 4,
  /*! Whether to use 2D block scaling for NVFP4 */
  kNVTEQuantizationConfigNVFP42DQuantization = 5,
  /*! Whether to enable stochastic rounding */
  kNVTEQuantizationConfigStochasticRounding = 6,
  /*! Whether to enable fast math operations with reduced accuracy.
   *
   *  Optimizations are kernel-specific and they may be applied
   *  inconsistently between kernels.
   */
  kNVTEQuantizationConfigUseFastMath = 7,
  /*! Method for NVFP4 4over6 block scale selection.
   *
   *  Non-disabled modes evaluate map-to-4 and map-to-6 candidates for each
   *  1x16 block and store the lower-error candidate. The value is an
   *  NVTENVFP44Over6Mode encoded as uint8_t.
   */
  kNVTEQuantizationConfigNVFP44Over6Mode = 8,
  /*! Whether the NVFP4 4over6 candidate error computation may use fast math.
   *
   *  This is intentionally separate from kNVTEQuantizationConfigUseFastMath so
   *  callers can keep candidate selection bitwise deterministic independent
   *  of ordinary NVFP4 fast-math settings.
   */
  kNVTEQuantizationConfigNVFP44Over6ErrUseFastMath = 9,
  /*! Whether to use 2D block scaling for MXFP8 */
  kNVTEQuantizationConfigMXFP82DQuantization = 10,
  /*! Philox state (NVTEPhiloxState) to take the stochastic rounding seed and offset from.
   *
   *  NVFP4 quantization through nvte_quantize or nvte_multi_tensor_quantize reads it in place
   *  of the RNG state tensor's contents, and fills that tensor from it only for a kernel that
   *  reads the tensor, so the RNG state tensor must still be set. Other functions read only the
   *  RNG state tensor.
   */
  kNVTEQuantizationConfigPhiloxState = 11,
  kNVTEQuantizationConfigNumAttributes
} NVTEQuantizationConfigAttribute;

/*! \brief Create a new quantization config.
 *  \return A new quantization config.
 */
NVTEQuantizationConfig nvte_create_quantization_config(void);

/*! \brief Query an option in quantization config.
 *
 *  \param[in]  config        Quantization config.
 *  \param[in]  attr          Option type.
 *  \param[out] buf           Memory address to write option value.
 *                            Ignored if NULL.
 *  \param[in]  size_in_bytes Size of buf.
 *  \param[out] size_written  Number of bytes that have been written to
 *                            buf. If buf is NULL, then the number of
 *                            bytes that would have been written.
 */
void nvte_get_quantization_config_attribute(NVTEQuantizationConfig config,
                                            NVTEQuantizationConfigAttribute attr, void *buf,
                                            size_t size_in_bytes, size_t *size_written);

/*! \brief Set an option in quantization config.
 *
 *  \param[in,out] config        Quantization config.
 *  \param[in]     attr          Option type.
 *  \param[in]     buf           Memory address to read option value.
 *  \param[in]     size_in_bytes Size of buf.
 */
void nvte_set_quantization_config_attribute(NVTEQuantizationConfig config,
                                            NVTEQuantizationConfigAttribute attr, const void *buf,
                                            size_t size_in_bytes);

/*! \brief Destroy a quantization config.
 *
 *  \param[in] config Config to be destroyed.
 */
void nvte_destroy_quantization_config(NVTEQuantizationConfig config);

/*! \brief Check if non-TN FP8 Gemm is supported.
 *
 *  \return A flag which indicates whether non-TN FP8 Gemm is supported or not.
 */
bool nvte_is_non_tn_fp8_gemm_supported(void);

/*! \brief Performs a memset of the data at the given pointer and size in bytes.
 *
 *  \param[in] ptr Pointer to the memory to be set.
 *  \param[in] value Value to set the memory to.
 *  \param[in] size_in_bytes Size of the memory in bytes.
 *  \param[in] stream CUDA stream to use for the operation.
 *
 *  This function calls a fill kernel for small sizes and calls cudaMemsetAsync for larger sizes.
*/
void nvte_memset(void *ptr, int value, size_t size_in_bytes, cudaStream_t stream);

/*! \brief Compute scaled prefix-sum offsets for grouped tensors.
 *
 *  Computes:
 *    output[0] = 0
 *    output[i + 1] = sum_{j=0..i}(split_sizes[j] * stride)
 *  for i in [0, num_splits - 1].
 *
 *  \param[in] split_sizes Pointer to device int64 array of size num_splits.
 *  \param[out] output Pointer to device int64 array of size num_splits + 1.
 *  \param[in] num_splits Number of entries in split_sizes.
 *  \param[in] stride Scale factor applied to each split_sizes entry.
 *  \param[in] stream CUDA stream to use for the operation.
 */
void nvte_splits_to_offsets(const int64_t *split_sizes, int64_t *output, size_t num_splits,
                            int64_t stride, cudaStream_t stream);

/*! \brief Compute prefix-sum element offsets for grouped tensors with both dimensions varying.
 *
 *  Given per-tensor "first" and "last" dimensions, compute the cumulative
 *  element offsets:
 *
 *    output[0] = 0
 *    output[i] = sum_{j < i} first_dims[j] * last_dims[j]   for i in [1, N]
 *
 *  where N is the number of entries in first_dims (== entries in last_dims).
 *
 *  \param[in] first_dims  Per-tensor first dim, int32/int64 1D tensor of shape [N].
 *  \param[in] last_dims   Per-tensor last dim, int32/int64 1D tensor of shape [N].
 *  \param[out] output     Int32/int64 1D output tensor of shape [N + 1].
 *  \param[in] stream      CUDA stream to use for the operation.
 */
void nvte_splits_to_offsets_2d(const NVTETensor first_dims, const NVTETensor last_dims,
                               NVTETensor output, cudaStream_t stream);

/*! \brief Compute multiple scaled prefix-sum offsets for grouped tensors.
 *
 *  Computes a prefix-sum over the values in split_sizes, and for each
 *  output multiplies the prefix-sum by a stride. Inputs and outputs
 *  can be any combination of int32 and int64 tensors.
 *
 *  Every split size must be a multiple of split_alignment. This is
 *  asserted on the device without synchronizing the host, so the
 *  validation remains active during CUDA graph replay.
 *
 *  \param[in] split_sizes Device int32/int64 split sizes with shape [N].
 *  \param[in] split_alignment Positive required divisor of every split size.
 *             Pass 1 to skip the alignment check.
 *  \param[out] outputs Array of int32/int64 1D output tensors, one per scan.
 *  \param[in] strides Per-output scale factor. Length num_outputs.
 *  \param[in] include_leading_zero Per-output flag: 0 if outputs[i] has length N
 *             (inclusive scan), nonzero if outputs[i] has length N + 1 (inclusive
 *             scan prepended with zero). Length num_outputs.
 *  \param[in] num_outputs Number of output tensors.
 *  \param[in] stream CUDA stream to use for the operation.
 */
void nvte_splits_to_offsets_multi(NVTETensor split_sizes, size_t split_alignment,
                                  NVTETensor *outputs, const int64_t *strides,
                                  const int *include_leading_zero, size_t num_outputs,
                                  cudaStream_t stream);

/*! \brief Deprecated alias for nvte_splits_to_offsets_multi.
 *
 *  \deprecated Use nvte_splits_to_offsets_multi instead.
 */
static inline void nvte_splits_to_offsets_multi_v2(NVTETensor split_sizes, size_t split_alignment,
                                                   NVTETensor *outputs, const int64_t *strides,
                                                   const int *include_leading_zero,
                                                   size_t num_outputs, cudaStream_t stream) {
  nvte_splits_to_offsets_multi(split_sizes, split_alignment, outputs, strides, include_leading_zero,
                               num_outputs, stream);
}

/*! \brief TE Grouped Tensor type
 *
 * NVTEGroupedTensor is a collection of tensors with potentially different shapes
 * but the same dtype and scaling mode. It does not own the memory it points to.
 */
typedef void *NVTEGroupedTensor;

/*! \enum NVTEGroupedTensorParam
 *  \brief Indicates the kind of the grouped tensor parameter to set/get.
 */
typedef enum NVTEGroupedTensorParam {
  kNVTEGroupedRowwiseData = 0,        /*!< Data usable in rowwise manner */
  kNVTEGroupedColumnwiseData = 1,     /*!< Data usable in columnwise manner */
  kNVTEGroupedScale = 2,              /*!< Scale tensor */
  kNVTEGroupedAmax = 3,               /*!< Amax tensor */
  kNVTEGroupedRowwiseScaleInv = 4,    /*!< Scale inverse tensor for decoding Rowwise Data */
  kNVTEGroupedColumnwiseScaleInv = 5, /*!< Scale inverse tensor for decoding Columnwise Data */
  kNVTEGroupedColumnwiseAmax = 6,     /*!< Columnwise Amax tensor */
  kNVTEGroupedFirstDims = 7, /*!< First dimension sizes (device pointer to int64_t array) */
  kNVTEGroupedLastDims = 8,  /*!< Last dimension sizes (device pointer to int64_t array) */
  kNVTEGroupedTensorOffsets =
      9, /*!< Tensor offsets for contiguous layout (device pointer to int64_t array) */
  kNVTEGroupedWithGEMMSwizzledScales =
      10, /*!< Whether scaling factors are in format expected by GEMM */
  kNVTEGroupedRowScaledNVFP4 =
      11, /*!< Whether NVFP4 data uses row scaling instead of tensor scaling */
  kNVTENumGroupedTensorParams
} NVTEGroupedTensorParam;

/* EXPERIMENTAL FEATURE AND SUBJECT TO CHANGE. */
/*! \brief Create a new TE grouped tensor.
 *
 * Create a new TE grouped tensor. Before use its parameters need to be set.
 * TE grouped tensors are just wrappers on top of raw data and do not
 * own memory.
 *
 *  \param[in] scaling_mode    Scaling mode of the grouped tensor.
 *  \param[in] num_tensors     Number of tensors in the group (must be > 0).
 *  \param[in] logical_shape   Logical 2D shape of the grouped data.
 *
 *  \return A new TE grouped tensor.
 */
NVTEGroupedTensor nvte_create_grouped_tensor(NVTEScalingMode scaling_mode, size_t num_tensors,
                                             NVTEShape logical_shape);

/* EXPERIMENTAL FEATURE AND SUBJECT TO CHANGE. */
/*! \brief Destroy a TE grouped tensor.
 *
 * Since the TE grouped tensor does not own memory, the underlying
 * data is not freed during this operation.
 *
 *  \param[in] tensor Grouped tensor to be destroyed.
 */
void nvte_destroy_grouped_tensor(NVTEGroupedTensor tensor);

/* EXPERIMENTAL FEATURE AND SUBJECT TO CHANGE. */
/*! \brief Set a grouped tensor parameter.
 *
 *  \param[in,out] tensor        Grouped tensor.
 *  \param[in]     param         Grouped tensor parameter type.
 *  \param[in]     buf           Memory address to read parameter value.
 *  \param[in]     size_in_bytes Size of buf.
 */
void nvte_set_grouped_tensor_param(NVTEGroupedTensor tensor, NVTEGroupedTensorParam param,
                                   const void *buf, size_t size_in_bytes);

/* EXPERIMENTAL FEATURE AND SUBJECT TO CHANGE. */
/*! \brief Query a grouped tensor parameter.
 *
 *  \param[in]  tensor        Grouped tensor.
 *  \param[in]  param         Grouped tensor parameter type.
 *  \param[out] buf           Memory address to write parameter value.
 *                            Ignored if NULL.
 *  \param[in]  size_in_bytes Size of buf.
 *  \param[out] size_written  Number of bytes that have been written to
 *                            buf. If buf is NULL, then the number of
 *                            bytes that would have been written.
 */
void nvte_get_grouped_tensor_param(const NVTEGroupedTensor tensor, NVTEGroupedTensorParam param,
                                   void *buf, size_t size_in_bytes, size_t *size_written);

/* EXPERIMENTAL FEATURE AND SUBJECT TO CHANGE. */
/*! \brief Get the number of tensors in a grouped tensor.
 *
 *  \param[in] tensor Grouped tensor.
 *
 *  \return Number of tensors in the group.
 */
size_t nvte_grouped_tensor_num_tensors(const NVTEGroupedTensor tensor);

/* EXPERIMENTAL FEATURE AND SUBJECT TO CHANGE. */
/*! \brief Get a grouped tensor's data type.
 *
 *  \param[in] tensor Grouped tensor.
 *
 *  \return A data type of the grouped tensor.
 */
NVTEDType nvte_grouped_tensor_type(const NVTEGroupedTensor tensor);

/* EXPERIMENTAL FEATURE AND SUBJECT TO CHANGE. */
/*! \brief Get a scaling mode of the grouped tensor.
 *
 *  \param[in] tensor Grouped tensor.
 *
 *  \return Scaling mode of the grouped tensor.
 */
NVTEScalingMode nvte_grouped_tensor_scaling_mode(const NVTEGroupedTensor tensor);

/* EXPERIMENTAL FEATURE AND SUBJECT TO CHANGE. */
/*! \brief Get the logical shape of a grouped tensor.
 *
 *  \param[in] tensor Grouped tensor.
 *
 *  \return Logical 2D shape.
 */
NVTEShape nvte_get_grouped_tensor_logical_shape(const NVTEGroupedTensor tensor);

#ifdef __cplusplus
}  // extern "C"

#include <utility>
#include <vector>

/*! \namespace transformer_engine
 *  \brief Namespace containing C++ API of Transformer Engine.
 */
namespace transformer_engine {

/*! \enum DType
 *  \brief TE datatype.
 */
enum class DType {
  kByte = 0,
  kInt16 = 1,
  kInt32 = 2,
  kInt64 = 3,
  kFloat32 = 4,
  kFloat16 = 5,
  kBFloat16 = 6,
  kFloat8E4M3 = 7,
  kFloat8E5M2 = 8,
  kFloat8E8M0 = 9,
  kFloat4E2M1 = 10,
  kFloat8UE5M3 = 11,
  kNumTypes
};

/*! \brief Check if TE datatype is FP8
 *
 *  Return whether datatype is FP8 E4M3 or FP8 E5M2. Other FP8 formats
 *  (E8M0, UE5M3) are not used as primary data encoding, but are
 *  auxiliary types for block scaling formats.
 *
 *  \param[in] t      TE Datatype of interest
 */
inline bool is_fp8_dtype(const DType t) {
  return t == DType::kFloat8E4M3 || t == DType::kFloat8E5M2;
}

/*! \brief Check if TE datatype is FP4
 *
 * Return true if TE datatype is FP4
 *  \param[in] t      TE Datatype of interest
 */
inline bool is_fp4_dtype(const DType t) { return t == DType::kFloat4E2M1; }

/*! \brief Check if TE datatype is high precision (FP32, FP16, BF16)
 *
 * Return true if TE datatype is high precision
 *  \param[in] t      TE Datatype of interest
 */
inline bool is_high_precision_dtype(const DType t) {
  return t == DType::kFloat32 || t == DType::kBFloat16 || t == DType::kFloat16;
}

/*! \struct TensorWrapper
 *  \brief C++ wrapper for the NVTETensor class.
 */
class TensorWrapper {
 public:
  /*! \brief Constructs new TensorWrapper.
   *
   * Create a new TE tensor with a given shape, datatype and data.
   * TE tensors are just wrappers on top of raw data and do not
   * own memory.
   *
   *  \param[in] dptr  Pointer to the tensor data.
   *  \param[in] shape Shape of the tensor.
   *  \param[in] dtype Data type of the tensor.
   *  \param[in] amax_dptr       Pointer to the AMAX value.
   *  \param[in] scale_dptr      Pointer to the scale value.
   *  \param[in] scale_inv_shape Shape of scale_inv
   *  \param[in] scale_inv_dptr  Pointer to the inverse of scale value.
   *  \param[in] scaling_mode    Tensor data format.
   */
  TensorWrapper(void *dptr, const NVTEShape &shape, const DType dtype, float *amax_dptr = nullptr,
                float *scale_dptr = nullptr, float *scale_inv_dptr = nullptr,
                NVTEShape scale_inv_shape = defaultShape,
                const NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING) {
    tensor_ = nvte_create_tensor(scaling_mode);
    NVTEBasicTensor data = {dptr, static_cast<NVTEDType>(dtype), shape};
    nvte_set_tensor_param(tensor_, kNVTERowwiseData, &data, sizeof(data));
    NVTEBasicTensor amax = {amax_dptr, kNVTEFloat32,
                            amax_dptr != nullptr ? defaultShape : emptyShape};
    nvte_set_tensor_param(tensor_, kNVTEAmax, &amax, sizeof(amax));
    NVTEBasicTensor scale = {scale_dptr, kNVTEFloat32,
                             scale_dptr != nullptr ? defaultShape : emptyShape};
    nvte_set_tensor_param(tensor_, kNVTEScale, &scale, sizeof(scale));
    if (scale_inv_dptr == nullptr && scale_inv_shape.ndim == defaultShape.ndim &&
        scale_inv_shape.ndim == 1 && scale_inv_shape.data[0] == defaultShape.data[0]) {
      // Scale-inv pointer has not been provided and shape matches default
      scale_inv_shape = emptyShape;
    }
    NVTEBasicTensor scale_inv = {scale_inv_dptr, kNVTEFloat32, scale_inv_shape};
    nvte_set_tensor_param(tensor_, kNVTERowwiseScaleInv, &scale_inv, sizeof(scale_inv));
  }

  /*! \brief Constructs new TensorWrapper.
   *
   * Create a new TE tensor with a given shape, datatype and data.
   * TE tensors are just wrappers on top of raw data and do not
   * own memory.
   *
   *  \param[in] dptr  Pointer to the tensor data.
   *  \param[in] shape Shape of the tensor.
   *  \param[in] dtype Data type of the tensor.
   *  \param[in] amax_dptr       Pointer to the AMAX value.
   *  \param[in] scale_dptr      Pointer to the scale value.
   *  \param[in] scale_inv_shape Shape of scale_inv
   *  \param[in] scale_inv_dptr  Pointer to the inverse of scale value.
   *  \param[in] scaling_mode    Tensor data format.
   */
  TensorWrapper(void *dptr, const std::vector<size_t> &shape, const DType dtype,
                float *amax_dptr = nullptr, float *scale_dptr = nullptr,
                float *scale_inv_dptr = nullptr, const std::vector<size_t> &scale_inv_shape = {1},
                const NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING)
      : TensorWrapper(dptr, nvte_make_shape(shape.data(), shape.size()), dtype, amax_dptr,
                      scale_dptr, scale_inv_dptr,
                      nvte_make_shape(scale_inv_shape.data(), scale_inv_shape.size()),
                      scaling_mode) {}

  /*! \brief Constructs new empty TensorWrapper.
   *
   * Create a new empty TE tensor which holds nothing.
   */
  explicit TensorWrapper(const NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING)
      : tensor_(nvte_create_tensor(scaling_mode)) {}

  /*! \brief TensorWrapper destructor. */
  ~TensorWrapper() { nvte_destroy_tensor(tensor_); }

  TensorWrapper &operator=(const TensorWrapper &other) = delete;
  TensorWrapper(const TensorWrapper &other) = delete;

  /*! \brief Constructs new TensorWrapper from existing TensorWrapper.
   *
   * Pass an existing TE tensor to a new TensorWrapper.
   *
   *  \param[in,out] other The source of the data.
   */
  TensorWrapper(TensorWrapper &&other) {
    tensor_ = other.tensor_;
    other.tensor_ = nullptr;
  }

  /*! \brief Assign the data from existing TensorWrapper.
   *
   * Change ownership of an existing TE tensor.
   *
   *  \param[in,out] other The source of the data.
   */
  TensorWrapper &operator=(TensorWrapper &&other) {
    if (this == &other) return *this;
    nvte_destroy_tensor(tensor_);
    tensor_ = other.tensor_;
    other.tensor_ = nullptr;
    return *this;
  }

  // Parameter setters
  template <typename ShapeType>
  TensorWrapper &set_parameter(const NVTETensorParam param, void *dptr, DType type,
                               const ShapeType &shape) noexcept {
    NVTEShape nvte_shape = this->convertShape(shape);
    NVTEBasicTensor data = {dptr, static_cast<NVTEDType>(type), nvte_shape};
    nvte_set_tensor_param(tensor_, param, &data, sizeof(data));
    return *this;
  }

  template <typename ShapeType>
  TensorWrapper &set_rowwise_data(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTERowwiseData, dptr, type, shape);
  }

  template <typename ShapeType>
  TensorWrapper &set_columnwise_data(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEColumnwiseData, dptr, type, shape);
  }

  template <typename ShapeType>
  TensorWrapper &set_scale(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEScale, dptr, type, shape);
  }

  template <typename ShapeType>
  TensorWrapper &set_amax(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEAmax, dptr, type, shape);
  }

  template <typename ShapeType>
  TensorWrapper &set_rowwise_scale_inv(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTERowwiseScaleInv, dptr, type, shape);
  }

  template <typename ShapeType>
  TensorWrapper &set_columnwise_scale_inv(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEColumnwiseScaleInv, dptr, type, shape);
  }

  template <typename ShapeType>
  TensorWrapper &set_columnwise_amax(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEColumnwiseAmax, dptr, type, shape);
  }

  void set_with_gemm_swizzled_scales(bool with_gemm_swizzled_scales) {
    const auto val = static_cast<uint8_t>(with_gemm_swizzled_scales);
    nvte_set_tensor_param(tensor_, kNVTEWithGEMMSwizzledScales, &val, sizeof(val));
  }

  void set_row_scaled_nvfp4(bool row_scaled_nvfp4) {
    const auto val = static_cast<uint8_t>(row_scaled_nvfp4);
    nvte_set_tensor_param(tensor_, kNVTERowScaledNVFP4, &val, sizeof(val));
  }

  void set_nvfp4_e4m3_max(int nvfp4_e4m3_max) {
    const auto val = nvfp4_e4m3_max;
    nvte_set_tensor_param(tensor_, kNVTENVFP4E4M3Max, &val, sizeof(val));
  }

  // Parameter getters

  NVTEBasicTensor get_parameter(const NVTETensorParam param) const noexcept {
    NVTEBasicTensor ret;
    nvte_get_tensor_param(tensor_, param, &ret, sizeof(ret), nullptr);
    return ret;
  }

  NVTEBasicTensor get_rowwise_data() const noexcept { return get_parameter(kNVTERowwiseData); }

  NVTEBasicTensor get_columnwise_data() const noexcept {
    return get_parameter(kNVTEColumnwiseData);
  }

  NVTEBasicTensor get_scale() const noexcept { return get_parameter(kNVTEScale); }

  NVTEBasicTensor get_amax() const noexcept { return get_parameter(kNVTEAmax); }

  NVTEBasicTensor get_rowwise_scale_inv() const noexcept {
    return get_parameter(kNVTERowwiseScaleInv);
  }

  NVTEBasicTensor get_columnwise_scale_inv() const noexcept {
    return get_parameter(kNVTEColumnwiseScaleInv);
  }

  NVTEBasicTensor get_columnwise_amax() const noexcept {
    return get_parameter(kNVTEColumnwiseAmax);
  }

  bool get_with_gemm_swizzled_scales() const {
    uint8_t val = 0;
    nvte_get_tensor_param(tensor_, kNVTEWithGEMMSwizzledScales, &val, sizeof(val), nullptr);
    return static_cast<bool>(val);
  }

  bool get_row_scaled_nvfp4() const {
    uint8_t val = 0;
    nvte_get_tensor_param(tensor_, kNVTERowScaledNVFP4, &val, sizeof(val), nullptr);
    return static_cast<bool>(val);
  }

  int get_nvfp4_e4m3_max() const {
    int val = 0;
    nvte_get_tensor_param(tensor_, kNVTENVFP4E4M3Max, &val, sizeof(val), nullptr);
    return val;
  }

  /*! \brief Get an underlying NVTETensor.
   *
   *  \return NVTETensor held by this TensorWrapper.
   */
  NVTETensor data() const noexcept { return tensor_; }

  /*! \brief Get the shape of this TensorWrapper.
   *
   *  \return Shape of this TensorWrapper.
   */
  const NVTEShape shape() const noexcept {
    if (tensor_ == nullptr) {
      return emptyShape;
    }
    return nvte_tensor_shape(tensor_);
  }

  /*! \brief Get the shape of this TensorWrapper.
   *
   *  \return Shape of this TensorWrapper.
   */
  const NVTEShape columnwise_shape() const noexcept {
    if (tensor_ == nullptr) {
      return emptyShape;
    }
    return nvte_tensor_columnwise_shape(tensor_);
  }

  /*! \brief Get the size of this TensorWrapper in the given dimension.
   *
   *  \param[in] dim Dimension index.
   *
   *  \return Size of this TensorWrapper in given dimension.
   */
  size_t size(const size_t dim) const {
    if (tensor_ == nullptr) return 0;
    return nvte_tensor_size(tensor_, dim);
  }

  /*! \brief Get the number of dimensions for this TensorWrapper.
   *
   *  \return Number of dimensions for this TensorWrapper.
   */
  size_t ndim() const noexcept {
    if (tensor_ == nullptr) return 0;
    return nvte_tensor_ndims(tensor_);
  }

  /*! \brief Get the number of allocated elements in the tensor. This will return 0 for tensors
   *         with nullptr data even if the TensorWrapper has a non-zero shape.
   *
   *
   *  \return Number of elements in the tensor.
   */
  size_t numel() const noexcept {
    if (tensor_ == nullptr) return 0;
    return nvte_tensor_numel(tensor_);
  }

  /*! \brief Get the tensor's element size in bytes.
   *
   *  \return Element size in bytes.
   */
  size_t element_size() const noexcept {
    if (tensor_ == nullptr) return 0;
    return nvte_tensor_element_size(tensor_);
  }

  /*! \brief Get the tensor's element size in bits.
   *
   *  \return Element size in bits.
   */
  size_t element_size_bits() const noexcept {
    if (tensor_ == nullptr) return 0;
    return nvte_tensor_element_size_bits(tensor_);
  }

  /*! \brief Get the tensor's allocated size in bytes. This will return 0 for tensors with nullptr
   *         data even if the TensorWrapper has a non-zero shape and valid dtype.
   *
   *  \return Total tensor size in bytes.
   */
  size_t bytes() const noexcept {
    if (tensor_ == nullptr || this->dptr() == nullptr) return 0;
    return nvte_tensor_size_bytes(tensor_);
  }

  /*! \brief Get the data type of this TensorWrapper.
   *
   *  \return Data type of this TensorWrapper.
   */
  DType dtype() const noexcept {
    if (tensor_ == nullptr) return DType::kNumTypes;
    return static_cast<DType>(nvte_tensor_type(tensor_));
  }

  /*! \brief Get a raw pointer to the tensor's data.
   *
   *  \return A raw pointer to tensor's data.
   */
  void *dptr() const noexcept {
    if (tensor_ == nullptr) return nullptr;
    return nvte_tensor_data(tensor_);
  }

  /*! \brief Get a raw pointer to the tensor's data.
   *
   *  \return A raw pointer to tensor's data.
   */
  void *columnwise_dptr() const noexcept {
    if (tensor_ == nullptr) return nullptr;
    return nvte_tensor_columnwise_data(tensor_);
  }

  /*! \brief Get a pointer to the tensor's amax data.
   *
   *  \return A pointer to tensor's amax data.
   */
  float *amax() const noexcept {
    if (tensor_ == nullptr) return nullptr;
    return nvte_tensor_amax(tensor_);
  }

  /*! \brief Get a pointer to the tensor's scale data.
   *
   *  \return A pointer to tensor's scale data.
   */
  float *scale() const noexcept {
    if (tensor_ == nullptr) return nullptr;
    return nvte_tensor_scale(tensor_);
  }

  /*! \brief Get a pointer to the tensor's inverse of scale data.
   *
   *  \return A pointer to tensor's inverse of scale data.
   */
  float *scale_inv() const noexcept {
    if (tensor_ == nullptr) return nullptr;
    return nvte_tensor_scale_inv(tensor_);
  }

  /*! \brief Get the scale_inv_shape of this TensorWrapper.
   *
   *  \return scale_inv_shape of this TensorWrapper.
   */
  const NVTEShape scale_inv_shape() const noexcept {
    if (tensor_ == nullptr) {
      return emptyShape;
    }
    return nvte_tensor_scale_inv_shape(tensor_);
  }

  /*! \brief Get a scaling mode of the tensor.
   *
   *  \return Scaling mode of the tensor.
   */
  NVTEScalingMode scaling_mode() const noexcept {
    if (tensor_ == nullptr) return NVTE_DELAYED_TENSOR_SCALING;
    return nvte_tensor_scaling_mode(tensor_);
  }

  void zero_(cudaStream_t stream) { nvte_zero_tensor(tensor_, stream); }

  static constexpr size_t defaultData = 1;
  static constexpr NVTEShape defaultShape = {
      {defaultData, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 1};
  static constexpr NVTEShape emptyShape = {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 1};

 private:
  NVTEShape convertShape(const NVTEShape &s) { return s; }

  NVTEShape convertShape(const std::vector<size_t> &s) {
    return nvte_make_shape(s.data(), s.size());
  }

  /*! \brief Wrapped NVTETensor. */
  NVTETensor tensor_ = nullptr;
};

/*! \struct MultiTensorWrapper
 *  \brief C++ wrapper for a batch of NVTETensors allocated together.
 */
class MultiTensorWrapper {
 public:
  /*! \brief Constructs an empty batch. */
  MultiTensorWrapper() = default;

  /*! \brief Allocates a batch of NVTETensors.
   *
   *  \param[in] num_tensors   Number of tensors to allocate.
   *  \param[in] scaling_mode  Scaling mode shared by all tensors.
   */
  explicit MultiTensorWrapper(size_t num_tensors,
                              NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING)
      : tensors_(num_tensors) {
    if (!tensors_.empty()) {
      nvte_create_tensors(scaling_mode, tensors_.data(), tensors_.size());
    }
  }

  ~MultiTensorWrapper() {
    if (!tensors_.empty()) {
      nvte_destroy_tensors(tensors_.data(), tensors_.size());
    }
  }

  MultiTensorWrapper(const MultiTensorWrapper &) = delete;
  MultiTensorWrapper &operator=(const MultiTensorWrapper &) = delete;

  MultiTensorWrapper(MultiTensorWrapper &&) noexcept = default;

  MultiTensorWrapper &operator=(MultiTensorWrapper &&other) noexcept {
    if (this == &other) return *this;
    if (!tensors_.empty()) {
      nvte_destroy_tensors(tensors_.data(), tensors_.size());
    }
    tensors_ = std::move(other.tensors_);
    return *this;
  }

  /*! \brief Number of tensors in the batch. */
  size_t size() const noexcept { return tensors_.size(); }

  /*! \brief Whether the batch is empty. */
  bool empty() const noexcept { return tensors_.empty(); }

  /*! \brief Access an NVTETensor by index. */
  NVTETensor operator[](size_t i) const noexcept { return tensors_[i]; }

  /*! \brief Pointer to the underlying NVTETensor array. */
  NVTETensor *data() noexcept { return tensors_.data(); }
  const NVTETensor *data() const noexcept { return tensors_.data(); }

  /*! \brief Implicit conversion for multi-tensor C API calls. */
  operator NVTETensor *() noexcept { return tensors_.data(); }

  /*! \brief Iteration over the underlying NVTETensors. */
  auto begin() noexcept { return tensors_.begin(); }
  auto end() noexcept { return tensors_.end(); }
  auto begin() const noexcept { return tensors_.begin(); }
  auto end() const noexcept { return tensors_.end(); }

 private:
  std::vector<NVTETensor> tensors_;
};

/*! \struct GroupedTensorWrapper
 *  \brief C++ wrapper for the NVTEGroupedTensor class.
 */

class GroupedTensorWrapper {
 public:
  /*! \brief Constructs new GroupedTensorWrapper.
   *
   * Create a new TE grouped tensor with a given logical shape.
   * TE grouped tensors are just wrappers on top of raw data and do not
   * own memory.
   *
   *  \param[in] num_tensors   Number of tensors in the group (must be > 0).
   *  \param[in] logical_shape Logical 2D shape of the grouped data.
   *  \param[in] scaling_mode  Tensor data format.
   */
  GroupedTensorWrapper(const size_t num_tensors, const NVTEShape &logical_shape,
                       const NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING)
      : tensor_(nvte_create_grouped_tensor(scaling_mode, num_tensors, logical_shape)) {}

  /*! \brief Constructs new GroupedTensorWrapper.
   *
   * Create a new TE grouped tensor with a given logical shape.
   *
   *  \param[in] num_tensors   Number of tensors in the group (must be > 0).
   *  \param[in] logical_shape Logical 2D shape of the grouped data.
   *  \param[in] scaling_mode  Tensor data format.
   */
  GroupedTensorWrapper(const size_t num_tensors, const std::vector<size_t> &logical_shape,
                       const NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING)
      : GroupedTensorWrapper(num_tensors,
                             nvte_make_shape(logical_shape.data(), logical_shape.size()),
                             scaling_mode) {}

  /*! \brief GroupedTensorWrapper destructor. */
  ~GroupedTensorWrapper() { nvte_destroy_grouped_tensor(tensor_); }

  GroupedTensorWrapper &operator=(const GroupedTensorWrapper &other) = delete;
  GroupedTensorWrapper(const GroupedTensorWrapper &other) = delete;

  /*! \brief Constructs new GroupedTensorWrapper from existing GroupedTensorWrapper. */
  GroupedTensorWrapper(GroupedTensorWrapper &&other) {
    tensor_ = other.tensor_;
    other.tensor_ = nullptr;
  }

  /*! \brief Assign the data from existing GroupedTensorWrapper. */
  GroupedTensorWrapper &operator=(GroupedTensorWrapper &&other) {
    if (this == &other) return *this;
    nvte_destroy_grouped_tensor(tensor_);
    tensor_ = other.tensor_;
    other.tensor_ = nullptr;
    return *this;
  }

  // Parameter setters
  template <typename ShapeType>
  GroupedTensorWrapper &set_parameter(const NVTEGroupedTensorParam param, void *dptr, DType type,
                                      const ShapeType &shape) noexcept {
    NVTEShape nvte_shape = this->convertShape(shape);
    NVTEBasicTensor data = {dptr, static_cast<NVTEDType>(type), nvte_shape};
    nvte_set_grouped_tensor_param(tensor_, param, &data, sizeof(data));
    return *this;
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_rowwise_data(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedRowwiseData, dptr, type, shape);
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_columnwise_data(void *dptr, DType type,
                                            const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedColumnwiseData, dptr, type, shape);
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_scale(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedScale, dptr, type, shape);
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_amax(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedAmax, dptr, type, shape);
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_rowwise_scale_inv(void *dptr, DType type,
                                              const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedRowwiseScaleInv, dptr, type, shape);
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_columnwise_scale_inv(void *dptr, DType type,
                                                 const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedColumnwiseScaleInv, dptr, type, shape);
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_columnwise_amax(void *dptr, DType type,
                                            const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedColumnwiseAmax, dptr, type, shape);
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_first_dims(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedFirstDims, dptr, type, shape);
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_last_dims(void *dptr, DType type, const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedLastDims, dptr, type, shape);
  }

  template <typename ShapeType>
  GroupedTensorWrapper &set_tensor_offsets(void *dptr, DType type,
                                           const ShapeType &shape) noexcept {
    return set_parameter(kNVTEGroupedTensorOffsets, dptr, type, shape);
  }

  void set_with_gemm_swizzled_scales(bool with_gemm_swizzled_scales) {
    const auto val = static_cast<uint8_t>(with_gemm_swizzled_scales);
    nvte_set_grouped_tensor_param(tensor_, kNVTEGroupedWithGEMMSwizzledScales, &val, sizeof(val));
  }

  void set_row_scaled_nvfp4(bool row_scaled_nvfp4) {
    const auto val = static_cast<uint8_t>(row_scaled_nvfp4);
    nvte_set_grouped_tensor_param(tensor_, kNVTEGroupedRowScaledNVFP4, &val, sizeof(val));
  }

  // Parameter getters
  NVTEBasicTensor get_parameter(const NVTEGroupedTensorParam param) const noexcept {
    NVTEBasicTensor ret;
    nvte_get_grouped_tensor_param(tensor_, param, &ret, sizeof(ret), nullptr);
    return ret;
  }

  NVTEBasicTensor get_rowwise_data() const noexcept {
    return get_parameter(kNVTEGroupedRowwiseData);
  }

  NVTEBasicTensor get_columnwise_data() const noexcept {
    return get_parameter(kNVTEGroupedColumnwiseData);
  }

  NVTEBasicTensor get_scale() const noexcept { return get_parameter(kNVTEGroupedScale); }

  NVTEBasicTensor get_amax() const noexcept { return get_parameter(kNVTEGroupedAmax); }

  NVTEBasicTensor get_rowwise_scale_inv() const noexcept {
    return get_parameter(kNVTEGroupedRowwiseScaleInv);
  }

  NVTEBasicTensor get_columnwise_scale_inv() const noexcept {
    return get_parameter(kNVTEGroupedColumnwiseScaleInv);
  }

  NVTEBasicTensor get_columnwise_amax() const noexcept {
    return get_parameter(kNVTEGroupedColumnwiseAmax);
  }

  NVTEBasicTensor get_first_dims() const noexcept { return get_parameter(kNVTEGroupedFirstDims); }

  NVTEBasicTensor get_last_dims() const noexcept { return get_parameter(kNVTEGroupedLastDims); }

  NVTEBasicTensor get_tensor_offsets() const noexcept {
    return get_parameter(kNVTEGroupedTensorOffsets);
  }

  bool get_with_gemm_swizzled_scales() const {
    uint8_t val = 0;
    nvte_get_grouped_tensor_param(tensor_, kNVTEGroupedWithGEMMSwizzledScales, &val, sizeof(val),
                                  nullptr);
    return static_cast<bool>(val);
  }

  bool get_row_scaled_nvfp4() const {
    uint8_t val = 0;
    nvte_get_grouped_tensor_param(tensor_, kNVTEGroupedRowScaledNVFP4, &val, sizeof(val), nullptr);
    return static_cast<bool>(val);
  }

  /*! \brief Get an underlying NVTEGroupedTensor.
   *
   *  \return NVTEGroupedTensor held by this GroupedTensorWrapper.
   */
  NVTEGroupedTensor data() const noexcept { return tensor_; }

  /*! \brief Get the number of tensors in this GroupedTensorWrapper. */
  size_t num_tensors() const noexcept {
    if (tensor_ == nullptr) return 0;
    return nvte_grouped_tensor_num_tensors(tensor_);
  }

  /*! \brief Get the data type of this GroupedTensorWrapper. */
  DType dtype() const noexcept {
    if (tensor_ == nullptr) return DType::kNumTypes;
    return static_cast<DType>(nvte_grouped_tensor_type(tensor_));
  }

  /*! \brief Get a scaling mode of the grouped tensor. */
  NVTEScalingMode scaling_mode() const noexcept {
    if (tensor_ == nullptr) return NVTE_DELAYED_TENSOR_SCALING;
    return nvte_grouped_tensor_scaling_mode(tensor_);
  }

  /*! \brief Get the logical shape of this GroupedTensorWrapper. */
  const NVTEShape logical_shape() const noexcept {
    if (tensor_ == nullptr) {
      return emptyShape;
    }
    return nvte_get_grouped_tensor_logical_shape(tensor_);
  }

  static constexpr size_t defaultData = 1;
  static constexpr NVTEShape defaultShape = {
      {defaultData, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 1};
  static constexpr NVTEShape emptyShape = {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 1};

 private:
  NVTEShape convertShape(const NVTEShape &s) { return s; }

  NVTEShape convertShape(const std::vector<size_t> &s) {
    return nvte_make_shape(s.data(), s.size());
  }

  /*! \brief Wrapped NVTEGroupedTensor. */
  NVTEGroupedTensor tensor_ = nullptr;
};

/*! \struct QuantizationConfigWrapper
 *  \brief C++ wrapper for NVTEQuantizationConfigWrapper.
 */
class QuantizationConfigWrapper {
 public:
  QuantizationConfigWrapper() : config_{nvte_create_quantization_config()} {}

  QuantizationConfigWrapper(const QuantizationConfigWrapper &) = delete;
  QuantizationConfigWrapper &operator=(const QuantizationConfigWrapper &) = delete;

  /*! \brief Move constructor. */
  QuantizationConfigWrapper(QuantizationConfigWrapper &&other) : config_{other.config_} {
    other.config_ = nullptr;
  }
  /*! \brief Move-assignment operator. */
  QuantizationConfigWrapper &operator=(QuantizationConfigWrapper &&other) {
    if (config_ != nullptr) {
      nvte_destroy_quantization_config(config_);
    }
    config_ = other.config_;
    other.config_ = nullptr;
    return *this;
  }

  ~QuantizationConfigWrapper() {
    if (config_ != nullptr) {
      nvte_destroy_quantization_config(config_);
      config_ = nullptr;
    }
  }

  /*! \brief Get the underlying NVTEQuantizationConfig.
   *
   *  \return NVTEQuantizationConfig held by this QuantizationConfigWrapper.
   */
  operator NVTEQuantizationConfig() const noexcept { return config_; }

  /*! \brief Set whether to force power of 2 scales */
  void set_force_pow_2_scales(bool force_pow_2_scales) {
    const auto val = static_cast<uint8_t>(force_pow_2_scales);
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigForcePow2Scales, &val,
                                           sizeof(val));
  }

  /*! \brief Set small value to add to amax */
  void set_amax_epsilon(float amax_epsilon) {
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigAmaxEpsilon,
                                           &amax_epsilon, sizeof(float));
  }

  /*! \brief Set noop tensor pointer */
  void set_noop_tensor(NVTETensor noop_tensor) {
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigNoopTensor, &noop_tensor,
                                           sizeof(NVTETensor));
  }

  /*! \brief Set stochastic rounding state */
  void set_rng_state(NVTETensor rng_state) {
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigRNGState, &rng_state,
                                           sizeof(NVTETensor));
  }

  /*! \brief Set the Philox state to take the stochastic rounding seed and offset from */
  void set_philox_state(const NVTEPhiloxState &philox_state) {
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigPhiloxState,
                                           &philox_state, sizeof(NVTEPhiloxState));
  }

  /*! \brief Set whether to use 2D block scaling for NVFP4 */
  void set_nvfp4_2d_quantization(bool nvfp4_2d_quantization) {
    const auto val = static_cast<uint8_t>(nvfp4_2d_quantization);
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigNVFP42DQuantization,
                                           &val, sizeof(val));
  }

  /*! \brief Set whether to use 2D block scaling for MXFP8 */
  void set_mxfp8_2d_quantization(bool mxfp8_2d_quantization) {
    const auto val = static_cast<uint8_t>(mxfp8_2d_quantization);
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigMXFP82DQuantization,
                                           &val, sizeof(val));
  }

  /*! \brief Set whether to use stochastic rounding */
  void set_stochastic_rounding(bool stochastic_rounding) {
    const auto val = static_cast<uint8_t>(stochastic_rounding);
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigStochasticRounding, &val,
                                           sizeof(val));
  }

  /*! \brief Set whether to enable fast math operations */
  void set_use_fast_math(bool use_fast_math) {
    const auto val = static_cast<uint8_t>(use_fast_math);
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigUseFastMath, &val,
                                           sizeof(val));
  }

  /*! \brief Set NVFP4 4over6 candidate-selection mode */
  void set_nvfp4_4over6_mode(NVTENVFP44Over6Mode mode) {
    const auto val = static_cast<uint8_t>(mode);
    nvte_set_quantization_config_attribute(config_, kNVTEQuantizationConfigNVFP44Over6Mode, &val,
                                           sizeof(val));
  }

  /*! \brief Set whether NVFP4 4over6 candidate error computation uses fast math */
  void set_nvfp4_4over6_err_use_fast_math(bool use_fast_math) {
    const auto val = static_cast<uint8_t>(use_fast_math);
    nvte_set_quantization_config_attribute(
        config_, kNVTEQuantizationConfigNVFP44Over6ErrUseFastMath, &val, sizeof(val));
  }

 private:
  /*! \brief Wrapped NVTEQuantizationConfig. */
  NVTEQuantizationConfig config_ = nullptr;
};

}  // namespace transformer_engine

#endif  // __cplusplus

#endif  // TRANSFORMER_ENGINE_TRANSFORMER_ENGINE_H_
