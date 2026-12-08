/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_PYTORCH_CSRC_COMMON_H_
#define TRANSFORMER_ENGINE_PYTORCH_CSRC_COMMON_H_

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/native/DispatchStub.h>
#include <c10/macros/Macros.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Float8_e5m2.h>
#include <cublasLt.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <torch/extension.h>
#include <torch/torch.h>
#include <transformer_engine/activation.h>
#include <transformer_engine/cast.h>
#include <transformer_engine/cast_transpose_noop.h>
#include <transformer_engine/comm_gemm_overlap.h>
#include <transformer_engine/fused_attn.h>
#include <transformer_engine/fused_rope.h>
#include <transformer_engine/fused_router.h>
#include <transformer_engine/gemm.h>
#include <transformer_engine/hadamard_transform.h>
#include <transformer_engine/multi_stream.h>
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/normalization.h>
#include <transformer_engine/padding.h>
#include <transformer_engine/permutation.h>
#include <transformer_engine/recipe.h>
#include <transformer_engine/softmax.h>
#include <transformer_engine/swizzle.h>
#include <transformer_engine/transformer_engine.h>
#include <transformer_engine/transpose.h>
#include <transformer_engine/utils.h>

#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <vector>

#include "c10/util/ArrayRef.h"
#include "common/util/logging.h"
#include "extensions/pybind_dtype_caster.h"

namespace transformer_engine::pytorch {

// in python we have: dist_group_type = torch.distributed.ProcessGroup
using dist_group_type = c10d::ProcessGroup;

// Each tensor here is shape (N, ) holding all scaling
// data for a single FP8 block, e.g. LayerNormLinear
class FP8TensorMeta {
 public:
  at::Tensor scale;
  at::Tensor scale_inv;
  at::Tensor amax_history;
};

// Used as named indices on the `scale`, `scale_inv`,
// and `amax` tensors in the `FP8TensorMeta` class.
enum FP8FwdTensors {
  GEMM1_INPUT = 0,
  GEMM1_WEIGHT = 1,
  GEMM1_OUTPUT = 2,
  GEMM2_INPUT = 3,
  GEMM2_WEIGHT = 4,
  GEMM2_OUTPUT = 5,
  GEMM3_INPUT = 6,
  GEMM3_WEIGHT = 7,
  GEMM3_OUTPUT = 8
};

// Used as named indices on the `scale`, `scale_inv`,
// and `amax` tensors in the `FP8TensorMeta` class.
enum FP8BwdTensors {
  GRAD_OUTPUT1 = 0,
  GRAD_INPUT1 = 1,
  GRAD_OUTPUT2 = 2,
  GRAD_INPUT2 = 3,
  GRAD_OUTPUT3 = 4,
  GRAD_INPUT3 = 5
};

class Quantizer {
 public:
  virtual NVTEScalingMode get_scaling_mode() const = 0;

  virtual void set_quantization_params(TensorWrapper* tensor) const = 0;

  /*! @brief Construct a tensor with uninitialized data */
  virtual std::pair<TensorWrapper, py::object> create_tensor(
      const std::vector<size_t>& shape, DType dtype,
      std::optional<at::Device> device = std::nullopt, bool pin_memory = false) const = 0;

  /*! @brief Construct a grouped tensor with uninitialized data
   *
   * @param tensor_offsets If provided, the precomputed inclusive scan of
   *   ``first_dims * logical_last_dim`` with a leading zero, used to locate
   *   each per-group sub-tensor in the shared backing buffer. If null, the
   *   offsets are computed from ``first_dims`` on demand. Passing this in lets
   *   callers that already have the scan (e.g. from
   *   ``tex.splits_to_offsets_multi``) skip the redundant kernel launch.
   */
  virtual std::pair<GroupedTensorWrapper, py::object> create_grouped_tensor(
      size_t num_tensors, const std::vector<size_t>& logical_shape, DType dtype,
      py::object quantizer, const std::optional<at::Tensor>& first_dims,
      const std::optional<at::Tensor>& last_dims,
      const std::optional<at::Tensor>& precomputed_tensor_offsets, size_t logical_first_dim,
      size_t logical_last_dim) const = 0;

  /*! @brief Convert a PyTorch tensor into a Transformer Engine C++ tensor
   *
   * The PyTorch tensor's attributes are modified to match the
   * quantizer's configuration.
   */
  virtual std::pair<TensorWrapper, py::object> convert_and_update_tensor(
      py::object tensor) const = 0;

  /*! @brief Convert to a quantized data format */
  virtual void quantize(const TensorWrapper& input, TensorWrapper& out,
                        const std::optional<TensorWrapper>& noop_flag = std::nullopt) = 0;

  virtual ~Quantizer() = default;

  DType dtype = DType::kNumTypes;
  bool rowwise_usage = true;
  bool columnwise_usage = true;
  bool internal = false;
  bool optimize_for_gemm = false;
  py::handle quantizer;

 protected:
  explicit Quantizer(const py::handle& quantizer);
};

class NoneQuantizer : public Quantizer {
 public:
  explicit NoneQuantizer(const py::handle& quantizer) : Quantizer(quantizer) {}

  NVTEScalingMode get_scaling_mode() const override { return NVTE_DELAYED_TENSOR_SCALING; }

  void set_quantization_params(TensorWrapper* tensor) const override {}

  std::pair<TensorWrapper, py::object> create_tensor(
      const std::vector<size_t>& shape, DType dtype,
      std::optional<at::Device> device = std::nullopt, bool pin_memory = false) const override;

  std::pair<GroupedTensorWrapper, py::object> create_grouped_tensor(
      size_t num_tensors, const std::vector<size_t>& logical_shape, DType dtype,
      py::object quantizer, const std::optional<at::Tensor>& first_dims,
      const std::optional<at::Tensor>& last_dims,
      const std::optional<at::Tensor>& precomputed_tensor_offsets, size_t logical_first_dim,
      size_t logical_last_dim) const override;

  /*! @brief Construct a tensor with pre-initialized data */
  std::pair<TensorWrapper, py::object> create_tensor(const std::vector<size_t>& shape, DType dtype,
                                                     at::Tensor data) const;

  std::pair<TensorWrapper, py::object> convert_and_update_tensor(py::object tensor) const override;

  void quantize(const TensorWrapper& input, TensorWrapper& out,
                const std::optional<TensorWrapper>& noop_flag = std::nullopt) override;
};

class Float8Quantizer : public Quantizer {
 public:
  at::Tensor scale;
  at::Tensor scale_inv;
  at::Tensor amax;

  explicit Float8Quantizer(const py::handle& quantizer);

  NVTEScalingMode get_scaling_mode() const override { return NVTE_DELAYED_TENSOR_SCALING; }

  void set_quantization_params(TensorWrapper* tensor) const override;

  std::pair<TensorWrapper, py::object> create_tensor(
      const std::vector<size_t>& shape, DType dtype,
      std::optional<at::Device> device = std::nullopt, bool pin_memory = false) const override;

  std::pair<GroupedTensorWrapper, py::object> create_grouped_tensor(
      size_t num_tensors, const std::vector<size_t>& logical_shape, DType dtype,
      py::object quantizer, const std::optional<at::Tensor>& first_dims,
      const std::optional<at::Tensor>& last_dims,
      const std::optional<at::Tensor>& precomputed_tensor_offsets, size_t logical_first_dim,
      size_t logical_last_dim) const override;

  /*! @brief Construct a tensor with pre-initialized data */
  std::pair<TensorWrapper, py::object> create_tensor(
      const std::vector<size_t>& shape, DType dtype, std::optional<at::Tensor> data,
      std::optional<at::Tensor> transpose, std::optional<at::Tensor> scale_inv,
      std::optional<at::Device> device = std::nullopt, bool pin_memory = false) const;

  std::pair<TensorWrapper, py::object> convert_and_update_tensor(py::object shape) const override;

  void quantize(const TensorWrapper& input, TensorWrapper& out,
                const std::optional<TensorWrapper>& noop_flag = std::nullopt) override;
};

class Float8CurrentScalingQuantizer : public Quantizer {
 public:
  DType dtype;
  bool with_amax_reduction;
  c10::intrusive_ptr<dist_group_type> amax_reduction_group;
  bool force_pow_2_scales = false;
  float amax_epsilon = 0.0;

  explicit Float8CurrentScalingQuantizer(const py::handle& quantizer);

  NVTEScalingMode get_scaling_mode() const override { return NVTE_DELAYED_TENSOR_SCALING; }

  void set_quantization_params(TensorWrapper* tensor) const override;

  std::pair<TensorWrapper, py::object> create_tensor(
      const std::vector<size_t>& shape, DType dtype,
      std::optional<at::Device> device = std::nullopt, bool pin_memory = false) const override;

  std::pair<GroupedTensorWrapper, py::object> create_grouped_tensor(
      size_t num_tensors, const std::vector<size_t>& logical_shape, DType dtype,
      py::object quantizer, const std::optional<at::Tensor>& first_dims,
      const std::optional<at::Tensor>& last_dims,
      const std::optional<at::Tensor>& precomputed_tensor_offsets, size_t logical_first_dim,
      size_t logical_last_dim) const override;

  /*! @brief Construct an unquantized tensor with a freshly allocated amax buffer.
   *
   * The amax is zeroed out. Most TE kernels that output amax expect
   * amax to be initialized to zero. The amax tensor is returned as
   * the third element to keep it alive in the caller's scope.
  */
  std::tuple<TensorWrapper, py::object, at::Tensor> create_unquantized_tensor_with_amax(
      const std::vector<size_t>& shape, DType dtype, std::optional<at::Tensor> data = std::nullopt);

  std::pair<TensorWrapper, py::object> convert_and_update_tensor(py::object shape) const override;

  void quantize(const TensorWrapper& input, TensorWrapper& out,
                const std::optional<TensorWrapper>& noop_flag = std::nullopt) override;

  /*! @brief Quantize to FP8, skipping local amax computation
   *
   * The provided amax tensor is assumed to already hold the local
   * amax. The amax may still be reduced across the amax reduction
   * group.
   */
  void quantize_with_amax(TensorWrapper& input, TensorWrapper& out, at::Tensor amax,
                          const std::optional<TensorWrapper>& noop_flag = std::nullopt);

 private:
  void quantize_impl(const TensorWrapper& input, TensorWrapper& out,
                     const std::optional<TensorWrapper>& noop_flag, bool compute_amax,
                     at::Tensor amax_buf, at::Tensor scale_buf);
};

class Float8BlockQuantizer : public Quantizer {
 public:
  // Options about how to quantize the tensor
  // Quantization scales are rounded down to powers of 2.
  bool force_pow_2_scales = false;
  // Amax within quantization tile has a floor of epsilon.
  float amax_epsilon = 0.0;

 private:
  int block_scaling_dim = 2;

 public:
  // Initializes from a python handle to a Float8BlockQuantizer
  explicit Float8BlockQuantizer(const py::handle& quantizer);

  NVTEScalingMode get_scaling_mode() const override {
    return (block_scaling_dim == 2) ? NVTE_BLOCK_SCALING_2D : NVTE_BLOCK_SCALING_1D;
  }

  // Gets rowwise and columnwise_data from tensor and sets them on wrapper
  void set_quantization_params(TensorWrapper* tensor) const override;

  // Create a python Float8BlockQuantized tensor and C++ wrapper
  // for the tensor. Should set quantized data, scales for rowwise
  // and optionally columnwise usage.
  std::pair<TensorWrapper, py::object> create_tensor(
      const std::vector<size_t>& shape, DType dtype,
      std::optional<at::Device> device = std::nullopt, bool pin_memory = false) const override;

  std::pair<GroupedTensorWrapper, py::object> create_grouped_tensor(
      size_t num_tensors, const std::vector<size_t>& logical_shape, DType dtype,
      py::object quantizer, const std::optional<at::Tensor>& first_dims,
      const std::optional<at::Tensor>& last_dims,
      const std::optional<at::Tensor>& precomputed_tensor_offsets, size_t logical_first_dim,
      size_t logical_last_dim) const override;

  std::pair<TensorWrapper, py::object> convert_and_update_tensor(py::object shape) const override;

  void quantize(const TensorWrapper& input, TensorWrapper& out,
                const std::optional<TensorWrapper>& noop_flag = std::nullopt) override;

  std::vector<size_t> get_scale_shape(const std::vector<size_t>& shape, bool columnwise) const;
};

class MXFP8Quantizer : public Quantizer {
 public:
  bool with_2d_quantization = false;

  explicit MXFP8Quantizer(const py::handle& quantizer);

  NVTEScalingMode get_scaling_mode() const override { return NVTE_MXFP8_1D_SCALING; }

  void set_quantization_params(TensorWrapper* tensor) const override;

  std::pair<TensorWrapper, py::object> create_tensor(
      const std::vector<size_t>& shape, DType dtype,
      std::optional<at::Device> device = std::nullopt, bool pin_memory = false) const override;

  std::pair<GroupedTensorWrapper, py::object> create_grouped_tensor(
      size_t num_tensors, const std::vector<size_t>& logical_shape, DType dtype,
      py::object quantizer, const std::optional<at::Tensor>& first_dims,
      const std::optional<at::Tensor>& last_dims,
      const std::optional<at::Tensor>& precomputed_tensor_offsets, size_t logical_first_dim,
      size_t logical_last_dim) const override;

  std::pair<TensorWrapper, py::object> convert_and_update_tensor(py::object shape) const override;

  void quantize(const TensorWrapper& input, TensorWrapper& out,
                const std::optional<TensorWrapper>& noop_flag = std::nullopt) override;

  std::vector<size_t> get_scale_shape(const std::vector<size_t>& shape, bool columnwise) const;
};

class NVFP4Quantizer : public Quantizer {
 public:
  using ShapeAlignment = std::optional<std::pair<size_t, size_t>>;

  // amax reduction for low precision FP4 AG
  bool with_amax_reduction;
  c10::intrusive_ptr<dist_group_type> amax_reduction_group;
  // random hadamard transform
  bool with_rht;
  bool with_post_rht_amax;
  // 2D block scaling
  bool with_2d_quantization;
  bool stochastic_rounding;
  // 4over6 candidate-selection mode used when quantizing emitted NVFP4 tensors.
  NVTENVFP44Over6Mode nvfp4_4over6_mode;
  // Global E4M3 scale bound used by emitted NVFP4 tensors (0 when inactive).
  int nvfp4_e4m3_max = 0;
  // Dtype of scale_inv tensors (kFloat8E4M3 or kFloat8UE5M3).
  DType scale_dtype;
  // Whether tensors emitted by this quantizer use row-scaled NVFP4 metadata.
  bool row_scaled_nvfp4;
  // Whether to use only block scaling by fixing the global encode scale to one.
  bool disable_second_level_scale;

  int rht_matrix_random_sign_mask_t;
  at::Tensor rht_matrix;

  explicit NVFP4Quantizer(const py::handle& quantizer);

  NVTEScalingMode get_scaling_mode() const override { return NVTE_NVFP4_1D_SCALING; }

  void set_quantization_params(TensorWrapper* tensor) const override;

  std::pair<TensorWrapper, py::object> create_tensor(
      const std::vector<size_t>& shape, DType dtype,
      std::optional<at::Device> device = std::nullopt, bool pin_memory = false) const override;

  std::pair<GroupedTensorWrapper, py::object> create_grouped_tensor(
      size_t num_tensors, const std::vector<size_t>& logical_shape, DType dtype,
      py::object quantizer, const std::optional<at::Tensor>& first_dims,
      const std::optional<at::Tensor>& last_dims,
      const std::optional<at::Tensor>& precomputed_tensor_offsets, size_t logical_first_dim,
      size_t logical_last_dim) const override;

  /*! @brief Construct an unquantized tensor that shares NVFP4 tensor's amax pointer
   *
   * The amax is zeroed out. Most TE kernels that output amax expect
   * amax to be initialized to zero.
   */
  std::pair<TensorWrapper, py::object> create_unquantized_tensor_with_amax(
      TensorWrapper& quantized_tensor, DType dtype);

  std::pair<TensorWrapper, py::object> convert_and_update_tensor(py::object shape) const override;

  void quantize(const TensorWrapper& input, TensorWrapper& out,
                const std::optional<TensorWrapper>& noop_flag = std::nullopt) override;
  void quantize_impl(const TensorWrapper& input, TensorWrapper& out,
                     const std::optional<TensorWrapper>& noop_flag, bool compute_amax);

  /*! @brief Quantize to NVFP4, skipping local amax computation
   *
   * The input tensor's amax pointer is assumed to already hold the
   * local amax. The amax may still be reduced across the amax
   * reduction group.
   */
  void quantize_with_amax(TensorWrapper& input, TensorWrapper& out);

  std::vector<size_t> get_scale_shape(const std::vector<size_t>& shape, bool columnwise) const;

  /*! @brief Whether a tensor of the given shape is eligible for
   *  the NVFP4 RHT cast-fusion kernel (single-tensor or grouped).
   */
  static bool is_eligible_for_rht_cast_fusion(const std::vector<size_t>& shape,
                                              bool for_grouped_kernel = false);

  /*! @brief Whether a tensor of the given shape can have GEMM-swizzled scale
   *  factors written directly by the (non-RHT) 2D NVFP4 quantize kernel.
   *
   *  The swizzled scale layout is tiled 128x4; requiring both flattened dims to
   *  be multiples of 128 guarantees no padded scale tiles are needed for either
   *  the rowwise or columnwise operand, so the standalone swizzle pass can be
   *  skipped entirely.
   */
  static bool is_eligible_for_2d_swizzle_fusion(const std::vector<size_t>& shape);
  bool emits_gemm_swizzled_scales(const std::vector<size_t>& shape) const;

  // Flattened row/column alignment for directly emitted GEMM-swizzled scales, or no such path.
  static ShapeAlignment gemm_swizzled_scales_alignment(bool optimize_for_gemm, bool with_rht,
                                                       bool with_2d_quantization,
                                                       bool row_scaled_nvfp4, bool nvfp4_use_4over6,
                                                       int sm_arch,
                                                       std::optional<bool> disable_rht_cast_fusion);

 private:
  static ShapeAlignment rht_cast_fusion_alignment(int sm_arch,
                                                  std::optional<bool> disable_rht_cast_fusion,
                                                  bool for_grouped_kernel = false);
  static ShapeAlignment get_2d_swizzle_fusion_alignment(int sm_arch);
  static bool meets_alignment(const std::vector<size_t>& shape, const ShapeAlignment& alignment);

  void quantize_with_rht_unfused_helper(const TensorWrapper& input, TensorWrapper& out,
                                        TensorWrapper& rht_output_t_cpp,
                                        QuantizationConfigWrapper& quant_config,
                                        QuantizationConfigWrapper& quant_config_columnwise,
                                        cudaStream_t stream);
};

/*! @brief Quantizer for FP4 E2M1 data with MX (E8M0, block-32) scaling.
 *
 *  Supports compact and GEMM-swizzled MXFP4 scale layouts. Both directions store
 *  packed [..., K/2] data in the logical (untransposed) orientation.
 */
class MXFP4Quantizer : public Quantizer {
 public:
  explicit MXFP4Quantizer(const py::handle& quantizer);

  NVTEScalingMode get_scaling_mode() const override { return NVTE_MXFP4_1D_SCALING; }

  void set_quantization_params(TensorWrapper* tensor) const override {}

  std::pair<TensorWrapper, py::object> create_tensor(
      const std::vector<size_t>& shape, DType dtype,
      std::optional<at::Device> device = std::nullopt, bool pin_memory = false) const override;

  std::pair<GroupedTensorWrapper, py::object> create_grouped_tensor(
      size_t num_tensors, const std::vector<size_t>& logical_shape, DType dtype,
      py::object quantizer, const std::optional<at::Tensor>& first_dims,
      const std::optional<at::Tensor>& last_dims,
      const std::optional<at::Tensor>& precomputed_tensor_offsets, size_t logical_first_dim,
      size_t logical_last_dim) const override;

  std::pair<TensorWrapper, py::object> convert_and_update_tensor(py::object tensor) const override;

  void quantize(const TensorWrapper& input, TensorWrapper& out,
                const std::optional<TensorWrapper>& noop_flag = std::nullopt) override;

  std::vector<size_t> get_scale_shape(const std::vector<size_t>& shape, bool columnwise) const;
};

std::unique_ptr<Quantizer> convert_quantizer(py::handle quantizer);

std::vector<size_t> getTensorShape(const at::Tensor& t);

transformer_engine::DType getTransformerEngineFP8Type(bool e4m3_if_hybrid,
                                                      const std::string& fp8_recipe);

/*! @brief Wrap a C++ ``transformer_engine::DType`` as the canonical Python
 *         ``transformer_engine.pytorch.DType`` ``IntEnum`` member.
 *
 * The returned object is cached per enum value (one ``py::object`` per
 * ``DType``), py::object corresponds to the python ``DType`` enum member
 * defined in transformer_engine.pytorch.
 */
pybind11::object MakePythonDType(transformer_engine::DType dtype);

inline size_t typeToNumBits(transformer_engine::DType t) {
  switch (t) {
    case transformer_engine::DType::kInt64:
      return 64;
    case transformer_engine::DType::kInt32:
    case transformer_engine::DType::kFloat32:
      return 32;
    case transformer_engine::DType::kInt16:
    case transformer_engine::DType::kFloat16:
    case transformer_engine::DType::kBFloat16:
      return 16;
    case transformer_engine::DType::kByte:
    case transformer_engine::DType::kFloat8E4M3:
    case transformer_engine::DType::kFloat8E5M2:
    case transformer_engine::DType::kFloat8E8M0:
    case transformer_engine::DType::kFloat8UE5M3:
      return 8;
    case transformer_engine::DType::kFloat4E2M1:
      return 4;
    default:
      NVTE_ERROR("Invalid type (", static_cast<int>(t), ").");
  }
}

inline at::ScalarType GetATenDType(transformer_engine::DType t) {
  switch (t) {
    case transformer_engine::DType::kInt16:
      return torch::kInt16;
    case transformer_engine::DType::kInt32:
      return torch::kInt32;
    case transformer_engine::DType::kInt64:
      return torch::kInt64;
    case transformer_engine::DType::kFloat32:
      return at::kFloat;
    case transformer_engine::DType::kFloat16:
      return at::kHalf;
    case transformer_engine::DType::kBFloat16:
      return at::kBFloat16;
    case transformer_engine::DType::kByte:
      return at::kByte;
    case transformer_engine::DType::kFloat8E4M3:
      return at::kFloat8_e4m3fn;
    case transformer_engine::DType::kFloat8E5M2:
      return at::kFloat8_e5m2;
    case transformer_engine::DType::kFloat8E8M0:
      return at::kByte;  // e8m0 dtype requires PyTorch 2.7.0+
    case transformer_engine::DType::kFloat8UE5M3:
      return at::kByte;
    default:
      NVTE_ERROR("Invalid type (", static_cast<int>(t), ").");
  }
}

inline transformer_engine::DType GetTransformerEngineDType(at::ScalarType t) {
  switch (t) {
    case at::kFloat8_e4m3fn:
      return transformer_engine::DType::kFloat8E4M3;
    case at::kFloat8_e5m2:
      return transformer_engine::DType::kFloat8E5M2;
    case at::kHalf:
      return transformer_engine::DType::kFloat16;
    case at::kFloat:
      return transformer_engine::DType::kFloat32;
    case at::kBFloat16:
      return transformer_engine::DType::kBFloat16;
    case at::kBool:
      return transformer_engine::DType::kByte;
    case torch::kByte:
      return transformer_engine::DType::kByte;
    case torch::kInt16:
      return transformer_engine::DType::kInt16;
    case torch::kInt32:
      return transformer_engine::DType::kInt32;
    case torch::kInt64:
      return transformer_engine::DType::kInt64;
    default:
      NVTE_ERROR("Invalid type (", static_cast<int>(t), ").");
  }
}

inline transformer_engine::DType GetTransformerEngineDType(int DType_value) {
  return static_cast<transformer_engine::DType>(DType_value);
}

transformer_engine::TensorWrapper makeTransformerEngineTensor(void* data_ptr,
                                                              const std::vector<size_t>& shape,
                                                              const transformer_engine::DType type);

transformer_engine::TensorWrapper makeTransformerEngineTensor(
    void* data_ptr, const std::vector<size_t>& shape, const transformer_engine::DType type,
    void* amax_ptr, void* scale_ptr, void* scale_inv_ptr, std::vector<size_t> scale_inv_shape = {1},
    NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING);

transformer_engine::TensorWrapper makeTransformerEngineTensor(
    void* data_ptr, void* columnwise_data_ptr, const std::vector<size_t>& shape,
    const std::vector<size_t>& columnwise_shape, const transformer_engine::DType type,
    void* amax_ptr, void* scale_ptr, void* scale_inv_ptr, void* columnwise_scale_inv_ptr,
    const std::vector<size_t>& scale_inv_shape = {1},
    const std::vector<size_t>& columnwise_scale_inv_shape = {1},
    NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING);

transformer_engine::TensorWrapper makeTransformerEngineTensor(void* data_ptr,
                                                              const NVTEShape& shape,
                                                              const transformer_engine::DType type);

transformer_engine::TensorWrapper makeTransformerEngineTensor(at::Tensor tensor);

struct NVTETensorListGuard {
  std::vector<NVTETensor> flat_tensors;
  std::vector<NVTETensor*> list_ptrs;
  size_t num_lists = 0;
  size_t num_tensors = 0;
  int64_t max_numel = 0;
  at::TensorOptions first_options;

  NVTETensorListGuard() = default;
  ~NVTETensorListGuard() {
    if (!flat_tensors.empty()) {
      nvte_destroy_tensors(flat_tensors.data(), flat_tensors.size());
    }
  }
  NVTETensorListGuard(const NVTETensorListGuard&) = delete;
  NVTETensorListGuard& operator=(const NVTETensorListGuard&) = delete;
  NVTETensorListGuard(NVTETensorListGuard&& other) noexcept
      : flat_tensors(std::move(other.flat_tensors)),
        list_ptrs(std::move(other.list_ptrs)),
        num_lists(other.num_lists),
        num_tensors(other.num_tensors),
        max_numel(other.max_numel),
        first_options(other.first_options) {
    other.flat_tensors.clear();
  }
  NVTETensorListGuard& operator=(NVTETensorListGuard&& other) noexcept {
    if (this != &other) {
      if (!flat_tensors.empty()) {
        nvte_destroy_tensors(flat_tensors.data(), flat_tensors.size());
      }
      flat_tensors = std::move(other.flat_tensors);
      list_ptrs = std::move(other.list_ptrs);
      num_lists = other.num_lists;
      num_tensors = other.num_tensors;
      max_numel = other.max_numel;
      first_options = other.first_options;
      other.flat_tensors.clear();
    }
    return *this;
  }
};

NVTETensorListGuard makeTransformerEngineTensorList(py::handle tensor_lists);

TensorWrapper makeTransformerEngineTensor(py::handle tensor, py::handle quantizer);

transformer_engine::TensorWrapper makeTransformerEngineTensor(
    at::Tensor tensor, at::Tensor amax, const at::Tensor scale, at::Tensor scale_inv,
    NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING);

template <typename T>
T product(const std::vector<T>& shape);

size_t product(const NVTEShape& shape, size_t begin, size_t end);

std::vector<size_t> nvte_shape_to_vector(const NVTEShape& nvte_shape);

at::Tensor allocateSpace(const std::vector<size_t>& shape, const transformer_engine::DType type,
                         bool init_to_zeros);

at::Tensor allocateSpace(const NVTEShape& shape, const transformer_engine::DType type,
                         bool init_to_zeros = false);

at::Tensor allocateTorchTensor(int M, int N, transformer_engine::DType dtype);

at::Tensor allocateTorchTensor(int M, transformer_engine::DType dtype);

void* getDataPtr(at::Tensor tensor, int offset = 0);

std::vector<size_t> convertShape(const NVTEShape& shape);

size_t roundup(size_t value, size_t multiple);

size_t ceildiv(size_t numer, size_t denom);

NVTEShape convertTorchShape(const c10::IntArrayRef torch_shape);

std::vector<size_t> convert_shape_back_from_fp4(const std::vector<size_t>& shape, bool transpose);

// Flatten an N-D shape to 2D: {product(shape[:-1]), shape[-1]}.
// With transpose=true: {shape[0], product(shape[1:])}.
std::array<size_t, 2> get_2d_dims(NVTEShape shape, bool transpose = false);

template <typename T>
inline std::array<size_t, 2> get_2d_dims(const std::vector<T>& shape, bool transpose = false) {
  NVTEShape s{};
  s.ndim = shape.size();
  constexpr size_t max_ndim = sizeof(s.data) / sizeof(size_t);
  NVTE_CHECK(s.ndim <= max_ndim, "Shape has too many dimensions (got ", s.ndim, ", max ", max_ndim,
             ").");
  for (size_t i = 0; i < shape.size(); ++i) s.data[i] = static_cast<size_t>(shape[i]);
  return get_2d_dims(s, transpose);
}

// unpack the PhiloxCudaState into CUDA tensor
void philox_unpack(at::PhiloxCudaState arg, int64_t* rng_state_ptr);

// extract PhiloxCudaState from CUDA random number generator
at::PhiloxCudaState init_philox_state(at::CUDAGeneratorImpl* gen, size_t elts_per_thread);

}  // namespace transformer_engine::pytorch

namespace std {
template <typename T>
string to_string(const vector<T>& vec) {
  string ret = "[";
  for (const auto& val : vec) {
    ret += to_string(val) + ",";
  }
  if (ret.size() > 1) {
    ret[ret.size() - 1] = ']';
  } else {
    ret += "]";
  }
  return ret;
}

// Torch shape -> string
template <typename T>
string to_string(const c10::ArrayRef<T>& vec) {
  string ret = "[";
  for (const auto& val : vec) {
    ret += to_string(val) + ",";
  }
  if (ret.size() > 1) {
    ret[ret.size() - 1] = ']';
  } else {
    ret += "]";
  }
  return ret;
}

inline string to_string(const NVTEShape& s) {
  string ret = "[";
  for (size_t i = 0; i < s.ndim; ++i) {
    ret += to_string(s.data[i]) + ",";
  }
  if (ret.size() > 1) {
    ret[ret.size() - 1] = ']';
  } else {
    ret += "]";
  }
  return ret;
}
}  // namespace std

#endif  // TRANSFORMER_ENGINE_PYTORCH_CSRC_COMMON_H_
