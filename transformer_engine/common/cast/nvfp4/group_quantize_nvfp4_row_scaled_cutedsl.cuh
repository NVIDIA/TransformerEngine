/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_CAST_NVFP4_GROUP_QUANTIZE_NVFP4_ROW_SCALED_CUTEDSL_CUH_
#define TRANSFORMER_ENGINE_COMMON_CAST_NVFP4_GROUP_QUANTIZE_NVFP4_ROW_SCALED_CUTEDSL_CUH_

#include <tvm/ffi/any.h>
#include <tvm/ffi/function.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "../../common.h"
#include "../../tvm_ffi_bridge.h"

namespace transformer_engine {
namespace cutedsl_backend {
#if FP4_TYPE_SUPPORTED

// DLTensorWrapper and TVMFFICentral live in transformer_engine::tvm_ffi_bridge.
using namespace tvm_ffi_bridge;

// Instantiation parameters of the CuTeDSL row-scaled grouped NVFP4 kernel
struct NVFP4RowScaledGroupQuantConfig {
  static constexpr const char *kEntrypointName =
      "get_nvfp4_row_scaled_group_quantize_graph_safe_function";

  bool use_stochastic_rounding;   // If stochastic rounding is applied during quantization
  bool use_fast_math;             // If fast math approximations are used during quantization
  bool return_rowwise;            // If rowwise output is produced
  bool return_colwise_transpose;  // If columnwise (transposed) output is produced
  bool swizzled;                  // If the scales are written in the GEMM-swizzled layout
  bool apply_colwise_rht;         // If the columns are Hadamard-transformed before transposition
  uint32_t sm_arch = static_cast<uint32_t>(cuda::sm_arch());

  // Bit layout: flags [5:0], SM architecture [14:6] (9 used/reserved).
  uint32_t to_id() const {
    NVTE_CHECK(sm_arch < 512, "SM architecture no longer fits in the 9 bits to_id() gives it.");
    return static_cast<uint32_t>(use_stochastic_rounding) |
           (static_cast<uint32_t>(use_fast_math) << 1) |
           (static_cast<uint32_t>(return_rowwise) << 2) |
           (static_cast<uint32_t>(return_colwise_transpose) << 3) |
           (static_cast<uint32_t>(swizzled) << 4) |
           (static_cast<uint32_t>(apply_colwise_rht) << 5) | (sm_arch << 6);
  }

  std::optional<tvm::ffi::Function> get_kernel() const {
    static TVMFFIConfigCache &cache = TVMFFIConfigCache::create();
    return cache.get_or_load(*this);
  }

  // Globally unique TVM-FFI registry key used when the CuTeDSL function is
  // compiled and registered on a cache miss.
  std::string to_key() const {
    std::string key;
    key.reserve(48);
    key.append("cutedsl_nvfp4_row_scaled_group_quantize_graph_safe_sm")
        .append(std::to_string(sm_arch));
    for (const bool flag : {use_stochastic_rounding, use_fast_math, return_rowwise,
                            return_colwise_transpose, swizzled, apply_colwise_rht}) {
      key.append(flag ? "_1" : "_0");
    }
    return key;
  }

  bool retrieve_func_from_python(const std::string &fn_name) const {
    auto entrypoint = tvm::ffi::Function::GetGlobal(kEntrypointName);
    if (!entrypoint.has_value()) {
      return false;
    }
    tvm::ffi::Any result =
        (*entrypoint)(tvm::ffi::String(fn_name), use_stochastic_rounding, use_fast_math,
                      return_rowwise, return_colwise_transpose, swizzled, apply_colwise_rht);
    return result.try_cast<bool>().value_or(false);
  }
};

// Instantiation parameters of the CuTeDSL row-scaled grouped NVFP4 amax kernels
struct NVFP4RowScaledGroupAmaxConfig {
  static constexpr const char *kEntrypointName =
      "get_nvfp4_row_scaled_group_amax_graph_safe_function";

  bool rowwise;        // If the per-row amaxes are computed
  bool colwise;        // If the per-member, per-column amaxes are computed
  bool apply_col_rht;  // If the columns are Hadamard-transformed before their amax
  uint32_t sm_arch = static_cast<uint32_t>(cuda::sm_arch());

  // Bit layout: flags [2:0], SM architecture [11:3] (9 used/reserved).
  uint32_t to_id() const {
    NVTE_CHECK(sm_arch < 512, "SM architecture no longer fits in the 9 bits to_id() gives it.");
    return static_cast<uint32_t>(rowwise) | (static_cast<uint32_t>(colwise) << 1) |
           (static_cast<uint32_t>(apply_col_rht) << 2) | (sm_arch << 3);
  }

  std::optional<tvm::ffi::Function> get_kernel() const {
    static TVMFFIConfigCache &cache = TVMFFIConfigCache::create();
    return cache.get_or_load(*this);
  }

  // Globally unique TVM-FFI registry key used when the CuTeDSL function is
  // compiled and registered on a cache miss.
  std::string to_key() const {
    std::string key;
    key.reserve(48);
    key.append("cutedsl_nvfp4_row_scaled_group_amax_graph_safe_sm").append(std::to_string(sm_arch));
    for (const bool flag : {rowwise, colwise, apply_col_rht}) {
      key.append(flag ? "_1" : "_0");
    }
    return key;
  }

  bool retrieve_func_from_python(const std::string &fn_name) const {
    auto entrypoint = tvm::ffi::Function::GetGlobal(kEntrypointName);
    if (!entrypoint.has_value()) {
      return false;
    }
    tvm::ffi::Any result =
        (*entrypoint)(tvm::ffi::String(fn_name), rowwise, colwise, apply_col_rht);
    return result.try_cast<bool>().value_or(false);
  }
};

// Dispatch to Python side via TVM FFI
inline bool nvfp4_row_scaled_group_quantize_graph_safe_cutedsl(
    const NVFP4RowScaledGroupQuantConfig &config, const GroupedTensor *input, const Tensor *noop,
    GroupedTensor *output, size_t scale_stride_row, const QuantizationConfig *quant_config,
    const Tensor *rht_matrix, cudaStream_t stream) {
  std::optional<tvm::ffi::Function> group_quant_func_opt = config.get_kernel();
  if (!group_quant_func_opt.has_value()) {
    return false;
  }

  const int32_t device_index = transformer_engine::cuda::current_device();
  const size_t num_tensors = input->num_tensors;
  const size_t capacity_rows = input->logical_shape.data[0];
  const size_t cols = input->logical_shape.data[1];
  const std::vector<size_t> logical_shape{capacity_rows, cols};

  DLTensorWrapper mX(make_basic_tensor(input->data.dptr, DType::kBFloat16, logical_shape), true,
                     device_index);

  // The rowwise outputs are stacked like the input; its scales are a (capacity_rows, stride) view
  // of the buffer whatever its declared shape.
  DLTensorWrapper mO_row, mS_row, mAmaxRow;
  if (config.return_rowwise) {
    mO_row =
        DLTensorWrapper(make_basic_tensor(output->data.dptr, DType::kFloat4E2M1, logical_shape),
                        true, device_index);
    mS_row = DLTensorWrapper(make_basic_tensor(output->scale_inv.dptr, DType::kFloat8E4M3,
                                               {capacity_rows, scale_stride_row}),
                             true, device_index);
    mAmaxRow =
        DLTensorWrapper(make_basic_tensor(output->amax.dptr, DType::kFloat32, {capacity_rows}),
                        false, device_index);
  }

  // Each member's transpose has its own row stride, so the kernel takes these buffers flat and
  // addresses each member from the offsets.
  DLTensorWrapper mO_col, mS_col, mAmaxCol;
  if (config.return_colwise_transpose) {
    mO_col = DLTensorWrapper(
        make_basic_tensor(output->columnwise_data.dptr, DType::kFloat4E2M1, {capacity_rows * cols}),
        false, device_index);
    mS_col =
        DLTensorWrapper(make_basic_tensor(output->columnwise_scale_inv.dptr, DType::kFloat8E4M3,
                                          {output->columnwise_scale_inv.numel()}),
                        false, device_index);
    mAmaxCol = DLTensorWrapper(
        make_basic_tensor(output->columnwise_amax.dptr, DType::kFloat32, {num_tensors * cols}),
        false, device_index);
  }

  DLTensorWrapper mOffsets(
      make_basic_tensor(output->tensor_offsets.dptr, DType::kInt64, {num_tensors + 1}), false,
      device_index);
  DLTensorWrapper mFirstDims(
      make_basic_tensor(output->first_dims.dptr, DType::kInt64, {num_tensors}), false,
      device_index);

  // Optional Philox RNG state ({seed, offset}); required (and only used) for SR.
  DLTensorWrapper mRngState;
  if (config.use_stochastic_rounding) {
    const Tensor &rng_state_tensor = *convertNVTETensor(quant_config->rng_state);
    mRngState = DLTensorWrapper(rng_state_tensor.data, false, device_index);
  }

  DLTensorWrapper mRHT;
  if (config.apply_colwise_rht) {
    mRHT = DLTensorWrapper(rht_matrix->data, false, device_index);
  }

  // noop passed as ptr because the null-check must be done at runtime on device
  void *noop_ptr = (noop != nullptr) ? noop->data.dptr : nullptr;
  (*group_quant_func_opt)(&mX, &mO_row, &mS_row, &mAmaxRow, &mO_col, &mS_col, &mAmaxCol, &mOffsets,
                          &mFirstDims, static_cast<int32_t>(num_tensors), noop_ptr, &mRngState,
                          &mRHT, static_cast<void *>(stream));
  return true;
}
#endif  // FP4_TYPE_SUPPORTED

// CuTeDSL counterparts of the graph-safe row-scaled grouped NVFP4 functions in
// group_quantize_transpose_nvfp4.cuh. The host-split ones, which take split sections from the
// host (group_quantize_transpose and group_row_amax), have none yet.

// CuTeDSL counterpart of nvfp4::group_row_scaled_cast_graph_safe, with the same arguments.
// Returns false to fall back to the CUDA kernel, which also raises the errors for invalid
// arguments.
inline bool nvfp4_row_scaled_group_quantize_graph_safe_cutedsl(
    const GroupedTensor *input, const Tensor *noop, GroupedTensor *output,
    const QuantizationConfig *quant_config, cudaStream_t stream,
    const Tensor *rht_matrix = nullptr) {
#if FP4_TYPE_SUPPORTED
  if (!TVMFFICentral::getInstance().get_cutedsl_backend_enabled()) {
    return false;
  }
  const bool return_rowwise = output->has_data();
  const bool return_colwise_transpose = output->has_columnwise_data();
  const bool apply_colwise_rht = rht_matrix != nullptr;
  if (input->dtype() != DType::kBFloat16 || !(return_rowwise || return_colwise_transpose) ||
      (apply_colwise_rht && !return_colwise_transpose)) {
    // Invalid arguments: the CUDA kernel raises the error.
    return false;
  }
  // TODO: implement each config below in CuTeDSL. Until then it falls back to CUDA without a
  // report, since CI turns every report into an error.
  const DType scale_dtype =
      return_rowwise ? output->scale_inv.dtype : output->columnwise_scale_inv.dtype;
  if (scale_dtype != DType::kFloat8E4M3) {
    return false;
  }
  // The stochastic rounding kernels use cvt.rs, which only SM 10.x has. CUDA rounds in software
  // elsewhere (ptx::stochastic_round_fp4_e2m1).
  const bool use_stochastic_rounding =
      quant_config != nullptr ? quant_config->stochastic_rounding : false;
  if (use_stochastic_rounding && cuda::sm_arch() / 10 != 10) {
    return false;
  }

  // Shape requirements shared with the CUDA kernel, which raises an error for them.
  const size_t num_tensors = input->num_tensors;
  const size_t capacity_rows = input->logical_shape.data[0];
  const size_t cols = input->logical_shape.data[1];
  if (!(output->all_same_last_dim() || output->all_same_shape())) {
    report_cutedsl_not_chosen("row-scaled grouped NVFP4 needs a common last dimension.");
    return false;
  }
  if (capacity_rows % 128 != 0 || cols % 128 != 0) {
    report_cutedsl_not_chosen("row-scaled grouped NVFP4 needs rows and columns divisible by 128.");
    return false;
  }
  if (output->tensor_offsets.dptr == nullptr || output->first_dims.dptr == nullptr) {
    report_cutedsl_not_chosen(
        "row-scaled grouped NVFP4 needs device tensor_offsets and first_dims.");
    return false;
  }
  if (num_tensors == 0 || num_tensors > static_cast<size_t>(INT32_MAX)) {
    report_cutedsl_not_chosen("the group size ", num_tensors, " is out of range.");
    return false;
  }

  // Per-row scale stride, from a 2D [rows, stride] scale or a flat 1D buffer, as in the CUDA path.
  size_t scale_stride_row = 0;
  if (return_rowwise) {
    NVTE_CHECK(output->scale_inv.dptr != nullptr, "Graph-safe cast requires rowwise scales.");
    NVTE_CHECK(output->amax.dptr != nullptr, "Graph-safe cast requires rowwise amax.");
    const auto &scale_shape = output->scale_inv.shape;
    if (scale_shape.size() >= 2) {
      scale_stride_row = scale_shape.back();
    } else {
      scale_stride_row = output->scale_inv.numel() / capacity_rows;
    }
    if (scale_stride_row % 4 != 0) {
      report_cutedsl_not_chosen("row-scaled grouped NVFP4 needs a rowwise scale stride divisible ",
                                "by 4, but got ", scale_stride_row, ".");
      return false;
    }
  }

  // Checks mirroring the CUDA version
  checkCuDriverContext(stream);
  CheckNoopTensor(*noop, "cast_noop");
  if (return_colwise_transpose) {
    NVTE_CHECK(
        output->columnwise_scale_inv.dptr != nullptr && output->columnwise_amax.dptr != nullptr,
        "Graph-safe transpose cast requires columnwise scale and amax buffers.");
  }
  if (apply_colwise_rht) {
    NVTE_CHECK(rht_matrix->dtype() == DType::kBFloat16, "Columnwise RHT matrix must be BF16.");
    NVTE_CHECK(
        rht_matrix->dim() == 2 && rht_matrix->shape()[0] == 16 && rht_matrix->shape()[1] == 16,
        "Columnwise RHT matrix must have shape [16, 16].");
  }
  if (use_stochastic_rounding) {
    NVTE_CHECK(quant_config->rng_state != nullptr,
               "Stochastic rounding requires an RNG state in the quantization config.");
    const Tensor &rng_state_tensor = *convertNVTETensor(quant_config->rng_state);
    NVTE_CHECK(rng_state_tensor.dtype() == DType::kInt64,
               "RNG state should contain 2 64-bit values.");
    NVTE_CHECK(rng_state_tensor.data.shape == Shape{2},
               "Shape of the RNG state should be [2], but got ", rng_state_tensor.data.shape);
  }

  const NVFP4RowScaledGroupQuantConfig config{
      /*use_stochastic_rounding=*/use_stochastic_rounding,
      /*use_fast_math=*/quant_config != nullptr ? quant_config->use_fast_math : false,
      /*return_rowwise=*/return_rowwise,
      /*return_colwise_transpose=*/return_colwise_transpose,
      /*swizzled=*/output->with_gemm_swizzled_scales,
      /*apply_colwise_rht=*/apply_colwise_rht,
  };
  return nvfp4_row_scaled_group_quantize_graph_safe_cutedsl(
      config, input, noop, output, scale_stride_row, quant_config, rht_matrix, stream);
#else
  NVTE_ERROR("FP4 support requires CUDA 12.8+, but compile-time CUDA version is ", CUDA_VERSION);
#endif  // FP4_TYPE_SUPPORTED
}

// CuTeDSL counterpart of nvfp4::group_row_amax_graph_safe, with the same arguments.
// Returns false to fall back to the CUDA kernels, which also raise the errors for invalid
// arguments.
inline bool nvfp4_row_scaled_group_amax_graph_safe_cutedsl(
    const GroupedTensor *input, const Tensor *noop, GroupedTensor *output, cudaStream_t stream,
    const bool apply_col_rht = false, const uint16_t rht_sign_mask_t = 0) {
#if FP4_TYPE_SUPPORTED
  if (!TVMFFICentral::getInstance().get_cutedsl_backend_enabled()) {
    return false;
  }
  const bool rowwise = output->amax.dptr != nullptr;
  const bool colwise = output->columnwise_amax.dptr != nullptr;
  if (input->dtype() != DType::kBFloat16 || !(rowwise || colwise)) {
    // Invalid arguments or nothing to do: the CUDA path raises the error or returns.
    return false;
  }

  // Shape requirements shared with the CUDA kernels, which raise an error for them.
  const size_t num_tensors = input->num_tensors;
  const size_t capacity_rows = input->logical_shape.data[0];
  const size_t cols = input->logical_shape.data[1];
  if (!(output->all_same_last_dim() || output->all_same_shape())) {
    report_cutedsl_not_chosen("row-scaled grouped NVFP4 amax needs a common last dimension.");
    return false;
  }
  if (capacity_rows % 128 != 0 || cols % 128 != 0) {
    report_cutedsl_not_chosen(
        "row-scaled grouped NVFP4 amax needs rows and columns divisible by 128.");
    return false;
  }
  if (output->tensor_offsets.dptr == nullptr) {
    report_cutedsl_not_chosen("row-scaled grouped NVFP4 amax needs device tensor_offsets.");
    return false;
  }
  if (num_tensors == 0 || num_tensors > static_cast<size_t>(INT32_MAX)) {
    report_cutedsl_not_chosen("the group size ", num_tensors, " is out of range.");
    return false;
  }

  const NVFP4RowScaledGroupAmaxConfig config{rowwise, colwise, apply_col_rht && colwise};
  std::optional<tvm::ffi::Function> amax_func_opt = config.get_kernel();
  if (!amax_func_opt.has_value()) {
    return false;
  }
  checkCuDriverContext(stream);

  const int32_t device_index = transformer_engine::cuda::current_device();
  DLTensorWrapper mX(make_basic_tensor(input->data.dptr, DType::kBFloat16, {capacity_rows, cols}),
                     true, device_index);
  DLTensorWrapper mAmaxRow, mAmaxCol;
  if (rowwise) {
    mAmaxRow =
        DLTensorWrapper(make_basic_tensor(output->amax.dptr, DType::kFloat32, {capacity_rows}),
                        false, device_index);
  }
  if (colwise) {
    mAmaxCol = DLTensorWrapper(
        make_basic_tensor(output->columnwise_amax.dptr, DType::kFloat32, {num_tensors * cols}),
        false, device_index);
  }
  DLTensorWrapper mOffsets(
      make_basic_tensor(output->tensor_offsets.dptr, DType::kInt64, {num_tensors + 1}), false,
      device_index);

  // noop passed as ptr because the null-check must be done at runtime on device
  void *noop_ptr = (noop != nullptr) ? noop->data.dptr : nullptr;
  (*amax_func_opt)(&mX, &mAmaxRow, &mAmaxCol, &mOffsets, static_cast<int32_t>(num_tensors),
                   noop_ptr, static_cast<int32_t>(rht_sign_mask_t), static_cast<void *>(stream));
  return true;
#else
  NVTE_ERROR("FP4 support requires CUDA 12.8+, but compile-time CUDA version is ", CUDA_VERSION);
#endif  // FP4_TYPE_SUPPORTED
}

}  // namespace cutedsl_backend
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_CAST_NVFP4_GROUP_QUANTIZE_NVFP4_ROW_SCALED_CUTEDSL_CUH_
