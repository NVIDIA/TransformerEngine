/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "common.h"
#include "common/common.h"
#include "extensions.h"
#include "pybind.h"
#include "util.h"

namespace transformer_engine {
namespace pytorch {

namespace {

void reset_tensor_data(transformer_engine::TensorWrapper &tensor, bool rowwise, bool columnwise) {
  NVTEShape shape;
  shape.ndim = 1;
  shape.data[0] = 0;
  const transformer_engine::DType dtype = transformer_engine::DType::kFloat32;
  if (rowwise) {
    tensor.set_rowwise_data(nullptr, dtype, shape);
    tensor.set_rowwise_scale_inv(nullptr, dtype, shape);
  }
  if (columnwise) {
    tensor.set_columnwise_data(nullptr, dtype, shape);
    tensor.set_columnwise_scale_inv(nullptr, dtype, shape);
  }
}

bool is_empty_grouped_tensor_param(const GroupedTensorWrapper &input) {
  const auto logical_shape = input.logical_shape();
  for (size_t dimension = 0; dimension < logical_shape.ndim; ++dimension) {
    if (logical_shape.data[dimension] == 0) {
      return true;
    }
  }
  return false;
}

// Whether a scale buffer is absent (an empty placeholder shape).
bool is_empty_scale_buffer(const NVTEBasicTensor &scales) {
  return scales.shape.ndim == 1 && scales.shape.data[0] == 0;
}

NVTEShape padded_scale_shape_for_gemm(NVTEShape shape, NVTEScalingMode scaling_mode, bool rowwise) {
  if (shape.ndim != 2) return shape;
  const bool scales_are_row_major = rowwise || scaling_mode == NVTE_NVFP4_1D_SCALING;
  if (scales_are_row_major) {
    shape.data[0] = DIVUP_TO_MULTIPLE(shape.data[0], 128);
    shape.data[1] = DIVUP_TO_MULTIPLE(shape.data[1], 4);
  } else {
    shape.data[0] = DIVUP_TO_MULTIPLE(shape.data[0], 4);
    shape.data[1] = DIVUP_TO_MULTIPLE(shape.data[1], 128);
  }
  return shape;
}

}  // namespace

void set_compact_tensor_data(TensorWrapper &view, const TensorWrapper &tensor, bool rowwise,
                             void *scales) {
  if (rowwise) {
    const auto data = tensor.get_rowwise_data();
    const auto scale_inv = tensor.get_rowwise_scale_inv();
    const auto amax = tensor.get_amax();
    view.set_rowwise_data(data.data_ptr, static_cast<DType>(data.dtype), data.shape)
        .set_rowwise_scale_inv(scales, static_cast<DType>(scale_inv.dtype), scale_inv.shape)
        .set_amax(amax.data_ptr, static_cast<DType>(amax.dtype), amax.shape);
  } else {
    const auto data = tensor.get_columnwise_data();
    const auto scale_inv = tensor.get_columnwise_scale_inv();
    const auto amax = tensor.get_columnwise_amax();
    view.set_columnwise_data(data.data_ptr, static_cast<DType>(data.dtype), data.shape)
        .set_columnwise_scale_inv(scales, static_cast<DType>(scale_inv.dtype), scale_inv.shape)
        .set_columnwise_amax(amax.data_ptr, static_cast<DType>(amax.dtype), amax.shape);
  }
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> swizzle_scales_for_gemm(
    transformer_engine::TensorWrapper &tensor, bool rowwise_usage, bool columnwise_usage) {
  // Return early if scale swizzling is not required
  const auto scaling_mode = tensor.scaling_mode();
  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING:
    case NVTE_MXFP4_1D_SCALING:
    case NVTE_NVFP4_1D_SCALING:
      // Tensor format requires scale swizzling
      break;
    case NVTE_INVALID_SCALING:
      NVTE_ERROR("Invalid scaling mode for swizzling scaling factors.");
    default:
      // Tensor format does not require scale swizzling for GEMM
      return {std::nullopt, std::nullopt};
  }

  // Return early if scales are already swizzled
  if (tensor.get_with_gemm_swizzled_scales()) {
    return {std::nullopt, std::nullopt};
  }

  // CUDA stream
  auto stream = at::cuda::getCurrentCUDAStream();

  // Swizzle row-wise scales if needed
  std::optional<at::Tensor> rowwise_scales_pyt;
  if (rowwise_usage) {
    // Buffer for unswizzled scales
    const auto input_scales_nvte = tensor.get_rowwise_scale_inv();
    void *input_scales_dptr = input_scales_nvte.data_ptr;
    const NVTEShape input_scales_shape = input_scales_nvte.shape;
    const auto scales_dtype = static_cast<DType>(input_scales_nvte.dtype);

    // Allocate buffer for swizzled scales (uint8, like all quantizer allocations)
    const NVTEShape output_scales_shape =
        padded_scale_shape_for_gemm(input_scales_shape, scaling_mode, /*rowwise=*/true);
    rowwise_scales_pyt = allocateSpace(output_scales_shape, DType::kByte, false);
    void *output_scales_dptr = getDataPtr(*rowwise_scales_pyt);

    // Initialize TE tensors with scales
    const auto data_nvte = tensor.get_rowwise_data();
    const auto data_dtype = static_cast<DType>(data_nvte.dtype);
    TensorWrapper input_nvte(scaling_mode);
    input_nvte.set_rowwise_data(nullptr, data_dtype, data_nvte.shape);
    input_nvte.set_rowwise_scale_inv(input_scales_dptr, scales_dtype, input_scales_shape);
    TensorWrapper output_nvte(scaling_mode);
    output_nvte.set_rowwise_data(nullptr, data_dtype, data_nvte.shape);
    output_nvte.set_rowwise_scale_inv(output_scales_dptr, scales_dtype, output_scales_shape);
    output_nvte.set_with_gemm_swizzled_scales(true);

    // Launch kernel
    NVTE_SCOPED_GIL_RELEASE(
        { nvte_swizzle_scaling_factors(input_nvte.data(), output_nvte.data(), stream); });

    // Update tensor with swizzled scales
    tensor.set_rowwise_scale_inv(output_scales_dptr, scales_dtype, output_scales_shape);
  }

  // Swizzle column-wise scales if needed
  std::optional<at::Tensor> columnwise_scales_pyt;
  if (columnwise_usage) {
    // Buffer for unswizzled scales
    const auto input_scales_nvte = tensor.get_columnwise_scale_inv();
    void *input_scales_dptr = input_scales_nvte.data_ptr;
    const NVTEShape input_scales_shape = input_scales_nvte.shape;
    const auto scales_dtype = static_cast<DType>(input_scales_nvte.dtype);

    // Allocate buffer for swizzled scales (uint8, like all quantizer allocations)
    const NVTEShape output_scales_shape =
        padded_scale_shape_for_gemm(input_scales_shape, scaling_mode, /*rowwise=*/false);
    columnwise_scales_pyt = allocateSpace(output_scales_shape, DType::kByte, false);
    void *output_scales_dptr = getDataPtr(*columnwise_scales_pyt);

    // Initialize TE tensors with scales
    const auto data_nvte = tensor.get_columnwise_data();
    const auto data_dtype = static_cast<DType>(data_nvte.dtype);
    TensorWrapper input_nvte(scaling_mode);
    input_nvte.set_columnwise_data(nullptr, data_dtype, data_nvte.shape);
    input_nvte.set_columnwise_scale_inv(input_scales_dptr, scales_dtype, input_scales_shape);
    TensorWrapper output_nvte(scaling_mode);
    output_nvte.set_columnwise_data(nullptr, data_dtype, data_nvte.shape);
    output_nvte.set_columnwise_scale_inv(output_scales_dptr, scales_dtype, output_scales_shape);
    output_nvte.set_with_gemm_swizzled_scales(true);

    // Launch kernel
    NVTE_SCOPED_GIL_RELEASE(
        { nvte_swizzle_scaling_factors(input_nvte.data(), output_nvte.data(), stream); });

    // Update tensor with swizzled scales
    tensor.set_columnwise_scale_inv(output_scales_dptr, scales_dtype, output_scales_shape);
  }

  // Update tensor
  reset_tensor_data(tensor, !rowwise_usage, !columnwise_usage);
  tensor.set_with_gemm_swizzled_scales(true);

  return {std::move(rowwise_scales_pyt), std::move(columnwise_scales_pyt)};
}

namespace {

std::optional<at::Tensor> multi_tensor_swizzle_scales_for_gemm_impl(
    std::vector<transformer_engine::TensorWrapper> &tensors, bool rowwise_usage,
    bool columnwise_usage, bool check_scale_inv_shapes) {
  // Checks and trivial cases
  NVTE_CHECK(rowwise_usage != columnwise_usage,
             "Expect exactly one of rowwise_usage=", rowwise_usage,
             " and columnwise_usage=", columnwise_usage, ".");
  if (tensors.empty()) {
    return std::nullopt;
  }
  const auto scaling_mode = tensors.front().scaling_mode();
  for (const auto &tensor : tensors) {
    NVTE_CHECK(tensor.scaling_mode() == scaling_mode, "Tensors have different scaling modes");
  }

  // Return early if scale swizzling is not required
  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING:
    case NVTE_MXFP4_1D_SCALING:
    case NVTE_NVFP4_1D_SCALING:
      // Tensor format requires scale swizzling
      break;
    case NVTE_INVALID_SCALING:
      NVTE_ERROR("Invalid scaling mode for swizzling scaling factors.");
    default:
      // Tensor format does not require scale swizzling for GEMM
      return std::nullopt;
  }

  // Filter out tensors that already have swizzled scales
  std::vector<TensorWrapper *> tensors_needing_swizzle;
  tensors_needing_swizzle.reserve(tensors.size());
  for (auto &tensor : tensors) {
    if (!tensor.get_with_gemm_swizzled_scales()) {
      tensors_needing_swizzle.push_back(&tensor);
    }
  }
  if (tensors_needing_swizzle.empty()) {
    return std::nullopt;
  }

  // Determine buffer size needed for swizzled scales
  std::vector<size_t> output_scales_offsets;
  output_scales_offsets.reserve(tensors_needing_swizzle.size());
  std::vector<NVTEShape> output_scales_shapes;
  output_scales_shapes.reserve(tensors_needing_swizzle.size());
  size_t output_scales_bytes = 0;
  for (auto &tensor : tensors_needing_swizzle) {
    const auto scales_nvte =
        (rowwise_usage ? tensor->get_rowwise_scale_inv() : tensor->get_columnwise_scale_inv());
    const auto shape = padded_scale_shape_for_gemm(scales_nvte.shape, scaling_mode, rowwise_usage);
    const auto dtype = static_cast<DType>(scales_nvte.dtype);
    const auto dtype_bits = transformer_engine::pytorch::typeToNumBits(dtype);
    const auto size = product(shape, 0, shape.ndim);
    output_scales_bytes = roundup(output_scales_bytes, 16);  // align to 16B
    output_scales_offsets.push_back(output_scales_bytes);
    output_scales_shapes.push_back(shape);
    output_scales_bytes += ceildiv(size * dtype_bits, 8);
  }

  // Allocate buffer for swizzled scales
  auto output_scales_pyt = allocateSpace(std::vector<size_t>{output_scales_bytes},
                                         transformer_engine::DType::kByte, false);
  uint8_t *output_scales_dptr = reinterpret_cast<uint8_t *>(getDataPtr(output_scales_pyt));

  // Allocate input/output NVTETensors as a single batch. The first
  // n_swizzle entries are inputs; the next n_swizzle are outputs.
  const size_t n_swizzle = tensors_needing_swizzle.size();
  MultiTensorWrapper nvte_tensors(2 * n_swizzle, scaling_mode);
  NVTETensor *inputs_nvte = nvte_tensors.data();
  NVTETensor *outputs_nvte = nvte_tensors.data() + n_swizzle;

  auto set_param = [](NVTETensor t, NVTETensorParam param, void *dptr,
                      transformer_engine::DType dtype, const NVTEShape &shape) {
    NVTEBasicTensor data{dptr, static_cast<NVTEDType>(dtype), shape};
    nvte_set_tensor_param(t, param, &data, sizeof(data));
  };

  // Cache output scale dtype/shape per tensor so we can update the
  // source TensorWrappers without re-reading from the output NVTETensors.
  std::vector<transformer_engine::DType> output_scales_dtypes(n_swizzle);
  for (size_t i = 0; i < n_swizzle; ++i) {
    auto &tensor = *tensors_needing_swizzle[i];
    const uint8_t swizzled_flag = 1;
    nvte_set_tensor_param(outputs_nvte[i], kNVTEWithGEMMSwizzledScales, &swizzled_flag,
                          sizeof(swizzled_flag));
    if (rowwise_usage) {
      const auto data_nvte = tensor.get_rowwise_data();
      const auto scales_nvte = tensor.get_rowwise_scale_inv();
      const auto data_dtype = static_cast<transformer_engine::DType>(data_nvte.dtype);
      const auto scales_dtype = static_cast<transformer_engine::DType>(scales_nvte.dtype);
      output_scales_dtypes[i] = scales_dtype;
      set_param(inputs_nvte[i], kNVTERowwiseData, nullptr, data_dtype, data_nvte.shape);
      set_param(inputs_nvte[i], kNVTERowwiseScaleInv, scales_nvte.data_ptr, scales_dtype,
                scales_nvte.shape);
      set_param(outputs_nvte[i], kNVTERowwiseData, nullptr, data_dtype, data_nvte.shape);
      set_param(outputs_nvte[i], kNVTERowwiseScaleInv,
                output_scales_dptr + output_scales_offsets[i], scales_dtype,
                output_scales_shapes[i]);
    } else {
      const auto data_nvte = tensor.get_columnwise_data();
      const auto scales_nvte = tensor.get_columnwise_scale_inv();
      const auto data_dtype = static_cast<transformer_engine::DType>(data_nvte.dtype);
      const auto scales_dtype = static_cast<transformer_engine::DType>(scales_nvte.dtype);
      output_scales_dtypes[i] = scales_dtype;
      set_param(inputs_nvte[i], kNVTEColumnwiseData, nullptr, data_dtype, data_nvte.shape);
      set_param(inputs_nvte[i], kNVTEColumnwiseScaleInv, scales_nvte.data_ptr, scales_dtype,
                scales_nvte.shape);
      set_param(outputs_nvte[i], kNVTEColumnwiseData, nullptr, data_dtype, data_nvte.shape);
      set_param(outputs_nvte[i], kNVTEColumnwiseScaleInv,
                output_scales_dptr + output_scales_offsets[i], scales_dtype,
                output_scales_shapes[i]);
    }
  }

  // Launch kernel
  NVTE_SCOPED_GIL_RELEASE({
    if (check_scale_inv_shapes) {
      nvte_multi_tensor_swizzle_scaling_factors(inputs_nvte, outputs_nvte, n_swizzle,
                                                at::cuda::getCurrentCUDAStream());
    } else {
      nvte_multi_tensor_swizzle_scaling_factors_unchecked(inputs_nvte, outputs_nvte, n_swizzle,
                                                          at::cuda::getCurrentCUDAStream());
    }
  });

  // Update tensors with swizzled scales
  for (size_t i = 0; i < n_swizzle; ++i) {
    auto &tensor = *tensors_needing_swizzle[i];
    reset_tensor_data(tensor, !rowwise_usage, !columnwise_usage);
    tensor.set_with_gemm_swizzled_scales(true);
    if (rowwise_usage) {
      tensor.set_rowwise_scale_inv(output_scales_dptr + output_scales_offsets[i],
                                   output_scales_dtypes[i], output_scales_shapes[i]);
    } else {
      tensor.set_columnwise_scale_inv(output_scales_dptr + output_scales_offsets[i],
                                      output_scales_dtypes[i], output_scales_shapes[i]);
    }
  }

  return std::move(output_scales_pyt);
}

}  // anonymous namespace

std::optional<at::Tensor> multi_tensor_swizzle_scales_for_gemm(
    std::vector<transformer_engine::TensorWrapper> &tensors, bool rowwise_usage,
    bool columnwise_usage) {
  return multi_tensor_swizzle_scales_for_gemm_impl(tensors, rowwise_usage, columnwise_usage,
                                                   /*check_scale_inv_shapes=*/true);
}

std::optional<at::Tensor> multi_tensor_swizzle_scales_for_gemm_unchecked(
    std::vector<transformer_engine::TensorWrapper> &tensors, bool rowwise_usage,
    bool columnwise_usage) {
  return multi_tensor_swizzle_scales_for_gemm_impl(tensors, rowwise_usage, columnwise_usage,
                                                   /*check_scale_inv_shapes=*/false);
}

namespace {

// Views of a block scaling tensor's data (columnwise data is reinterpreted as rowwise data of the
// transposed tensor) as a rowwise block scaling tensor and as an mxfp8 tensor without scaling
// factors, along with the shape of the mxfp8 tensor's swizzled scaling factors.
struct BlockScalingToMxfp8Views {
  TensorWrapper input;
  TensorWrapper output;
  std::vector<size_t> swizzled_scale_inv_shape;
};

BlockScalingToMxfp8Views make_block_scaling_to_mxfp8_views(TensorWrapper &input, bool rowwise) {
  // Check input tensor
  const NVTEScalingMode scaling_mode = input.scaling_mode();
  NVTE_CHECK(scaling_mode == NVTE_BLOCK_SCALING_1D || scaling_mode == NVTE_BLOCK_SCALING_2D,
             "Input tensor must be a block scaling tensor");

  // Get tensor data
  NVTEBasicTensor data = rowwise ? input.get_rowwise_data() : input.get_columnwise_data();
  const auto [data_flat_first_dim, data_flat_last_dim] = get_2d_dims(data.shape, !rowwise);
  NVTEShape data_shape{};
  data_shape.data[0] = data_flat_first_dim;
  data_shape.data[1] = data_flat_last_dim;
  data_shape.ndim = 2;

  // Recreate input tensor with rowwise usage
  BlockScalingToMxfp8Views views{
      TensorWrapper(scaling_mode),
      TensorWrapper(NVTE_MXFP8_1D_SCALING),
      {ceildiv(data_flat_first_dim, 128) * 128, ceildiv(data_flat_last_dim, 128) * 4}};
  views.input.set_rowwise_data(data.data_ptr, input.dtype(), data_shape);
  const NVTEBasicTensor scale_inv =
      rowwise ? input.get_rowwise_scale_inv() : input.get_columnwise_scale_inv();
  views.input.set_rowwise_scale_inv(
      scale_inv.data_ptr, static_cast<transformer_engine::DType>(scale_inv.dtype), scale_inv.shape);

  // Create output tensor
  views.output.set_rowwise_data(data.data_ptr, input.dtype(), data_shape);
  views.output.set_with_gemm_swizzled_scales(true);
  return views;
}

}  // namespace

at::Tensor convert_block_scaling_to_mxfp8_tensor(transformer_engine::TensorWrapper &input,
                                                 bool rowwise) {
  BlockScalingToMxfp8Views views = make_block_scaling_to_mxfp8_views(input, rowwise);

  // Allocate memory for swizzled mxfp8 scaling factors
  at::Tensor swizzled_scale_inv =
      allocateSpace(views.swizzled_scale_inv_shape, transformer_engine::DType::kByte, false);
  views.output.set_rowwise_scale_inv(getDataPtr(swizzled_scale_inv, 0),
                                     transformer_engine::DType::kFloat8E8M0,
                                     views.swizzled_scale_inv_shape);

  // Convert scaling factors from FP8 block scaling GEMM_READY format to mxfp8 swizzled format
  NVTE_SCOPED_GIL_RELEASE({
    nvte_swizzle_block_scaling_to_mxfp8_scaling_factors(views.input.data(), views.output.data(),
                                                        at::cuda::getCurrentCUDAStream());
  });

  // Set the input tensor to be the converted mxfp8 tensor and return the swizzled scaling factor
  // for it to be kept alive during the GEMM
  input = std::move(views.output);
  return swizzled_scale_inv;
}

at::Tensor convert_block_scaling_to_mxfp8_tensors(std::vector<TensorWrapper> &inputs,
                                                  bool rowwise) {
  std::vector<BlockScalingToMxfp8Views> views;
  views.reserve(inputs.size());
  size_t swizzled_scale_inv_bytes = 0;
  for (auto &input : inputs) {
    views.emplace_back(make_block_scaling_to_mxfp8_views(input, rowwise));
    swizzled_scale_inv_bytes += product(views.back().swizzled_scale_inv_shape);
  }

  // Allocate memory for all swizzled mxfp8 scaling factors. Each tensor's share is a multiple of
  // 512 bytes, so every tensor's scaling factors stay 16-byte aligned.
  at::Tensor swizzled_scale_inv = allocateSpace(std::vector<size_t>{swizzled_scale_inv_bytes},
                                                transformer_engine::DType::kByte, false);
  auto *swizzled_scale_inv_dptr = reinterpret_cast<uint8_t *>(getDataPtr(swizzled_scale_inv, 0));
  std::vector<NVTETensor> inputs_nvte, outputs_nvte;
  for (auto &view : views) {
    view.output.set_rowwise_scale_inv(swizzled_scale_inv_dptr,
                                      transformer_engine::DType::kFloat8E8M0,
                                      view.swizzled_scale_inv_shape);
    swizzled_scale_inv_dptr += product(view.swizzled_scale_inv_shape);
    inputs_nvte.push_back(view.input.data());
    outputs_nvte.push_back(view.output.data());
  }

  // Convert all scaling factors in one launch
  NVTE_SCOPED_GIL_RELEASE({
    nvte_multi_tensor_swizzle_block_scaling_to_mxfp8_scaling_factors(
        inputs_nvte.data(), outputs_nvte.data(), inputs.size(), at::cuda::getCurrentCUDAStream());
  });

  for (size_t i = 0; i < inputs.size(); ++i) {
    inputs[i] = std::move(views[i].output);
  }
  return swizzled_scale_inv;
}

at::Tensor convert_grouped_block_scaling_to_mxfp8_tensor(GroupedTensorWrapper &input,
                                                         bool rowwise) {
  const NVTEScalingMode scaling_mode = input.scaling_mode();
  NVTE_CHECK(scaling_mode == NVTE_BLOCK_SCALING_1D || scaling_mode == NVTE_BLOCK_SCALING_2D,
             "Input grouped tensor must be a block scaling tensor");
  const size_t num_tensors = input.num_tensors();
  const NVTEBasicTensor data = rowwise ? input.get_rowwise_data() : input.get_columnwise_data();
  const NVTEBasicTensor scale_inv =
      rowwise ? input.get_rowwise_scale_inv() : input.get_columnwise_scale_inv();
  NVTEBasicTensor first_dims = input.get_first_dims();
  NVTEBasicTensor last_dims = input.get_last_dims();
  const NVTEBasicTensor tensor_offsets = input.get_tensor_offsets();
  const NVTEShape logical_shape = input.logical_shape();
  NVTE_CHECK(logical_shape.ndim == 2, "Grouped tensor must have a 2D logical shape");

  // Columnwise FP8 block-scaling data is stored transposed, so view it as rowwise data of the
  // transposed tensors: swap the per-tensor dims and the logical shape.
  std::vector<size_t> view_shape{logical_shape.data[0], logical_shape.data[1]};
  if (!rowwise) {
    std::swap(first_dims, last_dims);
    if (first_dims.data_ptr == nullptr && last_dims.data_ptr == nullptr) {
      view_shape = {num_tensors * logical_shape.data[1], logical_shape.data[0] / num_tensors};
    } else {
      view_shape = {logical_shape.data[1], logical_shape.data[0]};
    }
  }
  const bool varying_first = first_dims.data_ptr != nullptr;
  const bool varying_last = last_dims.data_ptr != nullptr;

  auto make_view = [&](NVTEScalingMode mode) {
    GroupedTensorWrapper view(num_tensors, view_shape, mode);
    view.set_rowwise_data(data.data_ptr, static_cast<DType>(data.dtype), data.shape);
    if (varying_first) {
      view.set_first_dims(first_dims.data_ptr, static_cast<DType>(first_dims.dtype),
                          first_dims.shape);
    }
    if (varying_last) {
      view.set_last_dims(last_dims.data_ptr, static_cast<DType>(last_dims.dtype), last_dims.shape);
    }
    if (tensor_offsets.data_ptr != nullptr) {
      view.set_tensor_offsets(tensor_offsets.data_ptr, static_cast<DType>(tensor_offsets.dtype),
                              tensor_offsets.shape);
    }
    return view;
  };
  GroupedTensorWrapper input_cu = make_view(scaling_mode);
  input_cu.set_rowwise_scale_inv(scale_inv.data_ptr, static_cast<DType>(scale_inv.dtype),
                                 scale_inv.shape);
  // Per-tensor dims live on the device, so this is an upper bound from the logical shape.
  const size_t scale_bytes =
      nvte_get_grouped_block_scaling_to_mxfp8_scale_inv_size(input_cu.data());
  NVTE_CHECK(scale_bytes == 0 || data.data_ptr != nullptr,
             "FP8 block scaling grouped tensor is missing ", rowwise ? "row-wise" : "column-wise",
             " data required by this GEMM layout");
  GroupedTensorWrapper output_cu = make_view(NVTE_MXFP8_1D_SCALING);
  at::Tensor swizzled_scale_inv =
      allocateSpace(std::vector<size_t>{scale_bytes}, DType::kByte, false);
  output_cu.set_rowwise_scale_inv(getDataPtr(swizzled_scale_inv, 0), DType::kFloat8E8M0,
                                  std::vector<size_t>{scale_bytes});
  output_cu.set_with_gemm_swizzled_scales(true);
  if (scale_bytes > 0) {
    NVTE_SCOPED_GIL_RELEASE({
      nvte_swizzle_grouped_block_scaling_to_mxfp8_scaling_factors(input_cu.data(), output_cu.data(),
                                                                  at::cuda::getCurrentCUDAStream());
    });
  }

  // Replace the input with the MXFP8 view; the returned scales must stay alive during the GEMM.
  input = std::move(output_cu);
  return swizzled_scale_inv;
}

namespace {

// Shape of the GEMM-swizzled scale buffer for one orientation of a grouped tensor. The
// output is laid out the way the swizzle kernel writes it, so its consumer sees the correct
// stride between experts.
std::vector<size_t> grouped_swizzled_scale_shape(GroupedTensorWrapper &input, bool rowwise) {
  const auto first_dims = input.get_first_dims();
  const auto last_dims = input.get_last_dims();
  if (first_dims.data_ptr != nullptr || last_dims.data_ptr != nullptr) {
    // Grouped variable-shape scale storage is a concatenation of per-tensor padded
    // regions whose sizes live on the device. The swizzle kernel walks input and output
    // with identical per-group strides, so swizzling is size-preserving and the output
    // needs exactly the input's shape. The uniform-average formula below would be wrong
    // here: the average of per-group sizes is generally not tile-aligned, so its
    // rounded-up total matches neither the kernel's walk nor the input's capacity.
    const auto scales = rowwise ? input.get_rowwise_scale_inv() : input.get_columnwise_scale_inv();
    return nvte_shape_to_vector(scales.shape);
  }
  // Per-tensor logical dimensions (uniform-shape grouped tensor).
  const size_t num_tensors = input.num_tensors();
  const auto logical_shape_nvte = input.logical_shape();
  NVTE_CHECK(logical_shape_nvte.ndim >= 2,
             "Grouped GEMM swizzle expects logical_shape with ndim >= 2.");
  const size_t per_tensor_first_dim = logical_shape_nvte.data[0] / num_tensors;
  const size_t per_tensor_last_dim = logical_shape_nvte.data[logical_shape_nvte.ndim - 1];
  const size_t scale_block_size = input.scaling_mode() == NVTE_NVFP4_1D_SCALING ? 16 : 32;
  const size_t m = rowwise ? per_tensor_first_dim : per_tensor_last_dim;
  const size_t k = rowwise ? per_tensor_last_dim : per_tensor_first_dim;
  const size_t padded_m = ceildiv(m, size_t{128}) * 128;
  const size_t padded_k = ceildiv(ceildiv(k, scale_block_size), size_t{4}) * 4;
  return std::vector<size_t>{num_tensors * padded_m, padded_k};
}

// Swizzle the compact scales of a grouped tensor into the given output buffers, which
// must have grouped_swizzled_scale_shape(). A null output skips that orientation. The kernels
// skip all work when noop holds 1.0.
void swizzle_grouped_scales(GroupedTensorWrapper &input, void *rowwise_output,
                            void *columnwise_output, NVTETensor noop) {
  GroupedTensorWrapper swizzle_input(input.num_tensors(), input.logical_shape(),
                                     input.scaling_mode());
  GroupedTensorWrapper swizzle_output(input.num_tensors(), input.logical_shape(),
                                      input.scaling_mode());

  const auto tensor_offsets = input.get_tensor_offsets();
  if (tensor_offsets.data_ptr != nullptr) {
    swizzle_input.set_tensor_offsets(
        tensor_offsets.data_ptr, static_cast<DType>(tensor_offsets.dtype), tensor_offsets.shape);
    swizzle_output.set_tensor_offsets(
        tensor_offsets.data_ptr, static_cast<DType>(tensor_offsets.dtype), tensor_offsets.shape);
  }

  // Varying per-tensor dimensions. Leaving these unset declares the grouped tensor uniform,
  // which selects the uniform-shape swizzle kernel.
  const auto first_dims = input.get_first_dims();
  if (first_dims.data_ptr != nullptr) {
    swizzle_input.set_first_dims(first_dims.data_ptr, static_cast<DType>(first_dims.dtype),
                                 first_dims.shape);
    swizzle_output.set_first_dims(first_dims.data_ptr, static_cast<DType>(first_dims.dtype),
                                  first_dims.shape);
  }
  const auto last_dims = input.get_last_dims();
  if (last_dims.data_ptr != nullptr) {
    swizzle_input.set_last_dims(last_dims.data_ptr, static_cast<DType>(last_dims.dtype),
                                last_dims.shape);
    swizzle_output.set_last_dims(last_dims.data_ptr, static_cast<DType>(last_dims.dtype),
                                 last_dims.shape);
  }

  const auto logical_shape_nvte = input.logical_shape();
  // Python storage of sub-byte data is sized in bytes, while the grouped tensor checks
  // count elements. The swizzle only reads scales, so describe the data by element count.
  const std::vector<size_t> data_shape{product(logical_shape_nvte, 0, logical_shape_nvte.ndim)};

  if (rowwise_output != nullptr) {
    const auto data = input.get_rowwise_data();
    const auto scales = input.get_rowwise_scale_inv();
    const auto data_dtype = static_cast<DType>(data.dtype);
    const auto scales_dtype = static_cast<DType>(scales.dtype);
    const auto shape = grouped_swizzled_scale_shape(input, /*rowwise=*/true);
    swizzle_input.set_rowwise_data(nullptr, data_dtype, data_shape);
    swizzle_input.set_rowwise_scale_inv(scales.data_ptr, scales_dtype, scales.shape);
    swizzle_output.set_rowwise_data(nullptr, data_dtype, data_shape);
    swizzle_output.set_rowwise_scale_inv(rowwise_output, scales_dtype,
                                         nvte_make_shape(shape.data(), shape.size()));
  }
  if (columnwise_output != nullptr) {
    const auto data = input.get_columnwise_data();
    const auto scales = input.get_columnwise_scale_inv();
    const auto data_dtype = static_cast<DType>(data.dtype);
    const auto scales_dtype = static_cast<DType>(scales.dtype);
    const auto shape = grouped_swizzled_scale_shape(input, /*rowwise=*/false);
    swizzle_input.set_columnwise_data(nullptr, data_dtype, data_shape);
    swizzle_input.set_columnwise_scale_inv(scales.data_ptr, scales_dtype, scales.shape);
    swizzle_output.set_columnwise_data(nullptr, data_dtype, data_shape);
    swizzle_output.set_columnwise_scale_inv(columnwise_output, scales_dtype,
                                            nvte_make_shape(shape.data(), shape.size()));
  }
  swizzle_output.set_with_gemm_swizzled_scales(true);

  NVTE_SCOPED_GIL_RELEASE({
    nvte_swizzle_grouped_scaling_factors_noop(swizzle_input.data(), swizzle_output.data(), noop,
                                              at::cuda::getCurrentCUDAStream());
  });
}

}  // namespace

std::optional<SwizzledGroupedScales> maybe_swizzle_grouped_tensor(GroupedTensorWrapper &input,
                                                                  bool rowwise_usage,
                                                                  bool columnwise_usage) {
  const auto scaling_mode = input.scaling_mode();
  if (scaling_mode != NVTE_MXFP8_1D_SCALING && scaling_mode != NVTE_NVFP4_1D_SCALING) {
    return std::nullopt;
  }
  const auto row_scales = input.get_rowwise_scale_inv();
  const auto col_scales = input.get_columnwise_scale_inv();
  const bool empty_input = is_empty_grouped_tensor_param(input);
  const bool swizzle_rowwise = rowwise_usage && !empty_input;
  const bool swizzle_columnwise = columnwise_usage && !empty_input;
  if (input.get_with_gemm_swizzled_scales()) {
    return std::nullopt;
  }
  if (!swizzle_rowwise && !swizzle_columnwise) {
    if (empty_input) {
      input.set_with_gemm_swizzled_scales(true);
    }
    return std::nullopt;
  }

  std::optional<at::Tensor> rowwise_scales_pyt;
  std::optional<at::Tensor> columnwise_scales_pyt;
  if (swizzle_rowwise) {
    rowwise_scales_pyt = allocateSpace(grouped_swizzled_scale_shape(input, /*rowwise=*/true),
                                       static_cast<DType>(row_scales.dtype), false);
  }
  if (swizzle_columnwise) {
    columnwise_scales_pyt = allocateSpace(grouped_swizzled_scale_shape(input, /*rowwise=*/false),
                                          static_cast<DType>(col_scales.dtype), false);
  }
  TensorWrapper no_noop;
  swizzle_grouped_scales(input, rowwise_scales_pyt ? getDataPtr(*rowwise_scales_pyt) : nullptr,
                         columnwise_scales_pyt ? getDataPtr(*columnwise_scales_pyt) : nullptr,
                         no_noop.data());

  if (swizzle_rowwise) {
    input.set_rowwise_scale_inv(getDataPtr(*rowwise_scales_pyt),
                                static_cast<DType>(row_scales.dtype),
                                getTensorShape(*rowwise_scales_pyt));
  }
  if (swizzle_columnwise) {
    input.set_columnwise_scale_inv(getDataPtr(*columnwise_scales_pyt),
                                   static_cast<DType>(col_scales.dtype),
                                   getTensorShape(*columnwise_scales_pyt));
  }
  input.set_with_gemm_swizzled_scales(true);
  return SwizzledGroupedScales{std::move(rowwise_scales_pyt), std::move(columnwise_scales_pyt)};
}

py::tuple grouped_swizzled_scale_inv_shapes(py::handle tensor) {
  using namespace transformer_engine::pytorch::detail;
  auto tensor_nvte = GroupedTensorFromPyTorchGroupedTensor(tensor);
  NVTE_CHECK(tensor_nvte.scaling_mode() == NVTE_MXFP8_1D_SCALING,
             "grouped_swizzled_scale_inv_shapes only supports MXFP8 grouped tensors.");
  auto shape_of = [&](bool rowwise) -> py::object {
    const auto scales =
        rowwise ? tensor_nvte.get_rowwise_scale_inv() : tensor_nvte.get_columnwise_scale_inv();
    if (is_empty_scale_buffer(scales)) {
      return py::none();
    }
    return py::cast(grouped_swizzled_scale_shape(tensor_nvte, rowwise));
  };
  return py::make_tuple(shape_of(true), shape_of(false));
}

void grouped_swizzle_scales_into(py::handle src, py::handle dst, std::optional<at::Tensor> noop) {
  using namespace transformer_engine::pytorch::detail;
  auto src_nvte = GroupedTensorFromPyTorchGroupedTensor(src);
  auto dst_nvte = GroupedTensorFromPyTorchGroupedTensor(dst);
  NVTE_CHECK(src_nvte.scaling_mode() == NVTE_MXFP8_1D_SCALING &&
                 dst_nvte.scaling_mode() == NVTE_MXFP8_1D_SCALING,
             "grouped_swizzle_scales_into only supports MXFP8 grouped tensors.");
  NVTE_CHECK(!src_nvte.get_with_gemm_swizzled_scales(),
             "Expected source grouped tensor with scales in compact format.");
  NVTE_CHECK(dst_nvte.get_with_gemm_swizzled_scales(),
             "Expected destination grouped tensor with scales in GEMM swizzled format.");
  auto output_of = [&](bool rowwise) -> void * {
    const auto in_scales =
        rowwise ? src_nvte.get_rowwise_scale_inv() : src_nvte.get_columnwise_scale_inv();
    if (is_empty_scale_buffer(in_scales)) {
      return nullptr;
    }
    const auto out_scales =
        rowwise ? dst_nvte.get_rowwise_scale_inv() : dst_nvte.get_columnwise_scale_inv();
    const auto shape = grouped_swizzled_scale_shape(src_nvte, rowwise);
    NVTE_CHECK(!is_empty_scale_buffer(out_scales) &&
                   product(out_scales.shape, 0, out_scales.shape.ndim) == product(shape),
               "Destination grouped tensor ", rowwise ? "row-wise" : "column-wise",
               " scales must have the GEMM-swizzled scale shape.");
    return out_scales.data_ptr;
  };
  TensorWrapper noop_nvte;
  if (noop.has_value()) {
    noop_nvte = makeTransformerEngineTensor(*noop);
  }
  swizzle_grouped_scales(src_nvte, output_of(true), output_of(false), noop_nvte.data());
}

void grouped_swizzle_for_gemm(py::handle &tensor, bool rowwise, bool columnwise) {
  using namespace transformer_engine::pytorch::detail;

  auto tensor_nvte = GroupedTensorFromPyTorchGroupedTensor(tensor);

  auto result = maybe_swizzle_grouped_tensor(tensor_nvte, rowwise, columnwise);

  if (result.has_value()) {
    if (result->first.has_value()) {
      tensor.attr("scale_inv") = py::cast(*result->first);
    } else {
      tensor.attr("scale_inv") = py::none();
    }
    if (result->second.has_value()) {
      tensor.attr("columnwise_scale_inv") = py::cast(*result->second);
    } else {
      tensor.attr("columnwise_scale_inv") = py::none();
    }
  }
  tensor.attr("_with_gemm_swizzled_scales") = py::cast(tensor_nvte.get_with_gemm_swizzled_scales());
}

namespace {

void inplace_multi_tensor_swizzle_scales_for_gemm_impl(std::vector<py::object> &tensors,
                                                       bool rowwise_usage, bool columnwise_usage,
                                                       bool check_scale_inv_shapes) {
  NVTE_CHECK(rowwise_usage != columnwise_usage,
             "Expect exactly one of rowwise_usage and columnwise_usage.");
  if (tensors.empty()) {
    return;
  }

  // Convert Python tensors to TensorWrappers, filtering those that need swizzling
  std::vector<size_t> swizzle_indices;
  std::vector<transformer_engine::TensorWrapper> wrappers_to_swizzle;

  for (size_t i = 0; i < tensors.size(); ++i) {
    auto tw = makeTransformerEngineTensor(tensors[i], py::none());

    if (i == 0) {
      switch (tw.scaling_mode()) {
        case NVTE_MXFP8_1D_SCALING:
        case NVTE_MXFP4_1D_SCALING:
        case NVTE_NVFP4_1D_SCALING:
          break;
        case NVTE_INVALID_SCALING:
          NVTE_ERROR("Invalid scaling mode for swizzling scaling factors.");
        default:
          return;
      }
    }

    if (tw.get_with_gemm_swizzled_scales()) {
      continue;
    }
    const auto scales_nvte =
        rowwise_usage ? tw.get_rowwise_scale_inv() : tw.get_columnwise_scale_inv();
    if (scales_nvte.data_ptr == nullptr ||
        (scales_nvte.shape.ndim == 1 && scales_nvte.shape.data[0] == 0)) {
      continue;
    }

    swizzle_indices.push_back(i);
    wrappers_to_swizzle.push_back(std::move(tw));
  }

  if (wrappers_to_swizzle.empty()) {
    return;
  }

  // Delegate to core C++ function
  auto swizzle_fn = check_scale_inv_shapes ? multi_tensor_swizzle_scales_for_gemm
                                           : multi_tensor_swizzle_scales_for_gemm_unchecked;
  auto output_buffer = swizzle_fn(wrappers_to_swizzle, rowwise_usage, columnwise_usage);
  if (!output_buffer.has_value()) {
    return;
  }

  // Update Python objects with properly-shaped views into the contiguous output buffer
  const uint8_t *base = reinterpret_cast<const uint8_t *>(output_buffer->data_ptr());
  for (size_t j = 0; j < wrappers_to_swizzle.size(); ++j) {
    const auto scales_nvte = rowwise_usage ? wrappers_to_swizzle[j].get_rowwise_scale_inv()
                                           : wrappers_to_swizzle[j].get_columnwise_scale_inv();

    const size_t offset = reinterpret_cast<const uint8_t *>(scales_nvte.data_ptr) - base;
    const auto dtype = static_cast<DType>(scales_nvte.dtype);
    const size_t num_elements = product(scales_nvte.shape, 0, scales_nvte.shape.ndim);
    const size_t num_bytes =
        ceildiv(num_elements * transformer_engine::pytorch::typeToNumBits(dtype), size_t(8));

    std::vector<int64_t> torch_shape;
    for (size_t d = 0; d < scales_nvte.shape.ndim; ++d) {
      torch_shape.push_back(static_cast<int64_t>(scales_nvte.shape.data[d]));
    }
    auto scale_view =
        output_buffer->narrow(0, static_cast<int64_t>(offset), static_cast<int64_t>(num_bytes))
            .view(torch_shape);

    if (rowwise_usage) {
      tensors[swizzle_indices[j]].attr("_rowwise_scale_inv") = py::cast(scale_view);
    } else {
      tensors[swizzle_indices[j]].attr("_columnwise_scale_inv") = py::cast(scale_view);
    }
  }
}

}  // anonymous namespace

void inplace_multi_tensor_swizzle_scales_for_gemm(std::vector<py::object> &tensors,
                                                  bool rowwise_usage, bool columnwise_usage) {
  inplace_multi_tensor_swizzle_scales_for_gemm_impl(tensors, rowwise_usage, columnwise_usage,
                                                    /*check_scale_inv_shapes=*/true);
}

void inplace_multi_tensor_swizzle_scales_for_gemm_unchecked(std::vector<py::object> &tensors,
                                                            bool rowwise_usage,
                                                            bool columnwise_usage) {
  inplace_multi_tensor_swizzle_scales_for_gemm_impl(tensors, rowwise_usage, columnwise_usage,
                                                    /*check_scale_inv_shapes=*/false);
}

void swizzle_scales_into(py::handle src, py::handle dst, std::optional<at::Tensor> noop) {
  auto src_nvte = makeTransformerEngineTensor(src, py::none());
  auto dst_nvte = makeTransformerEngineTensor(dst, py::none());
  const auto scaling_mode = src_nvte.scaling_mode();
  NVTE_CHECK(scaling_mode == NVTE_MXFP8_1D_SCALING || scaling_mode == NVTE_NVFP4_1D_SCALING,
             "swizzle_scales_into only supports MXFP8 and NVFP4 tensors.");
  NVTE_CHECK(dst_nvte.scaling_mode() == scaling_mode,
             "Source and destination scaling modes differ.");
  NVTE_CHECK(!src_nvte.get_with_gemm_swizzled_scales(),
             "Expected source tensor with scales in compact format.");
  NVTE_CHECK(dst_nvte.get_with_gemm_swizzled_scales(),
             "Expected destination tensor with scales in GEMM swizzled format.");

  auto is_empty = [](const NVTEBasicTensor &t) -> bool {
    return t.shape.ndim == 1 && t.shape.data[0] == 0;
  };
  TensorWrapper noop_nvte;
  if (noop.has_value()) {
    noop_nvte = makeTransformerEngineTensor(*noop);
  }
  auto stream = at::cuda::getCurrentCUDAStream();

  // Swizzle one orientation from src's compact buffer into dst's preallocated buffer
  for (const bool rowwise : {true, false}) {
    const auto in_scales =
        rowwise ? src_nvte.get_rowwise_scale_inv() : src_nvte.get_columnwise_scale_inv();
    if (is_empty(in_scales)) {
      continue;
    }
    const auto out_scales =
        rowwise ? dst_nvte.get_rowwise_scale_inv() : dst_nvte.get_columnwise_scale_inv();
    NVTE_CHECK(!is_empty(out_scales), "Destination tensor is missing ",
               rowwise ? "row-wise" : "column-wise", " scaling factors.");
    NVTE_CHECK(product(in_scales.shape, 0, in_scales.shape.ndim) ==
                   product(out_scales.shape, 0, out_scales.shape.ndim),
               "Source and destination scaling factors have different sizes.");
    const auto data = rowwise ? src_nvte.get_rowwise_data() : src_nvte.get_columnwise_data();
    const auto data_dtype = static_cast<DType>(data.dtype);
    const auto scales_dtype = static_cast<DType>(in_scales.dtype);
    TensorWrapper input_nvte(scaling_mode);
    TensorWrapper output_nvte(scaling_mode);
    if (rowwise) {
      input_nvte.set_rowwise_data(nullptr, data_dtype, data.shape);
      input_nvte.set_rowwise_scale_inv(in_scales.data_ptr, scales_dtype, in_scales.shape);
      output_nvte.set_rowwise_data(nullptr, data_dtype, data.shape);
      output_nvte.set_rowwise_scale_inv(out_scales.data_ptr, scales_dtype, in_scales.shape);
    } else {
      input_nvte.set_columnwise_data(nullptr, data_dtype, data.shape);
      input_nvte.set_columnwise_scale_inv(in_scales.data_ptr, scales_dtype, in_scales.shape);
      output_nvte.set_columnwise_data(nullptr, data_dtype, data.shape);
      output_nvte.set_columnwise_scale_inv(out_scales.data_ptr, scales_dtype, in_scales.shape);
    }
    output_nvte.set_with_gemm_swizzled_scales(true);
    NVTE_SCOPED_GIL_RELEASE({
      nvte_swizzle_scaling_factors_noop(input_nvte.data(), output_nvte.data(), noop_nvte.data(),
                                        stream);
    });
  }
}

void multi_tensor_swizzle_scales_into(std::vector<py::handle> srcs, std::vector<py::handle> dsts,
                                      std::optional<at::Tensor> noop) {
  NVTE_CHECK(srcs.size() == dsts.size(), "Expected as many destination tensors (", dsts.size(),
             ") as source tensors (", srcs.size(), ").");
  if (srcs.empty()) {
    return;
  }
  std::vector<TensorWrapper> src_nvte, dst_nvte;
  src_nvte.reserve(srcs.size());
  dst_nvte.reserve(dsts.size());
  for (size_t i = 0; i < srcs.size(); ++i) {
    src_nvte.emplace_back(makeTransformerEngineTensor(srcs[i], py::none()));
    dst_nvte.emplace_back(makeTransformerEngineTensor(dsts[i], py::none()));
  }
  const auto scaling_mode = src_nvte.front().scaling_mode();
  NVTE_CHECK(scaling_mode == NVTE_MXFP8_1D_SCALING || scaling_mode == NVTE_NVFP4_1D_SCALING,
             "multi_tensor_swizzle_scales_into only supports MXFP8 and NVFP4 tensors.");
  for (size_t i = 0; i < srcs.size(); ++i) {
    NVTE_CHECK(
        src_nvte[i].scaling_mode() == scaling_mode && dst_nvte[i].scaling_mode() == scaling_mode,
        "Tensors have different scaling modes.");
    NVTE_CHECK(!src_nvte[i].get_with_gemm_swizzled_scales(),
               "Expected source tensors with scales in compact format.");
    NVTE_CHECK(dst_nvte[i].get_with_gemm_swizzled_scales(),
               "Expected destination tensors with scales in GEMM swizzled format.");
  }

  auto is_empty = [](const NVTEBasicTensor &t) -> bool {
    return t.shape.ndim == 1 && t.shape.data[0] == 0;
  };
  auto set_param = [](NVTETensor t, NVTETensorParam param, void *dptr,
                      transformer_engine::DType dtype, const NVTEShape &shape) {
    NVTEBasicTensor data{dptr, static_cast<NVTEDType>(dtype), shape};
    nvte_set_tensor_param(t, param, &data, sizeof(data));
  };
  TensorWrapper noop_nvte;
  if (noop.has_value()) {
    noop_nvte = makeTransformerEngineTensor(*noop);
  }
  const size_t n = srcs.size();

  // One launch per orientation, covering every tensor
  for (const bool rowwise : {true, false}) {
    auto scales_of = [rowwise](const TensorWrapper &t) {
      return rowwise ? t.get_rowwise_scale_inv() : t.get_columnwise_scale_inv();
    };
    const bool present = !is_empty(scales_of(src_nvte.front()));
    for (size_t i = 0; i < n; ++i) {
      NVTE_CHECK(!is_empty(scales_of(src_nvte[i])) == present,
                 "Source tensors must all have, or all lack, ",
                 rowwise ? "row-wise" : "column-wise", " scaling factors.");
    }
    if (!present) {
      continue;
    }
    MultiTensorWrapper nvte_tensors(2 * n, scaling_mode);
    NVTETensor *inputs_nvte = nvte_tensors.data();
    NVTETensor *outputs_nvte = nvte_tensors.data() + n;
    const auto data_param = rowwise ? kNVTERowwiseData : kNVTEColumnwiseData;
    const auto scales_param = rowwise ? kNVTERowwiseScaleInv : kNVTEColumnwiseScaleInv;
    for (size_t i = 0; i < n; ++i) {
      const auto data =
          rowwise ? src_nvte[i].get_rowwise_data() : src_nvte[i].get_columnwise_data();
      const auto in_scales = scales_of(src_nvte[i]);
      const auto out_scales = scales_of(dst_nvte[i]);
      NVTE_CHECK(!is_empty(out_scales), "Destination tensor ", i, " is missing ",
                 rowwise ? "row-wise" : "column-wise", " scaling factors.");
      NVTE_CHECK(product(in_scales.shape, 0, in_scales.shape.ndim) ==
                     product(out_scales.shape, 0, out_scales.shape.ndim),
                 "Source and destination scaling factors of tensor ", i, " have different sizes.");
      const auto data_dtype = static_cast<transformer_engine::DType>(data.dtype);
      const auto scales_dtype = static_cast<transformer_engine::DType>(in_scales.dtype);
      const uint8_t swizzled_flag = 1;
      nvte_set_tensor_param(outputs_nvte[i], kNVTEWithGEMMSwizzledScales, &swizzled_flag,
                            sizeof(swizzled_flag));
      set_param(inputs_nvte[i], data_param, nullptr, data_dtype, data.shape);
      set_param(inputs_nvte[i], scales_param, in_scales.data_ptr, scales_dtype, in_scales.shape);
      set_param(outputs_nvte[i], data_param, nullptr, data_dtype, data.shape);
      set_param(outputs_nvte[i], scales_param, out_scales.data_ptr, scales_dtype, in_scales.shape);
    }
    NVTE_SCOPED_GIL_RELEASE({
      nvte_multi_tensor_swizzle_scaling_factors_noop(inputs_nvte, outputs_nvte, n, noop_nvte.data(),
                                                     at::cuda::getCurrentCUDAStream());
    });
  }
}

void inplace_swizzle_scale_for_gemm(py::handle &tensor) {
  // Convert Python tensor to C++ tensor
  auto tensor_nvte = makeTransformerEngineTensor(tensor, py::none());

  // Return early if scale swizzling is not required
  const auto scaling_mode = tensor_nvte.scaling_mode();
  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING:
    case NVTE_MXFP4_1D_SCALING:
    case NVTE_NVFP4_1D_SCALING:
      // Tensor format requires scale swizzling
      break;
    case NVTE_INVALID_SCALING:
      NVTE_ERROR("Invalid scaling mode for swizzling scaling factors.");
    default:
      // Tensor format does not require scale swizzling for GEMM
      return;
  }

  // Return early if scales are already swizzled
  if (tensor_nvte.get_with_gemm_swizzled_scales()) {
    return;
  }

  // Check what scaling factors the tensor contains
  auto is_empty = [](const NVTEBasicTensor &t) -> bool {
    return t.shape.ndim == 1 && t.shape.data[0] == 0;
  };
  const bool has_rowwise_scales = !is_empty(tensor_nvte.get_rowwise_scale_inv());
  const bool has_columnwise_scales = !is_empty(tensor_nvte.get_columnwise_scale_inv());

  // Swizzle scaling factors
  auto [rowwise_scales, columnwise_scales] =
      swizzle_scales_for_gemm(tensor_nvte, has_rowwise_scales, has_columnwise_scales);

  // Update Python tensor with swizzled scales
  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING:
    case NVTE_MXFP4_1D_SCALING:
      if (has_rowwise_scales) {
        tensor.attr("_rowwise_scale_inv") = rowwise_scales;
      }
      if (has_columnwise_scales) {
        tensor.attr("_columnwise_scale_inv") = columnwise_scales;
      }
      tensor.attr("_with_gemm_swizzled_scales") = true;
      break;
    case NVTE_NVFP4_1D_SCALING:
      if (has_rowwise_scales) {
        tensor.attr("_rowwise_scale_inv") = rowwise_scales;
      }
      if (has_columnwise_scales) {
        tensor.attr("_columnwise_scale_inv") = columnwise_scales;
      }
      tensor.attr("_with_gemm_swizzled_scales") = true;
      break;
    default:
      NVTE_ERROR("Invalid scaling mode for swizzling scaling factors.");
  }
}

}  // namespace pytorch
}  // namespace transformer_engine
