/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime_api.h>
#include <pybind.h>

#include "common.h"
#include "common/util/cuda_runtime.h"
#include "common/util/system.h"
#include "pybind.h"
#include "torch/torch.h"
#include "util.h"

namespace transformer_engine::pytorch {

namespace {

/*! @brief Reject unsupported columnwise-only per-tensor FP8 quantization
 *
 * Per-tensor FP8 uses the legacy cast-transpose kernel whenever columnwise
 * output is requested. That kernel requires both rowwise and columnwise
 * output buffers, so a transpose-only output cannot be produced without an
 * otherwise-unused rowwise allocation and write. Keep this limitation
 * explicit until the kernel supports independently selecting its outputs.
 */
void check_per_tensor_fp8_quantize_output(const TensorWrapper& output) {
  const auto rowwise_data = output.get_rowwise_data();
  const auto columnwise_data = output.get_columnwise_data();
  if (rowwise_data.data_ptr == nullptr && columnwise_data.data_ptr != nullptr) {
    PyErr_SetString(PyExc_NotImplementedError,
                    "Columnwise-only per-tensor FP8 quantization is not implemented; "
                    "the cast-transpose kernel requires rowwise output storage.");
    throw py::error_already_set();
  }
}

/*! @brief Resolve an optional device to a concrete CUDA device
 *
 * If no device is provided, uses the current CUDA device.
 */
at::Device resolve_device(std::optional<at::Device> device,
                          const std::optional<at::Tensor>& data = std::nullopt) {
  if (device.has_value() && data.has_value()) {
    // Ensure that they are the same
    const auto provided_device = *device;
    const auto data_device = data->device();
    NVTE_CHECK(provided_device == data_device,
               "Provided device and the device of the provided data tensor are not the same.");
    return provided_device;
  }
  if (device.has_value()) {
    return *device;
  }
  if (data.has_value()) {
    return data->device();
  }
  return at::Device(torch::kCUDA, c10::cuda::current_device());
}

/*! @brief Transposed tensor shape
 *
 * The tensor is interpreted as a 2D matrix by flattening all but the
 * last dimension, and then transposed.
 */
template <typename T = size_t, typename S = T>
std::vector<T> make_transpose_shape(const std::vector<S>& shape) {
  std::vector<T> ret;
  if (shape.size() > 0) {
    ret.push_back(shape.back());
    for (size_t i = 0; i < shape.size() - 1; ++i) {
      ret.push_back(shape[i]);
    }
  }
  return ret;
}

/*! @brief Calculate stride from shape for contiguous tensors */
template <typename T>
std::vector<T> stride_from_shape(const std::vector<T>& shape) {
  std::vector<T> stride;
  if (shape.empty()) {
    return stride;
  }
  std::vector<T> rstride;
  rstride.reserve(shape.size());
  rstride.push_back(static_cast<T>(1));
  for (size_t i = shape.size(); i > 1; --i) {
    rstride.push_back(rstride.back() * shape[i - 1]);
  }
  stride.assign(rstride.rbegin(), rstride.rend());
  return stride;
}

/*! @brief Convert shape for FP4 data by dividing the last dimension by 2 */
template <typename T = size_t>
std::vector<T> convert_shape_for_fp4(const std::vector<T>& shape) {
  NVTE_CHECK(shape.back() % 2 == 0, "FP4 packing requires an even last dimension, got shape ",
             shape);
  std::vector<T> ret;
  for (size_t i = 0; i < shape.size() - 1; ++i) {
    ret.push_back(shape[i]);
  }
  ret.push_back(shape.back() / 2);
  return ret;
}

/*! @brief Validate an optional 1D int64 CUDA grouped-tensor metadata tensor
 *         (first_dims / last_dims / tensor_offsets) of a given expected length. */
void check_grouped_metadata_tensor(const at::Tensor& metadata_tensor, const char* metadata_name,
                                   const size_t expected_len) {
  NVTE_CHECK(metadata_tensor.is_cuda(), metadata_name, " must be on CUDA.");
  NVTE_CHECK(metadata_tensor.scalar_type() == at::kLong, metadata_name, " must have dtype int64.");
  NVTE_CHECK(metadata_tensor.is_contiguous(), metadata_name, " must be contiguous.");
  NVTE_CHECK(static_cast<size_t>(metadata_tensor.numel()) == expected_len, metadata_name,
             " must have length ", expected_len, ".");
}

std::optional<at::Tensor> build_grouped_tensor_offsets(const size_t num_tensors,
                                                       const std::optional<at::Tensor>& first_dims,
                                                       const std::optional<at::Tensor>& last_dims,
                                                       const size_t logical_first_dim,
                                                       const size_t logical_last_dim) {
  if (!first_dims.has_value() && !last_dims.has_value()) {
    return std::nullopt;
  }

  // Validate dims before the splits-to-offsets kernel reads them.
  if (first_dims.has_value()) {
    check_grouped_metadata_tensor(*first_dims, "first_dims", num_tensors);
  }
  if (last_dims.has_value()) {
    check_grouped_metadata_tensor(*last_dims, "last_dims", num_tensors);
  }

  const at::TensorOptions options =
      first_dims.has_value() ? first_dims->options() : last_dims->options();
  auto tensor_offsets = at::empty({static_cast<int64_t>(num_tensors) + 1}, options);
  if (first_dims.has_value() && last_dims.has_value()) {
    auto first_dims_nvte = makeTransformerEngineTensor(*first_dims);
    auto last_dims_nvte = makeTransformerEngineTensor(*last_dims);
    auto tensor_offsets_nvte = makeTransformerEngineTensor(tensor_offsets);
    NVTE_SCOPED_GIL_RELEASE({
      nvte_splits_to_offsets_2d(first_dims_nvte.data(), last_dims_nvte.data(),
                                tensor_offsets_nvte.data(), at::cuda::getCurrentCUDAStream());
    });
  } else if (first_dims.has_value()) {
    NVTE_SCOPED_GIL_RELEASE({
      nvte_splits_to_offsets(static_cast<const int64_t*>(first_dims->data_ptr()),
                             static_cast<int64_t*>(tensor_offsets.data_ptr()), num_tensors,
                             static_cast<int64_t>(logical_last_dim),
                             at::cuda::getCurrentCUDAStream());
    });
  } else {
    NVTE_SCOPED_GIL_RELEASE({
      nvte_splits_to_offsets(static_cast<const int64_t*>(last_dims->data_ptr()),
                             static_cast<int64_t*>(tensor_offsets.data_ptr()), num_tensors,
                             static_cast<int64_t>(logical_first_dim),
                             at::cuda::getCurrentCUDAStream());
    });
  }
  return tensor_offsets;
}

/*! @brief Validate grouped-tensor offset metadata and resolve the final offsets,
 *         whether they are precomputed or built from first_dims/last_dims. */
std::optional<at::Tensor> resolve_grouped_tensor_offsets(
    const size_t num_tensors, const std::optional<at::Tensor>& first_dims,
    const std::optional<at::Tensor>& last_dims,
    const std::optional<at::Tensor>& precomputed_tensor_offsets, const size_t logical_first_dim,
    const size_t logical_last_dim) {
  // Precomputed offsets take priority; otherwise build them from first_dims/last_dims
  // (which validates the dims internally).
  if (precomputed_tensor_offsets.has_value()) {
    // tensor_offsets uses a CSR-style prefix-sum layout with num_tensors+1 entries.
    check_grouped_metadata_tensor(*precomputed_tensor_offsets, "tensor_offsets", num_tensors + 1);
    return precomputed_tensor_offsets;
  }
  return build_grouped_tensor_offsets(num_tensors, first_dims, last_dims, logical_first_dim,
                                      logical_last_dim);
}

at::TensorOptions grouped_tensor_data_options(const DType dtype) {
  return at::TensorOptions().dtype(GetATenDType(dtype)).device(torch::kCUDA);
}

py::object maybe_tensor_to_py(const std::optional<at::Tensor>& tensor) {
  return tensor ? py::cast(*tensor) : py::none();
}

py::handle grouped_tensor_python_class(const bool internal) {
  PyTypeObject* cls = internal ? GroupedTensorStoragePythonClass : GroupedTensorPythonClass;
  return py::handle(reinterpret_cast<PyObject*>(cls));
}

}  // namespace

constexpr size_t NVFP4_BLOCK_SIZE = 16;
constexpr size_t MXFP8_BLOCK_SIZE = 32;

Quantizer::Quantizer(const py::handle& quantizer) {
  if (quantizer.is_none()) {
    this->rowwise_usage = true;
    this->columnwise_usage = true;
    this->internal = false;
    this->optimize_for_gemm = false;
  } else {
    this->rowwise_usage = quantizer.attr("rowwise_usage").cast<bool>();
    this->columnwise_usage = quantizer.attr("columnwise_usage").cast<bool>();
    this->internal = quantizer.attr("internal").cast<bool>();
    this->optimize_for_gemm = quantizer.attr("optimize_for_gemm").cast<bool>();
    this->quantizer = quantizer;
  }
}

Float8Quantizer::Float8Quantizer(const py::handle& quantizer) : Quantizer(quantizer) {
  const at::Tensor& scale = quantizer.attr("scale").cast<at::Tensor>();
  const at::Tensor& amax = quantizer.attr("amax").cast<at::Tensor>();
  const DType type = quantizer.attr("dtype").cast<DType>();

  this->amax = amax;
  this->scale = scale;
  this->dtype = type;
}

std::pair<TensorWrapper, py::object> NoneQuantizer::create_tensor(
    const std::vector<size_t>& shape, DType dtype, std::optional<at::Device> device_opt,
    bool pin_memory) const {
  const auto device = resolve_device(device_opt);
  const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
  const auto opts =
      at::TensorOptions().dtype(GetATenDType(dtype)).device(device).pinned_memory(pin_memory);
  return create_tensor(shape, dtype, at::empty(shape_int64, opts));
}

std::pair<TensorWrapper, py::object> NoneQuantizer::create_tensor(const std::vector<size_t>& shape,
                                                                  DType dtype,
                                                                  at::Tensor data) const {
  TensorWrapper out_cpp;
  out_cpp.set_rowwise_data(data.data_ptr(), dtype, shape);
  set_quantization_params(&out_cpp);
  return {std::move(out_cpp), py::cast(data)};
}

std::pair<GroupedTensorWrapper, py::object> NoneQuantizer::create_grouped_tensor(
    const size_t num_tensors, const std::vector<size_t>& logical_shape, const DType dtype,
    py::object quantizer, const std::optional<at::Tensor>& first_dims,
    const std::optional<at::Tensor>& last_dims,
    const std::optional<at::Tensor>& precomputed_tensor_offsets, const size_t logical_first_dim,
    const size_t logical_last_dim) const {
  using namespace pybind11::literals;

  const auto tensor_offsets =
      resolve_grouped_tensor_offsets(num_tensors, first_dims, last_dims, precomputed_tensor_offsets,
                                     logical_first_dim, logical_last_dim);
  const int64_t total_elements =
      static_cast<int64_t>(logical_first_dim) * static_cast<int64_t>(logical_last_dim);

  std::optional<at::Tensor> rowwise_data;
  std::optional<at::Tensor> columnwise_data;
  const bool with_rowwise_data = rowwise_usage;
  const bool with_columnwise_data = columnwise_usage;
  if (with_rowwise_data) {
    rowwise_data = at::empty({total_elements}, grouped_tensor_data_options(dtype));
  }
  if (with_columnwise_data) {
    columnwise_data = at::empty({total_elements}, grouped_tensor_data_options(dtype));
  }

  GroupedTensorWrapper out_cpp(num_tensors, logical_shape, this->get_scaling_mode());
  if (with_rowwise_data) {
    out_cpp.set_rowwise_data(rowwise_data->data_ptr(), dtype, getTensorShape(*rowwise_data));
  }
  if (with_columnwise_data) {
    out_cpp.set_columnwise_data(columnwise_data->data_ptr(), dtype,
                                getTensorShape(*columnwise_data));
  }
  if (first_dims.has_value()) {
    out_cpp.set_first_dims(first_dims->data_ptr(), DType::kInt64, getTensorShape(*first_dims));
  }
  if (last_dims.has_value()) {
    out_cpp.set_last_dims(last_dims->data_ptr(), DType::kInt64, getTensorShape(*last_dims));
  }
  if (tensor_offsets.has_value()) {
    out_cpp.set_tensor_offsets(tensor_offsets->data_ptr(), DType::kInt64,
                               getTensorShape(*tensor_offsets));
  }

  py::handle GroupedTensorClass = grouped_tensor_python_class(this->internal);
  py::dict kwargs;
  py::tuple args(0);
  const std::vector<int64_t> grouped_shape = {static_cast<int64_t>(logical_first_dim),
                                              static_cast<int64_t>(logical_last_dim)};
  const std::vector<int64_t> grouped_stride = stride_from_shape(grouped_shape);
  kwargs["shape"] = py::cast(grouped_shape);
  kwargs["stride"] = py::cast(grouped_stride);
  kwargs["dtype"] = py::cast(GetATenDType(dtype));
  kwargs["num_tensors"] = py::cast(num_tensors);
  kwargs["quantizer"] = quantizer;
  kwargs["data"] = maybe_tensor_to_py(rowwise_data);
  kwargs["columnwise_data"] = maybe_tensor_to_py(columnwise_data);
  kwargs["scale_inv"] = py::none();
  kwargs["columnwise_scale_inv"] = py::none();
  kwargs["amax"] = py::none();
  kwargs["columnwise_amax"] = py::none();
  kwargs["scale"] = py::none();
  kwargs["first_dims"] = first_dims.has_value() ? py::cast(*first_dims) : py::none();
  kwargs["last_dims"] = last_dims.has_value() ? py::cast(*last_dims) : py::none();
  kwargs["tensor_offsets"] = tensor_offsets.has_value() ? py::cast(*tensor_offsets) : py::none();
  kwargs["with_gemm_swizzled_scales"] = py::cast(false);
  PyObject* result = PyObject_Call(GroupedTensorClass.ptr(), args.ptr(), kwargs.ptr());
  if (result == nullptr) {
    PyErr_Print();
  }
  NVTE_CHECK(result != nullptr, "Failed to create GroupedTensor instance");
  py::object out_py = py::reinterpret_steal<py::object>(result);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<TensorWrapper, py::object> NoneQuantizer::convert_and_update_tensor(
    py::object tensor) const {
  auto out_cpp = makeTransformerEngineTensor(tensor, py::none());
  return {std::move(out_cpp), std::move(tensor)};
}

void NoneQuantizer::quantize(const TensorWrapper& input, TensorWrapper& out,
                             const std::optional<TensorWrapper>& noop_flag) {
  NVTE_ERROR("NoneQuantizer does not support quantization");
}

void Float8Quantizer::set_quantization_params(TensorWrapper* tensor) const {
  tensor->set_scale(scale.data_ptr(), GetTransformerEngineDType(scale.scalar_type()),
                    getTensorShape(scale));
  at::TensorOptions opts = opts.dtype(torch::kFloat32).device(torch::kCUDA);
  tensor->set_amax(amax.data_ptr(), GetTransformerEngineDType(amax.scalar_type()),
                   getTensorShape(amax));
}

std::pair<TensorWrapper, py::object> Float8Quantizer::create_tensor(
    const std::vector<size_t>& shape, DType dtype, std::optional<at::Device> device_opt,
    bool pin_memory) const {
  const auto device = resolve_device(device_opt);
  const auto opts =
      at::TensorOptions().dtype(torch::kFloat32).device(device).pinned_memory(pin_memory);
  at::Tensor scale_inv = at::empty(std::vector<int64_t>{1}, opts);
  return create_tensor(shape, dtype, std::nullopt, std::nullopt, std::move(scale_inv), device,
                       pin_memory);
}

std::pair<TensorWrapper, py::object> Float8Quantizer::create_tensor(
    const std::vector<size_t>& shape, DType dtype, std::optional<at::Tensor> data,
    std::optional<at::Tensor> transpose, std::optional<at::Tensor> scale_inv,
    std::optional<at::Device> device_opt, bool pin_memory) const {
  const auto device = resolve_device(device_opt, data);
  using namespace pybind11::literals;
  const bool is_non_tn_fp8_gemm_supported = nvte_is_non_tn_fp8_gemm_supported();
  // Initialize data tensor
  const bool with_data = rowwise_usage || is_non_tn_fp8_gemm_supported;
  if (with_data && !data) {
    const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
    const auto opts =
        at::TensorOptions().dtype(torch::kUInt8).device(device).pinned_memory(pin_memory);
    data = at::empty(shape_int64, opts);
  } else if (!with_data && data) {
    data.reset();
  }
  py::object data_py = with_data ? py::cast(*data) : py::none();

  // Initialize transpose tensor
  const bool with_transpose = columnwise_usage && !is_non_tn_fp8_gemm_supported;
  if (with_transpose && !transpose) {
    const auto transpose_shape = make_transpose_shape<int64_t>(shape);
    const auto opts =
        at::TensorOptions().dtype(torch::kUInt8).device(device).pinned_memory(pin_memory);
    transpose = at::empty(transpose_shape, opts);
  } else if (!with_transpose && transpose) {
    transpose.reset();
  }
  py::object transpose_py = with_transpose ? py::cast(*transpose) : py::none();
  // Initialize scale-inverse tensor
  if (!scale_inv) {
    scale_inv = at::reciprocal(scale);
  }
  py::object scale_inv_py = py::cast(*scale_inv);
  // Construct Python FP8 tensor
  py::object out_py;
  if (internal) {
    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    py::tuple args(0);
    kwargs["data"] = data_py;
    kwargs["fp8_scale_inv"] = scale_inv_py;
    kwargs["fp8_dtype"] = py::cast(this->dtype);
    kwargs["data_transpose"] = transpose_py;
    kwargs["quantizer"] = this->quantizer;
    kwargs["fake_dtype"] = GetATenDType(dtype);

    PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(Float8TensorStoragePythonClass),
                                     args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }
    NVTE_CHECK(result != nullptr, "Failed to create Float8TensorStorage instance");
    out_py = py::reinterpret_steal<py::object>(result);
  } else {
    const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
    const auto stride_int64 = stride_from_shape(shape_int64);

    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    py::tuple args(0);
    kwargs["shape"] = py::cast(shape_int64);
    kwargs["stride"] = py::cast(stride_int64);
    kwargs["dtype"] = py::cast(GetATenDType(dtype));
    kwargs["data"] = data_py;
    kwargs["fp8_scale_inv"] = scale_inv_py;
    kwargs["fp8_dtype"] = py::cast(this->dtype);
    kwargs["data_transpose"] = transpose_py;
    kwargs["quantizer"] = this->quantizer;
    kwargs["device"] = py::cast(device);
    PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(Float8TensorPythonClass),
                                     args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }

    NVTE_CHECK(result != nullptr, "Failed to create Float8Tensor instance");
    out_py = py::reinterpret_steal<py::object>(result);
  }

  // Construct C++ FP8 tensor
  TensorWrapper out_cpp(this->get_scaling_mode());
  if (with_data) {
    out_cpp.set_rowwise_data(data->data_ptr(), this->dtype, shape);
    out_cpp.set_rowwise_scale_inv(scale_inv->data_ptr(), DType::kFloat32, std::vector<size_t>{1});
  }
  if (with_transpose) {
    const auto transpose_shape = make_transpose_shape(shape);
    out_cpp.set_columnwise_data(transpose->data_ptr(), this->dtype, transpose_shape);
    out_cpp.set_columnwise_scale_inv(scale_inv->data_ptr(), DType::kFloat32,
                                     std::vector<size_t>{1});
  }
  this->set_quantization_params(&out_cpp);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<GroupedTensorWrapper, py::object> Float8Quantizer::create_grouped_tensor(
    const size_t num_tensors, const std::vector<size_t>& logical_shape, const DType dtype,
    py::object quantizer, const std::optional<at::Tensor>& first_dims,
    const std::optional<at::Tensor>& last_dims,
    const std::optional<at::Tensor>& precomputed_tensor_offsets, const size_t logical_first_dim,
    const size_t logical_last_dim) const {
  using namespace pybind11::literals;

  const auto tensor_offsets =
      resolve_grouped_tensor_offsets(num_tensors, first_dims, last_dims, precomputed_tensor_offsets,
                                     logical_first_dim, logical_last_dim);
  const int64_t total_elements =
      static_cast<int64_t>(logical_first_dim) * static_cast<int64_t>(logical_last_dim);

  const auto uint8_opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  const auto float_opts = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

  std::optional<at::Tensor> rowwise_data;
  std::optional<at::Tensor> columnwise_data;
  std::optional<at::Tensor> rowwise_scale_inv;
  std::optional<at::Tensor> columnwise_scale_inv;
  at::Tensor amax = at::empty({static_cast<int64_t>(num_tensors)}, float_opts);

  if (rowwise_usage) {
    rowwise_data = at::empty({total_elements}, uint8_opts);
    rowwise_scale_inv = at::empty({static_cast<int64_t>(num_tensors)}, float_opts);
  }
  if (columnwise_usage) {
    columnwise_data = at::empty({total_elements}, uint8_opts);
    columnwise_scale_inv = at::empty({static_cast<int64_t>(num_tensors)}, float_opts);
  }

  GroupedTensorWrapper out_cpp(num_tensors, logical_shape, this->get_scaling_mode());
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data->data_ptr(), this->dtype, getTensorShape(*rowwise_data));
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv->data_ptr(), DType::kFloat32,
                                  getTensorShape(*rowwise_scale_inv));
  }
  if (columnwise_usage) {
    out_cpp.set_columnwise_data(columnwise_data->data_ptr(), this->dtype,
                                getTensorShape(*columnwise_data));
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv->data_ptr(), DType::kFloat32,
                                     getTensorShape(*columnwise_scale_inv));
  }
  out_cpp.set_amax(amax.data_ptr(), DType::kFloat32, getTensorShape(amax));
  if (first_dims.has_value()) {
    out_cpp.set_first_dims(first_dims->data_ptr(), DType::kInt64, getTensorShape(*first_dims));
  }
  if (last_dims.has_value()) {
    out_cpp.set_last_dims(last_dims->data_ptr(), DType::kInt64, getTensorShape(*last_dims));
  }
  if (tensor_offsets.has_value()) {
    out_cpp.set_tensor_offsets(tensor_offsets->data_ptr(), DType::kInt64,
                               getTensorShape(*tensor_offsets));
  }

  py::handle GroupedTensorClass = grouped_tensor_python_class(this->internal);
  py::dict kwargs;
  py::tuple args(0);
  const std::vector<int64_t> grouped_shape = {static_cast<int64_t>(logical_first_dim),
                                              static_cast<int64_t>(logical_last_dim)};
  const std::vector<int64_t> grouped_stride = stride_from_shape(grouped_shape);
  kwargs["shape"] = py::cast(grouped_shape);
  kwargs["stride"] = py::cast(grouped_stride);
  kwargs["dtype"] = py::cast(GetATenDType(dtype));
  kwargs["num_tensors"] = py::cast(num_tensors);
  kwargs["quantizer"] = quantizer;
  kwargs["data"] = maybe_tensor_to_py(rowwise_data);
  kwargs["columnwise_data"] = maybe_tensor_to_py(columnwise_data);
  kwargs["scale_inv"] = maybe_tensor_to_py(rowwise_scale_inv);
  kwargs["columnwise_scale_inv"] = maybe_tensor_to_py(columnwise_scale_inv);
  kwargs["amax"] = amax;
  kwargs["columnwise_amax"] = py::none();
  kwargs["scale"] = py::none();
  kwargs["first_dims"] = first_dims.has_value() ? py::cast(*first_dims) : py::none();
  kwargs["last_dims"] = last_dims.has_value() ? py::cast(*last_dims) : py::none();
  kwargs["tensor_offsets"] = tensor_offsets.has_value() ? py::cast(*tensor_offsets) : py::none();
  kwargs["with_gemm_swizzled_scales"] = py::cast(false);
  PyObject* result = PyObject_Call(GroupedTensorClass.ptr(), args.ptr(), kwargs.ptr());
  if (result == nullptr) {
    PyErr_Print();
  }
  NVTE_CHECK(result != nullptr, "Failed to create GroupedTensor instance");
  py::object out_py = py::reinterpret_steal<py::object>(result);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<TensorWrapper, py::object> Float8Quantizer::convert_and_update_tensor(
    py::object tensor) const {
  NVTE_CHECK(detail::IsFloat8Tensor(tensor.ptr()), "Float8Quantizer must output to Float8Tensor.");
  const bool is_non_tn_fp8_gemm_supported = nvte_is_non_tn_fp8_gemm_supported();
  // Expected buffers
  const bool need_data = rowwise_usage || is_non_tn_fp8_gemm_supported;
  const bool need_transpose = columnwise_usage && !is_non_tn_fp8_gemm_supported;
  NVTE_CHECK(need_data || need_transpose, "Invalid usages for Float8Quantizer.");

  // Extract buffers from Python tensor
  auto data_py = tensor.attr("_data");
  auto transpose_py = tensor.attr("_transpose");
  const bool has_data = !data_py.is_none();
  const bool has_transpose = !transpose_py.is_none();
  NVTE_CHECK(has_data || has_transpose, "Float8Tensor has no data.");
  std::optional<at::Tensor> data_tensor, transpose_tensor;
  if (has_data) {
    data_tensor = data_py.cast<at::Tensor>();
  }
  if (has_transpose) {
    transpose_tensor = transpose_py.cast<at::Tensor>();
  }
  at::Tensor scale_inv_tensor = tensor.attr("_scale_inv").cast<at::Tensor>();

  // Tensor dimensions
  std::vector<size_t> shape;
  if (has_transpose) {
    const auto transpose_shape = getTensorShape(*transpose_tensor);
    if (transpose_shape.size() > 0) {
      for (size_t i = 1; i < transpose_shape.size(); ++i) {
        shape.push_back(transpose_shape[i]);
      }
      shape.push_back(transpose_shape.front());
    }
    if (has_data) {
      auto expected_shape = getTensorShape(*data_tensor);
      NVTE_CHECK(shape == expected_shape, "FP8 data (shape=", expected_shape,
                 ") and transpose (shape=", transpose_shape, ") do not match");
    }
  } else {  // Already checked has_data == true
    shape = getTensorShape(*data_tensor);
  }

  // Coerce data tensor
  if (has_data && !need_data) {
    data_tensor.reset();
    data_py = py::none();
    tensor.attr("_data") = data_py;
  } else if (!has_data && need_data) {
    const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
    const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    data_tensor = at::empty(shape_int64, opts);
    data_py = py::cast(data_tensor);
    tensor.attr("_data") = data_py;
  }

  // Coerce transpose tensor
  if (has_transpose && !need_transpose) {
    transpose_tensor.reset();
    transpose_py = py::none();
    tensor.attr("_transpose") = transpose_py;
  } else if (!has_transpose && need_transpose) {
    const auto transpose_shape = make_transpose_shape<int64_t>(shape);
    const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    transpose_tensor = at::empty(transpose_shape, opts);
    transpose_py = py::cast(transpose_tensor);
    tensor.attr("_transpose") = transpose_py;
  }
  tensor.attr("_transpose_invalid") = !need_transpose;

  // Coerce other attrs
  tensor.attr("_fp8_dtype") = py::cast(dtype);

  // Construct C++ FP8 tensor
  TensorWrapper out_cpp;
  if (data_tensor) {
    out_cpp.set_rowwise_data(data_tensor->data_ptr(), this->dtype, shape);
    out_cpp.set_rowwise_scale_inv(scale_inv_tensor.data_ptr(), DType::kFloat32,
                                  std::vector<size_t>{1});
  }
  if (transpose_tensor) {
    const auto transpose_shape = make_transpose_shape(shape);
    out_cpp.set_columnwise_data(transpose_tensor->data_ptr(), this->dtype, transpose_shape);
    out_cpp.set_columnwise_scale_inv(scale_inv_tensor.data_ptr(), DType::kFloat32,
                                     std::vector<size_t>{1});
  }
  this->set_quantization_params(&out_cpp);

  return {std::move(out_cpp), std::move(tensor)};
}

void Float8Quantizer::quantize(const TensorWrapper& input, TensorWrapper& out,
                               const std::optional<TensorWrapper>& noop_flag) {
  if (input.numel() == 0) {
    return;
  }
  check_per_tensor_fp8_quantize_output(out);
  QuantizationConfigWrapper quant_config;
  if (noop_flag) {
    quant_config.set_noop_tensor(noop_flag->data());
  }
  NVTE_SCOPED_GIL_RELEASE(
      { nvte_quantize(input.data(), out.data(), quant_config, at::cuda::getCurrentCUDAStream()); });
}

Float8CurrentScalingQuantizer::Float8CurrentScalingQuantizer(const py::handle& quantizer)
    : Quantizer(quantizer) {
  this->dtype = quantizer.attr("dtype").cast<DType>();

  // Get amax reduction group if needed
  const bool with_amax_reduction = quantizer.attr("with_amax_reduction").cast<bool>();
  c10::intrusive_ptr<dist_group_type> amax_reduction_group;
  if (with_amax_reduction) {
    auto group = quantizer.attr("_canonicalized_amax_reduction_group")();
    NVTE_CHECK(!group.is_none(),
               "Float8CurrentScalingQuantizer could not canonicalize amax reduction group");
    amax_reduction_group = group.cast<c10::intrusive_ptr<dist_group_type>>();
  }
  this->with_amax_reduction = with_amax_reduction;
  this->amax_reduction_group = amax_reduction_group;

  // fp8 current scaling specific quantization params
  this->force_pow_2_scales = quantizer.attr("force_pow_2_scales").cast<bool>();
  this->amax_epsilon = quantizer.attr("amax_epsilon").cast<float>();
}

void Float8CurrentScalingQuantizer::set_quantization_params(TensorWrapper* tensor) const {}

std::pair<TensorWrapper, py::object> Float8CurrentScalingQuantizer::create_tensor(
    const std::vector<size_t>& shape, DType dtype, std::optional<at::Device> device_opt,
    bool pin_memory) const {
  const auto device = resolve_device(device_opt);
  using namespace pybind11::literals;

  // Initialize data tensor
  at::Tensor data_tensor;
  const bool is_non_tn_fp8_gemm_supported = nvte_is_non_tn_fp8_gemm_supported();
  const bool with_data = rowwise_usage || is_non_tn_fp8_gemm_supported;
  if (with_data) {
    const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
    const auto opts =
        at::TensorOptions().dtype(torch::kUInt8).device(device).pinned_memory(pin_memory);
    data_tensor = at::empty(shape_int64, opts);
  }

  // Initialize transpose tensor
  at::Tensor transpose_tensor;
  const bool with_transpose = columnwise_usage && !is_non_tn_fp8_gemm_supported;
  if (with_transpose) {
    const auto transpose_shape = make_transpose_shape<int64_t>(shape);
    const auto opts =
        at::TensorOptions().dtype(torch::kUInt8).device(device).pinned_memory(pin_memory);
    transpose_tensor = at::empty(transpose_shape, opts);
  }
  // Initialize scale-inverse tensor
  at::Tensor scale_inv_tensor;
  {
    const std::vector<int64_t> scale_inv_shape = {1};
    const auto opts =
        at::TensorOptions().dtype(torch::kFloat32).device(device).pinned_memory(pin_memory);
    scale_inv_tensor = at::empty(scale_inv_shape, opts);
  }
  // Construct Python FP8 tensor
  py::object out_py;
  py::object scale_inv_py = py::cast(scale_inv_tensor);
  py::object data_py = with_data ? py::cast(data_tensor) : py::none();
  py::object transpose_py = with_transpose ? py::cast(transpose_tensor) : py::none();
  if (internal) {
    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    kwargs["data"] = data_py;
    kwargs["fp8_scale_inv"] = scale_inv_py;
    kwargs["fp8_dtype"] = py::cast(this->dtype);
    kwargs["data_transpose"] = transpose_py;
    kwargs["quantizer"] = this->quantizer;
    kwargs["fake_dtype"] = GetATenDType(dtype);

    py::tuple args(0);
    PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(Float8TensorStoragePythonClass),
                                     args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }
    NVTE_CHECK(result != nullptr, "Failed to create Float8TensorStorage instance");
    out_py = py::reinterpret_steal<py::object>(result);
  } else {
    const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
    const auto stride_int64 = stride_from_shape(shape_int64);
    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    kwargs["shape"] = py::cast(shape_int64);
    kwargs["stride"] = py::cast(stride_int64);
    kwargs["dtype"] = py::cast(GetATenDType(dtype));
    kwargs["data"] = data_py;
    kwargs["fp8_scale_inv"] = scale_inv_py;
    kwargs["fp8_dtype"] = py::cast(this->dtype);
    kwargs["data_transpose"] = transpose_py;
    kwargs["quantizer"] = this->quantizer;
    kwargs["device"] = py::cast(device);
    py::tuple args(0);
    PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(Float8TensorPythonClass),
                                     args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }

    NVTE_CHECK(result != nullptr, "Failed to create Float8Tensor instance");
    out_py = py::reinterpret_steal<py::object>(result);
  }

  // Construct C++ FP8 tensor
  TensorWrapper out_cpp(this->get_scaling_mode());
  if (with_data) {
    out_cpp.set_rowwise_data(data_tensor.data_ptr(), this->dtype, shape);
    out_cpp.set_rowwise_scale_inv(scale_inv_tensor.data_ptr(), DType::kFloat32,
                                  std::vector<size_t>{1});
  }
  if (with_transpose) {
    const auto transpose_shape = make_transpose_shape(shape);
    out_cpp.set_columnwise_data(transpose_tensor.data_ptr(), this->dtype, transpose_shape);
    out_cpp.set_columnwise_scale_inv(scale_inv_tensor.data_ptr(), DType::kFloat32,
                                     std::vector<size_t>{1});
  }
  this->set_quantization_params(&out_cpp);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<GroupedTensorWrapper, py::object> Float8CurrentScalingQuantizer::create_grouped_tensor(
    const size_t num_tensors, const std::vector<size_t>& logical_shape, const DType dtype,
    py::object quantizer, const std::optional<at::Tensor>& first_dims,
    const std::optional<at::Tensor>& last_dims,
    const std::optional<at::Tensor>& precomputed_tensor_offsets, const size_t logical_first_dim,
    const size_t logical_last_dim) const {
  using namespace pybind11::literals;

  // Group Quantize is not implemented for varying both dims yet.
  NVTE_CHECK(!(first_dims.has_value() && last_dims.has_value()),
             "FP8 current-scaling grouped quantization does not support varying both "
             "first and last dimensions.");

  const auto tensor_offsets =
      resolve_grouped_tensor_offsets(num_tensors, first_dims, last_dims, precomputed_tensor_offsets,
                                     logical_first_dim, logical_last_dim);
  const int64_t total_elements =
      static_cast<int64_t>(logical_first_dim) * static_cast<int64_t>(logical_last_dim);

  const auto uint8_opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  const auto float_opts = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

  std::optional<at::Tensor> rowwise_data;
  std::optional<at::Tensor> columnwise_data;
  std::optional<at::Tensor> rowwise_scale_inv;
  std::optional<at::Tensor> columnwise_scale_inv;
  at::Tensor scale = at::empty({static_cast<int64_t>(num_tensors)}, float_opts);
  at::Tensor amax = at::empty({static_cast<int64_t>(num_tensors)}, float_opts);
  const bool is_non_tn_fp8_gemm_supported = nvte_is_non_tn_fp8_gemm_supported();
  const bool with_rowwise_data = rowwise_usage || is_non_tn_fp8_gemm_supported;
  const bool with_columnwise_data = columnwise_usage && !is_non_tn_fp8_gemm_supported;

  // FP8 current scaling has a single per-tensor scale
  std::optional<at::Tensor> scale_inv;
  if (with_rowwise_data || with_columnwise_data) {
    scale_inv = at::empty({static_cast<int64_t>(num_tensors)}, float_opts);
  }
  if (with_rowwise_data) {
    rowwise_data = at::empty({total_elements}, uint8_opts);
    rowwise_scale_inv = scale_inv;
  }
  if (with_columnwise_data) {
    columnwise_data = at::empty({total_elements}, uint8_opts);
    columnwise_scale_inv = scale_inv;
  }

  GroupedTensorWrapper out_cpp(num_tensors, logical_shape, this->get_scaling_mode());
  if (with_rowwise_data) {
    out_cpp.set_rowwise_data(rowwise_data->data_ptr(), this->dtype, getTensorShape(*rowwise_data));
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv->data_ptr(), DType::kFloat32,
                                  getTensorShape(*rowwise_scale_inv));
  }
  if (with_columnwise_data) {
    out_cpp.set_columnwise_data(columnwise_data->data_ptr(), this->dtype,
                                getTensorShape(*columnwise_data));
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv->data_ptr(), DType::kFloat32,
                                     getTensorShape(*columnwise_scale_inv));
  }
  out_cpp.set_scale(scale.data_ptr(), DType::kFloat32, getTensorShape(scale));
  out_cpp.set_amax(amax.data_ptr(), DType::kFloat32, getTensorShape(amax));
  if (first_dims.has_value()) {
    out_cpp.set_first_dims(first_dims->data_ptr(), DType::kInt64, getTensorShape(*first_dims));
  }
  if (last_dims.has_value()) {
    out_cpp.set_last_dims(last_dims->data_ptr(), DType::kInt64, getTensorShape(*last_dims));
  }
  if (tensor_offsets.has_value()) {
    out_cpp.set_tensor_offsets(tensor_offsets->data_ptr(), DType::kInt64,
                               getTensorShape(*tensor_offsets));
  }

  py::handle GroupedTensorClass = grouped_tensor_python_class(this->internal);
  py::dict kwargs;
  py::tuple args(0);
  const std::vector<int64_t> grouped_shape = {static_cast<int64_t>(logical_first_dim),
                                              static_cast<int64_t>(logical_last_dim)};
  const std::vector<int64_t> grouped_stride = stride_from_shape(grouped_shape);
  kwargs["shape"] = py::cast(grouped_shape);
  kwargs["stride"] = py::cast(grouped_stride);
  kwargs["dtype"] = py::cast(GetATenDType(dtype));
  kwargs["num_tensors"] = py::cast(num_tensors);
  kwargs["quantizer"] = quantizer;
  kwargs["data"] = maybe_tensor_to_py(rowwise_data);
  kwargs["columnwise_data"] = maybe_tensor_to_py(columnwise_data);
  kwargs["scale_inv"] = maybe_tensor_to_py(rowwise_scale_inv);
  kwargs["columnwise_scale_inv"] = maybe_tensor_to_py(columnwise_scale_inv);
  kwargs["amax"] = amax;
  kwargs["columnwise_amax"] = py::none();
  kwargs["scale"] = scale;
  kwargs["first_dims"] = first_dims.has_value() ? py::cast(*first_dims) : py::none();
  kwargs["last_dims"] = last_dims.has_value() ? py::cast(*last_dims) : py::none();
  kwargs["tensor_offsets"] = tensor_offsets.has_value() ? py::cast(*tensor_offsets) : py::none();
  kwargs["offsets"] = py::none();
  kwargs["with_gemm_swizzled_scales"] = py::cast(false);
  PyObject* result = PyObject_Call(GroupedTensorClass.ptr(), args.ptr(), kwargs.ptr());
  if (result == nullptr) {
    PyErr_Print();
  }
  NVTE_CHECK(result != nullptr, "Failed to create GroupedTensor instance");
  py::object out_py = py::reinterpret_steal<py::object>(result);

  return {std::move(out_cpp), std::move(out_py)};
}

std::tuple<TensorWrapper, py::object, at::Tensor>
Float8CurrentScalingQuantizer::create_unquantized_tensor_with_amax(const std::vector<size_t>& shape,
                                                                   DType dtype,
                                                                   std::optional<at::Tensor> data) {
  const auto opts = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  at::Tensor amax_buf = at::zeros({1}, opts);
  auto out = data.has_value() ? NoneQuantizer(py::none()).create_tensor(shape, dtype, data.value())
                              : NoneQuantizer(py::none()).create_tensor(shape, dtype);
  TensorWrapper out_cpp = std::move(out.first);
  py::object out_py = std::move(out.second);
  out_cpp.set_amax(amax_buf.data_ptr(), DType::kFloat32, std::vector<size_t>{1});
  return {std::move(out_cpp), std::move(out_py), std::move(amax_buf)};
}

std::pair<TensorWrapper, py::object> Float8CurrentScalingQuantizer::convert_and_update_tensor(
    py::object tensor) const {
  NVTE_CHECK(detail::IsFloat8Tensor(tensor.ptr()),
             "Float8CurrentScalingQuantizer must output to Float8Tensor.");
  const bool is_non_tn_fp8_gemm_supported = nvte_is_non_tn_fp8_gemm_supported();
  // Expected buffers
  const bool need_data = rowwise_usage || is_non_tn_fp8_gemm_supported;
  const bool need_transpose = columnwise_usage && !is_non_tn_fp8_gemm_supported;
  NVTE_CHECK(need_data || need_transpose, "Invalid quantizer usages.");

  // Extract buffers from Python tensor
  auto data_py = tensor.attr("_data");
  auto transpose_py = tensor.attr("_transpose");
  const bool has_data = !data_py.is_none();
  const bool has_transpose = !transpose_py.is_none();
  NVTE_CHECK(has_data || has_transpose, "Tensor has no data.");
  std::optional<at::Tensor> data_tensor, transpose_tensor;
  if (has_data) {
    data_tensor = data_py.cast<at::Tensor>();
  }
  if (has_transpose) {
    transpose_tensor = transpose_py.cast<at::Tensor>();
  }
  at::Tensor scale_inv_tensor = tensor.attr("_scale_inv").cast<at::Tensor>();

  // Tensor dimensions
  std::vector<size_t> shape;
  if (has_transpose) {
    const auto transpose_shape = getTensorShape(*transpose_tensor);
    if (transpose_shape.size() > 0) {
      for (size_t i = 1; i < transpose_shape.size(); ++i) {
        shape.push_back(transpose_shape[i]);
      }
      shape.push_back(transpose_shape.front());
    }
    if (has_data) {
      auto expected_shape = getTensorShape(*data_tensor);
      NVTE_CHECK(shape == expected_shape, "FP8 data (shape=", expected_shape,
                 ") and transpose (shape=", transpose_shape, ") do not match");
    }
  } else {  // Already checked has_data == true
    shape = getTensorShape(*data_tensor);
  }

  // Coerce data tensor in Python tensor
  if (has_data && !need_data) {
    data_tensor.reset();
    data_py = py::none();
    tensor.attr("_data") = data_py;
  } else if (!has_data && need_data) {
    const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
    const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    data_tensor = at::empty(shape_int64, opts);
    data_py = py::cast(data_tensor);
    tensor.attr("_data") = data_py;
  }

  // Coerce transpose tensor
  if (has_transpose && !need_transpose) {
    transpose_tensor.reset();
    transpose_py = py::none();
    tensor.attr("_transpose") = transpose_py;
  } else if (!has_transpose && need_transpose) {
    const auto transpose_shape = make_transpose_shape<int64_t>(shape);
    const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    transpose_tensor = at::empty(transpose_shape, opts);
    transpose_py = py::cast(transpose_tensor);
    tensor.attr("_transpose") = transpose_py;
  }
  tensor.attr("_transpose_invalid") = !need_transpose;

  // Coerce other attrs
  tensor.attr("_fp8_dtype") = py::cast(dtype);

  // Construct C++ FP8 tensor
  TensorWrapper out_cpp;
  if (data_tensor) {
    out_cpp.set_rowwise_data(data_tensor->data_ptr(), this->dtype, shape);
    out_cpp.set_rowwise_scale_inv(scale_inv_tensor.data_ptr(), DType::kFloat32,
                                  std::vector<size_t>{1});
  }
  if (transpose_tensor) {
    const auto transpose_shape = make_transpose_shape(shape);
    out_cpp.set_columnwise_data(transpose_tensor->data_ptr(), this->dtype, transpose_shape);
    out_cpp.set_columnwise_scale_inv(scale_inv_tensor.data_ptr(), DType::kFloat32,
                                     std::vector<size_t>{1});
  }
  this->set_quantization_params(&out_cpp);

  return {std::move(out_cpp), std::move(tensor)};
}

void Float8CurrentScalingQuantizer::quantize_impl(const TensorWrapper& input, TensorWrapper& out,
                                                  const std::optional<TensorWrapper>& noop_flag,
                                                  bool compute_amax, at::Tensor amax_buf,
                                                  at::Tensor scale_buf) {
  out.set_amax(amax_buf.data_ptr(), DType::kFloat32, std::vector<size_t>{1});
  out.set_scale(scale_buf.data_ptr(), DType::kFloat32, std::vector<size_t>{1});

  auto stream = at::cuda::getCurrentCUDAStream();

  // Nothing to be done if input is empty
  if (input.numel() == 0) {
    // Clear amax/scale pointers defensively: amax_buf/scale_buf are caller-owned
    // locals that may be released right after this call, leaving dangling raw
    // pointers in `out`.
    out.set_amax(nullptr, DType::kFloat32, out.defaultShape);
    out.set_scale(nullptr, DType::kFloat32, out.defaultShape);
    return;
  }
  check_per_tensor_fp8_quantize_output(out);

  // Quantization configs
  QuantizationConfigWrapper quant_config;
  if (noop_flag) {
    quant_config.set_noop_tensor(noop_flag->data());
  }
  quant_config.set_force_pow_2_scales(force_pow_2_scales);
  quant_config.set_amax_epsilon(amax_epsilon);

  // Compute amax
  if (compute_amax) {
    NVTE_SCOPED_GIL_RELEASE(
        { nvte_compute_amax_with_config(input.data(), out.data(), quant_config, stream); });
  }

  // Perform amax reduction if needed
  if (with_amax_reduction) {
    // allreduce amax tensor
    c10d::AllreduceOptions opts;
    opts.reduceOp = c10d::ReduceOp::MAX;
    std::vector<at::Tensor> tensors = {amax_buf};
    NVTE_SCOPED_GIL_RELEASE({ amax_reduction_group->allreduce(tensors, opts)->wait(); });
  }

  // Compute scaling factor
  NVTE_SCOPED_GIL_RELEASE({ nvte_compute_scale_from_amax(out.data(), quant_config, stream); });

  // Cast to FP8
  out.set_amax(nullptr, DType::kFloat32, out.defaultShape);  // Avoid atomic amax updates
  NVTE_SCOPED_GIL_RELEASE({ nvte_quantize(input.data(), out.data(), quant_config, stream); });

  // Clear scale pointer defensively: amax_buf/scale_buf are caller-owned locals
  // that may be released right after this call, leaving a dangling raw pointer in `out`.
  out.set_scale(nullptr, DType::kFloat32, out.defaultShape);
}

void Float8CurrentScalingQuantizer::quantize(const TensorWrapper& input, TensorWrapper& out,
                                             const std::optional<TensorWrapper>& noop_flag) {
  const auto opts = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  at::Tensor amax_and_scale = at::empty({2}, opts);
  this->quantize_impl(input, out, noop_flag, true, amax_and_scale[0], amax_and_scale[1]);
}

void Float8CurrentScalingQuantizer::quantize_with_amax(
    TensorWrapper& input, TensorWrapper& out, at::Tensor amax,
    const std::optional<TensorWrapper>& noop_flag) {
  const auto opts = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  input.set_amax(nullptr, DType::kFloat32, input.defaultShape);
  this->quantize_impl(input, out, noop_flag, false, std::move(amax), at::empty({1}, opts));
}

Float8BlockQuantizer::Float8BlockQuantizer(const py::handle& quantizer) : Quantizer(quantizer) {
  this->dtype = quantizer.attr("dtype").cast<DType>();
  this->block_scaling_dim = quantizer.attr("block_scaling_dim").cast<int>();
  this->force_pow_2_scales = quantizer.attr("force_pow_2_scales").cast<bool>();
  this->amax_epsilon = quantizer.attr("amax_epsilon").cast<float>();
  NVTE_CHECK(this->block_scaling_dim == 1 || this->block_scaling_dim == 2,
             "Unsupported block scaling dim.");
}

void Float8BlockQuantizer::set_quantization_params(TensorWrapper* tensor) const {}

std::pair<TensorWrapper, py::object> Float8BlockQuantizer::create_tensor(
    const std::vector<size_t>& shape, DType dtype, std::optional<at::Device> device_opt,
    bool pin_memory) const {
  const auto device = resolve_device(device_opt);
  using namespace pybind11::literals;
  std::vector<int64_t> torch_shape;
  for (auto s : shape) {
    torch_shape.emplace_back(static_cast<int64_t>(s));
  }

  TensorWrapper tensor(this->get_scaling_mode());
  at::TensorOptions opts;
  at::TensorOptions scale_opts;
  at::Tensor data_rowwise, data_colwise, scale_inv_rowwise, scale_inv_colwise;
  opts = opts.dtype(torch::kUInt8).device(device).pinned_memory(pin_memory);
  scale_opts = scale_opts.dtype(torch::kFloat32).device(device).pinned_memory(pin_memory);

  if (rowwise_usage) {
    data_rowwise = at::empty(torch_shape, opts);
    auto scale_shape = get_scale_shape(shape, false);
    size_t sinv0 = scale_shape[0];
    size_t sinv1 = scale_shape[1];
    scale_inv_rowwise =
        at::empty({static_cast<int64_t>(sinv0), static_cast<int64_t>(sinv1)}, scale_opts);
    tensor.set_rowwise_data(data_rowwise.data_ptr(), this->dtype, shape);
    tensor.set_rowwise_scale_inv(scale_inv_rowwise.data_ptr(), DType::kFloat32,
                                 std::vector<size_t>{sinv0, sinv1});
  }

  if (columnwise_usage) {
    std::vector<int64_t> torch_columnwise_shape;
    std::vector<size_t> columnwise_shape;
    NVTE_CHECK(torch_shape.size() == shape.size(), "Shape expected to match torch shape. Shape ",
               columnwise_shape, " torch shape: ", torch_columnwise_shape);
    if (torch_shape.size() > 0) {
      torch_columnwise_shape.reserve(torch_shape.size());
      columnwise_shape.reserve(shape.size());
      torch_columnwise_shape.push_back(torch_shape[torch_shape.size() - 1]);
      columnwise_shape.push_back(shape[shape.size() - 1]);
      for (size_t i = 0; i < torch_shape.size() - 1; ++i) {
        torch_columnwise_shape.push_back(torch_shape[i]);
        columnwise_shape.push_back(shape[i]);
      }
    }
    auto scale_shape = get_scale_shape(shape, true);
    size_t sinv0 = scale_shape[0];
    size_t sinv1 = scale_shape[1];
    data_colwise = at::empty(torch_columnwise_shape, opts);
    scale_inv_colwise =
        at::empty({static_cast<int64_t>(sinv0), static_cast<int64_t>(sinv1)}, scale_opts);

    tensor.set_columnwise_data(data_colwise.data_ptr(), this->dtype, columnwise_shape);
    tensor.set_columnwise_scale_inv(scale_inv_colwise.data_ptr(), DType::kFloat32,
                                    std::vector<size_t>{sinv0, sinv1});
  }
  this->set_quantization_params(&tensor);

  py::object ret;
  if (internal) {
    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    kwargs["rowwise_data"] = py::cast(data_rowwise);
    kwargs["columnwise_data"] = py::cast(data_colwise);
    kwargs["rowwise_scale_inv"] = py::cast(scale_inv_rowwise);
    kwargs["columnwise_scale_inv"] = py::cast(scale_inv_colwise);
    kwargs["fp8_dtype"] = py::cast(this->dtype);
    kwargs["quantizer"] = this->quantizer;
    kwargs["is_2D_scaled"] = py::cast(block_scaling_dim == 2);
    kwargs["fake_dtype"] = GetATenDType(dtype);

    py::tuple args(0);
    PyObject* result =
        PyObject_Call(reinterpret_cast<PyObject*>(Float8BlockwiseQTensorStoragePythonClass),
                      args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }

    NVTE_CHECK(result != nullptr, "Failed to create Float8BlockwiseQTensorStorage instance");
    ret = py::reinterpret_steal<py::object>(result);
  } else {
    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    const auto stride_int64 = stride_from_shape(torch_shape);
    kwargs["shape"] = py::cast(torch_shape);
    kwargs["stride"] = py::cast(stride_int64);
    kwargs["dtype"] = py::cast(GetATenDType(dtype));
    kwargs["rowwise_data"] = py::cast(data_rowwise);
    kwargs["columnwise_data"] = py::cast(data_colwise);
    kwargs["rowwise_scale_inv"] = py::cast(scale_inv_rowwise);
    kwargs["columnwise_scale_inv"] = py::cast(scale_inv_colwise);
    kwargs["fp8_dtype"] = py::cast(this->dtype);
    kwargs["quantizer"] = this->quantizer;
    kwargs["is_2D_scaled"] = py::cast(block_scaling_dim == 2);
    kwargs["device"] = py::cast(device);

    py::tuple args(0);
    PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(Float8BlockwiseQTensorPythonClass),
                                     args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }
    NVTE_CHECK(result != nullptr, "Failed to create Float8BlockwiseQTensor instance");
    ret = py::reinterpret_steal<py::object>(result);
  }

  return {std::move(tensor), std::move(ret)};
}

std::pair<GroupedTensorWrapper, py::object> Float8BlockQuantizer::create_grouped_tensor(
    const size_t num_tensors, const std::vector<size_t>& logical_shape, const DType dtype,
    py::object quantizer, const std::optional<at::Tensor>& first_dims,
    const std::optional<at::Tensor>& last_dims,
    const std::optional<at::Tensor>& precomputed_tensor_offsets, const size_t logical_first_dim,
    const size_t logical_last_dim) const {
  using namespace pybind11::literals;

  const auto tensor_offsets =
      resolve_grouped_tensor_offsets(num_tensors, first_dims, last_dims, precomputed_tensor_offsets,
                                     logical_first_dim, logical_last_dim);
  const int64_t total_elements =
      static_cast<int64_t>(logical_first_dim) * static_cast<int64_t>(logical_last_dim);

  const auto uint8_opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  const auto float_opts = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

  std::optional<at::Tensor> rowwise_data;
  std::optional<at::Tensor> columnwise_data;
  std::optional<at::Tensor> rowwise_scale_inv;
  std::optional<at::Tensor> columnwise_scale_inv;
  const std::vector<size_t> logical_shape_vec = {logical_first_dim, logical_last_dim};

  // cuBLAS FP8 block-scaling grouped GEMM consumes each expert's scales from a
  // contiguous per-expert sub-block in the COMPACT (no 128x4 swizzle) layout —
  // VEC128_32F / BLK128x128_32F, unlike MXFP8/NVFP4 which require the swizzle.
  // Per-tensor first dims are multiples of 128, so the per-expert padded sizes
  // sum exactly to `get_scale_shape` of the logical total shape for 1D and
  // 2D-rowwise. The only case where the per-expert sum can exceed the
  // totals-based size is 2D columnwise (per-expert roundup(blocks_y_t, 4)),
  // so reserve a small slack there. Sizing from totals (instead of reading
  // first_dims on host) keeps allocation CUDA-graph-safe: no device->host copy.
  constexpr size_t kBlockLen = 128;
  const size_t blocks_X = ceildiv(logical_last_dim, kBlockLen);

  auto grouped_scale_elems = [&](bool columnwise) -> int64_t {
    const auto sh = get_scale_shape(logical_shape_vec, columnwise);
    int64_t total = static_cast<int64_t>(product(sh));
    if (columnwise && block_scaling_dim == 2 && num_tensors > 1) {
      // sum_t roundup(blocks_y_t, 4) <= roundup(total_blocks_y, 4) + 4*(num_tensors-1).
      total += static_cast<int64_t>(blocks_X * 4 * (num_tensors - 1));
    }
    return total;
  };

  if (rowwise_usage) {
    rowwise_data = at::empty({total_elements}, uint8_opts);
    rowwise_scale_inv = at::empty({grouped_scale_elems(false)}, float_opts);
  }

  if (columnwise_usage) {
    columnwise_data = at::empty({total_elements}, uint8_opts);
    columnwise_scale_inv = at::empty({grouped_scale_elems(true)}, float_opts);
  }

  GroupedTensorWrapper out_cpp(num_tensors, logical_shape, this->get_scaling_mode());
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data->data_ptr(), this->dtype, getTensorShape(*rowwise_data));
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv->data_ptr(), DType::kFloat32,
                                  getTensorShape(*rowwise_scale_inv));
  }
  if (columnwise_usage) {
    out_cpp.set_columnwise_data(columnwise_data->data_ptr(), this->dtype,
                                getTensorShape(*columnwise_data));
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv->data_ptr(), DType::kFloat32,
                                     getTensorShape(*columnwise_scale_inv));
  }
  // FP8 block-scaling grouped GEMM reads compact scales; never swizzle.
  out_cpp.set_with_gemm_swizzled_scales(false);
  if (first_dims.has_value()) {
    out_cpp.set_first_dims(first_dims->data_ptr(), DType::kInt64, getTensorShape(*first_dims));
  }
  if (last_dims.has_value()) {
    out_cpp.set_last_dims(last_dims->data_ptr(), DType::kInt64, getTensorShape(*last_dims));
  }
  if (tensor_offsets.has_value()) {
    out_cpp.set_tensor_offsets(tensor_offsets->data_ptr(), DType::kInt64,
                               getTensorShape(*tensor_offsets));
  }

  py::handle GroupedTensorClass = grouped_tensor_python_class(this->internal);
  py::dict kwargs;
  py::tuple args(0);
  const std::vector<int64_t> grouped_shape = {static_cast<int64_t>(logical_first_dim),
                                              static_cast<int64_t>(logical_last_dim)};
  const std::vector<int64_t> grouped_stride = stride_from_shape(grouped_shape);
  kwargs["shape"] = py::cast(grouped_shape);
  kwargs["stride"] = py::cast(grouped_stride);
  kwargs["dtype"] = py::cast(GetATenDType(dtype));
  kwargs["num_tensors"] = py::cast(num_tensors);
  kwargs["quantizer"] = quantizer;
  kwargs["data"] = maybe_tensor_to_py(rowwise_data);
  kwargs["columnwise_data"] = maybe_tensor_to_py(columnwise_data);
  kwargs["scale_inv"] = maybe_tensor_to_py(rowwise_scale_inv);
  kwargs["columnwise_scale_inv"] = maybe_tensor_to_py(columnwise_scale_inv);
  kwargs["amax"] = py::none();
  kwargs["columnwise_amax"] = py::none();
  kwargs["scale"] = py::none();
  kwargs["first_dims"] = first_dims.has_value() ? py::cast(*first_dims) : py::none();
  kwargs["last_dims"] = last_dims.has_value() ? py::cast(*last_dims) : py::none();
  kwargs["tensor_offsets"] = tensor_offsets.has_value() ? py::cast(*tensor_offsets) : py::none();
  kwargs["with_gemm_swizzled_scales"] = py::cast(false);
  PyObject* result = PyObject_Call(GroupedTensorClass.ptr(), args.ptr(), kwargs.ptr());
  if (result == nullptr) {
    PyErr_Print();
  }
  NVTE_CHECK(result != nullptr, "Failed to create GroupedTensor instance");
  py::object out_py = py::reinterpret_steal<py::object>(result);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<TensorWrapper, py::object> Float8BlockQuantizer::convert_and_update_tensor(
    py::object tensor) const {
  const DType dtype = tensor.attr("_fp8_dtype").cast<DType>();
  bool is_2D_scaled = tensor.attr("_is_2D_scaled").cast<bool>();
  const bool with_gemm_swizzled_scales = true;

  // Extract buffers from Python tensor
  auto get_tensor = [&tensor](const char* name) -> std::optional<at::Tensor> {
    auto attr_py = tensor.attr(name);
    if (attr_py.is_none()) {
      return std::nullopt;
    }
    return attr_py.cast<at::Tensor>();
  };
  auto rowwise_data = get_tensor("_rowwise_data");
  auto rowwise_scale_inv = get_tensor("_rowwise_scale_inv");
  auto columnwise_data = get_tensor("_columnwise_data");
  auto columnwise_scale_inv = get_tensor("_columnwise_scale_inv");
  NVTE_CHECK(rowwise_data || columnwise_data, "FP8BlockwiseTensor has no data.");

  // Tensor options and dimensions
  at::TensorOptions opts;
  at::TensorOptions scale_opts;
  opts = opts.dtype(torch::kUInt8).device(torch::kCUDA);
  scale_opts = scale_opts.dtype(torch::kFloat32).device(torch::kCUDA);

  auto get_columnwise_shape = [&columnwise_data]() -> std::vector<size_t> {
    if (!columnwise_data) {
      return std::vector<size_t>();
    }
    std::vector<size_t> shape = getTensorShape(*columnwise_data);
    std::vector<size_t> shape_transposed(shape.size());
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
      shape_transposed[i] = shape[i + 1];
    }
    if (shape.size() > 0) {
      shape_transposed[shape.size() - 1] = shape[0];
    }
    return shape_transposed;
  };
  std::vector<size_t> shape;
  if (rowwise_data) {
    shape = getTensorShape(*rowwise_data);
    if (columnwise_data) {
      auto expected_shape = get_columnwise_shape();
      NVTE_CHECK(shape == expected_shape, "BlockwiseFP8 row-wise data (shape=", shape,
                 ") and column-wise data (shape=", expected_shape, ") do not match");
    }
  } else {
    shape = get_columnwise_shape();
  }
  std::vector<int64_t> torch_shape;
  for (auto s : shape) {
    torch_shape.emplace_back(static_cast<int64_t>(s));
  }

  // Coerce row-wise data
  if (rowwise_usage) {
    if (!rowwise_data) {
      rowwise_data = at::empty(torch_shape, opts);
      tensor.attr("_rowwise_data") = *rowwise_data;
    }
    if (!rowwise_scale_inv) {
      auto scale_shape = get_scale_shape(shape, false);
      size_t sinv0 = scale_shape[0];
      size_t sinv1 = scale_shape[1];
      rowwise_scale_inv =
          at::empty({static_cast<int64_t>(sinv0), static_cast<int64_t>(sinv1)}, scale_opts);
      tensor.attr("_rowwise_scale_inv") = *rowwise_scale_inv;
    }
  } else {  // rowwise_usage == false
    if (rowwise_data) {
      rowwise_data.reset();
      tensor.attr("_rowwise_data") = py::none();
    }
    if (rowwise_scale_inv) {
      rowwise_scale_inv.reset();
      tensor.attr("_rowwise_scale_inv") = py::none();
    }
  }

  // Coerce column-wise data
  if (columnwise_usage) {
    std::vector<size_t> columnwise_shape;
    std::vector<int64_t> torch_columnwise_shape;
    if (torch_shape.size() > 0) {
      torch_columnwise_shape.reserve(torch_shape.size());
      columnwise_shape.reserve(shape.size());
      torch_columnwise_shape.push_back(torch_shape[torch_shape.size() - 1]);
      columnwise_shape.push_back(shape[shape.size() - 1]);
      for (size_t i = 0; i < torch_shape.size() - 1; ++i) {
        torch_columnwise_shape.push_back(torch_shape[i]);
        columnwise_shape.push_back(shape[i]);
      }
    }
    if (!columnwise_data) {
      columnwise_data = at::empty(torch_columnwise_shape, opts);
      tensor.attr("_columnwise_data") = *columnwise_data;
    }
    if (!columnwise_scale_inv) {
      auto scale_shape = get_scale_shape(shape, true);
      size_t sinv0 = scale_shape[0];
      size_t sinv1 = scale_shape[1];
      columnwise_scale_inv =
          at::empty({static_cast<int64_t>(sinv0), static_cast<int64_t>(sinv1)}, scale_opts);
      tensor.attr("_columnwise_scale_inv") = *columnwise_scale_inv;
    }
  } else {  // columnwise_usage == false
    if (columnwise_data) {
      columnwise_data.reset();
      tensor.attr("_columnwise_data") = py::none();
    }
    if (columnwise_scale_inv) {
      columnwise_scale_inv.reset();
      tensor.attr("_columnwise_scale_inv") = py::none();
    }
  }

  auto ret = TensorWrapper(is_2D_scaled ? NVTE_BLOCK_SCALING_2D : NVTE_BLOCK_SCALING_1D);

  if (rowwise_usage) {
    const at::Tensor& data_rowwise = tensor.attr("_rowwise_data").cast<at::Tensor>();
    const at::Tensor& scale_inv_rowwise = tensor.attr("_rowwise_scale_inv").cast<at::Tensor>();
    void* scale_inv_rowwise_dptr = scale_inv_rowwise.data_ptr();
    const auto& rowwise_shape = getTensorShape(data_rowwise);
    ret.set_rowwise_data(data_rowwise.data_ptr(), dtype, rowwise_shape);
    const auto scale_inv_rowwise_shape = getTensorShape(scale_inv_rowwise);
    ret.set_rowwise_scale_inv(scale_inv_rowwise_dptr, DType::kFloat32, scale_inv_rowwise_shape);
  }
  if (columnwise_usage) {
    const at::Tensor& data_colwise = tensor.attr("_columnwise_data").cast<at::Tensor>();
    const at::Tensor& scale_inv_colwise = tensor.attr("_columnwise_scale_inv").cast<at::Tensor>();
    void* scale_inv_colwise_dptr = scale_inv_colwise.data_ptr();
    const auto& shape = getTensorShape(data_colwise);
    ret.set_columnwise_data(data_colwise.data_ptr(), dtype, shape);
    const auto scale_inv_colwise_shape = getTensorShape(scale_inv_colwise);
    ret.set_columnwise_scale_inv(scale_inv_colwise_dptr, DType::kFloat32, scale_inv_colwise_shape);
  }
  ret.set_with_gemm_swizzled_scales(with_gemm_swizzled_scales);
  set_quantization_params(&ret);
  return {std::move(ret), std::move(tensor)};
}

void Float8BlockQuantizer::quantize(const TensorWrapper& input, TensorWrapper& out,
                                    const std::optional<TensorWrapper>& noop_flag) {
  if (input.numel() == 0) {
    return;
  }
  QuantizationConfigWrapper quant_config;
  if (noop_flag) {
    quant_config.set_noop_tensor(noop_flag->data());
  }
  quant_config.set_force_pow_2_scales(force_pow_2_scales);
  quant_config.set_amax_epsilon(amax_epsilon);
  NVTE_SCOPED_GIL_RELEASE(
      { nvte_quantize(input.data(), out.data(), quant_config, at::cuda::getCurrentCUDAStream()); });
}

std::vector<size_t> Float8BlockQuantizer::get_scale_shape(const std::vector<size_t>& shape,
                                                          bool columnwise) const {
  size_t numel = 1;
  for (auto s : shape) {
    numel *= s;
  }

  size_t k_dim = shape.size() == 0 ? 1u : shape.back();
  size_t m_dim = numel / k_dim;
  constexpr size_t kBlockLen = 128;

  std::vector<size_t> scale_shape;

  bool rowwise_usage = !columnwise;

  if (rowwise_usage) {
    // rowwise scaling factor shape
    size_t sinv0 = 0;
    size_t sinv1 = 0;
    if (block_scaling_dim == 2) {
      sinv0 = ceildiv(m_dim, kBlockLen);
      sinv1 = roundup(ceildiv(k_dim, kBlockLen), 4);
    } else if (block_scaling_dim == 1) {
      // default rowwise scaling factor shape already transpose the scaling factor so it's GEMM_READY
      sinv0 = ceildiv(k_dim, kBlockLen);
      sinv1 = roundup(m_dim, 4);
    } else {
      NVTE_ERROR(
          "Unsupported block_scaling_dim in create_tensor rowwise."
          "Expected 1 or 2. Got ",
          block_scaling_dim);
    }
    scale_shape = {sinv0, sinv1};
  } else {
    // columnwise scaling factor shape (compact)
    size_t sinv0 = 0;
    size_t sinv1 = 0;
    if (block_scaling_dim == 2) {
      sinv0 = ceildiv(k_dim, kBlockLen);
      sinv1 = roundup(ceildiv(m_dim, kBlockLen), 4);
    } else if (block_scaling_dim == 1) {
      sinv0 = ceildiv(m_dim, kBlockLen);
      sinv1 = roundup(k_dim, 4);
    } else {
      NVTE_ERROR(
          "Unsupported block_scaling_dim in create_tensor columnwise."
          "Expected 1 or 2. Got ",
          block_scaling_dim);
    }
    scale_shape = {sinv0, sinv1};
  }
  return scale_shape;
}

MXFP8Quantizer::MXFP8Quantizer(const py::handle& quantizer) : Quantizer(quantizer) {
  this->dtype = quantizer.attr("dtype").cast<DType>();
  this->with_2d_quantization = quantizer.attr("with_2d_quantization").cast<bool>();
}

void MXFP8Quantizer::set_quantization_params(TensorWrapper* tensor) const {}

std::pair<TensorWrapper, py::object> MXFP8Quantizer::create_tensor(
    const std::vector<size_t>& shape, DType dtype, std::optional<at::Device> device_opt,
    bool pin_memory) const {
  const auto device = resolve_device(device_opt);
  using namespace pybind11::literals;

  // Scaling factor format
  const bool with_gemm_swizzled_scales = this->optimize_for_gemm;

  // Tensor dimensions
  const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
  const auto [flat_first_dim, flat_last_dim] = get_2d_dims(shape);
  const auto rowwise_scale_inv_shape = get_scale_shape(shape, false);
  const auto columnwise_scale_inv_shape = get_scale_shape(shape, true);

  // Allocate tensors
  at::Tensor rowwise_data_tensor, rowwise_scale_inv_tensor;
  at::Tensor columnwise_data_tensor, columnwise_scale_inv_tensor;
  const auto uint8_tensor_opts =
      at::TensorOptions().dtype(torch::kUInt8).device(device).pinned_memory(pin_memory);
  if (rowwise_usage) {
    const std::vector<int64_t> scale_inv_shape_int64(rowwise_scale_inv_shape.begin(),
                                                     rowwise_scale_inv_shape.end());
    rowwise_data_tensor = at::empty(shape_int64, uint8_tensor_opts);
    rowwise_scale_inv_tensor = at::empty(scale_inv_shape_int64, uint8_tensor_opts);
  }
  if (columnwise_usage) {
    const std::vector<int64_t> scale_inv_shape_int64(columnwise_scale_inv_shape.begin(),
                                                     columnwise_scale_inv_shape.end());
    columnwise_data_tensor = at::empty(shape_int64, uint8_tensor_opts);
    columnwise_scale_inv_tensor = at::empty(scale_inv_shape_int64, uint8_tensor_opts);
  }

  // Convert tensors to Python
  auto py_cast = [](at::Tensor& tensor, bool need_cast) -> py::object {
    return need_cast ? py::cast(tensor) : py::none();
  };
  auto rowwise_data_py = py_cast(rowwise_data_tensor, rowwise_usage);
  auto rowwise_scale_inv_py = py_cast(rowwise_scale_inv_tensor, rowwise_usage);
  auto columnwise_data_py = py_cast(columnwise_data_tensor, columnwise_usage);
  auto columnwise_scale_inv_py = py_cast(columnwise_scale_inv_tensor, columnwise_usage);

  // Construct Python MXFP8 tensor
  py::object out_py;
  if (internal) {
    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    py::tuple args(0);
    kwargs["rowwise_data"] = rowwise_data_py;
    kwargs["columnwise_data"] = columnwise_data_py;
    kwargs["rowwise_scale_inv"] = rowwise_scale_inv_py;
    kwargs["columnwise_scale_inv"] = columnwise_scale_inv_py;
    kwargs["fp8_dtype"] = py::cast(this->dtype);
    kwargs["quantizer"] = this->quantizer;
    kwargs["with_gemm_swizzled_scales"] = py::cast(with_gemm_swizzled_scales);
    kwargs["fake_dtype"] = GetATenDType(dtype);

    PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(MXFP8TensorStoragePythonClass),
                                     args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }

    NVTE_CHECK(result != nullptr, "Failed to create MXFP8TensorStorage instance");
    out_py = py::reinterpret_steal<py::object>(result);
  } else {
    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    const auto stride_int64 = stride_from_shape(shape_int64);
    kwargs["shape"] = py::cast(shape_int64);
    kwargs["stride"] = py::cast(stride_int64);
    kwargs["dtype"] = py::cast(GetATenDType(dtype));
    kwargs["rowwise_data"] = rowwise_data_py;
    kwargs["columnwise_data"] = columnwise_data_py;
    kwargs["rowwise_scale_inv"] = rowwise_scale_inv_py;
    kwargs["columnwise_scale_inv"] = columnwise_scale_inv_py;
    kwargs["fp8_dtype"] = py::cast(this->dtype);
    kwargs["quantizer"] = this->quantizer;
    kwargs["with_gemm_swizzled_scales"] = py::cast(with_gemm_swizzled_scales);
    kwargs["device"] = py::cast(device);

    py::tuple args(0);
    PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(MXFP8TensorPythonClass),
                                     args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }

    NVTE_CHECK(result != nullptr, "Failed to create MXFP8Tensor instance");
    out_py = py::reinterpret_steal<py::object>(result);
  }

  // Construct C++ MXFP8 tensor
  TensorWrapper out_cpp(NVTE_MXFP8_1D_SCALING);
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data_tensor.data_ptr(), this->dtype, shape);
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv_tensor.data_ptr(), DType::kFloat8E8M0,
                                  rowwise_scale_inv_shape);
  }
  if (columnwise_usage) {
    out_cpp.set_columnwise_data(columnwise_data_tensor.data_ptr(), this->dtype, shape);
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv_tensor.data_ptr(), DType::kFloat8E8M0,
                                     columnwise_scale_inv_shape);
  }
  out_cpp.set_with_gemm_swizzled_scales(with_gemm_swizzled_scales);
  this->set_quantization_params(&out_cpp);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<GroupedTensorWrapper, py::object> MXFP8Quantizer::create_grouped_tensor(
    const size_t num_tensors, const std::vector<size_t>& logical_shape, const DType dtype,
    py::object quantizer, const std::optional<at::Tensor>& first_dims,
    const std::optional<at::Tensor>& last_dims,
    const std::optional<at::Tensor>& precomputed_tensor_offsets, const size_t logical_first_dim,
    const size_t logical_last_dim) const {
  using namespace pybind11::literals;

  const auto tensor_offsets =
      resolve_grouped_tensor_offsets(num_tensors, first_dims, last_dims, precomputed_tensor_offsets,
                                     logical_first_dim, logical_last_dim);
  const int64_t total_elements =
      static_cast<int64_t>(logical_first_dim) * static_cast<int64_t>(logical_last_dim);

  const auto uint8_opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);

  std::optional<at::Tensor> rowwise_data;
  std::optional<at::Tensor> columnwise_data;
  std::optional<at::Tensor> rowwise_scale_inv;
  std::optional<at::Tensor> columnwise_scale_inv;
  const std::vector<size_t> logical_shape_vec = {logical_first_dim, logical_last_dim};

  // For VARYING_BOTH_DIMS each tensor in the group must have its first and last
  // dim be a multiple of 128 (grouped-kernel tile alignment). MXFP8 stores one
  // E8M0 scale per MXFP8_BLOCK_SIZE (32) elements, so the 128-alignment
  // guarantees the per-group scale counts tile evenly and the total scale count
  // is simply scale_inv_numel = data_numel / MXFP8_BLOCK_SIZE (i.e. / 32).
  const bool is_varying_both = first_dims.has_value() && last_dims.has_value();

  if (rowwise_usage) {
    rowwise_data = at::empty({total_elements}, uint8_opts);
    int64_t total_scale_elements;
    if (is_varying_both) {
      total_scale_elements = total_elements / static_cast<int64_t>(MXFP8_BLOCK_SIZE);
    } else {
      const auto scale_shape = get_scale_shape(logical_shape_vec, false);
      total_scale_elements = static_cast<int64_t>(product(scale_shape));
    }
    rowwise_scale_inv = at::empty({total_scale_elements}, uint8_opts);
  }

  if (columnwise_usage) {
    columnwise_data = at::empty({total_elements}, uint8_opts);
    int64_t total_scale_elements;
    if (is_varying_both) {
      total_scale_elements = total_elements / static_cast<int64_t>(MXFP8_BLOCK_SIZE);
    } else {
      const auto scale_shape = get_scale_shape(logical_shape_vec, true);
      total_scale_elements = static_cast<int64_t>(product(scale_shape));
    }
    columnwise_scale_inv = at::empty({total_scale_elements}, uint8_opts);
  }

  GroupedTensorWrapper out_cpp(num_tensors, logical_shape, this->get_scaling_mode());
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data->data_ptr(), this->dtype, getTensorShape(*rowwise_data));
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv->data_ptr(), DType::kFloat8E8M0,
                                  getTensorShape(*rowwise_scale_inv));
  }
  if (columnwise_usage) {
    out_cpp.set_columnwise_data(columnwise_data->data_ptr(), this->dtype,
                                getTensorShape(*columnwise_data));
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv->data_ptr(), DType::kFloat8E8M0,
                                     getTensorShape(*columnwise_scale_inv));
  }
  if (first_dims.has_value()) {
    out_cpp.set_first_dims(first_dims->data_ptr(), DType::kInt64, getTensorShape(*first_dims));
  }
  if (last_dims.has_value()) {
    out_cpp.set_last_dims(last_dims->data_ptr(), DType::kInt64, getTensorShape(*last_dims));
  }
  if (tensor_offsets.has_value()) {
    out_cpp.set_tensor_offsets(tensor_offsets->data_ptr(), DType::kInt64,
                               getTensorShape(*tensor_offsets));
  }

  out_cpp.set_with_gemm_swizzled_scales(this->optimize_for_gemm);

  py::handle GroupedTensorClass = grouped_tensor_python_class(this->internal);
  py::dict kwargs;
  py::tuple args(0);
  const std::vector<int64_t> grouped_shape = {static_cast<int64_t>(logical_first_dim),
                                              static_cast<int64_t>(logical_last_dim)};
  const std::vector<int64_t> grouped_stride = stride_from_shape(grouped_shape);
  kwargs["shape"] = py::cast(grouped_shape);
  kwargs["stride"] = py::cast(grouped_stride);
  kwargs["dtype"] = py::cast(GetATenDType(dtype));
  kwargs["num_tensors"] = py::cast(num_tensors);
  kwargs["quantizer"] = quantizer;
  kwargs["data"] = maybe_tensor_to_py(rowwise_data);
  kwargs["columnwise_data"] = maybe_tensor_to_py(columnwise_data);
  kwargs["scale_inv"] = maybe_tensor_to_py(rowwise_scale_inv);
  kwargs["columnwise_scale_inv"] = maybe_tensor_to_py(columnwise_scale_inv);
  kwargs["amax"] = py::none();
  kwargs["columnwise_amax"] = py::none();
  kwargs["scale"] = py::none();
  kwargs["first_dims"] = first_dims.has_value() ? py::cast(*first_dims) : py::none();
  kwargs["last_dims"] = last_dims.has_value() ? py::cast(*last_dims) : py::none();
  kwargs["tensor_offsets"] = tensor_offsets.has_value() ? py::cast(*tensor_offsets) : py::none();
  kwargs["with_gemm_swizzled_scales"] = this->optimize_for_gemm;
  kwargs["scale_inv_dtype"] = py::cast(DType::kFloat8E8M0);
  PyObject* result = PyObject_Call(GroupedTensorClass.ptr(), args.ptr(), kwargs.ptr());
  if (result == nullptr) {
    PyErr_Print();
  }
  NVTE_CHECK(result != nullptr, "Failed to create GroupedTensor instance");
  py::object out_py = py::reinterpret_steal<py::object>(result);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<TensorWrapper, py::object> MXFP8Quantizer::convert_and_update_tensor(
    py::object tensor) const {
  NVTE_CHECK(detail::IsMXFP8Tensor(tensor.ptr()), "MXFP8Quantizer must output to MXFP8Tensor.");

  // Scaling factor format
  const bool with_gemm_swizzled_scales = this->optimize_for_gemm;

  // Extract buffers from Python tensor
  auto get_tensor = [&tensor](const char* name) -> std::optional<at::Tensor> {
    auto attr_py = tensor.attr(name);
    if (attr_py.is_none()) {
      return std::nullopt;
    }
    return attr_py.cast<at::Tensor>();
  };
  auto rowwise_data = get_tensor("_rowwise_data");
  auto rowwise_scale_inv = get_tensor("_rowwise_scale_inv");
  auto columnwise_data = get_tensor("_columnwise_data");
  auto columnwise_scale_inv = get_tensor("_columnwise_scale_inv");
  NVTE_CHECK(rowwise_data || columnwise_data, "MXFP8Tensor has no data.");

  // Tensor dimensions
  std::vector<size_t> shape;
  if (columnwise_data) {
    shape = getTensorShape(*columnwise_data);
    if (rowwise_data) {
      auto expected_shape = getTensorShape(*rowwise_data);
      NVTE_CHECK(shape == expected_shape, "MXFP8 row-wise data (shape=", expected_shape,
                 ") and column-wise data (shape=", shape, ") do not match");
    }
  } else {  // Already checked columnwise_data_tensor == true
    shape = getTensorShape(*rowwise_data);
  }

  // Coerce row-wise data
  if (rowwise_usage) {
    if (!rowwise_data) {
      const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
      const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
      rowwise_data = at::empty(shape_int64, opts);
      tensor.attr("_rowwise_data") = *rowwise_data;
    }
    if (!rowwise_scale_inv) {
      const auto scale_inv_shape = get_scale_shape(shape, false);
      const std::vector<int64_t> scale_inv_shape_int64(scale_inv_shape.begin(),
                                                       scale_inv_shape.end());
      const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
      rowwise_scale_inv = at::empty(scale_inv_shape_int64, opts);
      tensor.attr("_rowwise_scale_inv") = *rowwise_scale_inv;
    }
  } else {  // rowwise_usage == false
    if (rowwise_data) {
      rowwise_data.reset();
      tensor.attr("_rowwise_data") = py::none();
    }
    if (rowwise_scale_inv) {
      rowwise_scale_inv.reset();
      tensor.attr("_rowwise_scale_inv") = py::none();
    }
  }

  // Coerce column-wise data
  if (columnwise_usage) {
    if (!columnwise_data) {
      const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
      const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
      columnwise_data = at::empty(shape_int64, opts);
      tensor.attr("_columnwise_data") = *columnwise_data;
    }
    if (!columnwise_scale_inv) {
      const auto scale_inv_shape = get_scale_shape(shape, true);
      const std::vector<int64_t> scale_inv_shape_int64(scale_inv_shape.begin(),
                                                       scale_inv_shape.end());
      const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
      columnwise_scale_inv = at::empty(scale_inv_shape_int64, opts);
      tensor.attr("_columnwise_scale_inv") = *columnwise_scale_inv;
    }
  } else {  // columnwise_usage == false
    if (columnwise_data) {
      columnwise_data.reset();
      tensor.attr("_columnwise_data") = py::none();
    }
    if (columnwise_scale_inv) {
      columnwise_scale_inv.reset();
      tensor.attr("_columnwise_scale_inv") = py::none();
    }
  }

  // Coerce other attrs
  tensor.attr("_fp8_dtype") = py::cast(dtype);
  tensor.attr("_with_gemm_swizzled_scales") = with_gemm_swizzled_scales;

  // Construct C++ MXFP8 tensor
  TensorWrapper out_cpp(NVTE_MXFP8_1D_SCALING);
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data->data_ptr(), dtype, shape);
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv->data_ptr(), DType::kFloat8E8M0,
                                  getTensorShape(*rowwise_scale_inv));
  }
  if (columnwise_usage) {
    out_cpp.set_columnwise_data(columnwise_data->data_ptr(), dtype, shape);
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv->data_ptr(), DType::kFloat8E8M0,
                                     getTensorShape(*columnwise_scale_inv));
  }
  out_cpp.set_with_gemm_swizzled_scales(with_gemm_swizzled_scales);
  this->set_quantization_params(&out_cpp);

  return {std::move(out_cpp), std::move(tensor)};
}

void MXFP8Quantizer::quantize(const TensorWrapper& input, TensorWrapper& out,
                              const std::optional<TensorWrapper>& noop_flag) {
  if (input.numel() == 0) {
    return;
  }
  QuantizationConfigWrapper quant_config;
  if (noop_flag) {
    quant_config.set_noop_tensor(noop_flag->data());
  }
  if (this->with_2d_quantization) {
    quant_config.set_mxfp8_2d_quantization(true);
  }
  NVTE_SCOPED_GIL_RELEASE(
      { nvte_quantize(input.data(), out.data(), quant_config, at::cuda::getCurrentCUDAStream()); });
}

std::vector<size_t> MXFP8Quantizer::get_scale_shape(const std::vector<size_t>& shape,
                                                    bool columnwise) const {
  size_t numel = 1;
  for (auto s : shape) {
    numel *= s;
  }

  auto last_dim = shape.back();

  std::vector<size_t> scale_shape;

  bool rowwise_usage = !columnwise;

  if (rowwise_usage) {
    // rowwise scaling factor shape
    size_t sinv0 = roundup(numel / last_dim, 128);
    size_t sinv1 = roundup(ceildiv(last_dim, MXFP8_BLOCK_SIZE), 4);
    scale_shape = {sinv0, sinv1};
  } else {
    // columnwise scaling factor shape
    size_t sinv0 = roundup(ceildiv(numel / last_dim, MXFP8_BLOCK_SIZE), 4);
    size_t sinv1 = roundup(last_dim, 128);
    scale_shape = {sinv0, sinv1};
  }
  return scale_shape;
}

NVFP4Quantizer::NVFP4Quantizer(const py::handle& quantizer) : Quantizer(quantizer) {
  this->dtype = quantizer.attr("dtype").cast<DType>();
  this->with_rht = quantizer.attr("with_rht").cast<bool>();
  this->with_post_rht_amax = quantizer.attr("with_post_rht_amax").cast<bool>();
  this->with_2d_quantization = quantizer.attr("with_2d_quantization").cast<bool>();
  this->stochastic_rounding = quantizer.attr("stochastic_rounding").cast<bool>();
  const bool nvfp4_use_4over6 = quantizer.attr("nvfp4_use_4over6").cast<bool>();
  this->nvfp4_e4m3_max = quantizer.attr("nvfp4_e4m3_max").cast<int>();
  const auto nvfp4_4over6_err_mode = quantizer.attr("nvfp4_4over6_err_mode").cast<std::string>();
  if (!nvfp4_use_4over6) {
    this->nvfp4_4over6_mode = kNVTENVFP44Over6Disabled;
  } else if (nvfp4_4over6_err_mode == "MAE") {
    this->nvfp4_4over6_mode = kNVTENVFP44Over6MinMAE;
  } else if (nvfp4_4over6_err_mode == "MSE") {
    this->nvfp4_4over6_mode = kNVTENVFP44Over6MinMSE;
  } else {
    NVTE_ERROR("Unsupported NVFP4 4over6 error mode: ", nvfp4_4over6_err_mode);
  }
  this->row_scaled_nvfp4 = quantizer.attr("row_scaled_nvfp4").cast<bool>();
  this->scale_dtype = quantizer.attr("scale_dtype").cast<DType>();
  NVTE_CHECK(this->scale_dtype == DType::kFloat8E4M3 || this->scale_dtype == DType::kFloat8UE5M3,
             "Unsupported NVFP4 scale dtype: ", static_cast<int>(this->scale_dtype));
  this->disable_second_level_scale = quantizer.attr("disable_second_level_scale").cast<bool>();

  // Get amax reduction group if needed for NVFP4 AG
  const bool with_amax_reduction = quantizer.attr("with_amax_reduction").cast<bool>();
  c10::intrusive_ptr<dist_group_type> amax_reduction_group;
  if (with_amax_reduction) {
    auto group = quantizer.attr("_canonicalized_amax_reduction_group")();
    NVTE_CHECK(!group.is_none(), "NVFP4Quantizer could not canonicalize amax reduction group");
    amax_reduction_group = group.cast<c10::intrusive_ptr<dist_group_type>>();
  }
  this->with_amax_reduction = with_amax_reduction;
  this->amax_reduction_group = amax_reduction_group;

  this->rht_matrix_random_sign_mask_t = quantizer.attr("rht_matrix_random_sign_mask_t").cast<int>();
  this->rht_matrix = quantizer.attr("rht_matrix").cast<at::Tensor>();
}

void NVFP4Quantizer::set_quantization_params(TensorWrapper* tensor) const {
  // set dtype for rowwise and columnwise data in tensor wrapper
  auto rowwise_data = tensor->get_rowwise_data();
  rowwise_data.dtype = static_cast<NVTEDType>(this->dtype);

  auto columnwise_data = tensor->get_columnwise_data();
  columnwise_data.dtype = static_cast<NVTEDType>(this->dtype);

  tensor->set_rowwise_data(rowwise_data.data_ptr, static_cast<DType>(rowwise_data.dtype),
                           rowwise_data.shape);
  tensor->set_columnwise_data(columnwise_data.data_ptr, static_cast<DType>(columnwise_data.dtype),
                              columnwise_data.shape);
}

NVFP4Quantizer::ShapeAlignment NVFP4Quantizer::rht_cast_fusion_alignment(
    int sm_arch, std::optional<bool> disable_rht_cast_fusion, bool for_grouped_kernel) {
  const bool disabled =
      disable_rht_cast_fusion.has_value()
          ? *disable_rht_cast_fusion
          : transformer_engine::getenv<bool>("NVTE_NVFP4_DISABLE_RHT_CAST_FUSION");
  const bool supported_arch = (sm_arch >= 100 && sm_arch <= 110) ||
                              (!for_grouped_kernel && (sm_arch == 120 || sm_arch == 121));
  if (disabled || !supported_arch) {
    return std::nullopt;
  }
  return std::pair<size_t, size_t>{for_grouped_kernel ? 128 : 64, 128};
}

NVFP4Quantizer::ShapeAlignment NVFP4Quantizer::get_2d_swizzle_fusion_alignment(int sm_arch) {
  if (sm_arch < 100 || sm_arch > 110) {
    return std::nullopt;
  }
  return std::pair<size_t, size_t>{128, 128};
}

bool NVFP4Quantizer::meets_alignment(const std::vector<size_t>& shape,
                                     const ShapeAlignment& alignment) {
  if (!alignment) {
    return false;
  }
  const auto [rows, cols] = get_2d_dims(shape);
  return rows % alignment->first == 0 && cols % alignment->second == 0;
}

NVFP4Quantizer::ShapeAlignment NVFP4Quantizer::gemm_swizzled_scales_alignment(
    bool optimize_for_gemm, bool with_rht, bool with_2d_quantization, bool row_scaled_nvfp4,
    bool nvfp4_use_4over6, int sm_arch, std::optional<bool> disable_rht_cast_fusion) {
  if (!optimize_for_gemm || row_scaled_nvfp4) {
    return std::nullopt;
  }
  if (with_rht) {
    // The SM12x no-TMEM RHT path reuses the compact-scale 1D TMA quantizer.
    if (sm_arch == 120 || sm_arch == 121) {
      return std::nullopt;
    }
    return rht_cast_fusion_alignment(sm_arch, disable_rht_cast_fusion);
  }
  if (with_2d_quantization && !row_scaled_nvfp4 && !nvfp4_use_4over6) {
    return get_2d_swizzle_fusion_alignment(sm_arch);
  }
  return std::nullopt;
}

bool NVFP4Quantizer::is_eligible_for_rht_cast_fusion(const std::vector<size_t>& shape,
                                                     bool for_grouped_kernel) {
  return meets_alignment(shape, rht_cast_fusion_alignment(transformer_engine::cuda::sm_arch(),
                                                          std::nullopt, for_grouped_kernel));
}

bool NVFP4Quantizer::is_eligible_for_2d_swizzle_fusion(const std::vector<size_t>& shape) {
  return meets_alignment(shape,
                         get_2d_swizzle_fusion_alignment(transformer_engine::cuda::sm_arch()));
}

bool NVFP4Quantizer::emits_gemm_swizzled_scales(const std::vector<size_t>& shape) const {
  return meets_alignment(shape, gemm_swizzled_scales_alignment(
                                    optimize_for_gemm, with_rht, with_2d_quantization,
                                    row_scaled_nvfp4, nvfp4_4over6_mode != kNVTENVFP44Over6Disabled,
                                    transformer_engine::cuda::sm_arch(), std::nullopt));
}

std::pair<TensorWrapper, py::object> NVFP4Quantizer::create_tensor(
    const std::vector<size_t>& shape, DType dtype, std::optional<at::Device> device_opt,
    bool pin_memory) const {
  const auto device = resolve_device(device_opt);
  using namespace pybind11::literals;

  // Tensor dimensions
  const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
  const auto [flat_first_dim, flat_last_dim] = get_2d_dims(shape);

  const bool row_scaled_nvfp4 = this->row_scaled_nvfp4;
  const bool disable_second_level_scale = this->disable_second_level_scale;
  const bool nvfp4_use_4over6 = this->nvfp4_4over6_mode != kNVTENVFP44Over6Disabled;
  NVTE_CHECK(flat_last_dim % 2 == 0,
             "NVFP4 requires the last tensor dimension to be divisible by 2,"
             " got tensor with shape ",
             shape, " (flat_first_dim=", flat_first_dim, ", flat_last_dim=", flat_last_dim, ")");
  if (this->with_rht) {
    NVTE_CHECK(flat_first_dim % 16 == 0,
               "NVFP4 with random Hadamard transform requires the"
               " product of all dimensions except the last to be divisible by 16,"
               " got tensor with shape ",
               shape, " (flat_first_dim=", flat_first_dim, ")");
  }
  const auto rowwise_scale_inv_shape = get_scale_shape(shape, false);
  const auto columnwise_scale_inv_shape = get_scale_shape(shape, true);

  // Allocate tensors
  at::Tensor rowwise_data_tensor, rowwise_scale_inv_tensor, amax_rowwise;
  at::Tensor columnwise_data_tensor, columnwise_scale_inv_tensor, amax_columnwise;
  const auto bit8_tensor_opts =
      at::TensorOptions().dtype(torch::kUInt8).device(device).pinned_memory(pin_memory);
  const auto bit32_tensor_opts =
      at::TensorOptions().dtype(torch::kFloat32).device(device).pinned_memory(pin_memory);
  if (rowwise_usage) {
    const std::vector<int64_t> scale_inv_shape_int64(rowwise_scale_inv_shape.begin(),
                                                     rowwise_scale_inv_shape.end());
    rowwise_data_tensor = at::empty(convert_shape_for_fp4(shape_int64), bit8_tensor_opts);
    rowwise_scale_inv_tensor = at::empty(scale_inv_shape_int64, bit8_tensor_opts);
    const int64_t amax_rows = row_scaled_nvfp4 ? static_cast<int64_t>(flat_first_dim) : 1;
    // hadamard amax kernel will zero out pointer with ZeroAmaxKernel
    // nvte_compute_amax_with_config will zero out the pointer if needed
    if (!disable_second_level_scale) {
      amax_rowwise = at::empty({amax_rows}, bit32_tensor_opts);
    }
  }
  if (columnwise_usage) {
    const std::vector<int64_t> scale_inv_shape_int64(columnwise_scale_inv_shape.begin(),
                                                     columnwise_scale_inv_shape.end());
    // enforce 2D shape to avoid [S, B, H] shape and B and be 1
    // and the transposed shape is [H, S, B], so divide last dim by 2 gives zero
    std::vector<int64_t> shape_int64_2d = {static_cast<int64_t>(flat_first_dim),
                                           static_cast<int64_t>(flat_last_dim)};
    const auto transpose_shape_int64 = make_transpose_shape<int64_t>(shape_int64_2d);
    columnwise_data_tensor =
        at::empty(convert_shape_for_fp4(transpose_shape_int64), bit8_tensor_opts);
    columnwise_scale_inv_tensor = at::empty(scale_inv_shape_int64, bit8_tensor_opts);
    // hadamard amax kernel will zero out pointer with ZeroAmaxKernel
    // nvte_compute_amax_with_config will zero out the pointer if needed
    const int64_t amax_cols = row_scaled_nvfp4 ? static_cast<int64_t>(flat_last_dim) : 1;
    if (!disable_second_level_scale) {
      // No kernel writes the per-column amaxes of an empty row-scaled tensor, but the GEMM
      // output scaling still reads them.
      amax_columnwise = (row_scaled_nvfp4 && flat_first_dim == 0)
                            ? at::zeros({amax_cols}, bit32_tensor_opts)
                            : at::empty({amax_cols}, bit32_tensor_opts);
    }
  }

  // Convert tensors to Python
  auto py_cast = [](at::Tensor& tensor, bool need_cast) -> py::object {
    return need_cast ? py::cast(tensor) : py::none();
  };
  auto rowwise_data_py = py_cast(rowwise_data_tensor, rowwise_usage);
  auto rowwise_scale_inv_py = py_cast(rowwise_scale_inv_tensor, rowwise_usage);
  auto columnwise_data_py = py_cast(columnwise_data_tensor, columnwise_usage);
  auto columnwise_scale_inv_py = py_cast(columnwise_scale_inv_tensor, columnwise_usage);
  auto amax_rowwise_py = py_cast(amax_rowwise, rowwise_usage && !disable_second_level_scale);
  auto amax_columnwise_py =
      py_cast(amax_columnwise, columnwise_usage && !disable_second_level_scale);

  // Construct Python NVFP4 tensor
  py::object out_py;
  if (internal) {
    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    kwargs["rowwise_data"] = rowwise_data_py;
    kwargs["columnwise_data"] = columnwise_data_py;
    kwargs["rowwise_scale_inv"] = rowwise_scale_inv_py;
    kwargs["columnwise_scale_inv"] = columnwise_scale_inv_py;
    kwargs["amax_rowwise"] = amax_rowwise_py;
    kwargs["amax_columnwise"] = amax_columnwise_py;
    kwargs["fp4_dtype"] = py::cast(this->dtype);
    kwargs["scale_dtype"] = py::cast(this->scale_dtype);
    kwargs["quantizer"] = this->quantizer;
    kwargs["with_gemm_swizzled_scales"] = py::cast(this->optimize_for_gemm);
    kwargs["row_scaled_nvfp4"] = py::cast(row_scaled_nvfp4);
    kwargs["nvfp4_use_4over6"] = py::cast(nvfp4_use_4over6);
    kwargs["nvfp4_e4m3_max"] = py::cast(this->nvfp4_e4m3_max);
    kwargs["fake_dtype"] = GetATenDType(dtype);

    py::tuple args(0);

    PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(NVFP4TensorStoragePythonClass),
                                     args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }

    NVTE_CHECK(result != nullptr, "Failed to create NVFP4TensorStorage instance");
    out_py = py::reinterpret_steal<py::object>(result);
  } else {
    // Use direct C API call bypassing pybind11 overhead
    py::dict kwargs;
    const auto stride_int64 = stride_from_shape(shape_int64);
    kwargs["shape"] = py::cast(shape_int64);
    kwargs["stride"] = py::cast(stride_int64);
    kwargs["dtype"] = py::cast(GetATenDType(dtype));
    kwargs["rowwise_data"] = rowwise_data_py;
    kwargs["columnwise_data"] = columnwise_data_py;
    kwargs["rowwise_scale_inv"] = rowwise_scale_inv_py;
    kwargs["columnwise_scale_inv"] = columnwise_scale_inv_py;
    kwargs["amax_rowwise"] = amax_rowwise_py;
    kwargs["amax_columnwise"] = amax_columnwise_py;
    kwargs["fp4_dtype"] = py::cast(this->dtype);
    kwargs["scale_dtype"] = py::cast(this->scale_dtype);
    kwargs["quantizer"] = this->quantizer;
    kwargs["with_gemm_swizzled_scales"] = py::cast(this->optimize_for_gemm);
    kwargs["device"] = py::cast(device);
    kwargs["row_scaled_nvfp4"] = py::cast(row_scaled_nvfp4);
    kwargs["nvfp4_use_4over6"] = py::cast(nvfp4_use_4over6);
    kwargs["nvfp4_e4m3_max"] = py::cast(this->nvfp4_e4m3_max);
    py::tuple args(0);
    PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(NVFP4TensorPythonClass),
                                     args.ptr(), kwargs.ptr());
    if (result == nullptr) {
      PyErr_Print();
    }

    NVTE_CHECK(result != nullptr, "Failed to create NVFP4Tensor instance");
    out_py = py::reinterpret_steal<py::object>(result);
  }

  // Construct C++ tensor
  TensorWrapper out_cpp(NVTE_NVFP4_1D_SCALING);
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data_tensor.data_ptr(), DType::kFloat4E2M1, shape);
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv_tensor.data_ptr(), this->scale_dtype,
                                  rowwise_scale_inv_shape);
    if (!disable_second_level_scale) {
      out_cpp.set_amax(amax_rowwise.data_ptr(), DType::kFloat32, getTensorShape(amax_rowwise));
    }
  }
  if (columnwise_usage) {
    // enforce 2D shape to avoid [S, B, H] shape and B and be 1
    // and the transposed shape is [H, S, B], so divide last dim by 2 gives zero
    std::vector<size_t> shape_2d = {flat_first_dim, flat_last_dim};
    auto col_data_shape_fp4 = make_transpose_shape<size_t>(shape_2d);
    out_cpp.set_columnwise_data(columnwise_data_tensor.data_ptr(), DType::kFloat4E2M1,
                                col_data_shape_fp4);
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv_tensor.data_ptr(), this->scale_dtype,
                                     columnwise_scale_inv_shape);
    if (!disable_second_level_scale) {
      out_cpp.set_columnwise_amax(amax_columnwise.data_ptr(), DType::kFloat32,
                                  getTensorShape(amax_columnwise));
    }
  }
  out_cpp.set_with_gemm_swizzled_scales(this->optimize_for_gemm);
  out_cpp.set_row_scaled_nvfp4(row_scaled_nvfp4);
  if (this->nvfp4_e4m3_max != 0) {
    out_cpp.set_nvfp4_e4m3_max(this->nvfp4_e4m3_max);
  }
  this->set_quantization_params(&out_cpp);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<GroupedTensorWrapper, py::object> NVFP4Quantizer::create_grouped_tensor(
    const size_t num_tensors, const std::vector<size_t>& logical_shape, const DType dtype,
    py::object quantizer, const std::optional<at::Tensor>& first_dims,
    const std::optional<at::Tensor>& last_dims,
    const std::optional<at::Tensor>& precomputed_tensor_offsets, const size_t logical_first_dim,
    const size_t logical_last_dim) const {
  using namespace pybind11::literals;

  const auto tensor_offsets =
      resolve_grouped_tensor_offsets(num_tensors, first_dims, last_dims, precomputed_tensor_offsets,
                                     logical_first_dim, logical_last_dim);
  const int64_t total_elements =
      static_cast<int64_t>(logical_first_dim) * static_cast<int64_t>(logical_last_dim);
  NVTE_CHECK(total_elements % 2 == 0, "NVFP4 data size must be divisible by 2.");

  const auto uint8_opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  const auto float_opts = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

  std::optional<at::Tensor> rowwise_data;
  std::optional<at::Tensor> columnwise_data;
  std::optional<at::Tensor> rowwise_scale_inv;
  std::optional<at::Tensor> columnwise_scale_inv;
  std::optional<at::Tensor> rowwise_amax;
  std::optional<at::Tensor> columnwise_amax;
  const std::vector<size_t> logical_shape_vec = {logical_first_dim, logical_last_dim};
  const bool row_scaled_nvfp4 = this->row_scaled_nvfp4;
  const bool disable_second_level_scale = this->disable_second_level_scale;
  const bool nvfp4_use_4over6 = this->nvfp4_4over6_mode != kNVTENVFP44Over6Disabled;

  const int64_t total_data_elements = total_elements / 2;

  if (rowwise_usage) {
    rowwise_data = at::empty({total_data_elements}, uint8_opts);
    const auto scale_shape = get_scale_shape(logical_shape_vec, false);
    const int64_t total_scale_elements = static_cast<int64_t>(product(scale_shape));
    rowwise_scale_inv = at::empty({total_scale_elements}, uint8_opts);
    const int64_t amax_elements = row_scaled_nvfp4 ? static_cast<int64_t>(logical_first_dim)
                                                   : static_cast<int64_t>(num_tensors);
    if (!disable_second_level_scale) {
      rowwise_amax = at::empty({amax_elements}, float_opts);
    }
  }

  if (columnwise_usage) {
    columnwise_data = at::empty({total_data_elements}, uint8_opts);
    const auto scale_shape = get_scale_shape(logical_shape_vec, true);
    const int64_t total_scale_elements = static_cast<int64_t>(product(scale_shape));
    columnwise_scale_inv = at::empty({total_scale_elements}, uint8_opts);
    if (!disable_second_level_scale) {
      const int64_t col_amax_elements =
          row_scaled_nvfp4
              ? static_cast<int64_t>(num_tensors) * static_cast<int64_t>(logical_last_dim)
              : static_cast<int64_t>(num_tensors);
      columnwise_amax = at::empty({col_amax_elements}, float_opts);
    }
  }

  GroupedTensorWrapper out_cpp(num_tensors, logical_shape, this->get_scaling_mode());
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data->data_ptr(), this->dtype, getTensorShape(*rowwise_data));
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv->data_ptr(), this->scale_dtype,
                                  getTensorShape(*rowwise_scale_inv));
    if (rowwise_amax.has_value()) {
      out_cpp.set_amax(rowwise_amax->data_ptr(), DType::kFloat32, getTensorShape(*rowwise_amax));
    }
  }
  if (columnwise_usage) {
    out_cpp.set_columnwise_data(columnwise_data->data_ptr(), this->dtype,
                                getTensorShape(*columnwise_data));
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv->data_ptr(), this->scale_dtype,
                                     getTensorShape(*columnwise_scale_inv));
    if (columnwise_amax.has_value()) {
      out_cpp.set_columnwise_amax(columnwise_amax->data_ptr(), DType::kFloat32,
                                  getTensorShape(*columnwise_amax));
    }
  }
  if (first_dims.has_value()) {
    out_cpp.set_first_dims(first_dims->data_ptr(), DType::kInt64, getTensorShape(*first_dims));
  }
  if (last_dims.has_value()) {
    out_cpp.set_last_dims(last_dims->data_ptr(), DType::kInt64, getTensorShape(*last_dims));
  }
  if (tensor_offsets.has_value()) {
    out_cpp.set_tensor_offsets(tensor_offsets->data_ptr(), DType::kInt64,
                               getTensorShape(*tensor_offsets));
  }

  out_cpp.set_with_gemm_swizzled_scales(this->optimize_for_gemm);
  out_cpp.set_row_scaled_nvfp4(row_scaled_nvfp4);

  py::handle GroupedTensorClass = grouped_tensor_python_class(this->internal);
  py::dict kwargs;
  py::tuple args(0);
  const std::vector<int64_t> grouped_shape = {static_cast<int64_t>(logical_first_dim),
                                              static_cast<int64_t>(logical_last_dim)};
  const std::vector<int64_t> grouped_stride = stride_from_shape(grouped_shape);
  kwargs["shape"] = py::cast(grouped_shape);
  kwargs["stride"] = py::cast(grouped_stride);
  kwargs["dtype"] = py::cast(GetATenDType(dtype));
  kwargs["num_tensors"] = py::cast(num_tensors);
  kwargs["quantizer"] = quantizer;
  kwargs["data"] = maybe_tensor_to_py(rowwise_data);
  kwargs["columnwise_data"] = maybe_tensor_to_py(columnwise_data);
  kwargs["scale_inv"] = maybe_tensor_to_py(rowwise_scale_inv);
  kwargs["columnwise_scale_inv"] = maybe_tensor_to_py(columnwise_scale_inv);
  kwargs["amax"] = maybe_tensor_to_py(rowwise_amax);
  kwargs["columnwise_amax"] = maybe_tensor_to_py(columnwise_amax);
  kwargs["scale"] = py::none();
  kwargs["first_dims"] = first_dims.has_value() ? py::cast(*first_dims) : py::none();
  kwargs["last_dims"] = last_dims.has_value() ? py::cast(*last_dims) : py::none();
  kwargs["tensor_offsets"] = tensor_offsets.has_value() ? py::cast(*tensor_offsets) : py::none();
  kwargs["with_gemm_swizzled_scales"] = this->optimize_for_gemm;
  kwargs["row_scaled_nvfp4"] = py::cast(row_scaled_nvfp4);
  kwargs["nvfp4_use_4over6"] = py::cast(nvfp4_use_4over6);
  kwargs["nvfp4_e4m3_max"] = py::cast(this->nvfp4_e4m3_max);
  kwargs["scale_inv_dtype"] = py::cast(this->scale_dtype);
  PyObject* result = PyObject_Call(GroupedTensorClass.ptr(), args.ptr(), kwargs.ptr());
  if (result == nullptr) {
    PyErr_Print();
  }
  NVTE_CHECK(result != nullptr, "Failed to create GroupedTensor instance");
  py::object out_py = py::reinterpret_steal<py::object>(result);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<TensorWrapper, py::object> NVFP4Quantizer::create_unquantized_tensor_with_amax(
    TensorWrapper& quantized_tensor, DType dtype) {
  // Construct tensor
  auto shape = convertShape(quantized_tensor.shape());
  auto [out_cpp, out_py] = NoneQuantizer(py::none()).create_tensor(shape, dtype);

  // Register amax pointer from quantized tensor
  auto rowwise_amax = quantized_tensor.get_amax();
  auto columnwise_amax = quantized_tensor.get_columnwise_amax();

  void* amax_ptr = rowwise_amax.data_ptr;
  std::vector<size_t> amax_shape = convertShape(rowwise_amax.shape);
  if (amax_ptr == nullptr) {
    amax_ptr = columnwise_amax.data_ptr;
    amax_shape = convertShape(columnwise_amax.shape);
  }
  NVTE_CHECK(amax_ptr != nullptr, "Could not extract amax pointer from NVFP4 tensor.");
  out_cpp.set_amax(amax_ptr, DType::kFloat32, amax_shape);

  // Zero out amax
  const size_t amax_numel = product(amax_shape);
  NVTE_CHECK_CUDA(
      cudaMemsetAsync(amax_ptr, 0, amax_numel * sizeof(float), at::cuda::getCurrentCUDAStream()));

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<TensorWrapper, py::object> NVFP4Quantizer::convert_and_update_tensor(
    py::object tensor) const {
  NVTE_CHECK(detail::IsNVFP4Tensor(tensor.ptr()), "NVFP4Quantizer must output to IsNVFP4Tensor.");

  // Extract buffers from Python tensor
  auto get_tensor = [&tensor](const char* name) -> std::optional<at::Tensor> {
    auto attr_py = tensor.attr(name);
    if (attr_py.is_none()) {
      return std::nullopt;
    }
    return attr_py.cast<at::Tensor>();
  };
  auto rowwise_data = get_tensor("_rowwise_data");
  auto rowwise_scale_inv = get_tensor("_rowwise_scale_inv");
  auto columnwise_data = get_tensor("_columnwise_data");
  auto columnwise_scale_inv = get_tensor("_columnwise_scale_inv");
  auto amax_rowwise = get_tensor("_amax_rowwise");
  auto amax_columnwise = get_tensor("_amax_columnwise");
  NVTE_CHECK(rowwise_data || columnwise_data, "NVFP4Tensor has no data.");

  // Tensor dimensions, shape means original shape
  std::vector<size_t> shape;
  if (rowwise_data) {
    shape = convert_shape_back_from_fp4(getTensorShape(*rowwise_data), false);
    if (columnwise_data) {
      auto col_shape = convert_shape_back_from_fp4(getTensorShape(*columnwise_data), true);
      NVTE_CHECK(get_2d_dims(shape) == get_2d_dims(col_shape), "NVFP4 row-wise data (shape=", shape,
                 ") and column-wise data (shape=", col_shape, ") do not match");
    }
  } else {
    shape = convert_shape_back_from_fp4(getTensorShape(*columnwise_data), true);
  }

  const auto [flat_first_dim, flat_last_dim] = get_2d_dims(shape);

  const bool row_scaled_nvfp4 = this->row_scaled_nvfp4;
  const bool disable_second_level_scale = this->disable_second_level_scale;
  const bool nvfp4_use_4over6 = this->nvfp4_4over6_mode != kNVTENVFP44Over6Disabled;
  tensor.attr("_row_scaled_nvfp4") = row_scaled_nvfp4;
  tensor.attr("_with_gemm_swizzled_scales") = this->optimize_for_gemm;
  tensor.attr("_nvfp4_use_4over6") = py::cast(nvfp4_use_4over6);
  tensor.attr("_nvfp4_e4m3_max") = py::cast(this->nvfp4_e4m3_max);
  tensor.attr("_scale_dtype") = py::cast(this->scale_dtype);

  // Coerce row-wise data
  if (rowwise_usage) {
    if (!rowwise_data) {
      const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
      const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
      rowwise_data = at::empty(convert_shape_for_fp4(shape_int64), opts);
      tensor.attr("_rowwise_data") = *rowwise_data;
    }
    if (!rowwise_scale_inv) {
      const auto scale_inv_shape = get_scale_shape(shape, false);
      const std::vector<int64_t> scale_inv_shape_int64(scale_inv_shape.begin(),
                                                       scale_inv_shape.end());
      const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
      rowwise_scale_inv = at::empty(scale_inv_shape_int64, opts);
      tensor.attr("_rowwise_scale_inv") = *rowwise_scale_inv;
    }
    const int64_t amax_rows = row_scaled_nvfp4 ? static_cast<int64_t>(flat_first_dim) : 1;
    if (disable_second_level_scale) {
      amax_rowwise.reset();
      tensor.attr("_amax_rowwise") = py::none();
    } else if (!amax_rowwise || amax_rowwise->numel() != amax_rows) {
      const auto opts = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
      // hadamard amax kernel will zero out pointer with ZeroAmaxKernel
      // nvte_compute_amax_with_config will zero out the pointer if needed
      amax_rowwise = at::empty({amax_rows}, opts);
      tensor.attr("_amax_rowwise") = *amax_rowwise;
    }
  } else {  // rowwise_usage == false
    if (rowwise_data) {
      rowwise_data.reset();
      tensor.attr("_rowwise_data") = py::none();
    }
    if (rowwise_scale_inv) {
      rowwise_scale_inv.reset();
      tensor.attr("_rowwise_scale_inv") = py::none();
    }
    if (amax_rowwise) {
      amax_rowwise.reset();
      tensor.attr("_amax_rowwise") = py::none();
    }
  }

  // Coerce column-wise data
  if (columnwise_usage) {
    if (!columnwise_data) {
      // enforce 2D shape to avoid [S, B, H] shape and B and be 1
      // and the transposed shape is [H, S, B], so divide last dim by 2 gives zero
      std::vector<int64_t> shape_int64_2d = {static_cast<int64_t>(flat_first_dim),
                                             static_cast<int64_t>(flat_last_dim)};
      const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
      const auto transpose_shape_int64 = make_transpose_shape<int64_t>(shape_int64_2d);
      columnwise_data = at::empty(convert_shape_for_fp4(transpose_shape_int64), opts);
      tensor.attr("_columnwise_data") = *columnwise_data;
    }
    if (!columnwise_scale_inv) {
      const auto scale_inv_shape = get_scale_shape(shape, true);
      const std::vector<int64_t> scale_inv_shape_int64(scale_inv_shape.begin(),
                                                       scale_inv_shape.end());
      const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
      columnwise_scale_inv = at::empty(scale_inv_shape_int64, opts);
      tensor.attr("_columnwise_scale_inv") = *columnwise_scale_inv;
    }
    const int64_t amax_cols = row_scaled_nvfp4 ? static_cast<int64_t>(flat_last_dim) : 1;
    if (disable_second_level_scale) {
      amax_columnwise.reset();
      tensor.attr("_amax_columnwise") = py::none();
    } else if (!amax_columnwise || amax_columnwise->numel() != amax_cols) {
      const auto opts = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
      // hadamard amax kernel will zero out pointer with ZeroAmaxKernel
      // nvte_compute_amax_with_config will zero out the pointer if needed
      amax_columnwise = at::empty({amax_cols}, opts);
      tensor.attr("_amax_columnwise") = *amax_columnwise;
    }
  } else {  // columnwise_usage == false
    if (columnwise_data) {
      columnwise_data.reset();
      tensor.attr("_columnwise_data") = py::none();
    }
    if (columnwise_scale_inv) {
      columnwise_scale_inv.reset();
      tensor.attr("_columnwise_scale_inv") = py::none();
    }
    if (amax_columnwise) {
      amax_columnwise.reset();
      tensor.attr("_amax_columnwise") = py::none();
    }
  }

  // Construct C++ tensor
  TensorWrapper out_cpp(NVTE_NVFP4_1D_SCALING);
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data->data_ptr(), DType::kFloat4E2M1, shape);
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv->data_ptr(), this->scale_dtype,
                                  getTensorShape(*rowwise_scale_inv));
    if (amax_rowwise.has_value()) {
      out_cpp.set_amax(amax_rowwise->data_ptr(), DType::kFloat32, getTensorShape(*amax_rowwise));
    }
  }
  if (columnwise_usage) {
    // enforce 2D shape to avoid [S, B, H] shape and B and be 1
    // and the transposed shape is [H, S, B], so divide last dim by 2 gives zero
    std::vector<size_t> shape_2d = {flat_first_dim, flat_last_dim};
    auto col_data_shape_fp4 = make_transpose_shape<size_t>(shape_2d);
    out_cpp.set_columnwise_data(columnwise_data->data_ptr(), DType::kFloat4E2M1,
                                col_data_shape_fp4);
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv->data_ptr(), this->scale_dtype,
                                     getTensorShape(*columnwise_scale_inv));
    if (amax_columnwise.has_value()) {
      out_cpp.set_columnwise_amax(amax_columnwise->data_ptr(), DType::kFloat32,
                                  getTensorShape(*amax_columnwise));
    }
  }
  out_cpp.set_with_gemm_swizzled_scales(this->optimize_for_gemm);
  out_cpp.set_row_scaled_nvfp4(row_scaled_nvfp4);
  if (this->nvfp4_e4m3_max != 0) {
    out_cpp.set_nvfp4_e4m3_max(this->nvfp4_e4m3_max);
  }
  this->set_quantization_params(&out_cpp);

  return {std::move(out_cpp), std::move(tensor)};
}

void NVFP4Quantizer::quantize_with_rht_unfused_helper(
    const TensorWrapper& input, TensorWrapper& out, TensorWrapper& rht_output_t_cpp,
    QuantizationConfigWrapper& quant_config, QuantizationConfigWrapper& quant_config_columnwise,
    cudaStream_t stream) {
  // The kernels invoked below reject swizzled-SF output, so trip a clear
  // error here before reaching them.
  NVTE_CHECK(!out.get_with_gemm_swizzled_scales(),
             "NVFP4 RHT-unfused fallback path does not support "
             "with_gemm_swizzled_scales=True. Either disable optimize_for_gemm on the "
             "quantizer, or ensure the input shape is eligible for RHT cast-fusion "
             "(bf16 dtype + rows%64==0 + cols%128==0 + SM 100/110).");

  if (rowwise_usage) {
    // For rowwise usage, we need to quantize the input directly, but we need to avoid quantizing columnwise
    TensorWrapper out_identity(out.scaling_mode());
    auto out_identity_data = out.get_rowwise_data();
    auto out_identity_scale_inv = out.get_rowwise_scale_inv();
    auto out_identity_amax = out.get_amax();
    out_identity.set_rowwise_data(out_identity_data.data_ptr,
                                  static_cast<DType>(out_identity_data.dtype),
                                  out_identity_data.shape);
    out_identity.set_rowwise_scale_inv(out_identity_scale_inv.data_ptr,
                                       static_cast<DType>(out_identity_scale_inv.dtype),
                                       out_identity_scale_inv.shape);
    out_identity.set_amax(out_identity_amax.data_ptr, static_cast<DType>(out_identity_amax.dtype),
                          out_identity_amax.shape);
    out_identity.set_row_scaled_nvfp4(out.get_row_scaled_nvfp4());

    NVTE_SCOPED_GIL_RELEASE(
        { nvte_quantize(input.data(), out_identity.data(), quant_config, stream); });
  }

  if (columnwise_usage) {
    // Get the output columnwise data, scale_inv, and amax
    auto out_columnwise_data = out.get_columnwise_data();
    auto out_columnwise_scale_inv = out.get_columnwise_scale_inv();
    // NOTE: should already be populated.
    auto out_columnwise_amax = out.get_columnwise_amax();

    // Flatten column-wise data shape to 2D to avoid problems when
    // converting between FP4 tensor shape and byte tensor shape
    // (involves dividing last dim by 2).
    auto [flat_first_dim, flat_last_dim] = get_2d_dims(out_columnwise_data.shape, true);
    std::vector<size_t> colwise_data_shape_2d = {flat_first_dim, flat_last_dim};

    // Create a wrapper for the columnwise output, as the rowwise output.
    // The reason is due to the input `rht_output_t` is already in the transposed layout.
    // Thus, we only need a rowwise quantization to generate the columnwise output.
    TensorWrapper out_transpose(out.scaling_mode());
    out_transpose.set_rowwise_data(out_columnwise_data.data_ptr,
                                   static_cast<DType>(out_columnwise_data.dtype),
                                   colwise_data_shape_2d);
    out_transpose.set_rowwise_scale_inv(out_columnwise_scale_inv.data_ptr,
                                        static_cast<DType>(out_columnwise_scale_inv.dtype),
                                        out_columnwise_scale_inv.shape);
    out_transpose.set_amax(out_columnwise_amax.data_ptr,
                           static_cast<DType>(out_columnwise_amax.dtype),
                           out_columnwise_amax.shape);
    out_transpose.set_row_scaled_nvfp4(out.get_row_scaled_nvfp4());

    // Invoking fallback RHT kernel unfused.
    NVTE_SCOPED_GIL_RELEASE({
      // Perform the RHT(input.t), and write to rht_output_cpp.columnwise.
      nvte_hadamard_transform(input.data(), rht_output_t_cpp.data(), 0,
                              this->rht_matrix_random_sign_mask_t, stream);
    });

    // Quantize kernel will treat everything as rowwise input/output, which is
    // intended.
    NVTE_SCOPED_GIL_RELEASE({
      nvte_quantize(rht_output_t_cpp.data(), out_transpose.data(), quant_config_columnwise, stream);
    });
  }
}

void NVFP4Quantizer::quantize_impl(const TensorWrapper& input, TensorWrapper& out,
                                   const std::optional<TensorWrapper>& noop_flag,
                                   bool compute_amax) {
  at::Tensor rowwise_scales, columnwise_scales;
  std::optional<TensorWrapper> compact_out;
  std::vector<TensorWrapper> scale_inputs;
  if (input.numel() != 0 && out.get_with_gemm_swizzled_scales() &&
      !emits_gemm_swizzled_scales(convertShape(input.shape()))) {
    compact_out.emplace(NVTE_NVFP4_1D_SCALING);
    if (out.get_rowwise_scale_inv().data_ptr != nullptr) {
      rowwise_scales = allocateSpace(out.get_rowwise_scale_inv().shape, DType::kByte, false);
      set_compact_tensor_data(*compact_out, out, /*rowwise=*/true, rowwise_scales.data_ptr());
      auto& scale_view = scale_inputs.emplace_back(NVTE_NVFP4_1D_SCALING);
      set_compact_tensor_data(scale_view, out, /*rowwise=*/true, rowwise_scales.data_ptr());
    }
    if (out.get_columnwise_scale_inv().data_ptr != nullptr) {
      columnwise_scales = allocateSpace(out.get_columnwise_scale_inv().shape, DType::kByte, false);
      set_compact_tensor_data(*compact_out, out, /*rowwise=*/false, columnwise_scales.data_ptr());
      auto& scale_view = scale_inputs.emplace_back(NVTE_NVFP4_1D_SCALING);
      set_compact_tensor_data(scale_view, out, /*rowwise=*/false, columnwise_scales.data_ptr());
    }
    compact_out->set_row_scaled_nvfp4(out.get_row_scaled_nvfp4());
    compact_out->set_nvfp4_e4m3_max(out.get_nvfp4_e4m3_max());
    if (noop_flag) {
      // Preserve cached scales when the quantization kernel is a GPU no-op.
      for (auto& scale_view : scale_inputs) {
        NVTE_SCOPED_GIL_RELEASE({
          nvte_unswizzle_scaling_factors(out.data(), scale_view.data(),
                                         at::cuda::getCurrentCUDAStream());
        });
      }
    }
  }
  TensorWrapper& kernel_out = compact_out ? *compact_out : out;

  auto reduce_amaxes = [&]() {
    if (!this->with_amax_reduction || this->disable_second_level_scale) {
      return;
    }

    std::vector<at::Tensor> amax_tensors;
    auto make_amax_tensor = [](void* data_ptr) {
      NVTE_CHECK(data_ptr != nullptr, "Could not find amax pointer for NVFP4 amax reduction.");
      return at::from_blob(
          data_ptr, std::vector<int64_t>{1},
          [](void*) {},  // deleter doing nothing since it doesn't own the data
          at::device(at::kCUDA).dtype(torch::kFloat32));
    };
    if (rowwise_usage) {
      amax_tensors.push_back(make_amax_tensor(kernel_out.get_amax().data_ptr));
    }
    if (columnwise_usage) {
      amax_tensors.push_back(make_amax_tensor(kernel_out.get_columnwise_amax().data_ptr));
    }
    if (amax_tensors.empty()) {
      return;
    }

    c10d::AllreduceCoalescedOptions opts;
    opts.reduceOp = c10d::ReduceOp::MAX;
    NVTE_SCOPED_GIL_RELEASE(
        { this->amax_reduction_group->allreduce_coalesced(amax_tensors, opts)->wait(); });
  };

  // Nothing to be done if input is empty
  if (input.numel() == 0) {
    if (!compute_amax) {
      reduce_amaxes();
    }
    return;
  }

  auto stream = at::cuda::getCurrentCUDAStream();

  QuantizationConfigWrapper quant_config;
  QuantizationConfigWrapper quant_config_columnwise;
  if (noop_flag) {
    quant_config.set_noop_tensor(noop_flag->data());
    quant_config_columnwise.set_noop_tensor(noop_flag->data());
  }
  quant_config.set_nvfp4_2d_quantization(this->with_2d_quantization);
  quant_config.set_stochastic_rounding(this->stochastic_rounding);
  quant_config.set_nvfp4_4over6_mode(this->nvfp4_4over6_mode);
  quant_config_columnwise.set_nvfp4_4over6_mode(this->nvfp4_4over6_mode);

  if (this->nvfp4_4over6_mode != kNVTENVFP44Over6Disabled) {
    NVTE_CHECK(!this->with_rht, "NVFP4 4over6 quantization does not support RHT.");
    NVTE_CHECK(!this->stochastic_rounding,
               "NVFP4 4over6 quantization does not support stochastic rounding.");
  }

  // We only need RHT for columnwise usage.
  // flat first dim and last dim for multi dimensional input
  const auto [rows, cols] = get_2d_dims(input.shape());

  const bool row_scaled_nvfp4 = kernel_out.get_row_scaled_nvfp4();
  if (row_scaled_nvfp4) {
    NVTE_CHECK(!this->with_2d_quantization,
               "Row-scaled NVFP4 quantization does not support 2D quantization.");
    NVTE_CHECK(!this->with_amax_reduction,
               "Row-scaled NVFP4 quantization does not support amax reduction.");
    NVTE_CHECK(cols % 16 == 0, "Row-scaled NVFP4 quantization requires last dim divisible by 16.");
  }

  // Restriction for the RHT cast fusion kernel because we are using MMA hardware for computing RHT
  const bool eligible_for_rht_cast_fusion =
      !row_scaled_nvfp4 && input.dtype() == DType::kBFloat16 &&
      NVFP4Quantizer::is_eligible_for_rht_cast_fusion(convertShape(input.shape()));

  // Stochastic rounding
  // When both rowwise and columnwise quantization are used with RHT,
  // we need separate RNG states for each to ensure they use different random numbers.
  // TensorWrapper does not own storage; retain both RNG buffers through dispatch.
  at::Tensor rng_state;
  at::Tensor rng_state_columnwise;
  TensorWrapper te_rng_state;
  TensorWrapper te_rng_state_columnwise;

  // Only need a separate rng state when:
  // 1. Stochastic rounding is enabled
  // 2. RHT is enabled
  // 3. Columnwise usage is enabled
  // 4. Rowwise and columnwise quantization are not fused,
  //    because within a single kernel we can generate two different random numbers for rowwise and columnwise
  const bool need_separate_columnwise_rng = this->stochastic_rounding && this->with_rht &&
                                            this->columnwise_usage &&
                                            (!eligible_for_rht_cast_fusion);

  if (this->stochastic_rounding) {
    const size_t rng_elts_per_thread = 1024;  // Wild guess, probably can be tightened
    auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
        std::nullopt, at::cuda::detail::getDefaultCUDAGenerator());
    auto opts = at::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);

    // Generate RNG state for rowwise quantization
    at::PhiloxCudaState philox_args = init_philox_state(gen, rng_elts_per_thread);
    rng_state = torch::empty({2}, opts);
    philox_unpack(philox_args, static_cast<int64_t*>(rng_state.data_ptr()));
    te_rng_state = makeTransformerEngineTensor(rng_state);
    quant_config.set_rng_state(te_rng_state.data());

    // Generate separate RNG state for columnwise quantization
    if (need_separate_columnwise_rng) {
      at::PhiloxCudaState philox_args_columnwise = init_philox_state(gen, rng_elts_per_thread);
      rng_state_columnwise = torch::empty({2}, opts);
      philox_unpack(philox_args_columnwise, static_cast<int64_t*>(rng_state_columnwise.data_ptr()));
      te_rng_state_columnwise = makeTransformerEngineTensor(rng_state_columnwise);
      quant_config_columnwise.set_stochastic_rounding(true);
      quant_config_columnwise.set_rng_state(te_rng_state_columnwise.data());
      quant_config_columnwise.set_nvfp4_2d_quantization(this->with_2d_quantization);
    }
  }

  // Opt-in (NVTE_NVFP4_DEFERRED_SCALE): skip the separate amax pass. The fused RHT cast kernel
  // computes the amaxes itself and writes BF16 block scales; after the amax reduction, a small
  // kernel picks a power-of-two global scale and writes the E4M3 block scales.
  // SM120/SM121 use a different RHT cast kernel that does not support it.
  const int deferred_sm_arch = transformer_engine::cuda::sm_arch();
  const bool use_deferred_scale =
      transformer_engine::getenv<bool>("NVTE_NVFP4_DEFERRED_SCALE") && deferred_sm_arch != 120 &&
      deferred_sm_arch != 121 && compute_amax && this->with_rht && this->with_post_rht_amax &&
      eligible_for_rht_cast_fusion && !this->disable_second_level_scale && !row_scaled_nvfp4 &&
      this->nvfp4_4over6_mode == kNVTENVFP44Over6Disabled &&
      this->scale_dtype == DType::kFloat8E4M3 &&
      !transformer_engine::getenv<bool>("NVTE_USE_FAST_MATH");

  // Compute amax.
  if (!compute_amax || this->disable_second_level_scale || row_scaled_nvfp4 || use_deferred_scale) {
    // Amax compute isn't needed
  } else if (this->with_rht) {
    if (input.dtype() != DType::kBFloat16) {
      NVTE_ERROR("RHT is only supported for bfloat16 input, got dtype enum value ",
                 static_cast<int>(input.dtype()));
    }
    if (this->with_post_rht_amax) {
      // We need:
      // 1. Rowwise amax = amax for input
      // 2. Columnwise amax = amax for RHT(input.t)
      NVTE_SCOPED_GIL_RELEASE({
        nvte_hadamard_transform_amax(input.data(), kernel_out.data(), 0,
                                     this->rht_matrix_random_sign_mask_t, stream);
      });
    } else {
      // raise error since it's not supported yet
      NVTE_ERROR(
          "Pre-RHT amax is not supported yet. "
          "Use with_post_rht_amax=true instead.");
    }
  } else {  // Without RHT
    // Amax pointers
    auto rowwise_amax_ptr = kernel_out.get_amax().data_ptr;
    auto columnwise_amax_ptr = kernel_out.get_columnwise_amax().data_ptr;
    void* amax_ptr = rowwise_amax_ptr != nullptr ? rowwise_amax_ptr : columnwise_amax_ptr;
    NVTE_CHECK(amax_ptr != nullptr, "Could not find amax pointer");

    // Compute amax of input tensor. When both the row-wise and the column-wise amax are
    // allocated, the amax kernel updates both (identical values)
    kernel_out.set_amax(amax_ptr, DType::kFloat32, std::vector<size_t>{1});
    NVTE_SCOPED_GIL_RELEASE(
        { nvte_compute_amax_with_config(input.data(), kernel_out.data(), quant_config, stream); });
    kernel_out.set_amax(rowwise_amax_ptr, DType::kFloat32, std::vector<size_t>{1});
  }
  if (!use_deferred_scale) {
    reduce_amaxes();
  }

  // Fast math toggle: RHT transform can be accelerated
  // What math is accelerated? Only the high precision math, so numerical impact is minimal
  // 1. replace 1 / x by reciprocal_approximate_ftz(x)
  // 2. when RHT cast fusion is available, fusion allows cast to be performed on FP32 data,
  //    this will essentially remove a round trip between FP32 to BF16 then FP32
  // NVFP4 4over6 candidate error math is controlled separately by
  // NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH.
  const auto use_fast_math = transformer_engine::getenv<bool>("NVTE_USE_FAST_MATH");
  if (use_fast_math && this->nvfp4_4over6_mode == kNVTENVFP44Over6Disabled) {
    quant_config.set_use_fast_math(true);
    quant_config_columnwise.set_use_fast_math(true);
  }

  const auto use_4over6_err_use_fast_math =
      transformer_engine::getenv<bool>("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH");
  if (use_4over6_err_use_fast_math) {
    quant_config.set_nvfp4_4over6_err_use_fast_math(true);
    quant_config_columnwise.set_nvfp4_4over6_err_use_fast_math(true);
  }

  if (this->with_rht) {
    if (eligible_for_rht_cast_fusion) {
      // fusion kernel requires passing in RHT matrix directly for maximum performance
      NVTE_CHECK(this->rht_matrix.defined() && this->rht_matrix.numel() > 0,
                 "RHT matrix is not available.");
      auto rht_matrix_nvte = makeTransformerEngineTensor(this->rht_matrix);
      if (use_deferred_scale) {
        // Provisional BF16 block scales, with the shapes of the E4M3 scales
        auto make_scale_tmp = [](const NVTEShape& shape) {
          return at::empty({static_cast<int64_t>(product(shape, 0, shape.ndim))},
                           at::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
        };
        at::Tensor row_tmp, col_tmp;
        if (rowwise_usage) {
          row_tmp = make_scale_tmp(kernel_out.get_rowwise_scale_inv().shape);
        }
        if (columnwise_usage) {
          col_tmp = make_scale_tmp(kernel_out.get_columnwise_scale_inv().shape);
        }
        void* row_tmp_ptr = rowwise_usage ? row_tmp.data_ptr() : nullptr;
        void* col_tmp_ptr = columnwise_usage ? col_tmp.data_ptr() : nullptr;
        NVTE_SCOPED_GIL_RELEASE({
          nvte_quantize_with_hadamard_transform_deferred_scale(input.data(), kernel_out.data(),
                                                               rht_matrix_nvte.data(), quant_config,
                                                               row_tmp_ptr, col_tmp_ptr, stream);
        });
        reduce_amaxes();
        NVTE_SCOPED_GIL_RELEASE({
          nvte_nvfp4_finalize_deferred_scale(kernel_out.data(), row_tmp_ptr, col_tmp_ptr, stream);
        });
      } else {
        // Fusion kernel that does the following:
        // 1. Rowwise quantization
        // 2. RHT followed by columnwise quantization & transpose
        NVTE_SCOPED_GIL_RELEASE({
          nvte_quantize_with_hadamard_transform(input.data(), kernel_out.data(),
                                                rht_matrix_nvte.data(), quant_config, stream);
        });
      }
    } else {
      // Use separate RNG state for columnwise to ensure different random numbers than rowwise
      // This is only necessary because it's the unfused path where rowwise and columnwise
      // are separate kernel launches
      auto& columnwise_quant_config_to_use =
          need_separate_columnwise_rng ? quant_config_columnwise : quant_config;
      // unfused path also needs memory allocation for intermediate buffer for RHT output
      at::Tensor rht_output_t;  // The RHT(x_t) output, in columnwise layout
      // This wrapper is going to be passed as input to the quantization kernel.
      TensorWrapper rht_output_t_cpp;  // Wrapper to contain the RHT(x) and RHT(x_t) outputs
      rht_output_t =
          allocateTorchTensor(static_cast<int>(cols), static_cast<int>(rows), input.dtype());
      // NOTE (frsun): This is non-intuitive, we are writing the
      // result of transposed RHT to the output of rowwise.
      rht_output_t_cpp.set_rowwise_data(rht_output_t.data_ptr(), input.dtype(),
                                        std::vector<size_t>{cols, rows});
      this->quantize_with_rht_unfused_helper(input, kernel_out, rht_output_t_cpp, quant_config,
                                             columnwise_quant_config_to_use, stream);
    }
  } else {
    NVTE_SCOPED_GIL_RELEASE(
        { nvte_quantize(input.data(), kernel_out.data(), quant_config, stream); });
  }
  for (auto& scale_view : scale_inputs) {
    NVTE_SCOPED_GIL_RELEASE(
        { nvte_swizzle_scaling_factors(scale_view.data(), out.data(), stream); });
  }
}

void NVFP4Quantizer::quantize(const TensorWrapper& input, TensorWrapper& out,
                              const std::optional<TensorWrapper>& noop_flag) {
  this->quantize_impl(input, out, noop_flag, true);
}

void NVFP4Quantizer::quantize_with_amax(TensorWrapper& input, TensorWrapper& out) {
  NVTE_CHECK(!out.get_row_scaled_nvfp4(),
             "quantize_with_amax is not supported for row-scaled NVFP4 quantization.");
  // Update output tensor amaxes with input tensor amax
  auto input_amax_ptr = input.amax();
  auto output_rowwise_amax_ptr = out.get_amax().data_ptr;
  auto output_columnwise_amax_ptr = out.get_columnwise_amax().data_ptr;
  NVTE_CHECK(input_amax_ptr != nullptr ||
                 (output_rowwise_amax_ptr == nullptr && output_columnwise_amax_ptr == nullptr),
             "Input tensor does not have pre-computed amax");
  if (input_amax_ptr != output_rowwise_amax_ptr && input_amax_ptr != nullptr &&
      output_rowwise_amax_ptr != nullptr) {
    NVTE_CHECK_CUDA(cudaMemcpyAsync(output_rowwise_amax_ptr, input_amax_ptr, sizeof(float),
                                    cudaMemcpyDeviceToDevice, at::cuda::getCurrentCUDAStream()));
  }
  if (input_amax_ptr != output_columnwise_amax_ptr && input_amax_ptr != nullptr &&
      output_columnwise_amax_ptr != nullptr) {
    NVTE_CHECK_CUDA(cudaMemcpyAsync(output_columnwise_amax_ptr, input_amax_ptr, sizeof(float),
                                    cudaMemcpyDeviceToDevice, at::cuda::getCurrentCUDAStream()));
  }
  input.set_amax(nullptr, DType::kFloat32, input.defaultShape);

  // Perform quantization
  this->quantize_impl(input, out, std::nullopt, false);
}

std::vector<size_t> NVFP4Quantizer::get_scale_shape(const std::vector<size_t>& shape,
                                                    bool columnwise) const {
  const auto [flat_first_dim, last_dim] = get_2d_dims(shape);

  std::vector<size_t> scale_shape;

  bool rowwise_usage = !columnwise;

  if (rowwise_usage) {
    // rowwise scaling factor shape
    size_t sinv0 = roundup(flat_first_dim, 128);
    size_t sinv1 = roundup(ceildiv(last_dim, NVFP4_BLOCK_SIZE), 4);
    scale_shape = {sinv0, sinv1};
  } else {
    // columnwise scaling factor shape
    size_t sinv0 = roundup(last_dim, 128);
    size_t sinv1 = roundup(ceildiv(flat_first_dim, NVFP4_BLOCK_SIZE), 4);
    scale_shape = {sinv0, sinv1};
  }
  return scale_shape;
}

MXFP4Quantizer::MXFP4Quantizer(const py::handle& quantizer) : Quantizer(quantizer) {
  this->dtype = DType::kFloat4E2M1;
}

std::pair<TensorWrapper, py::object> MXFP4Quantizer::create_tensor(
    const std::vector<size_t>& shape, DType dtype, std::optional<at::Device> device_opt,
    bool pin_memory) const {
  const auto device = resolve_device(device_opt);

  const bool with_gemm_swizzled_scales = this->optimize_for_gemm;
  const std::vector<int64_t> shape_int64(shape.begin(), shape.end());
  const std::vector<int64_t> data_shape_int64 = convert_shape_for_fp4(shape_int64);
  const auto rowwise_scale_inv_shape = get_scale_shape(shape, false);
  const auto columnwise_scale_inv_shape = get_scale_shape(shape, true);

  at::Tensor rowwise_data_tensor, rowwise_scale_inv_tensor;
  at::Tensor columnwise_data_tensor, columnwise_scale_inv_tensor;
  const auto uint8_tensor_opts =
      at::TensorOptions().dtype(torch::kUInt8).device(device).pinned_memory(pin_memory);
  if (rowwise_usage) {
    const std::vector<int64_t> scale_inv_shape_int64(rowwise_scale_inv_shape.begin(),
                                                     rowwise_scale_inv_shape.end());
    rowwise_data_tensor = at::empty(data_shape_int64, uint8_tensor_opts);
    rowwise_scale_inv_tensor = at::empty(scale_inv_shape_int64, uint8_tensor_opts);
  }
  if (columnwise_usage) {
    const std::vector<int64_t> scale_inv_shape_int64(columnwise_scale_inv_shape.begin(),
                                                     columnwise_scale_inv_shape.end());
    columnwise_data_tensor = at::empty(data_shape_int64, uint8_tensor_opts);
    columnwise_scale_inv_tensor = at::empty(scale_inv_shape_int64, uint8_tensor_opts);
  }

  auto py_cast = [](at::Tensor& tensor, bool need_cast) -> py::object {
    return need_cast ? py::cast(tensor) : py::none();
  };
  py::dict kwargs;
  kwargs["rowwise_data"] = py_cast(rowwise_data_tensor, rowwise_usage);
  kwargs["rowwise_scale_inv"] = py_cast(rowwise_scale_inv_tensor, rowwise_usage);
  kwargs["columnwise_data"] = py_cast(columnwise_data_tensor, columnwise_usage);
  kwargs["columnwise_scale_inv"] = py_cast(columnwise_scale_inv_tensor, columnwise_usage);
  kwargs["quantizer"] = this->quantizer;
  kwargs["with_gemm_swizzled_scales"] = py::cast(with_gemm_swizzled_scales);
  PyTypeObject* py_class = MXFP4TensorStoragePythonClass;
  if (internal) {
    kwargs["fake_dtype"] = GetATenDType(dtype);
  } else {
    kwargs["shape"] = py::cast(shape_int64);
    kwargs["stride"] = py::cast(stride_from_shape(shape_int64));
    kwargs["dtype"] = py::cast(GetATenDType(dtype));
    kwargs["device"] = py::cast(device);
    py_class = MXFP4TensorPythonClass;
  }
  py::tuple args(0);
  PyObject* result = PyObject_Call(reinterpret_cast<PyObject*>(py_class), args.ptr(), kwargs.ptr());
  if (result == nullptr) {
    PyErr_Print();
  }
  NVTE_CHECK(result != nullptr, "Failed to create MXFP4 tensor instance");
  py::object out_py = py::reinterpret_steal<py::object>(result);

  TensorWrapper out_cpp(NVTE_MXFP4_1D_SCALING);
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data_tensor.data_ptr(), DType::kFloat4E2M1, shape);
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv_tensor.data_ptr(), DType::kFloat8E8M0,
                                  rowwise_scale_inv_shape);
  }
  if (columnwise_usage) {
    out_cpp.set_columnwise_data(columnwise_data_tensor.data_ptr(), DType::kFloat4E2M1, shape);
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv_tensor.data_ptr(), DType::kFloat8E8M0,
                                     columnwise_scale_inv_shape);
  }
  out_cpp.set_with_gemm_swizzled_scales(with_gemm_swizzled_scales);

  return {std::move(out_cpp), std::move(out_py)};
}

std::pair<GroupedTensorWrapper, py::object> MXFP4Quantizer::create_grouped_tensor(
    size_t num_tensors, const std::vector<size_t>& logical_shape, DType dtype, py::object quantizer,
    const std::optional<at::Tensor>& first_dims, const std::optional<at::Tensor>& last_dims,
    const std::optional<at::Tensor>& precomputed_tensor_offsets, size_t logical_first_dim,
    size_t logical_last_dim) const {
  NVTE_ERROR("Grouped tensors are not supported for MXFP4.");
}

std::pair<TensorWrapper, py::object> MXFP4Quantizer::convert_and_update_tensor(
    py::object tensor) const {
  NVTE_CHECK(detail::IsMXFP4Tensor(tensor.ptr()), "MXFP4Quantizer must output to MXFP4Tensor.");

  const bool with_gemm_swizzled_scales = this->optimize_for_gemm;

  auto get_tensor = [&tensor](const char* name) -> std::optional<at::Tensor> {
    auto attr_py = tensor.attr(name);
    if (attr_py.is_none()) {
      return std::nullopt;
    }
    return attr_py.cast<at::Tensor>();
  };
  auto rowwise_data = get_tensor("_rowwise_data");
  auto rowwise_scale_inv = get_tensor("_rowwise_scale_inv");
  auto columnwise_data = get_tensor("_columnwise_data");
  auto columnwise_scale_inv = get_tensor("_columnwise_scale_inv");
  NVTE_CHECK(rowwise_data || columnwise_data, "MXFP4Tensor has no data.");

  const at::Tensor& reference_data = rowwise_data ? *rowwise_data : *columnwise_data;
  const auto data_shape = getTensorShape(reference_data);
  if (rowwise_data && columnwise_data) {
    NVTE_CHECK(
        getTensorShape(*columnwise_data) == data_shape, "MXFP4 row-wise data (shape=", data_shape,
        ") and column-wise data (shape=", getTensorShape(*columnwise_data), ") do not match");
  }
  const std::vector<int64_t> data_shape_int64(data_shape.begin(), data_shape.end());
  const auto shape = convert_shape_back_from_fp4(data_shape, false);
  const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(reference_data.device());

  auto coerce = [&](bool usage, std::optional<at::Tensor>& data,
                    std::optional<at::Tensor>& scale_inv, const char* data_name,
                    const char* scale_inv_name, bool columnwise) {
    if (usage) {
      if (!data) {
        data = at::empty(data_shape_int64, opts);
        tensor.attr(data_name) = *data;
      }
      if (!scale_inv) {
        const auto scale_inv_shape = get_scale_shape(shape, columnwise);
        scale_inv =
            at::empty(std::vector<int64_t>(scale_inv_shape.begin(), scale_inv_shape.end()), opts);
        tensor.attr(scale_inv_name) = *scale_inv;
      }
    } else {
      data.reset();
      scale_inv.reset();
      tensor.attr(data_name) = py::none();
      tensor.attr(scale_inv_name) = py::none();
    }
  };
  coerce(rowwise_usage, rowwise_data, rowwise_scale_inv, "_rowwise_data", "_rowwise_scale_inv",
         false);
  coerce(columnwise_usage, columnwise_data, columnwise_scale_inv, "_columnwise_data",
         "_columnwise_scale_inv", true);
  tensor.attr("_with_gemm_swizzled_scales") = with_gemm_swizzled_scales;

  TensorWrapper out_cpp(NVTE_MXFP4_1D_SCALING);
  if (rowwise_usage) {
    out_cpp.set_rowwise_data(rowwise_data->data_ptr(), DType::kFloat4E2M1, shape);
    out_cpp.set_rowwise_scale_inv(rowwise_scale_inv->data_ptr(), DType::kFloat8E8M0,
                                  getTensorShape(*rowwise_scale_inv));
  }
  if (columnwise_usage) {
    out_cpp.set_columnwise_data(columnwise_data->data_ptr(), DType::kFloat4E2M1, shape);
    out_cpp.set_columnwise_scale_inv(columnwise_scale_inv->data_ptr(), DType::kFloat8E8M0,
                                     getTensorShape(*columnwise_scale_inv));
  }
  out_cpp.set_with_gemm_swizzled_scales(with_gemm_swizzled_scales);

  return {std::move(out_cpp), std::move(tensor)};
}

void MXFP4Quantizer::quantize(const TensorWrapper& input, TensorWrapper& out,
                              const std::optional<TensorWrapper>& noop_flag) {
  if (input.numel() == 0) {
    return;
  }
  QuantizationConfigWrapper quant_config;
  if (noop_flag) {
    quant_config.set_noop_tensor(noop_flag->data());
  }
  NVTE_SCOPED_GIL_RELEASE(
      { nvte_quantize(input.data(), out.data(), quant_config, at::cuda::getCurrentCUDAStream()); });
}

std::vector<size_t> MXFP4Quantizer::get_scale_shape(const std::vector<size_t>& shape,
                                                    bool columnwise) const {
  const auto [flat_first_dim, last_dim] = get_2d_dims(shape);
  NVTE_CHECK(last_dim % MXFP8_BLOCK_SIZE == 0 && flat_first_dim % MXFP8_BLOCK_SIZE == 0,
             "MXFP4 requires tensor dims that are divisible by ", MXFP8_BLOCK_SIZE,
             " (got shape=", shape, ")");
  if (columnwise) {
    return {roundup(flat_first_dim / MXFP8_BLOCK_SIZE, 4), roundup(last_dim, 128)};
  }
  return {roundup(flat_first_dim, 128), roundup(last_dim / MXFP8_BLOCK_SIZE, 4)};
}

}  // namespace transformer_engine::pytorch
