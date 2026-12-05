/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <transformer_engine/cast.h>
#include <transformer_engine/swizzle.h>
#include <transformer_engine/transformer_engine.h>

#include "../test_common.h"

using namespace transformer_engine;
using namespace test;

// Exported by the TE library for tests, not declared in a public header.
extern "C" void nvte_set_cutedsl_backend(int enabled);
extern "C" int nvte_is_cutedsl_backend_built();

namespace {

constexpr size_t kMXFP8ScaleDim = 32;

struct GroupShapeCase {
  std::string name;
  std::vector<std::pair<size_t, size_t>> shapes;
  size_t capacity_rows = 0;
};

struct GroupShapeInfo {
  size_t num_tensors = 0;
  size_t total_elements = 0;
  size_t rowwise_scale_elements = 0;
  size_t columnwise_scale_elements = 0;
  bool same_first_dim = false;
  bool same_last_dim = false;
  std::vector<size_t> logical_shape;
  std::vector<int64_t> first_dims;
  std::vector<int64_t> last_dims;
  std::vector<int64_t> offsets;
};

size_t round_up(size_t value, size_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

GroupShapeInfo make_shape_info(const GroupShapeCase &test_case) {
  GroupShapeInfo info;
  info.num_tensors = test_case.shapes.size();
  info.first_dims.reserve(info.num_tensors);
  info.last_dims.reserve(info.num_tensors);
  info.offsets.reserve(info.num_tensors + 1);
  info.offsets.push_back(0);

  for (const auto &[rows, cols] : test_case.shapes) {
    info.first_dims.push_back(static_cast<int64_t>(rows));
    info.last_dims.push_back(static_cast<int64_t>(cols));
    info.total_elements += rows * cols;
    info.offsets.push_back(static_cast<int64_t>(info.total_elements));
  }

  info.same_first_dim = true;
  info.same_last_dim = true;
  for (size_t i = 1; i < info.num_tensors; ++i) {
    info.same_first_dim &= info.first_dims[i] == info.first_dims[0];
    info.same_last_dim &= info.last_dims[i] == info.last_dims[0];
  }

  if (info.same_first_dim && info.same_last_dim) {
    info.logical_shape = {
        static_cast<size_t>(info.first_dims[0]) * info.num_tensors,
        static_cast<size_t>(info.last_dims[0]),
    };
  } else if (!info.same_first_dim && info.same_last_dim) {
    size_t total_rows = 0;
    for (const int64_t rows : info.first_dims) {
      total_rows += static_cast<size_t>(rows);
    }
    info.logical_shape = {total_rows, static_cast<size_t>(info.last_dims[0])};
  } else if (info.same_first_dim && !info.same_last_dim) {
    size_t total_cols = 0;
    for (const int64_t cols : info.last_dims) {
      total_cols += static_cast<size_t>(cols);
    }
    info.logical_shape = {static_cast<size_t>(info.first_dims[0]), total_cols};
  } else {
    info.logical_shape = {1, info.total_elements};
  }

  if (test_case.capacity_rows != 0) {
    NVTE_CHECK(info.same_last_dim && test_case.capacity_rows >= info.logical_shape[0],
               "Capacity requires a common hidden dimension and enough rows.");
    info.same_first_dim = false;
    info.logical_shape[0] = test_case.capacity_rows;
    info.total_elements = test_case.capacity_rows * info.logical_shape[1];
  }

  // SAME_BOTH_DIMS and VARYING_FIRST_DIM are represented as one tall tensor by
  // the grouped MXFP8 kernels. Their compact scales therefore have padding only
  // at the end of the whole group, not between member tensors.
  if (info.same_last_dim) {
    const size_t total_rows = info.logical_shape[0];
    const size_t cols = info.logical_shape[1];
    const size_t rowwise_stride = round_up(
        (cols + kMXFP8ScaleDim - 1) / kMXFP8ScaleDim,
        scale_tensor_alignment_X_rowwise);
    const size_t columnwise_stride = round_up(cols, scale_tensor_alignment_X_colwise);
    info.rowwise_scale_elements =
        round_up(total_rows, scale_tensor_alignment_Y_rowwise) * rowwise_stride;
    info.columnwise_scale_elements =
        round_up((total_rows + kMXFP8ScaleDim - 1) / kMXFP8ScaleDim,
                 scale_tensor_alignment_Y_colwise) *
        columnwise_stride;
  } else {
    // For varying last dimensions, each member has its own descriptor and its
    // own compact scale range. The test shapes obey the grouped-kernel contract
    // (both member dimensions are multiples of 128), so compact and padded
    // capacities are identical.
    for (const auto &[rows, cols] : test_case.shapes) {
      const size_t rowwise_rows = round_up(rows, scale_tensor_alignment_Y_rowwise);
      const size_t rowwise_cols = round_up(
          (cols + kMXFP8ScaleDim - 1) / kMXFP8ScaleDim,
          scale_tensor_alignment_X_rowwise);
      const size_t columnwise_rows = round_up(
          (rows + kMXFP8ScaleDim - 1) / kMXFP8ScaleDim,
          scale_tensor_alignment_Y_colwise);
      const size_t columnwise_cols = round_up(cols, scale_tensor_alignment_X_colwise);
      info.rowwise_scale_elements += rowwise_rows * rowwise_cols;
      info.columnwise_scale_elements += columnwise_rows * columnwise_cols;
    }
  }

  return info;
}

size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::kFloat32:
      return sizeof(float);
    case DType::kBFloat16:
      return sizeof(bf16);
    case DType::kFloat8E4M3:
      return sizeof(fp8e4m3);
    case DType::kFloat8E5M2:
      return sizeof(fp8e5m2);
    default:
      NVTE_ERROR("Unsupported dtype in grouped MXFP8 requantize test: ",
                 static_cast<int>(dtype));
  }
  return 0;
}

struct OwnedGroupedTensor {
  std::unique_ptr<GroupedTensorWrapper> tensor;
  test::CudaPtr<> rowwise_data;
  test::CudaPtr<> columnwise_data;
  test::CudaPtr<> rowwise_scale_inv;
  test::CudaPtr<> columnwise_scale_inv;
  test::CudaPtr<int64_t> first_dims;
  test::CudaPtr<int64_t> last_dims;
  test::CudaPtr<int64_t> offsets;
  size_t data_bytes = 0;
  size_t rowwise_scale_bytes = 0;
  size_t columnwise_scale_bytes = 0;

  NVTEGroupedTensor data() const { return tensor->data(); }
};

OwnedGroupedTensor make_grouped_tensor(const GroupShapeInfo &shape_info, DType dtype,
                                       NVTEScalingMode scaling_mode, bool rowwise,
                                       bool columnwise, bool swizzled = false) {
  OwnedGroupedTensor result;
  result.tensor = std::make_unique<GroupedTensorWrapper>(
      shape_info.num_tensors, shape_info.logical_shape, scaling_mode);

  const std::vector<size_t> flat_data_shape = {shape_info.logical_shape[0] * shape_info.logical_shape[1]};
  result.data_bytes = shape_info.total_elements * dtype_size(dtype);
  if (rowwise) {
    result.rowwise_data = test::cuda_alloc(result.data_bytes);
    result.tensor->set_rowwise_data(result.rowwise_data.get(), dtype, flat_data_shape);
  }
  if (columnwise) {
    result.columnwise_data = test::cuda_alloc(result.data_bytes);
    result.tensor->set_columnwise_data(result.columnwise_data.get(), dtype, flat_data_shape);
  }

  if (scaling_mode == NVTE_MXFP8_1D_SCALING) {
    if (rowwise) {
      result.rowwise_scale_bytes = shape_info.rowwise_scale_elements;
      result.rowwise_scale_inv = test::cuda_alloc(result.rowwise_scale_bytes);
      result.tensor->set_rowwise_scale_inv(
          result.rowwise_scale_inv.get(), DType::kFloat8E8M0,
          std::vector<size_t>{shape_info.rowwise_scale_elements});
    }
    if (columnwise) {
      result.columnwise_scale_bytes = shape_info.columnwise_scale_elements;
      result.columnwise_scale_inv = test::cuda_alloc(result.columnwise_scale_bytes);
      result.tensor->set_columnwise_scale_inv(
          result.columnwise_scale_inv.get(), DType::kFloat8E8M0,
          std::vector<size_t>{shape_info.columnwise_scale_elements});
    }
    result.tensor->set_with_gemm_swizzled_scales(swizzled);
  }

  const std::vector<size_t> dims_shape = {shape_info.num_tensors};
  if (!shape_info.same_first_dim) {
    const size_t bytes = shape_info.num_tensors * sizeof(int64_t);
    result.first_dims = test::cuda_alloc<int64_t>(bytes);
    NVTE_CHECK_CUDA(cudaMemcpy(result.first_dims.get(), shape_info.first_dims.data(), bytes,
                               cudaMemcpyHostToDevice));
    result.tensor->set_first_dims(result.first_dims.get(), DType::kInt64, dims_shape);
  }
  if (!shape_info.same_last_dim) {
    const size_t bytes = shape_info.num_tensors * sizeof(int64_t);
    result.last_dims = test::cuda_alloc<int64_t>(bytes);
    NVTE_CHECK_CUDA(cudaMemcpy(result.last_dims.get(), shape_info.last_dims.data(), bytes,
                               cudaMemcpyHostToDevice));
    result.tensor->set_last_dims(result.last_dims.get(), DType::kInt64, dims_shape);
  }
  if (!shape_info.same_first_dim || !shape_info.same_last_dim) {
    const size_t bytes = (shape_info.num_tensors + 1) * sizeof(int64_t);
    result.offsets = test::cuda_alloc<int64_t>(bytes);
    NVTE_CHECK_CUDA(cudaMemcpy(result.offsets.get(), shape_info.offsets.data(), bytes,
                               cudaMemcpyHostToDevice));
    result.tensor->set_tensor_offsets(
        result.offsets.get(), DType::kInt64,
        std::vector<size_t>{shape_info.num_tensors + 1});
  }

  return result;
}

void fill_source(OwnedGroupedTensor &source, const GroupShapeInfo &shape_info) {
  std::vector<bf16> host_data(shape_info.total_elements);
  for (size_t i = 0; i < host_data.size(); ++i) {
    const int value = static_cast<int>((i * 17 + i / 13) % 251) - 125;
    host_data[i] = static_cast<bf16>(static_cast<float>(value) / 16.0f);
  }
  NVTE_CHECK_CUDA(cudaMemcpy(source.rowwise_data.get(), host_data.data(), source.data_bytes,
                             cudaMemcpyHostToDevice));
}

void fill_output_sentinel(OwnedGroupedTensor &tensor) {
  if (tensor.rowwise_data != nullptr) {
    NVTE_CHECK_CUDA(cudaMemset(tensor.rowwise_data.get(), 0xA5, tensor.data_bytes));
  }
  if (tensor.columnwise_data != nullptr) {
    NVTE_CHECK_CUDA(cudaMemset(tensor.columnwise_data.get(), 0xA5, tensor.data_bytes));
  }
  if (tensor.rowwise_scale_inv != nullptr) {
    NVTE_CHECK_CUDA(
        cudaMemset(tensor.rowwise_scale_inv.get(), 0xA5, tensor.rowwise_scale_bytes));
  }
  if (tensor.columnwise_scale_inv != nullptr) {
    NVTE_CHECK_CUDA(cudaMemset(tensor.columnwise_scale_inv.get(), 0xA5,
                               tensor.columnwise_scale_bytes));
  }
}

void expect_bytes_equal(const std::string &name, const void *actual_dptr,
                        const void *expected_dptr, size_t bytes, bool ignore_zero_sign = false) {
  std::vector<uint8_t> actual(bytes);
  std::vector<uint8_t> expected(bytes);
  NVTE_CHECK_CUDA(
      cudaMemcpy(actual.data(), actual_dptr, bytes, cudaMemcpyDeviceToHost));
  NVTE_CHECK_CUDA(
      cudaMemcpy(expected.data(), expected_dptr, bytes, cudaMemcpyDeviceToHost));

  for (size_t i = 0; i < bytes; ++i) {
    if (ignore_zero_sign && ((actual[i] | expected[i]) & 0x7F) == 0) {
      continue;
    }
    ASSERT_EQ(actual[i], expected[i])
        << name << " mismatch at byte " << i << ": actual="
        << static_cast<int>(actual[i]) << ", expected=" << static_cast<int>(expected[i]);
  }
}

bool cutedsl_backend_env_enabled() {
  const char *flag = std::getenv("NVTE_ENABLE_CUTEDSL_BACKEND");
  return flag != nullptr && std::atoi(flag) != 0;
}

// Selects the CuTeDSL or CUDA kernels while in scope, then restores the
// NVTE_ENABLE_CUTEDSL_BACKEND choice.
class CuTeDSLBackendGuard {
 public:
  explicit CuTeDSLBackendGuard(bool enabled) { nvte_set_cutedsl_backend(enabled); }
  ~CuTeDSLBackendGuard() { nvte_set_cutedsl_backend(cutedsl_backend_env_enabled()); }
};

using RequantizeParam = std::tuple<GroupShapeCase, DType, bool, bool>;

class GroupedRequantizeMXFP8TestSuite : public ::testing::TestWithParam<RequantizeParam> {};

TEST(GroupedRequantizeTest, RejectsUnsupportedScalingModes) {
  const std::vector<size_t> shape = {128, 128};
  GroupedTensorWrapper delayed(1, shape, NVTE_DELAYED_TENSOR_SCALING);
  GroupedTensorWrapper mxfp8(1, shape, NVTE_MXFP8_1D_SCALING);

  EXPECT_THROW(nvte_group_requantize(delayed.data(), mxfp8.data(), nullptr, nullptr, nullptr, 0),
               std::runtime_error);
  EXPECT_THROW(nvte_group_requantize(mxfp8.data(), delayed.data(), nullptr, nullptr, nullptr, 0),
               std::runtime_error);
}

TEST(GroupedRequantizeTest, OptionalRowwiseOutputsAndAliasRules) {
  if (test::getDeviceComputeCapability() < test::blackwellComputeCapability) {
    GTEST_SKIP();
  }

  const GroupShapeInfo shape_info = make_shape_info({"Single", {{128, 128}}});
  const std::vector<size_t> data_shape = {shape_info.total_elements};
  const std::vector<size_t> scale_shape = {shape_info.rowwise_scale_elements};
  auto source = make_grouped_tensor(shape_info, DType::kBFloat16,
                                    NVTE_DELAYED_TENSOR_SCALING,
                                    /*rowwise=*/true, /*columnwise=*/false);
  auto input = make_grouped_tensor(shape_info, DType::kFloat8E4M3,
                                   NVTE_MXFP8_1D_SCALING,
                                   /*rowwise=*/true, /*columnwise=*/false);
  fill_source(source, shape_info);
  nvte_group_quantize(source.data(), input.data(), nullptr, nullptr, 0);

  auto output = make_grouped_tensor(shape_info, DType::kFloat8E4M3,
                                    NVTE_MXFP8_1D_SCALING,
                                    /*rowwise=*/false, /*columnwise=*/true,
                                    /*swizzled=*/true);
  // Both rowwise output fields may be absent, including with an unallocated
  // optional dequantized descriptor (the faster path must still be selected).
  TensorWrapper unallocated;
  nvte_group_requantize(input.data(), output.data(), unallocated.data(), nullptr, nullptr, 0);

  auto dequantized = test::cuda_alloc(shape_info.total_elements * sizeof(bf16));
  TensorWrapper dequantized_nvte(dequantized.get(), shape_info.logical_shape, DType::kBFloat16);
  nvte_group_requantize(input.data(), output.data(), dequantized_nvte.data(), nullptr, nullptr, 0);
  output.tensor->set_with_gemm_swizzled_scales(false);
  nvte_group_requantize(input.data(), output.data(), dequantized_nvte.data(), nullptr, nullptr, 0);
  output.tensor->set_with_gemm_swizzled_scales(true);

  output.tensor->set_rowwise_data(input.rowwise_data.get(), DType::kFloat8E4M3,
                                   data_shape);
  // The data may alias the input even when no rowwise scale output is requested.
  nvte_group_requantize(input.data(), output.data(), nullptr, nullptr, nullptr, 0);

  auto unrelated_data = test::cuda_alloc(shape_info.total_elements);
  output.tensor->set_rowwise_data(unrelated_data.get(), DType::kFloat8E4M3,
                                   data_shape);
  EXPECT_THROW(nvte_group_requantize(input.data(), output.data(), nullptr, nullptr, nullptr, 0),
               std::runtime_error);
  output.tensor->set_rowwise_data(input.rowwise_data.get(), DType::kFloat8E4M3,
                                   data_shape);

  output.tensor->set_rowwise_scale_inv(input.rowwise_scale_inv.get(),
                                        DType::kFloat8E8M0, scale_shape);
  EXPECT_THROW(nvte_group_requantize(input.data(), output.data(), nullptr, nullptr, nullptr, 0),
               std::runtime_error);

  output.tensor->set_with_gemm_swizzled_scales(false);
  nvte_group_requantize(input.data(), output.data(), nullptr, nullptr, nullptr, 0);

  auto unrelated_scales = test::cuda_alloc(shape_info.rowwise_scale_elements);
  output.tensor->set_rowwise_scale_inv(unrelated_scales.get(),
                                        DType::kFloat8E8M0, scale_shape);
  EXPECT_THROW(nvte_group_requantize(input.data(), output.data(), nullptr, nullptr, nullptr, 0),
               std::runtime_error);
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
}

TEST(GroupedRequantizeTest, BF16IntermediateIgnoresFastMath) {
  if (test::getDeviceComputeCapability() < test::blackwellComputeCapability) {
    GTEST_SKIP();
  }
  const auto shape_info = make_shape_info({"Single", {{128, 128}}});
  auto input = make_grouped_tensor(shape_info, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING,
                                   /*rowwise=*/true, /*columnwise=*/false);
  // These decoded values are below half the smallest BF16 subnormal but remain
  // nonzero in FP32, so this checks the intermediate precision as well as flags.
  std::vector<fp8e4m3> data(shape_info.total_elements, static_cast<fp8e4m3>(3.0f / 512.0f));
  NVTE_CHECK_CUDA(cudaMemcpy(input.rowwise_data.get(), data.data(), data.size(),
                            cudaMemcpyHostToDevice));
  NVTE_CHECK_CUDA(cudaMemset(input.rowwise_scale_inv.get(), 0, shape_info.rowwise_scale_elements));
  auto baseline = make_grouped_tensor(shape_info, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING,
                                      /*rowwise=*/false, /*columnwise=*/true);
  auto dequantized = test::cuda_alloc(shape_info.total_elements * sizeof(bf16));
  TensorWrapper dequantized_nvte(dequantized.get(), shape_info.logical_shape, DType::kBFloat16);
  nvte_group_requantize(input.data(), baseline.data(), dequantized_nvte.data(), nullptr, nullptr, 0);
  std::vector<bf16> decoded(shape_info.total_elements);
  NVTE_CHECK_CUDA(cudaMemcpy(decoded.data(), dequantized.get(), decoded.size() * sizeof(bf16),
                            cudaMemcpyDeviceToHost));
  for (const auto value : decoded) {
    ASSERT_EQ(static_cast<float>(value), 0.0f);
  }
  for (const bool fast_math : {false, true}) {
    QuantizationConfigWrapper config;
    config.set_use_fast_math(fast_math);
    auto actual = make_grouped_tensor(shape_info, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING,
                                      /*rowwise=*/false, /*columnwise=*/true);
    for (const bool return_dequantized : {false, true}) {
      nvte_group_requantize(input.data(), actual.data(),
                           return_dequantized ? dequantized_nvte.data() : nullptr, nullptr, config, 0);
      expect_bytes_equal("columnwise data", actual.columnwise_data.get(),
                         baseline.columnwise_data.get(), actual.data_bytes);
      expect_bytes_equal("columnwise scales", actual.columnwise_scale_inv.get(),
                         baseline.columnwise_scale_inv.get(), actual.columnwise_scale_bytes);
    }
  }
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
}

// Raw FP8 codes with NaN, Inf, -0, max-normal and subnormal values, and all-NaN and all -0
// columns. The CuTeDSL kernel for varying first dims is compared byte for byte with the general
// CUDA kernel, which requesting the dequantized output selects.
TEST(GroupedRequantizeTest, SpecialValuesMatchGeneralKernel) {
  if (test::getDeviceComputeCapability() < test::blackwellComputeCapability) {
    GTEST_SKIP();
  }
  if (!nvte_is_cutedsl_backend_built() || !cutedsl_backend_env_enabled()) {
    GTEST_SKIP() << "Needs the CuTeDSL backend (NVTE_ENABLE_CUTEDSL_BACKEND=1).";
  }
  // An odd number of live 128 x 128 tiles, an empty member and a capacity tail.
  const auto shape_info = make_shape_info({"Special", {{256, 384}, {0, 384}, {128, 384}}, 512});
  const size_t cols = shape_info.logical_shape[1];
  const std::vector<uint8_t> scale_codes = {1, 100, 110, 120, 127, 134, 200};
  for (const DType input_dtype : {DType::kFloat8E4M3, DType::kFloat8E5M2}) {
    const bool e5m2 = input_dtype == DType::kFloat8E5M2;
    const uint8_t nan = e5m2 ? 0x7E : 0x7F;
    const uint8_t max_normal = e5m2 ? 0x7B : 0x7E;
    const uint8_t inf_or_max = e5m2 ? 0x7C : max_normal;
    const std::vector<uint8_t> special = {nan,        static_cast<uint8_t>(nan | 0x80),
                                          0x80,       0x00,
                                          0x01,       0x81,
                                          max_normal, static_cast<uint8_t>(max_normal | 0x80),
                                          inf_or_max, static_cast<uint8_t>(inf_or_max | 0x80)};
    std::vector<uint8_t> data(shape_info.total_elements);
    for (size_t i = 0; i < data.size(); ++i) {
      const size_t col = i % cols;
      if (col == 5) {
        data[i] = nan;
      } else if (col == 6) {
        data[i] = 0x80;
      } else if (col == 7) {
        data[i] = inf_or_max;
      } else if (col % 4 == 0) {
        data[i] = special[(i / cols + col) % special.size()];
      } else {
        data[i] = static_cast<uint8_t>((i * 2654435761u) >> 24);
      }
    }
    std::vector<uint8_t> scales(shape_info.rowwise_scale_elements);
    for (size_t i = 0; i < scales.size(); ++i) {
      scales[i] = scale_codes[i % scale_codes.size()];
    }
    auto input = make_grouped_tensor(shape_info, input_dtype, NVTE_MXFP8_1D_SCALING,
                                     /*rowwise=*/true, /*columnwise=*/false);
    NVTE_CHECK_CUDA(
        cudaMemcpy(input.rowwise_data.get(), data.data(), data.size(), cudaMemcpyHostToDevice));
    NVTE_CHECK_CUDA(cudaMemcpy(input.rowwise_scale_inv.get(), scales.data(), scales.size(),
                               cudaMemcpyHostToDevice));
    auto dequantized = test::cuda_alloc(shape_info.total_elements * sizeof(bf16));
    TensorWrapper dequantized_nvte(dequantized.get(), shape_info.logical_shape, DType::kBFloat16);

    for (const bool swizzled : {false, true}) {
      SCOPED_TRACE(std::string(e5m2 ? "E5M2" : "E4M3") + (swizzled ? " swizzled" : " compact"));
      std::vector<OwnedGroupedTensor> outputs;
      for (const bool return_dequantized : {false, true}) {
        auto output = make_grouped_tensor(shape_info, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING,
                                          /*rowwise=*/false, /*columnwise=*/true, swizzled);
        output.rowwise_scale_bytes = shape_info.rowwise_scale_elements;
        if (swizzled) {
          output.rowwise_scale_inv = test::cuda_alloc(output.rowwise_scale_bytes);
        }
        output.tensor->set_rowwise_data(input.rowwise_data.get(), input_dtype,
                                        std::vector<size_t>{shape_info.total_elements});
        output.tensor->set_rowwise_scale_inv(
            swizzled ? output.rowwise_scale_inv.get() : input.rowwise_scale_inv.get(),
            DType::kFloat8E8M0, std::vector<size_t>{shape_info.rowwise_scale_elements});
        fill_output_sentinel(output);
        const CuTeDSLBackendGuard backend(!return_dequantized);
        nvte_group_requantize(input.data(), output.data(),
                              return_dequantized ? dequantized_nvte.data() : nullptr,
                              nullptr, nullptr, 0);
        outputs.push_back(std::move(output));
      }
      NVTE_CHECK_CUDA(cudaDeviceSynchronize());
      const auto &fast = outputs[0];
      const auto &general = outputs[1];
#if CUDA_VERSION < 13010
      // Before CUDA 13.1 the general kernel writes +0 where CuTeDSL keeps -0.
      constexpr bool ignore_zero_sign = true;
#else
      constexpr bool ignore_zero_sign = false;
#endif
      expect_bytes_equal("columnwise data", fast.columnwise_data.get(),
                         general.columnwise_data.get(), fast.data_bytes, ignore_zero_sign);
      expect_bytes_equal("columnwise scales", fast.columnwise_scale_inv.get(),
                         general.columnwise_scale_inv.get(), fast.columnwise_scale_bytes);
      if (swizzled) {
        expect_bytes_equal("rowwise scales", fast.rowwise_scale_inv.get(),
                           general.rowwise_scale_inv.get(), fast.rowwise_scale_bytes);
      }
    }
  }
}

TEST_P(GroupedRequantizeMXFP8TestSuite, MatchesDequantizeThenQuantize) {
  if (test::getDeviceComputeCapability() < test::blackwellComputeCapability) {
    GTEST_SKIP();
  }

  const auto &test_case = std::get<0>(GetParam());
  const DType input_dtype = std::get<1>(GetParam());
  const bool return_dequantized = std::get<2>(GetParam());
  const bool output_swizzled = std::get<3>(GetParam());
  const DType intermediate_dtype = DType::kBFloat16;
  const GroupShapeInfo shape_info = make_shape_info(test_case);

  // Build a production-like wire tensor: high precision -> grouped rowwise
  // MXFP8 with compact scales. This is the only input representation accepted
  // by nvte_group_requantize.
  auto source = make_grouped_tensor(shape_info, DType::kBFloat16,
                                    NVTE_DELAYED_TENSOR_SCALING,
                                    /*rowwise=*/true, /*columnwise=*/false);
  auto input = make_grouped_tensor(shape_info, input_dtype, NVTE_MXFP8_1D_SCALING,
                                   /*rowwise=*/true, /*columnwise=*/false,
                                   /*swizzled=*/false);
  fill_source(source, shape_info);
  fill_output_sentinel(input);
  TensorWrapper workspace;
  nvte_group_quantize(source.data(), input.data(), workspace.data(), nullptr, 0);
  auto workspace_data = test::cuda_alloc(workspace.shape().data[0]);
  workspace.set_rowwise_data(workspace_data.get(), workspace.dtype(), workspace.shape());
  nvte_group_quantize(source.data(), input.data(), workspace.data(), nullptr, 0);

  // Code under test.
  auto actual = make_grouped_tensor(shape_info, DType::kFloat8E4M3,
                                    NVTE_MXFP8_1D_SCALING,
                                    /*rowwise=*/false, /*columnwise=*/true,
                                    output_swizzled);
  actual.rowwise_scale_bytes = shape_info.rowwise_scale_elements;
  if (output_swizzled) {
    actual.rowwise_scale_inv = test::cuda_alloc(actual.rowwise_scale_bytes);
  }
  actual.tensor->set_rowwise_data(input.rowwise_data.get(), input_dtype,
                                   std::vector<size_t>{shape_info.total_elements});
  actual.tensor->set_rowwise_scale_inv(
      output_swizzled ? actual.rowwise_scale_inv.get() : input.rowwise_scale_inv.get(),
      DType::kFloat8E8M0,
      std::vector<size_t>{shape_info.rowwise_scale_elements});
  fill_output_sentinel(actual);
  test::CudaPtr<> dequantized_out;
  TensorWrapper dequantized_nvte;
  if (return_dequantized) {
    dequantized_out = test::cuda_alloc(shape_info.total_elements * sizeof(bf16));
    NVTE_CHECK_CUDA(cudaMemset(dequantized_out.get(), 0xA5,
                              shape_info.total_elements * sizeof(bf16)));
    dequantized_nvte.set_rowwise_data(dequantized_out.get(), DType::kBFloat16,
                                    shape_info.logical_shape);
  }
  test::CudaPtr<> requantize_workspace_data;
  if (shape_info.same_last_dim) {
    nvte_group_requantize(input.data(), actual.data(),
                         return_dequantized ? dequantized_nvte.data() : nullptr, nullptr, nullptr, 0);
  } else {
    TensorWrapper requantize_workspace;
    nvte_group_requantize(input.data(), actual.data(),
                            return_dequantized ? dequantized_nvte.data() : nullptr,
                            requantize_workspace.data(), nullptr, 0);
    requantize_workspace_data = test::cuda_alloc(requantize_workspace.shape().data[0]);
    requantize_workspace.set_rowwise_data(
        requantize_workspace_data.get(), requantize_workspace.dtype(), requantize_workspace.shape());
    nvte_group_requantize(input.data(), actual.data(),
                            return_dequantized ? dequantized_nvte.data() : nullptr,
                            requantize_workspace.data(), nullptr, 0);
  }

  // Reference descriptors delimit the live prefix, while allocations retain
  // full capacity so byte comparisons also check untouched tails.
  auto reference_shape_info = shape_info;
  if (test_case.capacity_rows != 0) {
    reference_shape_info.logical_shape[0] = shape_info.offsets.back() / shape_info.logical_shape[1];
  }
  auto reference_input = make_grouped_tensor(reference_shape_info, input_dtype,
                                            NVTE_MXFP8_1D_SCALING,
                                            /*rowwise=*/false, /*columnwise=*/false);
  reference_input.tensor->set_rowwise_data(
      input.rowwise_data.get(), input_dtype,
      std::vector<size_t>{reference_shape_info.logical_shape[0] * reference_shape_info.logical_shape[1]});
  reference_input.tensor->set_rowwise_scale_inv(input.rowwise_scale_inv.get(), DType::kFloat8E8M0,
                                               std::vector<size_t>{shape_info.rowwise_scale_elements});

  // Exact reference: requantization uses BF16 regardless of the fast-math setting.
  auto dequantized = make_grouped_tensor(reference_shape_info, intermediate_dtype,
                                         NVTE_DELAYED_TENSOR_SCALING,
                                         /*rowwise=*/true, /*columnwise=*/false);
  fill_output_sentinel(dequantized);
  TensorWrapper dequantize_workspace;
  nvte_group_dequantize(reference_input.data(), dequantized.data(),
                           dequantize_workspace.data(), 0);
  auto dequantize_workspace_data = test::cuda_alloc(dequantize_workspace.shape().data[0]);
  dequantize_workspace.set_rowwise_data(dequantize_workspace_data.get(), dequantize_workspace.dtype(),
                                        dequantize_workspace.shape());
  nvte_group_dequantize(reference_input.data(), dequantized.data(),
                           dequantize_workspace.data(), 0);

  auto reference_compact = make_grouped_tensor(
      reference_shape_info, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING,
      /*rowwise=*/false, /*columnwise=*/true, /*swizzled=*/false);
  fill_output_sentinel(reference_compact);
  TensorWrapper reference_workspace;
  nvte_group_quantize(dequantized.data(), reference_compact.data(), reference_workspace.data(),
                         nullptr, 0);
  auto reference_workspace_data = test::cuda_alloc(reference_workspace.shape().data[0]);
  reference_workspace.set_rowwise_data(reference_workspace_data.get(), reference_workspace.dtype(),
                                       reference_workspace.shape());
  nvte_group_quantize(dequantized.data(), reference_compact.data(), reference_workspace.data(),
                         nullptr, 0);

  std::unique_ptr<OwnedGroupedTensor> reference_swizzled;
  if (output_swizzled) {
    reference_swizzled = std::make_unique<OwnedGroupedTensor>(make_grouped_tensor(
        reference_shape_info, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING,
        /*rowwise=*/false, /*columnwise=*/true, /*swizzled=*/true));
    fill_output_sentinel(*reference_swizzled);
    nvte_swizzle_grouped_scaling_factors(reference_compact.data(),
                                          reference_swizzled->data(), 0);
  }

  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  if (return_dequantized) {
    expect_bytes_equal("dequantized data", dequantized_out.get(),
                       dequantized.rowwise_data.get(), dequantized.data_bytes);
  }

  // Scale layout does not affect FP8 data. Only the scale reference changes
  // when the target requests GEMM-swizzled scales.
  expect_bytes_equal("columnwise data", actual.columnwise_data.get(),
                     reference_compact.columnwise_data.get(), actual.data_bytes);
  const void *expected_scales = output_swizzled
                                    ? reference_swizzled->columnwise_scale_inv.get()
                                    : reference_compact.columnwise_scale_inv.get();
  expect_bytes_equal("columnwise scales", actual.columnwise_scale_inv.get(),
                     expected_scales, actual.columnwise_scale_bytes);
  std::unique_ptr<OwnedGroupedTensor> reference_rowwise_swizzled;
  const void *expected_rowwise_scales = input.rowwise_scale_inv.get();
  if (output_swizzled) {
    reference_rowwise_swizzled = std::make_unique<OwnedGroupedTensor>(make_grouped_tensor(
        reference_shape_info, input_dtype, NVTE_MXFP8_1D_SCALING,
        /*rowwise=*/true, /*columnwise=*/false, /*swizzled=*/true));
    fill_output_sentinel(*reference_rowwise_swizzled);
    nvte_swizzle_grouped_scaling_factors(reference_input.data(),
                                          reference_rowwise_swizzled->data(), 0);
    expected_rowwise_scales = reference_rowwise_swizzled->rowwise_scale_inv.get();
  }
  expect_bytes_equal("rowwise scales", actual.tensor->get_rowwise_scale_inv().data_ptr,
                     expected_rowwise_scales, actual.rowwise_scale_bytes);
  EXPECT_EQ(actual.tensor->get_rowwise_data().data_ptr, input.rowwise_data.get());
  EXPECT_EQ(actual.tensor->get_with_gemm_swizzled_scales(), output_swizzled);
}

// More than 32 groups, with empty groups across the 32-group boundary.
GroupShapeCase many_groups_case() {
  GroupShapeCase test_case{"ManyGroupsWithEmpty", {}};
  for (size_t i = 0; i < 40; ++i) {
    const size_t rows = (i >= 31 && i <= 33) ? 0 : 128 * (1 + i % 3);
    test_case.shapes.emplace_back(rows, 256);
  }
  return test_case;
}

TEST(GroupedRequantizeTest, WorkspaceQueryAndValidation) {
  if (test::getDeviceComputeCapability() < test::blackwellComputeCapability) GTEST_SKIP();
  for (const auto &shape : {GroupShapeCase{"Uniform", {{128, 128}, {128, 128}}},
                            GroupShapeCase{"VaryingLast", {{128, 128}, {128, 256}}}}) {
    SCOPED_TRACE(shape.name);
    const auto info = make_shape_info(shape);
    auto input = make_grouped_tensor(info, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING,
                                     /*rowwise=*/true, /*columnwise=*/false);
    auto output = make_grouped_tensor(info, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING,
                                      /*rowwise=*/false, /*columnwise=*/true);
    fill_output_sentinel(output);
    if (!info.same_last_dim) {
      EXPECT_THROW(nvte_group_requantize(input.data(), output.data(), nullptr, nullptr, nullptr, 0),
                   std::runtime_error);
    }
    TensorWrapper requirement;
    cudaStream_t stream;
    cudaGraph_t graph;
    NVTE_CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    NVTE_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    nvte_group_requantize(input.data(), output.data(), nullptr, requirement.data(), nullptr,
                             stream);
    NVTE_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    NVTE_CHECK_CUDA(cudaGraphGetNodes(graph, nullptr, &nodes));
    EXPECT_EQ(nodes, 0);
    NVTE_CHECK_CUDA(cudaGraphDestroy(graph));
    NVTE_CHECK_CUDA(cudaStreamDestroy(stream));
    EXPECT_EQ(requirement.dtype(), DType::kByte);
    if (info.same_last_dim) {
      EXPECT_EQ(requirement.shape().data[0], 1);
    } else {
      EXPECT_GT(requirement.shape().data[0], 1);
    }
    for (const auto &[ptr, bytes] :
         {std::make_pair(output.columnwise_data.get(), output.data_bytes),
          std::make_pair(output.columnwise_scale_inv.get(), output.columnwise_scale_bytes)}) {
      std::vector<uint8_t> untouched(bytes);
      NVTE_CHECK_CUDA(cudaMemcpy(untouched.data(), ptr, bytes, cudaMemcpyDeviceToHost));
      EXPECT_EQ(untouched, std::vector<uint8_t>(bytes, 0xA5));
    }
    const size_t bytes = requirement.shape().data[0];
    auto storage = test::cuda_alloc(bytes);
    TensorWrapper workspace(storage.get(), std::vector<size_t>{bytes - 1}, DType::kByte);
    EXPECT_THROW(nvte_group_requantize(input.data(), output.data(), nullptr, workspace.data(),
                                          nullptr, 0),
                 std::runtime_error);
    if (!info.same_last_dim) {
      workspace.set_rowwise_data(static_cast<char *>(storage.get()) + 1, DType::kByte,
                                 std::vector<size_t>{bytes});
      EXPECT_THROW(nvte_group_requantize(input.data(), output.data(), nullptr, workspace.data(),
                                            nullptr, 0),
                   std::runtime_error);
    }
    input.tensor->set_rowwise_data(input.rowwise_data.get(), DType::kByte,
                                   std::vector<size_t>{info.total_elements});
    EXPECT_THROW(nvte_group_requantize(input.data(), output.data(), nullptr, requirement.data(),
                                          nullptr, 0),
                 std::runtime_error);
  }
}

const std::vector<GroupShapeCase> kGroupShapeCases = {
    {"Single", {{1024, 512}}},
    {"UniformSmall", {{512, 512}, {512, 512}, {512, 512}, {512, 512}}},
    {"VaryingFirstSmall", {{256, 256}, {1024, 256}, {128, 256}, {640, 256}}},
    // An odd number of 128 x 128 tiles.
    {"VaryingFirstOddTiles", {{256, 384}, {128, 384}}},
    many_groups_case(),
    {"EmptyFront", {{0, 512}, {512, 512}, {256, 512}}},
    {"EmptyAdjacent", {{256, 384}, {0, 384}, {0, 384}, {512, 384}}},
    {"EmptyEnd", {{512, 512}, {256, 512}, {0, 512}}},
    {"CapacityTail", {{512, 8192}, {256, 8192}, {512, 8192}}, 2048},
    {"EmptyGroupsAndTail", {{0, 512}, {512, 512}, {0, 512}, {256, 512}}, 1024},
    {"UnsupportedCuTeStrideAndTail", {{0, 640}, {384, 640}, {128, 640}}, 1024},
    {"SameBothDims_1024x4096",
     {{1024, 4096}, {1024, 4096}, {1024, 4096}, {1024, 4096}}},
    {"SameBothDims_2048x8192",
     {{2048, 8192}, {2048, 8192}, {2048, 8192}, {2048, 8192}}},
    {"SameBothDims_4096x16384",
     {{4096, 16384}, {4096, 16384}, {4096, 16384}, {4096, 16384}}},
    {"VaryingFirstDim_512to2048x4096",
     {{512, 4096}, {512, 4096}, {1024, 4096}, {2048, 4096}}},
    {"VaryingFirstDim_1024to4096x8192",
     {{1024, 8192}, {1024, 8192}, {2048, 8192}, {4096, 8192}}},
    {"VaryingFirstDim_2048to8192x16384",
     {{2048, 16384}, {2048, 16384}, {4096, 16384}, {8192, 16384}}},
    // An empty member in the middle must not terminate the persistent work loop.
    {"VaryingFirstDimWithEmpty",
     {{128, 256}, {0, 256}, {384, 256}, {512, 256}}},
    {"VaryingLastDim",
     {{256, 128}, {256, 384}, {256, 640}}},
    {"VaryingBothDims",
     {{128, 128}, {256, 384}, {512, 640}}},
};

std::string make_test_name(
    const testing::TestParamInfo<GroupedRequantizeMXFP8TestSuite::ParamType> &info) {
  const auto &test_case = std::get<0>(info.param);
  const DType input_dtype = std::get<1>(info.param);
  const bool return_dequantized = std::get<2>(info.param);
  const bool output_swizzled = std::get<3>(info.param);

  std::string name = test_case.name;
  name += input_dtype == DType::kFloat8E4M3 ? "_E4M3" : "_E5M2";
  name += return_dequantized ? "_WithDequantized" : "_WithoutDequantized";
  name += output_swizzled ? "_Swizzled" : "_Compact";
  return name;
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest, GroupedRequantizeMXFP8TestSuite,
    ::testing::Combine(
        ::testing::ValuesIn(kGroupShapeCases),
        ::testing::Values(DType::kFloat8E4M3, DType::kFloat8E5M2),
        ::testing::Bool(),
        ::testing::Bool()
      ),
    make_test_name);

}  // namespace
