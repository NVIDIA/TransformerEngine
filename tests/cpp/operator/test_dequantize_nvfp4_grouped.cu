/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <transformer_engine/cast.h>
#include <transformer_engine/swizzle.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "../test_common.h"

#if FP4_TYPE_SUPPORTED

using namespace transformer_engine;
using namespace test;

namespace {

enum class AmaxMode { NO_AMAX, SHARED_AMAX, PER_TENSOR_AMAX, ROW_SCALED_AMAX };
enum class FirstDimMode { UNIFORM, VARYING_ALIGNED, VARYING_UNALIGNED };

template <typename T>
CudaPtr<T> copyToDevice(const std::vector<T>& host) {
  const size_t bytes = host.size() * sizeof(T);
  if (bytes == 0) return {};
  auto device = cuda_alloc<T>(bytes);
  NVTE_CHECK_CUDA(cudaMemcpy(device.get(), host.data(), bytes, cudaMemcpyHostToDevice));
  return device;
}

void performTest(DType output_type, FirstDimMode first_dim_mode, AmaxMode amax_mode,
                 bool swizzled) {
  constexpr size_t cols = 176;
  constexpr size_t scale_cols = cols / 16;
  const size_t padded_stride =
      round_up_to_nearest_multiple(scale_cols, scale_tensor_alignment_X_rowwise);
  constexpr uint8_t padding_byte = 0xa5;
  const bool varying_first_dim = first_dim_mode != FirstDimMode::UNIFORM;
  std::vector<int64_t> first_dims;
  switch (first_dim_mode) {
    case FirstDimMode::UNIFORM:
      first_dims = {160, 160, 160};
      break;
    case FirstDimMode::VARYING_ALIGNED:
      first_dims = {0, 128, 0, 0, 256, 128, 0};
      break;
    case FirstDimMode::VARYING_UNALIGNED:
      first_dims = {0, 64, 0, 160, 128, 0};
      break;
  }
  const size_t num_tensors = first_dims.size();
  std::vector<int64_t> offsets(num_tensors + 1);
  std::vector<size_t> padded_scale_offsets(num_tensors + 1);
  for (size_t t = 0; t < num_tensors; ++t) {
    offsets[t + 1] = offsets[t] + first_dims[t] * cols;
    const size_t padded_rows =
        round_up_to_nearest_multiple(first_dims[t], scale_tensor_alignment_Y_rowwise);
    padded_scale_offsets[t + 1] = padded_scale_offsets[t] + padded_rows * padded_stride;
  }

  const size_t live_elements = offsets.back();
  const size_t extra_rows = varying_first_dim ? scale_tensor_alignment_Y_rowwise : 0;
  const size_t capacity_rows = live_elements / cols + extra_rows;
  const size_t capacity = capacity_rows * cols;
  const size_t grouped_scale_count = padded_scale_offsets.back() + extra_rows * padded_stride;
  const size_t output_element_bytes = typeToNumBits(output_type) / 8;
  const size_t output_bytes = capacity * output_element_bytes;

  std::mt19937 rng(42);
  std::uniform_int_distribution<int> fp4_bits(0, 255);
  std::uniform_int_distribution<int> scale_bits(1, 126);  // Positive finite E4M3.
  std::vector<uint8_t> input(capacity / 2);
  for (auto& value : input) value = fp4_bits(rng);

  // Grouped compact scales concatenate the padded per-tensor scales.
  std::vector<uint8_t> reference_scales(grouped_scale_count);
  for (size_t t = 0; t < num_tensors; ++t) {
    for (size_t row = 0; row < static_cast<size_t>(first_dims[t]); ++row) {
      auto* ref_row = reference_scales.data() + padded_scale_offsets[t] + row * padded_stride;
      for (size_t block = 0; block < scale_cols; ++block) ref_row[block] = scale_bits(rng);
    }
  }

  std::vector<float> amax;
  switch (amax_mode) {
    case AmaxMode::NO_AMAX:
      break;
    case AmaxMode::SHARED_AMAX:
      amax.resize(1);
      break;
    case AmaxMode::PER_TENSOR_AMAX:
      amax.resize(num_tensors);
      break;
    case AmaxMode::ROW_SCALED_AMAX:
      amax.resize(capacity_rows);
      break;
  }
  for (size_t i = 0; i < amax.size(); ++i) amax[i] = 1.31f + (i % 127) * 1.17f;

  auto input_d = copyToDevice(input);
  auto reference_scales_d = copyToDevice(reference_scales);
  auto amax_d = copyToDevice(amax);
  auto swizzled_scales_d = swizzled ? cuda_alloc<uint8_t>(grouped_scale_count) : CudaPtr<uint8_t>{};
  auto output_d = cuda_alloc<uint8_t>(output_bytes);
  auto reference_d = cuda_alloc<uint8_t>(live_elements * output_element_bytes);
  NVTE_CHECK_CUDA(cudaMemset(output_d.get(), padding_byte, output_bytes));

  const bool row_scaled = amax_mode == AmaxMode::ROW_SCALED_AMAX;
  for (size_t t = 0; t < num_tensors; ++t) {
    const size_t rows = first_dims[t];
    if (rows == 0) continue;

    const size_t tensor_offset = offsets[t];
    const size_t scale_offset = padded_scale_offsets[t];
    const size_t padded_rows = (padded_scale_offsets[t + 1] - scale_offset) / padded_stride;
    const std::vector<size_t> shape{rows, cols};
    const std::vector<size_t> scale_shape{padded_rows, padded_stride};

    TensorWrapper tensor(NVTE_NVFP4_1D_SCALING);
    tensor.set_rowwise_data(input_d.get() + tensor_offset / 2, DType::kFloat4E2M1, shape);
    tensor.set_rowwise_scale_inv(reference_scales_d.get() + scale_offset, DType::kFloat8E4M3,
                                 scale_shape);
    if (amax_d) {
      size_t amax_offset = 0;
      if (row_scaled) {
        amax_offset = tensor_offset / cols;
      } else if (amax_mode == AmaxMode::PER_TENSOR_AMAX) {
        amax_offset = t;
      }
      tensor.set_amax(amax_d.get() + amax_offset, DType::kFloat32,
                      std::vector<size_t>{row_scaled ? rows : 1});
    }
    tensor.set_row_scaled_nvfp4(row_scaled);

    if (swizzled) {
      TensorWrapper swizzled_tensor(NVTE_NVFP4_1D_SCALING);
      swizzled_tensor.set_rowwise_data(input_d.get() + tensor_offset / 2, DType::kFloat4E2M1,
                                       shape);
      swizzled_tensor.set_rowwise_scale_inv(swizzled_scales_d.get() + scale_offset,
                                            DType::kFloat8E4M3, scale_shape);
      swizzled_tensor.set_with_gemm_swizzled_scales(true);
      nvte_swizzle_scaling_factors(tensor.data(), swizzled_tensor.data(), 0);
    }

    TensorWrapper reference(reference_d.get() + tensor_offset * output_element_bytes, shape,
                            output_type);
    nvte_dequantize(tensor.data(), reference.data(), 0);
  }

  const std::vector<size_t> logical_shape{capacity_rows, cols};
  GroupedTensorWrapper grouped_input(num_tensors, logical_shape, NVTE_NVFP4_1D_SCALING);
  GroupedTensorWrapper grouped_output(num_tensors, logical_shape);
  grouped_input.set_rowwise_data(input_d.get(), DType::kFloat4E2M1, std::vector<size_t>{capacity});
  grouped_output.set_rowwise_data(output_d.get(), output_type, std::vector<size_t>{capacity});
  grouped_input.set_rowwise_scale_inv(swizzled ? swizzled_scales_d.get() : reference_scales_d.get(),
                                      DType::kFloat8E4M3, std::vector<size_t>{grouped_scale_count});
  grouped_input.set_with_gemm_swizzled_scales(swizzled);
  grouped_input.set_row_scaled_nvfp4(row_scaled);
  if (amax_d) {
    grouped_input.set_amax(amax_d.get(), DType::kFloat32, std::vector<size_t>{amax.size()});
  }

  CudaPtr<int64_t> first_dims_d, offsets_d;
  if (varying_first_dim) {
    first_dims_d = copyToDevice(first_dims);
    offsets_d = copyToDevice(offsets);
    for (auto* tensor : {&grouped_input, &grouped_output}) {
      tensor->set_first_dims(first_dims_d.get(), DType::kInt64, std::vector<size_t>{num_tensors});
      tensor->set_tensor_offsets(offsets_d.get(), DType::kInt64,
                                 std::vector<size_t>{num_tensors + 1});
    }
  }
  std::vector<uint8_t> output(output_bytes);
  TensorWrapper workspace;
  nvte_group_dequantize(grouped_input.data(), grouped_output.data(), workspace.data(), 0);
  NVTE_CHECK_CUDA(cudaMemcpy(output.data(), output_d.get(), output.size(), cudaMemcpyDeviceToHost));
  EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](uint8_t value) {
    return value == padding_byte;
  })) << "Workspace query modified the output buffer.";
  ASSERT_EQ(workspace.dtype(), DType::kByte);
  ASSERT_EQ(workspace.shape().ndim, 1);
  ASSERT_EQ(workspace.shape().data[0], 1);

  auto workspace_d = cuda_alloc<uint8_t>(workspace.shape().data[0]);
  workspace.set_rowwise_data(workspace_d.get(), workspace.dtype(), workspace.shape());

  std::vector<uint8_t> reference(live_elements * output_element_bytes);
  NVTE_CHECK_CUDA(
      cudaMemcpy(reference.data(), reference_d.get(), reference.size(), cudaMemcpyDeviceToHost));
  for (NVTETensor launch_workspace : {workspace.data(), static_cast<NVTETensor>(nullptr)}) {
    SCOPED_TRACE(launch_workspace == nullptr ? "Null workspace" : "Allocated workspace");
    NVTE_CHECK_CUDA(cudaMemset(output_d.get(), padding_byte, output_bytes));
    nvte_group_dequantize(grouped_input.data(), grouped_output.data(), launch_workspace, 0);
    NVTE_CHECK_CUDA(cudaDeviceSynchronize());
    NVTE_CHECK_CUDA(
        cudaMemcpy(output.data(), output_d.get(), output.size(), cudaMemcpyDeviceToHost));
    for (size_t t = 0; t < num_tensors; ++t) {
      if (first_dims[t] == 0) continue;
      const size_t byte_offset = offsets[t] * output_element_bytes;
      const size_t byte_count = first_dims[t] * cols * output_element_bytes;
      EXPECT_EQ(
          std::memcmp(output.data() + byte_offset, reference.data() + byte_offset, byte_count), 0)
          << "Tensor " << t;
    }
    EXPECT_TRUE(std::all_of(output.begin() + reference.size(), output.end(), [](uint8_t value) {
      return value == padding_byte;
    })) << "Grouped dequantize modified spare capacity.";
  }
}

class GroupedDequantizeNVFP4TestSuite
    : public ::testing::TestWithParam<std::tuple<DType, FirstDimMode, AmaxMode, bool>> {};

TEST_P(GroupedDequantizeNVFP4TestSuite, MatchesPerTensorDequantize) {
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP();
  }

  const auto [output_type, first_dim_mode, amax_mode, swizzled] = GetParam();
  performTest(output_type, first_dim_mode, amax_mode, swizzled);
}

std::string testCaseName(
    const testing::TestParamInfo<GroupedDequantizeNVFP4TestSuite::ParamType>& info) {
  const auto [output_type, first_dim_mode, amax_mode, swizzled] = info.param;
  constexpr const char* amax_names[] = {"NoAmax", "SharedAmax", "PerTensorAmax", "RowScaledAmax"};
  constexpr const char* first_dim_names[] = {"_SameBothDims_", "_VaryingFirstDim_",
                                             "_VaryingUnalignedFirstDim_"};
  return typeName(output_type) + first_dim_names[static_cast<size_t>(first_dim_mode)] +
         amax_names[static_cast<size_t>(amax_mode)] + (swizzled ? "_Swizzled" : "_Compact");
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest, GroupedDequantizeNVFP4TestSuite,
    ::testing::Combine(::testing::Values(DType::kBFloat16, DType::kFloat16, DType::kFloat32),
                       ::testing::Values(FirstDimMode::UNIFORM, FirstDimMode::VARYING_ALIGNED,
                                         FirstDimMode::VARYING_UNALIGNED),
                       ::testing::Values(AmaxMode::NO_AMAX, AmaxMode::SHARED_AMAX,
                                         AmaxMode::PER_TENSOR_AMAX, AmaxMode::ROW_SCALED_AMAX),
                       ::testing::Bool()),
    testCaseName);

}  // namespace

#endif  // FP4_TYPE_SUPPORTED
