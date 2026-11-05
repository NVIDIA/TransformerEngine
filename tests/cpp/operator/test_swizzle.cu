/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <transformer_engine/swizzle.h>

#include "../test_common.h"
#include "transformer_engine/transformer_engine.h"

using namespace transformer_engine;

constexpr int MAT_TILE_DIM_M = 128;
constexpr int MAT_TILE_DIM_K = 128;

template <int SF_TILE_DIM_M, int SF_TILE_DIM_K, bool row_scaling>
void compute_ref_swizzle(const uint8_t *h_input, uint8_t *h_output,
                         const size_t M, const size_t K) {

  constexpr int NEW_SF_TILE_DIM_M = SF_TILE_DIM_M / 4;
  constexpr int NEW_SF_TILE_DIM_K = SF_TILE_DIM_K * 4;
  constexpr int SF_TILE_SIZE = SF_TILE_DIM_M * SF_TILE_DIM_K;

  for (int m = 0; m < M; m++) {
    for (int k = 0; k < K; k++) {

      int tile_id_m = m / SF_TILE_DIM_M;
      int tile_id_k = k / SF_TILE_DIM_K;
      int m_in_tile = m % SF_TILE_DIM_M;
      int k_in_tile = k % SF_TILE_DIM_K;

      int row_in_new_tile = m_in_tile % NEW_SF_TILE_DIM_M;
      int col_in_new_tile = m_in_tile / NEW_SF_TILE_DIM_M * SF_TILE_DIM_K + k_in_tile;

      int tile_output_ptr = tile_id_m * SF_TILE_DIM_M * K + tile_id_k * SF_TILE_SIZE;
      int out_index = tile_output_ptr + row_in_new_tile * NEW_SF_TILE_DIM_K + col_in_new_tile;
      if constexpr(row_scaling)
        h_output[out_index] = h_input[k + m * K];
      else
        h_output[out_index] = h_input[k * M + m];
    }
  }
}

template <int SF_TILE_DIM_M, int SF_TILE_DIM_K, bool row_scaling>
void compute_ref_unswizzle(const uint8_t *h_input, uint8_t *h_output,
                           const size_t M, const size_t K) {

  constexpr int NEW_SF_TILE_DIM_M = SF_TILE_DIM_M / 4;
  constexpr int NEW_SF_TILE_DIM_K = SF_TILE_DIM_K * 4;
  constexpr int SF_TILE_SIZE = SF_TILE_DIM_M * SF_TILE_DIM_K;

  for (int m = 0; m < M; m++) {
    for (int k = 0; k < K; k++) {

      int tile_id_m = m / SF_TILE_DIM_M;
      int tile_id_k = k / SF_TILE_DIM_K;
      int m_in_tile = m % SF_TILE_DIM_M;
      int k_in_tile = k % SF_TILE_DIM_K;

      int row_in_new_tile = m_in_tile % NEW_SF_TILE_DIM_M;
      int col_in_new_tile = m_in_tile / NEW_SF_TILE_DIM_M * SF_TILE_DIM_K + k_in_tile;

      int tile_input_ptr = tile_id_m * SF_TILE_DIM_M * K + tile_id_k * SF_TILE_SIZE;
      int in_index = tile_input_ptr + row_in_new_tile * NEW_SF_TILE_DIM_K + col_in_new_tile;
      if constexpr(row_scaling)
        h_output[k + m * K] = h_input[in_index];
      else
        h_output[k * M + m] = h_input[in_index];
    }
  }
}

void performTestSwizzle1D(const int num_tiles_M, const int num_tiles_K, bool rowwise, bool columnwise, const bool transa) {
  using namespace test;

  int SF_MODE_X, SF_MODE_Y;
  if (rowwise) {
    SF_MODE_X = 1;
    SF_MODE_Y = 32;
  }
  if (columnwise) {
    SF_MODE_X = 32;
    SF_MODE_Y = 1;
  }

  if ((rowwise && columnwise) || !(rowwise || columnwise)){
    GTEST_SKIP() << "TEST SKIPPED, The scaling mode " + std::to_string(SF_MODE_X) + "x" +
      std::to_string(SF_MODE_Y) + "is not implemented.";
  }

  DType dtype = DType::kFloat8E4M3;

  const size_t M = num_tiles_M * MAT_TILE_DIM_M;
  const size_t K = num_tiles_K * MAT_TILE_DIM_K;
  const auto data_shape = transa ? std::vector<size_t>{M, K} : std::vector<size_t>{K, M};

  const auto scale_shape = std::vector<size_t>{data_shape[0] / SF_MODE_X, data_shape[1] /SF_MODE_Y};

  std::vector<int> scaling_mode = {SF_MODE_X, SF_MODE_Y, 0};
  Tensor input("input", data_shape, dtype, rowwise, columnwise, NVTE_MXFP8_1D_SCALING);
  Tensor output("output", data_shape, dtype, rowwise, columnwise, NVTE_MXFP8_1D_SCALING);
  output.set_with_gemm_swizzled_scales(true);

  fillUniform(&input);

  std::unique_ptr<uint8_t[]> ref_output = std::make_unique<uint8_t[]>(scale_shape[0] * scale_shape[1]);

  nvte_swizzle_scaling_factors(input.data(), output.data(), 0);

  if (rowwise)
    compute_ref_swizzle<128, 4, true>(input.rowwise_cpu_scale_inv_ptr<uint8_t>(), ref_output.get(), scale_shape[0], scale_shape[1]);
  else
    compute_ref_swizzle<128, 4, false>(input.columnwise_cpu_scale_inv_ptr<uint8_t>(), ref_output.get(), scale_shape[1], scale_shape[0]);

  cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  output.to_cpu();
  if (rowwise) {
    compareResults("output_swizzle", output.rowwise_cpu_scale_inv_ptr<uint8_t>(), ref_output.get(), scale_shape[0] * scale_shape[1]);
  } else {
    compareResults("output_swizzle", output.columnwise_cpu_scale_inv_ptr<uint8_t>(), ref_output.get(), scale_shape[0] * scale_shape[1]);
  }
}

void performTestUnswizzle1D(const size_t M, const size_t K, bool rowwise, bool columnwise, const bool transa) {
  using namespace test;

  int SF_MODE_X, SF_MODE_Y;
  if (rowwise) {
    SF_MODE_X = 1;
    SF_MODE_Y = 32;
  }
  if (columnwise) {
    SF_MODE_X = 32;
    SF_MODE_Y = 1;
  }

  if (!rowwise && !columnwise) {
    GTEST_SKIP() << "TEST SKIPPED, Either rowwise or columnwise scaling mode must be true.";
  }
  if (rowwise && columnwise) {
    GTEST_SKIP() << "TEST SKIPPED, The scaling mode " + std::to_string(SF_MODE_X) + "x" +
      std::to_string(SF_MODE_Y) + " is not implemented.";
  }

  DType dtype = DType::kFloat8E4M3;

  const auto data_shape = transa ? std::vector<size_t>{M, K} : std::vector<size_t>{K, M};

  Tensor input("input", data_shape, dtype, rowwise, columnwise, NVTE_MXFP8_1D_SCALING);
  input.set_with_gemm_swizzled_scales(true);
  Tensor output("output", data_shape, dtype, rowwise, columnwise, NVTE_MXFP8_1D_SCALING);

  fillUniform(&input);

  // Use the actual padded compact scale shape from the tensor for both the reference
  // and the comparison. This correctly covers padded cases where M is not a multiple
  // of 128 or K/32 is not a multiple of 4.
  const auto padded_scale_shape = rowwise
    ? input.rowwise_scale_inv_shape()
    : input.columnwise_scale_inv_shape();
  const size_t padded_dim0 = padded_scale_shape.data[0];
  const size_t padded_dim1 = padded_scale_shape.data[1];
  std::unique_ptr<uint8_t[]> ref_output = std::make_unique<uint8_t[]>(padded_dim0 * padded_dim1);

  nvte_unswizzle_scaling_factors(input.data(), output.data(), 0);

  if (rowwise)
    compute_ref_unswizzle<128, 4, true>(input.rowwise_cpu_scale_inv_ptr<uint8_t>(), ref_output.get(), padded_dim0, padded_dim1);
  else
    compute_ref_unswizzle<128, 4, false>(input.columnwise_cpu_scale_inv_ptr<uint8_t>(), ref_output.get(), padded_dim1, padded_dim0);

  cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  output.to_cpu();
  if (rowwise) {
    compareResults("output_unswizzle", output.rowwise_cpu_scale_inv_ptr<uint8_t>(), ref_output.get(), padded_dim0 * padded_dim1);
  } else {
    compareResults("output_unswizzle", output.columnwise_cpu_scale_inv_ptr<uint8_t>(), ref_output.get(), padded_dim0 * padded_dim1);
  }
}

// Zero out padding in a scale_inv CPU buffer so that the CPU reference
// matches the kernel, which zeroes elements outside the original dims.
// The buffer is stored in leading-dim-major order (row-major for rowwise,
// column-major for colwise).  `padded_rows x padded_cols` is the full
// (padded) shape; `orig_rows` / `orig_cols` are the unpadded extents.
static void set_scale_inv_padding(uint8_t *buf,
                                  size_t padded_rows, size_t padded_cols,
                                  size_t orig_rows, size_t orig_cols,
                                  uint8_t value) {
  for (size_t r = 0; r < padded_rows; ++r) {
    for (size_t c = 0; c < padded_cols; ++c) {
      if (r >= orig_rows || c >= orig_cols) {
        buf[r * padded_cols + c] = value;
      }
    }
  }
}

static void zero_scale_inv_padding(uint8_t *buf,
                                   size_t padded_rows, size_t padded_cols,
                                   size_t orig_rows, size_t orig_cols) {
  set_scale_inv_padding(buf, padded_rows, padded_cols, orig_rows, orig_cols, 0);
}

class SwizzleUnpaddedOuterDimTestSuite
    : public ::testing::TestWithParam<
          std::tuple<std::pair<size_t, size_t>, NVTEScalingMode, bool>> {
 protected:
  void Run(size_t num_tensors, bool unchecked = false, bool mixed_padding = false) {
    using namespace test;
    const auto& [shape, scaling_mode, rowwise] = GetParam();
    const auto [rows, cols] = shape;
    SCOPED_TRACE(::testing::Message() << "num_tensors=" << num_tensors);
    const bool nvfp4 = scaling_mode == NVTE_NVFP4_1D_SCALING;
    const bool row_major_scales = rowwise || nvfp4;
    const size_t block_size = nvfp4 ? 16 : 32;
    const size_t outer_dim =
        nvfp4 ? (rowwise ? rows : cols) : (rowwise ? rows : divide_round_up(rows, block_size));
    const size_t inner_dim = nvfp4 ? divide_round_up(rowwise ? cols : rows, block_size)
                                   : (rowwise ? divide_round_up(cols, block_size) : cols);
    const size_t padded_outer = round_up_to_nearest_multiple(outer_dim, row_major_scales ? 128 : 4);
    const size_t padded_inner = round_up_to_nearest_multiple(inner_dim, row_major_scales ? 4 : 128);
    ASSERT_LT(outer_dim, padded_outer);
    const std::vector<size_t> output_scale_shape{padded_outer, padded_inner};
    const std::vector<size_t> data_shape =
        nvfp4 && !rowwise ? std::vector<size_t>{cols, rows} : std::vector<size_t>{rows, cols};
    const DType data_dtype = nvfp4 ? DType::kFloat4E2M1 : DType::kFloat8E4M3;
    const DType scale_dtype = nvfp4 ? DType::kFloat8E4M3 : DType::kFloat8E8M0;
    const size_t output_size = padded_outer * padded_inner;

    std::vector<CudaPtr<uint8_t>> input_buffers, output_buffers;
    std::vector<TensorWrapper> inputs, outputs;
    std::vector<NVTETensor> input_handles, output_handles;
    std::vector<std::vector<uint8_t>> references;
    inputs.reserve(num_tensors);
    outputs.reserve(num_tensors);
    for (size_t tensor_index = 0; tensor_index < num_tensors; ++tensor_index) {
      const bool unpadded = !mixed_padding || tensor_index % 2 == 0;
      const std::vector<size_t> input_scale_shape{unpadded ? outer_dim : padded_outer, padded_inner};
      const size_t input_size = input_scale_shape[0] * padded_inner;
      std::vector<uint8_t> input_scales(input_size, unpadded ? 0xFF : 0);
      std::vector<uint8_t> padded_scales(output_size, 0);
      for (size_t outer = 0; outer < outer_dim; ++outer) {
        for (size_t inner = 0; inner < inner_dim; ++inner) {
          const uint8_t value = 1 + (37 * outer + 13 * inner + 17 * tensor_index) % 254;
          input_scales[outer * padded_inner + inner] = value;
          padded_scales[outer * padded_inner + inner] = value;
        }
      }
      references.emplace_back(output_size);
      if (row_major_scales) {
        compute_ref_swizzle<128, 4, true>(padded_scales.data(), references.back().data(),
                                          padded_outer, padded_inner);
      } else {
        compute_ref_swizzle<128, 4, false>(padded_scales.data(), references.back().data(),
                                           padded_inner, padded_outer);
      }

      input_buffers.push_back(cuda_alloc<uint8_t>(input_size));
      output_buffers.push_back(cuda_alloc<uint8_t>(output_size));
      NVTE_CHECK_CUDA(cudaMemcpy(input_buffers.back().get(), input_scales.data(), input_size,
                                 cudaMemcpyHostToDevice));
      NVTE_CHECK_CUDA(cudaMemset(output_buffers.back().get(), 0xA5, output_size));
      inputs.emplace_back(scaling_mode);
      outputs.emplace_back(scaling_mode);
      if (rowwise) {
        inputs.back().set_rowwise_data(nullptr, data_dtype, data_shape);
        inputs.back().set_rowwise_scale_inv(input_buffers.back().get(), scale_dtype,
                                            input_scale_shape);
        outputs.back().set_rowwise_data(nullptr, data_dtype, data_shape);
        outputs.back().set_rowwise_scale_inv(output_buffers.back().get(), scale_dtype,
                                             output_scale_shape);
      } else {
        inputs.back().set_columnwise_data(nullptr, data_dtype, data_shape);
        inputs.back().set_columnwise_scale_inv(input_buffers.back().get(), scale_dtype,
                                               input_scale_shape);
        outputs.back().set_columnwise_data(nullptr, data_dtype, data_shape);
        outputs.back().set_columnwise_scale_inv(output_buffers.back().get(), scale_dtype,
                                                output_scale_shape);
      }
      outputs.back().set_with_gemm_swizzled_scales(true);
      input_handles.push_back(inputs.back().data());
      output_handles.push_back(outputs.back().data());
    }

    const auto launch = [&](cudaStream_t stream) {
      if (num_tensors == 1) {
        nvte_swizzle_scaling_factors(input_handles.front(), output_handles.front(), stream);
      } else if (unchecked) {
        nvte_multi_tensor_swizzle_scaling_factors_unchecked(
            input_handles.data(), output_handles.data(), num_tensors, stream);
      } else {
        nvte_multi_tensor_swizzle_scaling_factors(input_handles.data(), output_handles.data(),
                                                 num_tensors, stream);
      }
    };
    launch(0);
    NVTE_CHECK_CUDA(cudaDeviceSynchronize());
    if (mixed_padding) {
      cudaStream_t stream;
      NVTE_CHECK_CUDA(cudaStreamCreate(&stream));
      NVTE_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
      launch(stream);
      cudaGraph_t graph;
      NVTE_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
      size_t num_nodes = 0;
      NVTE_CHECK_CUDA(cudaGraphGetNodes(graph, nullptr, &num_nodes));
      std::vector<cudaGraphNode_t> nodes(num_nodes);
      NVTE_CHECK_CUDA(cudaGraphGetNodes(graph, nodes.data(), &num_nodes));
      size_t num_kernels = 0;
      for (const auto node : nodes) {
        cudaGraphNodeType node_type;
        NVTE_CHECK_CUDA(cudaGraphNodeGetType(node, &node_type));
        num_kernels += node_type == cudaGraphNodeTypeKernel;
      }
      NVTE_CHECK_CUDA(cudaGraphDestroy(graph));
      NVTE_CHECK_CUDA(cudaStreamDestroy(stream));
      const size_t num_padded = num_tensors / 2;
      const size_t num_unpadded = num_tensors - num_padded;
      EXPECT_EQ(num_kernels, divide_round_up(num_padded, size_t{64}) +
                                 divide_round_up(num_unpadded, size_t{64}));
    }
    for (size_t tensor_index = 0; tensor_index < num_tensors; ++tensor_index) {
      std::vector<uint8_t> actual(output_size);
      NVTE_CHECK_CUDA(cudaMemcpy(actual.data(), output_buffers[tensor_index].get(), output_size,
                                 cudaMemcpyDeviceToHost));
      compareResults("unpadded_outer_dim_" + std::to_string(tensor_index), actual.data(),
                     references[tensor_index].data(), output_size);
    }
  }
};

TEST_P(SwizzleUnpaddedOuterDimTestSuite, SingleTensor) { Run(1); }

TEST_P(SwizzleUnpaddedOuterDimTestSuite, MultiTensor) {
  Run(4);
  Run(65);
}

TEST_P(SwizzleUnpaddedOuterDimTestSuite, MultiTensorUnchecked) {
  Run(4, true);
  Run(65, true);
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest, SwizzleUnpaddedOuterDimTestSuite,
    ::testing::Combine(
        ::testing::ValuesIn(std::vector<std::pair<size_t, size_t>>{
            {32, 32}, {160, 96}, {4063, 96}, {4192, 2016}, {160, 8096}, {8096, 160}}),
        ::testing::Values(NVTE_MXFP8_1D_SCALING, NVTE_NVFP4_1D_SCALING), ::testing::Bool()),
    [](const testing::TestParamInfo<SwizzleUnpaddedOuterDimTestSuite::ParamType>& info) {
      const auto& shape = std::get<0>(info.param);
      const auto scaling_mode = std::get<1>(info.param);
      const auto rowwise = std::get<2>(info.param);
      return "M" + std::to_string(shape.first) + "_K" + std::to_string(shape.second) +
             (scaling_mode == NVTE_NVFP4_1D_SCALING ? "_NVFP4" : "_MXFP8") +
             (rowwise ? "_rowwise" : "_columnwise");
    });

class SwizzleMixedPaddingTestSuite : public SwizzleUnpaddedOuterDimTestSuite {};

TEST_P(SwizzleMixedPaddingTestSuite, MultiTensor) {
  for (const size_t num_tensors : {64, 65, 129, 130}) {
    Run(num_tensors, false, true);
  }
}

TEST_P(SwizzleMixedPaddingTestSuite, MultiTensorUnchecked) {
  for (const size_t num_tensors : {64, 65, 129, 130}) {
    Run(num_tensors, true, true);
  }
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest, SwizzleMixedPaddingTestSuite,
    ::testing::Combine(::testing::Values(std::pair<size_t, size_t>{160, 96}),
                       ::testing::Values(NVTE_MXFP8_1D_SCALING, NVTE_NVFP4_1D_SCALING),
                       ::testing::Bool()));

void performTestSwizzleNVFP4(const size_t M, const size_t K, bool rowwise) {
  using namespace test;
  constexpr size_t BLOCK_SIZE = 16;

  const std::vector<size_t> shape{M, K};
  Tensor input("input", shape, DType::kFloat4E2M1, rowwise, !rowwise, NVTE_NVFP4_1D_SCALING);
  Tensor output("output", shape, DType::kFloat4E2M1, rowwise, !rowwise, NVTE_NVFP4_1D_SCALING);
  output.set_with_gemm_swizzled_scales(true);
  if (rowwise) {
    input.fill_uniform_rowwise_scale_inv();
  } else {
    input.fill_uniform_columnwise_scale_inv();
  }

  const NVTEShape scale_shape =
      rowwise ? input.rowwise_scale_inv_shape() : input.columnwise_scale_inv_shape();
  uint8_t *input_scales = rowwise ? input.rowwise_cpu_scale_inv_ptr<uint8_t>()
                                  : input.columnwise_cpu_scale_inv_ptr<uint8_t>();
  const size_t original_rows = rowwise ? M : K;
  const size_t original_cols =
      rowwise ? divide_round_up(K, BLOCK_SIZE) : divide_round_up(M, BLOCK_SIZE);
  set_scale_inv_padding(input_scales, scale_shape.data[0], scale_shape.data[1], original_rows,
                        original_cols, 0xFF);
  std::vector<uint8_t> reference_input(
      input_scales, input_scales + scale_shape.data[0] * scale_shape.data[1]);
  zero_scale_inv_padding(reference_input.data(), scale_shape.data[0], scale_shape.data[1],
                         original_rows, original_cols);
  input.from_cpu();

  std::vector<uint8_t> reference(scale_shape.data[0] * scale_shape.data[1]);
  compute_ref_swizzle<128, 4, true>(reference_input.data(), reference.data(), scale_shape.data[0],
                                    scale_shape.data[1]);
  nvte_swizzle_scaling_factors(input.data(), output.data(), 0);
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  output.to_cpu();

  const uint8_t *actual = rowwise ? output.rowwise_cpu_scale_inv_ptr<uint8_t>()
                                  : output.columnwise_cpu_scale_inv_ptr<uint8_t>();
  compareResults("nvfp4_swizzle", actual, reference.data(), reference.size());
}

TEST(SwizzleTest, NVFP4FullWidthChunkAndFallback) {
  performTestSwizzleNVFP4(128, 128, true);
  performTestSwizzleNVFP4(128, 128, false);
  performTestSwizzleNVFP4(160, 96, true);      // Padding in both scale dimensions.
  performTestSwizzleNVFP4(160, 96, false);     // Transposed padding in both scale dimensions.
  performTestSwizzleNVFP4(128, 3584, true);    // 28.5 KiB, 1 tile: rowwise full-width kernel.
  performTestSwizzleNVFP4(2048, 3584, true);   // 28.5 KiB, 16 tiles: rowwise full-width kernel.
  performTestSwizzleNVFP4(2176, 3584, true);   // 28.5 KiB, 17 tiles: regular fallback.
  performTestSwizzleNVFP4(128, 4032, true);    // 31.5 KiB: regular fallback.
  performTestSwizzleNVFP4(128, 4096, true);    // 32.5 KiB: regular fallback.
  performTestSwizzleNVFP4(3584, 128, false);   // 28.5 KiB, 1 tile: transposed full-width kernel.
  performTestSwizzleNVFP4(3584, 2048, false);  // 28.5 KiB, 16 tiles: transposed full-width kernel.
  performTestSwizzleNVFP4(3584, 2176, false);  // 28.5 KiB, 17 tiles: regular fallback.
  performTestSwizzleNVFP4(4032, 128, false);   // 31.5 KiB: regular fallback.
  performTestSwizzleNVFP4(4096, 128, false);   // 32.5 KiB: regular fallback.
}

constexpr size_t kAlignmentTestM = 128;
constexpr size_t kAlignmentTestK = 128;
constexpr size_t kAlignmentTestBlockSize = 32;
constexpr size_t kAlignmentOffsetBytes = 4;

void performTestRejectUnalignedMXFP8Scales(bool rowwise, bool offset_input) {
  using namespace test;
  constexpr size_t kDataSize = kAlignmentTestM * kAlignmentTestK;
  constexpr size_t kScaleSize = kDataSize / kAlignmentTestBlockSize;
  auto input_data = cuda_alloc<uint8_t>(kDataSize);
  auto output_data = cuda_alloc<uint8_t>(kDataSize);
  auto input_storage = cuda_alloc<uint8_t>(kScaleSize + kAlignmentOffsetBytes);
  auto output_storage = cuda_alloc<uint8_t>(kScaleSize + kAlignmentOffsetBytes);
  uint8_t* input_scales = input_storage.get() + (offset_input ? kAlignmentOffsetBytes : 0);
  uint8_t* output_scales = output_storage.get() + (offset_input ? 0 : kAlignmentOffsetBytes);
  TensorWrapper input(NVTE_MXFP8_1D_SCALING);
  TensorWrapper output(NVTE_MXFP8_1D_SCALING);
  const std::vector<size_t> data_shape{kAlignmentTestM, kAlignmentTestK};
  const std::vector<size_t> scale_shape =
      rowwise ? std::vector<size_t>{kAlignmentTestM, kAlignmentTestK / kAlignmentTestBlockSize}
              : std::vector<size_t>{kAlignmentTestM / kAlignmentTestBlockSize, kAlignmentTestK};
  if (rowwise) {
    input.set_rowwise_data(input_data.get(), DType::kFloat8E4M3, data_shape);
    input.set_rowwise_scale_inv(input_scales, DType::kFloat8E8M0, scale_shape);
    output.set_rowwise_data(output_data.get(), DType::kFloat8E4M3, data_shape);
    output.set_rowwise_scale_inv(output_scales, DType::kFloat8E8M0, scale_shape);
  } else {
    input.set_columnwise_data(input_data.get(), DType::kFloat8E4M3, data_shape);
    input.set_columnwise_scale_inv(input_scales, DType::kFloat8E8M0, scale_shape);
    output.set_columnwise_data(output_data.get(), DType::kFloat8E4M3, data_shape);
    output.set_columnwise_scale_inv(output_scales, DType::kFloat8E8M0, scale_shape);
  }
  output.set_with_gemm_swizzled_scales(true);
  EXPECT_THROW(nvte_swizzle_scaling_factors(input.data(), output.data(), 0), std::runtime_error);
}

TEST(SwizzleTest, RejectUnalignedMXFP8ScaleBuffers) {
  for (bool rowwise : {true, false}) {
    performTestRejectUnalignedMXFP8Scales(rowwise, true);
    performTestRejectUnalignedMXFP8Scales(rowwise, false);
  }
}

TEST(SwizzleTest, RejectUnalignedMultiMXFP8ScaleBuffers) {
  using namespace test;
  constexpr size_t kNumTensors = 2;
  constexpr size_t kDataSize = kAlignmentTestM * kAlignmentTestK;
  constexpr size_t kScaleSize = kDataSize / kAlignmentTestBlockSize;
  const std::vector<size_t> data_shape{kAlignmentTestM, kAlignmentTestK};
  const std::vector<size_t> scale_shape{kAlignmentTestM,
                                        kAlignmentTestK / kAlignmentTestBlockSize};
  for (bool offset_input : {true, false}) {
    std::vector<CudaPtr<uint8_t>> input_data, output_data, input_storage, output_storage;
    std::vector<TensorWrapper> input_tensors, output_tensors;
    std::vector<NVTETensor> inputs, outputs;
    input_tensors.reserve(kNumTensors);
    output_tensors.reserve(kNumTensors);
    for (size_t i = 0; i < kNumTensors; i++) {
      input_data.push_back(cuda_alloc<uint8_t>(kDataSize));
      output_data.push_back(cuda_alloc<uint8_t>(kDataSize));
      input_storage.push_back(cuda_alloc<uint8_t>(kScaleSize + kAlignmentOffsetBytes));
      output_storage.push_back(cuda_alloc<uint8_t>(kScaleSize + kAlignmentOffsetBytes));
      uint8_t* input_scales =
          input_storage.back().get() + (i == 0 && offset_input ? kAlignmentOffsetBytes : 0);
      uint8_t* output_scales =
          output_storage.back().get() + (i == 0 && !offset_input ? kAlignmentOffsetBytes : 0);
      input_tensors.emplace_back(NVTE_MXFP8_1D_SCALING);
      output_tensors.emplace_back(NVTE_MXFP8_1D_SCALING);
      input_tensors.back().set_rowwise_data(input_data.back().get(), DType::kFloat8E4M3,
                                            data_shape);
      input_tensors.back().set_rowwise_scale_inv(input_scales, DType::kFloat8E8M0, scale_shape);
      output_tensors.back().set_rowwise_data(output_data.back().get(), DType::kFloat8E4M3,
                                             data_shape);
      output_tensors.back().set_rowwise_scale_inv(output_scales, DType::kFloat8E8M0, scale_shape);
      output_tensors.back().set_with_gemm_swizzled_scales(true);
      inputs.push_back(input_tensors.back().data());
      outputs.push_back(output_tensors.back().data());
    }
    EXPECT_THROW(
        nvte_multi_tensor_swizzle_scaling_factors(inputs.data(), outputs.data(), inputs.size(), 0),
        std::runtime_error);
  }
}

void performTestGroupedSwizzleMXFP8(const int num_tensors, const size_t M, const size_t K) {
  using namespace transformer_engine;
  using namespace test;

  std::vector<std::unique_ptr<Tensor>> input_tensors;
  std::vector<std::unique_ptr<Tensor>> output_tensors;
  std::vector<Tensor*> input_ptrs;
  std::vector<Tensor*> output_ptrs;
  input_tensors.reserve(num_tensors);
  output_tensors.reserve(num_tensors);
  input_ptrs.reserve(num_tensors);
  output_ptrs.reserve(num_tensors);

  constexpr size_t BLOCK_SIZE = 32;
  const std::vector<size_t> shape{M, K};
  for (int i = 0; i < num_tensors; ++i) {
    auto input = std::make_unique<Tensor>("input_" + std::to_string(i), shape,
                                          DType::kFloat8E4M3, true, true,
                                          NVTE_MXFP8_1D_SCALING);
    auto output = std::make_unique<Tensor>("output_" + std::to_string(i), shape,
                                           DType::kFloat8E4M3, true, true,
                                           NVTE_MXFP8_1D_SCALING);
    fillUniform(input.get());
    fillUniform(output.get());

    // The grouped swizzle kernel zeroes scale_inv elements that fall
    // outside the original (unpadded) dimensions.  Mirror that in the
    // per-tensor CPU buffers so the CPU reference produces identical output.
    input->to_cpu();
    const NVTEShape rs = input->rowwise_scale_inv_shape();
    zero_scale_inv_padding(input->rowwise_cpu_scale_inv_ptr<uint8_t>(),
                           rs.data[0], rs.data[1],
                           M, divide_round_up(K, BLOCK_SIZE));
    const NVTEShape cs = input->columnwise_scale_inv_shape();
    zero_scale_inv_padding(input->columnwise_cpu_scale_inv_ptr<uint8_t>(),
                           cs.data[0], cs.data[1],
                           divide_round_up(M, BLOCK_SIZE), K);
    input->from_cpu();

    input_ptrs.push_back(input.get());
    output_ptrs.push_back(output.get());
    input_tensors.emplace_back(std::move(input));
    output_tensors.emplace_back(std::move(output));
  }

  GroupedBuffers grouped_input = build_grouped_tensor(input_ptrs, NVTE_MXFP8_1D_SCALING);
  GroupedBuffers grouped_output = build_grouped_tensor(output_ptrs, NVTE_MXFP8_1D_SCALING);
  const uint8_t input_swizzled = 0;
  nvte_set_grouped_tensor_param(grouped_input.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &input_swizzled, sizeof(input_swizzled));
  const uint8_t output_swizzled = 1;
  nvte_set_grouped_tensor_param(grouped_output.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &output_swizzled, sizeof(output_swizzled));

  const NVTEShape row_shape = input_tensors[0]->rowwise_scale_inv_shape();
  const NVTEShape col_shape = input_tensors[0]->columnwise_scale_inv_shape();
  const size_t row_numel = row_shape.data[0] * row_shape.data[1];
  const size_t col_numel = col_shape.data[0] * col_shape.data[1];

  NVTE_CHECK_CUDA(cudaMemset(grouped_output.scale_inv.get(), 0, num_tensors * row_numel));
  NVTE_CHECK_CUDA(cudaMemset(grouped_output.columnwise_scale_inv.get(), 0, num_tensors * col_numel));

  nvte_swizzle_grouped_scaling_factors(grouped_input.get_handle(),
                                       grouped_output.get_handle(), 0);

  std::vector<uint8_t> output_row(num_tensors * row_numel);
  std::vector<uint8_t> output_col(num_tensors * col_numel);
  NVTE_CHECK_CUDA(cudaMemcpy(output_row.data(), grouped_output.scale_inv.get(),
                             output_row.size(), cudaMemcpyDeviceToHost));
  NVTE_CHECK_CUDA(cudaMemcpy(output_col.data(), grouped_output.columnwise_scale_inv.get(),
                             output_col.size(), cudaMemcpyDeviceToHost));

  std::vector<uint8_t> ref_row(num_tensors * row_numel);
  std::vector<uint8_t> ref_col(num_tensors * col_numel);
  for (int i = 0; i < num_tensors; ++i) {
    compute_ref_swizzle<128, 4, true>(input_tensors[i]->rowwise_cpu_scale_inv_ptr<uint8_t>(),
                                      ref_row.data() + i * row_numel,
                                      row_shape.data[0], row_shape.data[1]);
    compute_ref_swizzle<128, 4, false>(
        input_tensors[i]->columnwise_cpu_scale_inv_ptr<uint8_t>(),
        ref_col.data() + i * col_numel,
        col_shape.data[1], col_shape.data[0]);
  }

  compareResults("grouped_swizzle_rowwise", output_row.data(), ref_row.data(),
                 num_tensors * row_numel);
  compareResults("grouped_swizzle_colwise", output_col.data(), ref_col.data(),
                 num_tensors * col_numel);
}

// nvte_swizzle_scaling_factors_noop leaves the output untouched when noop holds 1 and
// matches the reference swizzle when it holds 0.
void performTestSwizzle1DNoop(const int num_tiles_M, const int num_tiles_K, const bool rowwise) {
  using namespace test;

  const int SF_MODE_X = rowwise ? 1 : 32;
  const int SF_MODE_Y = rowwise ? 32 : 1;
  const size_t M = num_tiles_M * MAT_TILE_DIM_M;
  const size_t K = num_tiles_K * MAT_TILE_DIM_K;
  const auto data_shape = std::vector<size_t>{M, K};
  const auto scale_shape =
      std::vector<size_t>{data_shape[0] / SF_MODE_X, data_shape[1] / SF_MODE_Y};
  const size_t num_scales = scale_shape[0] * scale_shape[1];

  Tensor input("input", data_shape, DType::kFloat8E4M3, rowwise, !rowwise, NVTE_MXFP8_1D_SCALING);
  Tensor output("output", data_shape, DType::kFloat8E4M3, rowwise, !rowwise, NVTE_MXFP8_1D_SCALING);
  output.set_with_gemm_swizzled_scales(true);
  fillUniform(&input);
  fillUniform(&output);
  output.to_cpu();
  auto output_scales = [&]() {
    return rowwise ? output.rowwise_cpu_scale_inv_ptr<uint8_t>()
                   : output.columnwise_cpu_scale_inv_ptr<uint8_t>();
  };
  std::vector<uint8_t> before(output_scales(), output_scales() + num_scales);

  Tensor noop("noop", std::vector<size_t>{1}, DType::kFloat32);
  auto set_noop = [&](float value) {
    ASSERT_EQ(cudaMemcpy(noop.rowwise_dptr(), &value, sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
  };

  set_noop(1.0f);
  nvte_swizzle_scaling_factors_noop(input.data(), output.data(), noop.data(), 0);
  cudaDeviceSynchronize();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  output.to_cpu();
  compareResults("output_noop", output_scales(), before.data(), num_scales);

  set_noop(0.0f);
  nvte_swizzle_scaling_factors_noop(input.data(), output.data(), noop.data(), 0);
  cudaDeviceSynchronize();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  output.to_cpu();
  std::unique_ptr<uint8_t[]> ref_output = std::make_unique<uint8_t[]>(num_scales);
  if (rowwise) {
    compute_ref_swizzle<128, 4, true>(input.rowwise_cpu_scale_inv_ptr<uint8_t>(), ref_output.get(),
                                      scale_shape[0], scale_shape[1]);
  } else {
    compute_ref_swizzle<128, 4, false>(input.columnwise_cpu_scale_inv_ptr<uint8_t>(),
                                       ref_output.get(), scale_shape[1], scale_shape[0]);
  }
  compareResults("output_swizzle", output_scales(), ref_output.get(), num_scales);
}

class SwizzleTestSuite
    : public ::testing::TestWithParam<
          std::tuple<std::pair<int, int>, std::pair<bool, bool>, bool>> {};

class SwizzleNoopTestSuite
    : public ::testing::TestWithParam<std::tuple<std::pair<int, int>, bool>> {};

TEST_P(SwizzleNoopTestSuite, TestSwizzleNoop) {
  const auto num_tiles = std::get<0>(GetParam());
  performTestSwizzle1DNoop(num_tiles.first, num_tiles.second, std::get<1>(GetParam()));
}

// The shapes cover the narrow (full-width) and wide row-wise kernels, and grids large
// enough to go through the multi-tensor launchers.
INSTANTIATE_TEST_SUITE_P(OperatorTest, SwizzleNoopTestSuite,
                         ::testing::Combine(::testing::Values(std::make_pair(1, 1),
                                                              std::make_pair(4, 8),
                                                              std::make_pair(16, 3),
                                                              std::make_pair(2, 64),
                                                              std::make_pair(256, 4)),
                                            ::testing::Values(true, false)),
                         [](const testing::TestParamInfo<SwizzleNoopTestSuite::ParamType>& info) {
                           return "ntiles" + std::to_string(std::get<0>(info.param).first) + "X" +
                                  std::to_string(std::get<0>(info.param).second) +
                                  (std::get<1>(info.param) ? "Rowwise" : "Colwise");
                         });

TEST_P(SwizzleTestSuite, TestSwizzle) {
    using namespace transformer_engine;
    using namespace test;

  const auto num_tiles = std::get<0>(GetParam());
  const auto scaling_mode = std::get<1>(GetParam());
  const auto transa = std::get<2>(GetParam());

  performTestSwizzle1D(num_tiles.first, num_tiles.second,
                       scaling_mode.first, scaling_mode.second,
                       transa);
}

class UnswizzleTestSuite : public ::testing::TestWithParam<std::tuple<std::pair<size_t, size_t>, std::pair<bool, bool>, bool>> {};

TEST_P(UnswizzleTestSuite, TestUnswizzle) {
    using namespace transformer_engine;
    using namespace test;

  const auto data_shape = std::get<0>(GetParam());
  const auto scaling_mode = std::get<1>(GetParam());
  const auto transa = std::get<2>(GetParam());

  performTestUnswizzle1D(data_shape.first, data_shape.second,
                         scaling_mode.first, scaling_mode.second,
                         transa);
}

void performTestGroupedUnswizzleMXFP8(const int num_tensors, const size_t M, const size_t K) {
  using namespace transformer_engine;
  using namespace test;

  std::vector<std::unique_ptr<Tensor>> input_tensors;
  std::vector<std::unique_ptr<Tensor>> output_tensors;
  std::vector<Tensor*> input_ptrs;
  std::vector<Tensor*> output_ptrs;
  input_tensors.reserve(num_tensors);
  output_tensors.reserve(num_tensors);
  input_ptrs.reserve(num_tensors);
  output_ptrs.reserve(num_tensors);

  const std::vector<size_t> shape{M, K};
  for (int i = 0; i < num_tensors; ++i) {
    auto input = std::make_unique<Tensor>("input_" + std::to_string(i), shape,
                                          DType::kFloat8E4M3, true, true,
                                          NVTE_MXFP8_1D_SCALING);
    auto output = std::make_unique<Tensor>("output_" + std::to_string(i), shape,
                                           DType::kFloat8E4M3, true, true,
                                           NVTE_MXFP8_1D_SCALING);
    fillUniform(input.get());
    fillUniform(output.get());

    input_ptrs.push_back(input.get());
    output_ptrs.push_back(output.get());
    input_tensors.emplace_back(std::move(input));
    output_tensors.emplace_back(std::move(output));
  }

  GroupedBuffers grouped_input = build_grouped_tensor(input_ptrs, NVTE_MXFP8_1D_SCALING);
  GroupedBuffers grouped_output = build_grouped_tensor(output_ptrs, NVTE_MXFP8_1D_SCALING);
  const uint8_t input_swizzled = 1;
  nvte_set_grouped_tensor_param(grouped_input.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &input_swizzled, sizeof(input_swizzled));
  const uint8_t output_swizzled = 0;
  nvte_set_grouped_tensor_param(grouped_output.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &output_swizzled, sizeof(output_swizzled));

  const NVTEShape row_shape = input_tensors[0]->rowwise_scale_inv_shape();
  const NVTEShape col_shape = input_tensors[0]->columnwise_scale_inv_shape();
  const size_t row_numel = row_shape.data[0] * row_shape.data[1];
  const size_t col_numel = col_shape.data[0] * col_shape.data[1];

  NVTE_CHECK_CUDA(cudaMemset(grouped_output.scale_inv.get(), 0, num_tensors * row_numel));
  NVTE_CHECK_CUDA(cudaMemset(grouped_output.columnwise_scale_inv.get(), 0, num_tensors * col_numel));

  nvte_unswizzle_grouped_scaling_factors(grouped_input.get_handle(),
                                         grouped_output.get_handle(), 0);

  std::vector<uint8_t> output_row(num_tensors * row_numel);
  std::vector<uint8_t> output_col(num_tensors * col_numel);
  NVTE_CHECK_CUDA(cudaMemcpy(output_row.data(), grouped_output.scale_inv.get(),
                             output_row.size(), cudaMemcpyDeviceToHost));
  NVTE_CHECK_CUDA(cudaMemcpy(output_col.data(), grouped_output.columnwise_scale_inv.get(),
                             output_col.size(), cudaMemcpyDeviceToHost));

  std::vector<uint8_t> ref_row(num_tensors * row_numel);
  std::vector<uint8_t> ref_col(num_tensors * col_numel);
  for (int i = 0; i < num_tensors; ++i) {
    compute_ref_unswizzle<128, 4, true>(input_tensors[i]->rowwise_cpu_scale_inv_ptr<uint8_t>(),
                                        ref_row.data() + i * row_numel,
                                        row_shape.data[0], row_shape.data[1]);
    compute_ref_unswizzle<128, 4, false>(
        input_tensors[i]->columnwise_cpu_scale_inv_ptr<uint8_t>(),
        ref_col.data() + i * col_numel,
        col_shape.data[1], col_shape.data[0]);
  }

  compareResults("grouped_unswizzle_rowwise", output_row.data(), ref_row.data(),
                 num_tensors * row_numel);
  compareResults("grouped_unswizzle_colwise", output_col.data(), ref_col.data(),
                 num_tensors * col_numel);
}

void performTestGroupedSwizzleUnswizzleRoundtrip(const int num_tensors, const size_t M,
                                                  const size_t K) {
  using namespace transformer_engine;
  using namespace test;

  constexpr size_t BLOCK_SIZE = 32;
  const std::vector<size_t> shape{M, K};

  std::vector<std::unique_ptr<Tensor>> orig_tensors, mid_tensors, final_tensors;
  std::vector<Tensor*> orig_ptrs, mid_ptrs, final_ptrs;
  orig_tensors.reserve(num_tensors);
  mid_tensors.reserve(num_tensors);
  final_tensors.reserve(num_tensors);

  for (int i = 0; i < num_tensors; ++i) {
    auto orig = std::make_unique<Tensor>("orig_" + std::to_string(i), shape,
                                         DType::kFloat8E4M3, true, true, NVTE_MXFP8_1D_SCALING);
    auto mid = std::make_unique<Tensor>("mid_" + std::to_string(i), shape,
                                        DType::kFloat8E4M3, true, true, NVTE_MXFP8_1D_SCALING);
    auto fin = std::make_unique<Tensor>("fin_" + std::to_string(i), shape,
                                        DType::kFloat8E4M3, true, true, NVTE_MXFP8_1D_SCALING);
    fillUniform(orig.get());

    // Zero padding so the round-trip comparison is exact.
    orig->to_cpu();
    const NVTEShape rs = orig->rowwise_scale_inv_shape();
    zero_scale_inv_padding(orig->rowwise_cpu_scale_inv_ptr<uint8_t>(),
                           rs.data[0], rs.data[1],
                           M, divide_round_up(K, BLOCK_SIZE));
    const NVTEShape cs = orig->columnwise_scale_inv_shape();
    zero_scale_inv_padding(orig->columnwise_cpu_scale_inv_ptr<uint8_t>(),
                           cs.data[0], cs.data[1],
                           divide_round_up(M, BLOCK_SIZE), K);
    orig->from_cpu();

    orig_ptrs.push_back(orig.get());
    mid_ptrs.push_back(mid.get());
    final_ptrs.push_back(fin.get());
    orig_tensors.emplace_back(std::move(orig));
    mid_tensors.emplace_back(std::move(mid));
    final_tensors.emplace_back(std::move(fin));
  }

  GroupedBuffers grouped_orig = build_grouped_tensor(orig_ptrs, NVTE_MXFP8_1D_SCALING);
  GroupedBuffers grouped_mid = build_grouped_tensor(mid_ptrs, NVTE_MXFP8_1D_SCALING);
  GroupedBuffers grouped_fin = build_grouped_tensor(final_ptrs, NVTE_MXFP8_1D_SCALING);

  const NVTEShape row_shape = orig_tensors[0]->rowwise_scale_inv_shape();
  const NVTEShape col_shape = orig_tensors[0]->columnwise_scale_inv_shape();
  const size_t row_numel = row_shape.data[0] * row_shape.data[1];
  const size_t col_numel = col_shape.data[0] * col_shape.data[1];

  const uint8_t no_swizzle = 0, has_swizzle = 1;
  nvte_set_grouped_tensor_param(grouped_orig.get_handle(), kNVTEGroupedWithGEMMSwizzledScales,
                                &no_swizzle, sizeof(no_swizzle));
  nvte_set_grouped_tensor_param(grouped_mid.get_handle(), kNVTEGroupedWithGEMMSwizzledScales,
                                &has_swizzle, sizeof(has_swizzle));
  nvte_set_grouped_tensor_param(grouped_fin.get_handle(), kNVTEGroupedWithGEMMSwizzledScales,
                                &no_swizzle, sizeof(no_swizzle));

  NVTE_CHECK_CUDA(cudaMemset(grouped_mid.scale_inv.get(), 0, num_tensors * row_numel));
  NVTE_CHECK_CUDA(cudaMemset(grouped_mid.columnwise_scale_inv.get(), 0, num_tensors * col_numel));
  NVTE_CHECK_CUDA(cudaMemset(grouped_fin.scale_inv.get(), 0, num_tensors * row_numel));
  NVTE_CHECK_CUDA(cudaMemset(grouped_fin.columnwise_scale_inv.get(), 0, num_tensors * col_numel));

  nvte_swizzle_grouped_scaling_factors(grouped_orig.get_handle(), grouped_mid.get_handle(), 0);
  nvte_unswizzle_grouped_scaling_factors(grouped_mid.get_handle(), grouped_fin.get_handle(), 0);

  std::vector<uint8_t> result_row(num_tensors * row_numel);
  std::vector<uint8_t> result_col(num_tensors * col_numel);
  NVTE_CHECK_CUDA(cudaMemcpy(result_row.data(), grouped_fin.scale_inv.get(),
                             result_row.size(), cudaMemcpyDeviceToHost));
  NVTE_CHECK_CUDA(cudaMemcpy(result_col.data(), grouped_fin.columnwise_scale_inv.get(),
                             result_col.size(), cudaMemcpyDeviceToHost));

  std::vector<uint8_t> ref_row(num_tensors * row_numel);
  std::vector<uint8_t> ref_col(num_tensors * col_numel);
  for (int i = 0; i < num_tensors; ++i) {
    memcpy(ref_row.data() + i * row_numel,
           orig_tensors[i]->rowwise_cpu_scale_inv_ptr<uint8_t>(), row_numel);
    memcpy(ref_col.data() + i * col_numel,
           orig_tensors[i]->columnwise_cpu_scale_inv_ptr<uint8_t>(), col_numel);
  }

  compareResults("grouped_roundtrip_rowwise", result_row.data(), ref_row.data(),
                 num_tensors * row_numel);
  compareResults("grouped_roundtrip_colwise", result_col.data(), ref_col.data(),
                 num_tensors * col_numel);
}

void performTestGroupedSwizzleMXFP8Variable(const std::vector<std::pair<size_t, size_t>>& shapes) {
  using namespace transformer_engine;
  using namespace test;

  int num_tensors = shapes.size();
  std::vector<std::unique_ptr<Tensor>> input_tensors;
  std::vector<std::unique_ptr<Tensor>> output_tensors;
  std::vector<Tensor*> input_ptrs;
  std::vector<Tensor*> output_ptrs;
  input_tensors.reserve(num_tensors);
  output_tensors.reserve(num_tensors);
  input_ptrs.reserve(num_tensors);
  output_ptrs.reserve(num_tensors);

  constexpr size_t BLOCK_SIZE = 32;
  for (int i = 0; i < num_tensors; ++i) {
    const std::vector<size_t> shape{shapes[i].first, shapes[i].second};
    auto input = std::make_unique<Tensor>("input_" + std::to_string(i), shape,
                                          DType::kFloat8E4M3, true, true,
                                          NVTE_MXFP8_1D_SCALING);
    auto output = std::make_unique<Tensor>("output_" + std::to_string(i), shape,
                                           DType::kFloat8E4M3, true, true,
                                           NVTE_MXFP8_1D_SCALING);
    fillUniform(input.get());
    fillUniform(output.get());

    // Zero padding
    input->to_cpu();
    const NVTEShape rs = input->rowwise_scale_inv_shape();
    zero_scale_inv_padding(input->rowwise_cpu_scale_inv_ptr<uint8_t>(),
                           rs.data[0], rs.data[1],
                           shapes[i].first, (shapes[i].second + BLOCK_SIZE - 1) / BLOCK_SIZE);
    const NVTEShape cs = input->columnwise_scale_inv_shape();
    zero_scale_inv_padding(input->columnwise_cpu_scale_inv_ptr<uint8_t>(),
                           cs.data[0], cs.data[1],
                           (shapes[i].first + BLOCK_SIZE - 1) / BLOCK_SIZE, shapes[i].second);
    input->from_cpu();

    input_ptrs.push_back(input.get());
    output_ptrs.push_back(output.get());
    input_tensors.emplace_back(std::move(input));
    output_tensors.emplace_back(std::move(output));
  }

  GroupedBuffers grouped_input = build_grouped_tensor(input_ptrs, NVTE_MXFP8_1D_SCALING);
  GroupedBuffers grouped_output = build_grouped_tensor(output_ptrs, NVTE_MXFP8_1D_SCALING);

  const uint8_t input_swizzled = 0;
  nvte_set_grouped_tensor_param(grouped_input.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &input_swizzled, sizeof(input_swizzled));
  const uint8_t output_swizzled = 1;
  nvte_set_grouped_tensor_param(grouped_output.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &output_swizzled, sizeof(output_swizzled));

  nvte_swizzle_grouped_scaling_factors(grouped_input.get_handle(),
                                       grouped_output.get_handle(),
                                       0);

  cudaDeviceSynchronize();
  NVTE_CHECK_CUDA(cudaGetLastError());

  // Verification
  size_t row_offset = 0;
  size_t col_offset = 0;
  for (int i = 0; i < num_tensors; ++i) {
    const NVTEShape row_shape = input_tensors[i]->rowwise_scale_inv_shape();
    const NVTEShape col_shape = input_tensors[i]->columnwise_scale_inv_shape();
    const size_t row_numel = row_shape.data[0] * row_shape.data[1];
    const size_t col_numel = col_shape.data[0] * col_shape.data[1];

    std::vector<uint8_t> output_row_host(row_numel);
    std::vector<uint8_t> output_col_host(col_numel);
    NVTE_CHECK_CUDA(cudaMemcpy(output_row_host.data(),
                               static_cast<uint8_t*>(grouped_output.scale_inv.get()) + row_offset,
                               row_numel, cudaMemcpyDeviceToHost));
    NVTE_CHECK_CUDA(cudaMemcpy(output_col_host.data(),
                               static_cast<uint8_t*>(grouped_output.columnwise_scale_inv.get()) + col_offset,
                               col_numel, cudaMemcpyDeviceToHost));

    std::vector<uint8_t> ref_row(row_numel);
    std::vector<uint8_t> ref_col(col_numel);
    compute_ref_swizzle<128, 4, true>(input_tensors[i]->rowwise_cpu_scale_inv_ptr<uint8_t>(),
                                      ref_row.data(),
                                      row_shape.data[0], row_shape.data[1]);
    compute_ref_swizzle<128, 4, false>(
        input_tensors[i]->columnwise_cpu_scale_inv_ptr<uint8_t>(),
        ref_col.data(),
        col_shape.data[1], col_shape.data[0]);

    compareResults("grouped_swizzle_variable_rowwise_" + std::to_string(i),
                   output_row_host.data(), ref_row.data(), row_numel);
    compareResults("grouped_swizzle_variable_colwise_" + std::to_string(i),
                   output_col_host.data(), ref_col.data(), col_numel);

    row_offset += row_numel;
    col_offset += col_numel;
  }
}

class SwizzleGroupedVariableTestSuite
    : public ::testing::TestWithParam<std::vector<std::pair<size_t, size_t>>> {};

TEST_P(SwizzleGroupedVariableTestSuite, TestGroupedSwizzleMXFP8Variable) {
  const auto shapes = GetParam();
  performTestGroupedSwizzleMXFP8Variable(shapes);
}

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  SwizzleGroupedVariableTestSuite,
  ::testing::Values(
    // Case 1: num_tensors = 1 (n+3 = 4, even). Check simple alignment.
    std::vector<std::pair<size_t, size_t>>{{1024, 1024}},

    // Case 2: num_tensors = 2 (n+3 = 5, odd). Forces padding logic to trigger.
    std::vector<std::pair<size_t, size_t>>{{128, 128}, {256, 256}},

    // Case 3: Mixed small/irregular shapes.
    std::vector<std::pair<size_t, size_t>>{{200, 160}, {33, 64}, {1, 32}},

    // Case 4: Large workload to verify persistent grid
    std::vector<std::pair<size_t, size_t>>(10, {4096, 4096}),

    // Case 5: Variable M, Uniform K (Semi-variable)
    std::vector<std::pair<size_t, size_t>>{{128, 256}, {512, 256}, {64, 256}},

    // Case 6: Uniform M, Variable K (Semi-variable)
    std::vector<std::pair<size_t, size_t>>{{512, 128}, {512, 1024}, {512, 32}}
  ),
  [](const testing::TestParamInfo<SwizzleGroupedVariableTestSuite::ParamType>& info) {
    return "VariableShapes_" + std::to_string(info.index) + "_N" + std::to_string(info.param.size());
  }
);

void performTestGroupedSwizzleNVFP4(const std::vector<std::pair<size_t, size_t>>& shapes) {
  using namespace transformer_engine;
  using namespace test;

  const int num_tensors = shapes.size();
  std::vector<std::unique_ptr<Tensor>> input_tensors;
  std::vector<std::unique_ptr<Tensor>> output_tensors;
  std::vector<Tensor*> input_ptrs;
  std::vector<Tensor*> output_ptrs;

  constexpr size_t BLOCK_SIZE = 16;
  for (int i = 0; i < num_tensors; ++i) {
    const auto [M, K] = shapes[i];
    const std::vector<size_t> shape{M, K};
    auto input = std::make_unique<Tensor>("input_" + std::to_string(i), shape,
                                          DType::kFloat4E2M1, true, true,
                                          NVTE_NVFP4_1D_SCALING);
    auto output = std::make_unique<Tensor>("output_" + std::to_string(i), shape,
                                           DType::kFloat4E2M1, true, true,
                                           NVTE_NVFP4_1D_SCALING);
    input->fill_uniform_rowwise_scale_inv();
    input->fill_uniform_columnwise_scale_inv();

    // NVFP4 column-wise scales belong to the transposed data, so both
    // directions are row-major with the quantized dimension last.
    const NVTEShape rs = input->rowwise_scale_inv_shape();
    zero_scale_inv_padding(input->rowwise_cpu_scale_inv_ptr<uint8_t>(), rs.data[0], rs.data[1],
                           M, divide_round_up(K, BLOCK_SIZE));
    const NVTEShape cs = input->columnwise_scale_inv_shape();
    zero_scale_inv_padding(input->columnwise_cpu_scale_inv_ptr<uint8_t>(), cs.data[0],
                           cs.data[1], K, divide_round_up(M, BLOCK_SIZE));
    input->from_cpu();

    input_ptrs.push_back(input.get());
    output_ptrs.push_back(output.get());
    input_tensors.emplace_back(std::move(input));
    output_tensors.emplace_back(std::move(output));
  }

  GroupedBuffers grouped_input = build_grouped_tensor(input_ptrs, NVTE_NVFP4_1D_SCALING);
  GroupedBuffers grouped_output = build_grouped_tensor(output_ptrs, NVTE_NVFP4_1D_SCALING);
  // build_grouped_tensor pads variable-shape FP4 data between tensors, but the grouped
  // tensor checks expect exactly the logical size. The swizzle only reads scales.
  for (GroupedBuffers* grouped : {&grouped_input, &grouped_output}) {
    size_t numel = grouped->logical_shape.data[0] * grouped->logical_shape.data[1];
    const NVTEShape flat_shape = nvte_make_shape(&numel, 1);
    NVTEBasicTensor row{grouped->data.get(), kNVTEFloat4E2M1, flat_shape};
    NVTEBasicTensor col{grouped->columnwise_data.get(), kNVTEFloat4E2M1, flat_shape};
    nvte_set_grouped_tensor_param(grouped->get_handle(), kNVTEGroupedRowwiseData, &row,
                                  sizeof(row));
    nvte_set_grouped_tensor_param(grouped->get_handle(), kNVTEGroupedColumnwiseData, &col,
                                  sizeof(col));
  }
  const uint8_t input_swizzled = 0;
  nvte_set_grouped_tensor_param(grouped_input.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &input_swizzled, sizeof(input_swizzled));
  const uint8_t output_swizzled = 1;
  nvte_set_grouped_tensor_param(grouped_output.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &output_swizzled, sizeof(output_swizzled));

  size_t row_total = 0;
  size_t col_total = 0;
  for (const auto& t : input_tensors) {
    const NVTEShape rs = t->rowwise_scale_inv_shape();
    const NVTEShape cs = t->columnwise_scale_inv_shape();
    row_total += rs.data[0] * rs.data[1];
    col_total += cs.data[0] * cs.data[1];
  }
  NVTE_CHECK_CUDA(cudaMemset(grouped_output.scale_inv.get(), 0, row_total));
  NVTE_CHECK_CUDA(cudaMemset(grouped_output.columnwise_scale_inv.get(), 0, col_total));

  nvte_swizzle_grouped_scaling_factors(grouped_input.get_handle(),
                                       grouped_output.get_handle(), 0);
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<uint8_t> output_row(row_total);
  std::vector<uint8_t> output_col(col_total);
  NVTE_CHECK_CUDA(cudaMemcpy(output_row.data(), grouped_output.scale_inv.get(), row_total,
                             cudaMemcpyDeviceToHost));
  NVTE_CHECK_CUDA(cudaMemcpy(output_col.data(), grouped_output.columnwise_scale_inv.get(),
                             col_total, cudaMemcpyDeviceToHost));

  std::vector<uint8_t> ref_row(row_total);
  std::vector<uint8_t> ref_col(col_total);
  size_t row_offset = 0;
  size_t col_offset = 0;
  for (const auto& t : input_tensors) {
    const NVTEShape rs = t->rowwise_scale_inv_shape();
    const NVTEShape cs = t->columnwise_scale_inv_shape();
    compute_ref_swizzle<128, 4, true>(t->rowwise_cpu_scale_inv_ptr<uint8_t>(),
                                      ref_row.data() + row_offset, rs.data[0], rs.data[1]);
    compute_ref_swizzle<128, 4, true>(t->columnwise_cpu_scale_inv_ptr<uint8_t>(),
                                      ref_col.data() + col_offset, cs.data[0], cs.data[1]);
    row_offset += rs.data[0] * rs.data[1];
    col_offset += cs.data[0] * cs.data[1];
  }

  compareResults("grouped_swizzle_nvfp4_rowwise", output_row.data(), ref_row.data(), row_total);
  compareResults("grouped_swizzle_nvfp4_colwise", output_col.data(), ref_col.data(), col_total);
}

class SwizzleGroupedNVFP4TestSuite
    : public ::testing::TestWithParam<std::vector<std::pair<size_t, size_t>>> {};

TEST_P(SwizzleGroupedNVFP4TestSuite, TestGroupedSwizzleNVFP4) {
  performTestGroupedSwizzleNVFP4(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  SwizzleGroupedNVFP4TestSuite,
  ::testing::Values(
    // Uniform shapes
    std::vector<std::pair<size_t, size_t>>(4, {128, 128}),
    std::vector<std::pair<size_t, size_t>>(3, {256, 512}),
    std::vector<std::pair<size_t, size_t>>(3, {224, 160}),
    std::vector<std::pair<size_t, size_t>>(2, {64, 96}),
    std::vector<std::pair<size_t, size_t>>(10, {2048, 1024}),
    // Variable first dimension
    std::vector<std::pair<size_t, size_t>>{{128, 256}, {512, 256}, {64, 256}},
    // Variable last dimension
    std::vector<std::pair<size_t, size_t>>{{256, 128}, {256, 1024}, {256, 96}},
    // Both dimensions vary
    std::vector<std::pair<size_t, size_t>>{{224, 160}, {96, 64}, {32, 32}}
  ),
  [](const testing::TestParamInfo<SwizzleGroupedNVFP4TestSuite::ParamType>& info) {
    return "Shapes_" + std::to_string(info.index) + "_N" + std::to_string(info.param.size());
  }
);

class SwizzleGroupedTestSuite
    : public ::testing::TestWithParam<std::tuple<int, size_t, size_t>> {};

TEST_P(SwizzleGroupedTestSuite, TestGroupedSwizzleMXFP8) {
  const auto num_tensors = std::get<0>(GetParam());
  const auto M = std::get<1>(GetParam());
  const auto K = std::get<2>(GetParam());
  performTestGroupedSwizzleMXFP8(num_tensors, M, K);
}

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  SwizzleGroupedTestSuite,
  ::testing::Values(
    // M and K both divisible by 128
    std::make_tuple(3, 256, 256),
    std::make_tuple(4, 128, 128),
    // M not divisible by 128
    std::make_tuple(3, 200, 256),
    std::make_tuple(2, 65, 256),
    // K not divisible by 128
    std::make_tuple(3, 256, 160),
    std::make_tuple(2, 256, 96),
    // Neither M nor K divisible by 128
    std::make_tuple(3, 200, 160),
    std::make_tuple(4, 33, 64),
    std::make_tuple(2, 1, 32)
  ),
  [](const testing::TestParamInfo<SwizzleGroupedTestSuite::ParamType>& info) {
    return "n" + std::to_string(std::get<0>(info.param)) +
           "_M" + std::to_string(std::get<1>(info.param)) +
           "_K" + std::to_string(std::get<2>(info.param));
  }
);

// Build a "compact" grouped MXFP8 scale_inv buffer for swizzle input. This is
// the layout produced by the grouped MXFP8 quantize kernel: the per-tensor
// stride is `M_per_tensor * padded_K` (rowwise) or `DIVUP(M,32) * padded_K_for_cols`
// (columnwise) -- i.e. NO per-tensor padding rows are inserted. The total buffer
// is rounded up at its very end to a multiple of 128 (rowwise) or 4 (columnwise)
// in the grouped first dim, matching what the C++ allocator hands out.
//
// Each tensor's compact scales are gathered from the unpadded-prefix rows of
// that tensor's per-tensor padded CPU scale buffer.
namespace {

struct CompactScaleBuffer {
  test::CudaPtr<> ptr;
  size_t numel{0};
};

CompactScaleBuffer gather_compact_grouped_scale(
    const std::vector<std::unique_ptr<test::Tensor>>& tensors,
    size_t M_per_tensor, size_t K_per_tensor, bool rowwise) {
  using namespace test;
  constexpr size_t BLOCK = 32;
  const size_t num_tensors = tensors.size();

  size_t per_tensor_first_unpadded;
  size_t per_tensor_last_padded;
  size_t group_first_align;
  if (rowwise) {
    per_tensor_first_unpadded = M_per_tensor;
    per_tensor_last_padded =
        round_up_to_nearest_multiple(divide_round_up(K_per_tensor, BLOCK), 4);
    group_first_align = 128;
  } else {
    per_tensor_first_unpadded = divide_round_up(M_per_tensor, BLOCK);
    per_tensor_last_padded = round_up_to_nearest_multiple(K_per_tensor, 128);
    group_first_align = 4;
  }

  const size_t per_tensor_compact_numel =
      per_tensor_first_unpadded * per_tensor_last_padded;
  const size_t total_first = round_up_to_nearest_multiple(
      num_tensors * per_tensor_first_unpadded, group_first_align);
  const size_t total_numel = total_first * per_tensor_last_padded;

  std::vector<uint8_t> host_buf(total_numel, 0);
  for (size_t i = 0; i < num_tensors; ++i) {
    tensors[i]->to_cpu();
    const NVTEShape padded_shape = rowwise ? tensors[i]->rowwise_scale_inv_shape()
                                           : tensors[i]->columnwise_scale_inv_shape();
    NVTE_CHECK(padded_shape.data[1] == per_tensor_last_padded,
               "Unexpected per-tensor padded last dim in compact gather.");
    const uint8_t* src = rowwise
        ? tensors[i]->rowwise_cpu_scale_inv_ptr<uint8_t>()
        : tensors[i]->columnwise_cpu_scale_inv_ptr<uint8_t>();
    uint8_t* dst = host_buf.data() + i * per_tensor_compact_numel;
    // Per-tensor padded buffer is row-major (padded_first, padded_last); copy
    // only the first `per_tensor_first_unpadded` rows.
    std::memcpy(dst, src, per_tensor_compact_numel);
  }

  CompactScaleBuffer out;
  out.ptr = cuda_alloc(total_numel);
  NVTE_CHECK_CUDA(cudaMemcpy(out.ptr.get(), host_buf.data(),
                             total_numel, cudaMemcpyHostToDevice));
  out.numel = total_numel;
  return out;
}

}  // namespace

// Tests that grouped_swizzle_for_gemm correctly handles a COMPACT input
// scale_inv buffer (no per-tensor padding rows), producing an output in the
// per-tensor padded layout with padded regions zeroed out. This is the layout
// produced by the grouped MXFP8 quantize kernel; previously the swizzle kernel
// asserted the input matched the per-tensor padded packed size, which broke
// grouped MLP weights with M not a multiple of 128.
void performTestGroupedSwizzleMXFP8CompactInput(const int num_tensors, const size_t M,
                                                const size_t K) {
  using namespace transformer_engine;
  using namespace test;

  std::vector<std::unique_ptr<Tensor>> input_tensors;
  std::vector<std::unique_ptr<Tensor>> output_tensors;
  std::vector<Tensor*> input_ptrs, output_ptrs;
  input_tensors.reserve(num_tensors);
  output_tensors.reserve(num_tensors);
  input_ptrs.reserve(num_tensors);
  output_ptrs.reserve(num_tensors);

  constexpr size_t BLOCK_SIZE = 32;
  const std::vector<size_t> shape{M, K};
  for (int i = 0; i < num_tensors; ++i) {
    auto input = std::make_unique<Tensor>("input_" + std::to_string(i), shape,
                                          DType::kFloat8E4M3, true, true,
                                          NVTE_MXFP8_1D_SCALING);
    auto output = std::make_unique<Tensor>("output_" + std::to_string(i), shape,
                                           DType::kFloat8E4M3, true, true,
                                           NVTE_MXFP8_1D_SCALING);
    fillUniform(input.get());
    fillUniform(output.get());

    // Zero the per-tensor padded regions so the reference (which sees the
    // padded layout) and the kernel (which sees the compact layout but writes
    // zeros into output padding) agree byte-for-byte.
    input->to_cpu();
    const NVTEShape rs = input->rowwise_scale_inv_shape();
    zero_scale_inv_padding(input->rowwise_cpu_scale_inv_ptr<uint8_t>(),
                           rs.data[0], rs.data[1],
                           M, divide_round_up(K, BLOCK_SIZE));
    const NVTEShape cs = input->columnwise_scale_inv_shape();
    zero_scale_inv_padding(input->columnwise_cpu_scale_inv_ptr<uint8_t>(),
                           cs.data[0], cs.data[1],
                           divide_round_up(M, BLOCK_SIZE), K);
    input->from_cpu();

    input_ptrs.push_back(input.get());
    output_ptrs.push_back(output.get());
    input_tensors.emplace_back(std::move(input));
    output_tensors.emplace_back(std::move(output));
  }

  // Build a per-tensor padded grouped output via the standard helper, and a
  // compact-scale grouped input by overriding the scale_inv buffers of a
  // padded grouped input with newly allocated compact buffers.
  GroupedBuffers grouped_input = build_grouped_tensor(input_ptrs, NVTE_MXFP8_1D_SCALING);
  GroupedBuffers grouped_output = build_grouped_tensor(output_ptrs, NVTE_MXFP8_1D_SCALING);

  CompactScaleBuffer compact_row =
      gather_compact_grouped_scale(input_tensors, M, K, /*rowwise=*/true);
  CompactScaleBuffer compact_col =
      gather_compact_grouped_scale(input_tensors, M, K, /*rowwise=*/false);

  grouped_input.scale_inv = std::move(compact_row.ptr);
  grouped_input.columnwise_scale_inv = std::move(compact_col.ptr);
  {
    NVTEShape s = nvte_make_shape(&compact_row.numel, 1);
    NVTEBasicTensor t{grouped_input.scale_inv.get(), kNVTEFloat8E8M0, s};
    nvte_set_grouped_tensor_param(grouped_input.get_handle(),
                                  kNVTEGroupedRowwiseScaleInv, &t, sizeof(t));
  }
  {
    NVTEShape s = nvte_make_shape(&compact_col.numel, 1);
    NVTEBasicTensor t{grouped_input.columnwise_scale_inv.get(), kNVTEFloat8E8M0, s};
    nvte_set_grouped_tensor_param(grouped_input.get_handle(),
                                  kNVTEGroupedColumnwiseScaleInv, &t, sizeof(t));
  }

  const uint8_t input_swizzled = 0;
  nvte_set_grouped_tensor_param(grouped_input.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &input_swizzled, sizeof(input_swizzled));
  const uint8_t output_swizzled = 1;
  nvte_set_grouped_tensor_param(grouped_output.get_handle(),
                                kNVTEGroupedWithGEMMSwizzledScales,
                                &output_swizzled, sizeof(output_swizzled));

  const NVTEShape row_shape = input_tensors[0]->rowwise_scale_inv_shape();
  const NVTEShape col_shape = input_tensors[0]->columnwise_scale_inv_shape();
  const size_t row_numel = row_shape.data[0] * row_shape.data[1];
  const size_t col_numel = col_shape.data[0] * col_shape.data[1];

  // Memset to a non-zero sentinel so we can detect kernel failures to write
  // padded regions (those must be overwritten with zero by the kernel).
  NVTE_CHECK_CUDA(cudaMemset(grouped_output.scale_inv.get(), 0xCD,
                             num_tensors * row_numel));
  NVTE_CHECK_CUDA(cudaMemset(grouped_output.columnwise_scale_inv.get(), 0xCD,
                             num_tensors * col_numel));

  nvte_swizzle_grouped_scaling_factors(grouped_input.get_handle(),
                                       grouped_output.get_handle(), 0);
  cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  std::vector<uint8_t> output_row(num_tensors * row_numel);
  std::vector<uint8_t> output_col(num_tensors * col_numel);
  NVTE_CHECK_CUDA(cudaMemcpy(output_row.data(), grouped_output.scale_inv.get(),
                             output_row.size(), cudaMemcpyDeviceToHost));
  NVTE_CHECK_CUDA(cudaMemcpy(output_col.data(),
                             grouped_output.columnwise_scale_inv.get(),
                             output_col.size(), cudaMemcpyDeviceToHost));

  std::vector<uint8_t> ref_row(num_tensors * row_numel);
  std::vector<uint8_t> ref_col(num_tensors * col_numel);
  for (int i = 0; i < num_tensors; ++i) {
    compute_ref_swizzle<128, 4, true>(
        input_tensors[i]->rowwise_cpu_scale_inv_ptr<uint8_t>(),
        ref_row.data() + i * row_numel,
        row_shape.data[0], row_shape.data[1]);
    compute_ref_swizzle<128, 4, false>(
        input_tensors[i]->columnwise_cpu_scale_inv_ptr<uint8_t>(),
        ref_col.data() + i * col_numel,
        col_shape.data[1], col_shape.data[0]);
  }

  compareResults("grouped_swizzle_compact_rowwise", output_row.data(),
                 ref_row.data(), num_tensors * row_numel);
  compareResults("grouped_swizzle_compact_colwise", output_col.data(),
                 ref_col.data(), num_tensors * col_numel);
}

class SwizzleGroupedCompactInputTestSuite
    : public ::testing::TestWithParam<std::tuple<int, size_t, size_t>> {};

TEST_P(SwizzleGroupedCompactInputTestSuite, TestGroupedSwizzleMXFP8CompactInput) {
  const auto num_tensors = std::get<0>(GetParam());
  const auto M = std::get<1>(GetParam());
  const auto K = std::get<2>(GetParam());
  performTestGroupedSwizzleMXFP8CompactInput(num_tensors, M, K);
}

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  SwizzleGroupedCompactInputTestSuite,
  ::testing::Values(
    // Aligned M and K. Per-tensor compact stride == per-tensor padded stride,
    // so the kernel may use either layout; serves as a sanity check that the
    // compact-input plumbing doesn't regress aligned shapes.
    std::make_tuple(3, 256, 256),
    std::make_tuple(4, 128, 128),
    // M NOT divisible by 128 (the original-bug case): per-tensor compact stride
    // shrinks vs padded. We pick (num_tensors, M) so that BOTH
    //   round_up(N * M, 128) != N * round_up(M, 128)               (rowwise)
    //   round_up(N * DIVUP(M,32), 4) != N * round_up(DIVUP(M,32),4) (colwise)
    // i.e. compact_total != padded_total on either axis, so the kernel
    // unambiguously detects the compact layout.
    std::make_tuple(4, 200, 256),
    std::make_tuple(4, 65, 256),
    std::make_tuple(2, 2880, 2880),  // shape from the originally failing workload
    // K not divisible by 128 (DIVUP(K,32) padded up to a multiple of 4).
    std::make_tuple(3, 256, 160),
    std::make_tuple(2, 256, 96),
    // Neither M nor K aligned.
    std::make_tuple(4, 200, 160),
    std::make_tuple(4, 33, 64),
    std::make_tuple(2, 1, 32),
    // num_tensors * M not aligned to 128 -> exercises trailing alignment slack
    // at the end of the compact rowwise buffer.
    std::make_tuple(3, 64, 128),
    std::make_tuple(5, 33, 96)
  ),
  [](const testing::TestParamInfo<SwizzleGroupedCompactInputTestSuite::ParamType>& info) {
    return "n" + std::to_string(std::get<0>(info.param)) +
           "_M" + std::to_string(std::get<1>(info.param)) +
           "_K" + std::to_string(std::get<2>(info.param));
  }
);

class UnswizzleGroupedTestSuite
    : public ::testing::TestWithParam<std::tuple<int, size_t, size_t>> {};

TEST_P(UnswizzleGroupedTestSuite, TestGroupedUnswizzleMXFP8) {
  const auto num_tensors = std::get<0>(GetParam());
  const auto M = std::get<1>(GetParam());
  const auto K = std::get<2>(GetParam());
  performTestGroupedUnswizzleMXFP8(num_tensors, M, K);
}

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  UnswizzleGroupedTestSuite,
  ::testing::Values(
    std::make_tuple(3, 256, 256),
    std::make_tuple(4, 128, 128),
    std::make_tuple(3, 200, 256),
    std::make_tuple(2, 65, 256),
    std::make_tuple(3, 256, 160),
    std::make_tuple(2, 256, 96),
    std::make_tuple(3, 200, 160),
    std::make_tuple(4, 33, 64),
    std::make_tuple(2, 1, 32)
  ),
  [](const testing::TestParamInfo<UnswizzleGroupedTestSuite::ParamType>& info) {
    return "n" + std::to_string(std::get<0>(info.param)) +
           "_M" + std::to_string(std::get<1>(info.param)) +
           "_K" + std::to_string(std::get<2>(info.param));
  }
);

class SwizzleUnswizzleGroupedRoundtripTestSuite
    : public ::testing::TestWithParam<std::tuple<int, size_t, size_t>> {};

TEST_P(SwizzleUnswizzleGroupedRoundtripTestSuite, TestGroupedSwizzleUnswizzleRoundtrip) {
  const auto num_tensors = std::get<0>(GetParam());
  const auto M = std::get<1>(GetParam());
  const auto K = std::get<2>(GetParam());
  performTestGroupedSwizzleUnswizzleRoundtrip(num_tensors, M, K);
}

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  SwizzleUnswizzleGroupedRoundtripTestSuite,
  ::testing::Values(
    std::make_tuple(3, 256, 256),
    std::make_tuple(4, 128, 128),
    std::make_tuple(3, 200, 256),
    std::make_tuple(2, 65, 256),
    std::make_tuple(3, 256, 160),
    std::make_tuple(2, 256, 96),
    std::make_tuple(3, 200, 160),
    std::make_tuple(4, 33, 64),
    std::make_tuple(2, 1, 32)
  ),
  [](const testing::TestParamInfo<SwizzleUnswizzleGroupedRoundtripTestSuite::ParamType>& info) {
    return "n" + std::to_string(std::get<0>(info.param)) +
           "_M" + std::to_string(std::get<1>(info.param)) +
           "_K" + std::to_string(std::get<2>(info.param));
  }
);

namespace {

std::vector<std::pair<int, int>> num_tiles = {
  {1, 1},
  {1, 132},
  {132, 1},
  {65, 256},
  {65, 257},
  {65, 258},
  {65, 259},
  {1, 4},
  {1, 8},
  {4, 1},
  {8, 1},
  {31, 1},
  {1, 31},
  {2, 63},    // Above 30 KiB: regular fallback.
  {2, 64},    // Above 32 KiB: regular fallback.
  {16, 56},   // 28.5 KiB: rowwise full-width kernel.
  {1600, 1},  // MXFP8: more row-wise tiles than one CTA per tile allows
};

// Raw {M, K} data shapes for unswizzle tests. Includes aligned cases (scale dims
// already multiples of 128 and 4) and padded cases where M or K/32 are not yet
// aligned, forcing the compact scale_inv to carry a padded tail.
// All K values must be multiples of 32 (MXFP8 block size).
std::vector<std::pair<size_t, size_t>> unswizzle_data_shapes = {
  // Aligned: scale dims are already multiples of 128 and 4
  {128, 128},
  {128, 16896},   // K = 132 * 128, large K
  {16896, 128},   // M = 132 * 128, large M
  // M-padding only: M not a multiple of 128 (scale-M needs padding to 256)
  {160, 128},
  // scale-K padding only: K/32 = 3, padded to 4
  {128, 96},
  // Both M and scale-K need padding
  {160, 96},
  {16896, 16896},
};

std::vector<std::pair<bool, bool>> scaling_mode = {
  {true, false},
  {false, true}
};

std::vector<bool> transa = {true, false};

}  // namespace

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  SwizzleTestSuite,
  ::testing::Combine(
    ::testing::ValuesIn(num_tiles),
    ::testing::ValuesIn(scaling_mode),
    ::testing::ValuesIn(transa)
  ),
  [](const testing::TestParamInfo<SwizzleTestSuite::ParamType>& info) {
    std::string name = "ntiles" +
      std::to_string(std::get<0>(info.param).first) + "X" +
      std::to_string(std::get<0>(info.param).second) + "smode" +
      std::to_string(std::get<1>(info.param).first) + "X"+
      std::to_string(std::get<1>(info.param).second) + "trans" +
      std::to_string(std::get<2>(info.param));
    return name;
    });

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  UnswizzleTestSuite,
  ::testing::Combine(
    ::testing::ValuesIn(unswizzle_data_shapes),
    ::testing::ValuesIn(scaling_mode),
    ::testing::ValuesIn(transa)
  ),
  [](const testing::TestParamInfo<UnswizzleTestSuite::ParamType>& info) {
    std::string name = "MK" +
      std::to_string(std::get<0>(info.param).first) + "X" +
      std::to_string(std::get<0>(info.param).second) + "smode" +
      std::to_string(std::get<1>(info.param).first) + "X"+
      std::to_string(std::get<1>(info.param).second) + "trans" +
      std::to_string(std::get<2>(info.param));
    return name;
    });

void performTestSwizzleUnswizzleRoundtrip(const size_t M, const size_t K, bool rowwise, bool columnwise, const bool transa) {
  using namespace test;

  int SF_MODE_X, SF_MODE_Y;
  if (rowwise) {
    SF_MODE_X = 1;
    SF_MODE_Y = 32;
  }
  if (columnwise) {
    SF_MODE_X = 32;
    SF_MODE_Y = 1;
  }

  if (!rowwise && !columnwise) {
    GTEST_SKIP() << "TEST SKIPPED, Either rowwise or columnwise scaling mode must be true.";
  }
  if (rowwise && columnwise){
    GTEST_SKIP() << "TEST SKIPPED, The scaling mode " + std::to_string(SF_MODE_X) + "x" +
      std::to_string(SF_MODE_Y) + " is not implemented.";
  }

  DType dtype = DType::kFloat8E4M3;

  const auto data_shape = transa ? std::vector<size_t>{M, K} : std::vector<size_t>{K, M};
  const size_t logical_dim0 = data_shape[0] / SF_MODE_X;
  const size_t logical_dim1 = data_shape[1] / SF_MODE_Y;

  Tensor input("input", data_shape, dtype, rowwise, columnwise, NVTE_MXFP8_1D_SCALING);
  Tensor swizzled("swizzled", data_shape, dtype, rowwise, columnwise, NVTE_MXFP8_1D_SCALING);
  swizzled.set_with_gemm_swizzled_scales(true);
  Tensor output("output", data_shape, dtype, rowwise, columnwise, NVTE_MXFP8_1D_SCALING);

  fillUniform(&input);

  // fillUniform fills all scale_inv entries including the padded region with random bytes.
  // After swizzle, the swizzle kernel zeroes padded positions in the swizzled output, so
  // after unswizzle those positions come back as zero in the compact output. Zero them in
  // the input now so the full-buffer comparison is valid.
  const auto padded_scale_shape = rowwise
    ? input.rowwise_scale_inv_shape()
    : input.columnwise_scale_inv_shape();
  const size_t padded_dim0 = padded_scale_shape.data[0];
  const size_t padded_dim1 = padded_scale_shape.data[1];

  if (padded_dim0 != logical_dim0 || padded_dim1 != logical_dim1) {
    auto* scale_ptr = rowwise
      ? input.rowwise_cpu_scale_inv_ptr<uint8_t>()
      : input.columnwise_cpu_scale_inv_ptr<uint8_t>();
    for (size_t r = 0; r < padded_dim0; r++) {
      for (size_t c = 0; c < padded_dim1; c++) {
        if (r >= logical_dim0 || c >= logical_dim1) {
          scale_ptr[r * padded_dim1 + c] = 0;
        }
      }
    }
    input.from_cpu();
  }

  nvte_swizzle_scaling_factors(input.data(), swizzled.data(), 0);
  nvte_unswizzle_scaling_factors(swizzled.data(), output.data(), 0);

  cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  input.to_cpu();
  output.to_cpu();
  if (rowwise) {
    compareResults("roundtrip_rowwise", output.rowwise_cpu_scale_inv_ptr<uint8_t>(),
                   input.rowwise_cpu_scale_inv_ptr<uint8_t>(), padded_dim0 * padded_dim1);
  } else {
    compareResults("roundtrip_columnwise", output.columnwise_cpu_scale_inv_ptr<uint8_t>(),
                   input.columnwise_cpu_scale_inv_ptr<uint8_t>(), padded_dim0 * padded_dim1);
  }
}

class SwizzleUnswizzleRoundtripTestSuite : public ::testing::TestWithParam<std::tuple<std::pair<size_t, size_t>, std::pair<bool, bool>, bool>> {};

TEST_P(SwizzleUnswizzleRoundtripTestSuite, TestSwizzleUnswizzleRoundtrip) {
  using namespace transformer_engine;
  using namespace test;

  const auto data_shape = std::get<0>(GetParam());
  const auto scaling_mode = std::get<1>(GetParam());
  const auto transa = std::get<2>(GetParam());

  performTestSwizzleUnswizzleRoundtrip(data_shape.first, data_shape.second,
                                       scaling_mode.first, scaling_mode.second,
                                       transa);
}

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  SwizzleUnswizzleRoundtripTestSuite,
  ::testing::Combine(
    ::testing::ValuesIn(unswizzle_data_shapes),
    ::testing::ValuesIn(scaling_mode),
    ::testing::ValuesIn(transa)
  ),
  [](const testing::TestParamInfo<SwizzleUnswizzleRoundtripTestSuite::ParamType>& info) {
    std::string name = "roundtrip_MK" +
      std::to_string(std::get<0>(info.param).first) + "X" +
      std::to_string(std::get<0>(info.param).second) + "smode" +
      std::to_string(std::get<1>(info.param).first) + "X"+
      std::to_string(std::get<1>(info.param).second) + "trans" +
      std::to_string(std::get<2>(info.param));
    return name;
    });
