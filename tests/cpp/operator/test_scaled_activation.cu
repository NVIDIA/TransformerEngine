/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <transformer_engine/activation.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#include "../test_common.h"

using namespace transformer_engine;

namespace {

enum class ScaledActivationCase {
  kSwiGLU,
  kSiTUGLU,
  kClampedSwiGLU,
  kSReLU,
};

constexpr float kClampedLimit = 0.5f;
constexpr float kClampedAlpha = 1.702f;
constexpr float kClampedLinearOffset = 0.5f;
constexpr float kSiTUBeta1 = 4.0f;
constexpr float kSiTUBeta2 = 25.0f;

const char *activation_name(ScaledActivationCase activation) {
  switch (activation) {
    case ScaledActivationCase::kSwiGLU:
      return "scaled_swiglu";
    case ScaledActivationCase::kSiTUGLU:
      return "scaled_situglu";
    case ScaledActivationCase::kClampedSwiGLU:
      return "scaled_clamped_swiglu";
    case ScaledActivationCase::kSReLU:
      return "scaled_srelu";
  }
  return "unknown";
}

inline void glu_indices(const size_t row, const size_t col, const size_t hidden,
                        const int64_t interleave, size_t *act_idx, size_t *linear_idx) {
  if (interleave > 0) {
    const size_t block = col / static_cast<size_t>(interleave);
    const size_t lane = col % static_cast<size_t>(interleave);
    const size_t base = row * hidden * 2 + block * static_cast<size_t>(interleave) * 2 + lane;
    *act_idx = base;
    *linear_idx = base + static_cast<size_t>(interleave);
  } else {
    const size_t base = row * hidden * 2;
    *act_idx = base + col;
    *linear_idx = base + hidden + col;
  }
}

inline void gated_grads(const ScaledActivationCase activation, const float act_in,
                        const float linear_in, float *dact, float *dlinear, float *unscaled) {
  switch (activation) {
    case ScaledActivationCase::kSwiGLU: {
      const float act = test::silu(act_in);
      *unscaled = act * linear_in;
      *dact = test::dsilu(act_in) * linear_in;
      *dlinear = act;
      return;
    }
    case ScaledActivationCase::kSiTUGLU: {
      const float gate_tanh = tanhf(act_in / kSiTUBeta1);
      const float gate_sigmoid = 1.0f / (1.0f + expf(-act_in));
      const float gate = kSiTUBeta1 * gate_tanh * gate_sigmoid;
      const float up_tanh = tanhf(linear_in / kSiTUBeta2);
      const float up = kSiTUBeta2 * up_tanh;
      *unscaled = gate * up;
      *dact = ((1.0f - gate_tanh * gate_tanh) * gate_sigmoid +
               kSiTUBeta1 * gate_tanh * gate_sigmoid * (1.0f - gate_sigmoid)) *
              up;
      *dlinear = gate * (1.0f - up_tanh * up_tanh);
      return;
    }
    case ScaledActivationCase::kClampedSwiGLU: {
      const bool dlinear_mask = linear_in <= kClampedLimit && linear_in >= -kClampedLimit;
      const float act = test::qgelu(fminf(kClampedLimit, act_in));
      const float dact_base =
          act_in <= kClampedLimit ? test::dqgelu(fminf(kClampedLimit, act_in)) : 0.0f;
      const float linear =
          fminf(fmaxf(-kClampedLimit, linear_in), kClampedLimit) + kClampedLinearOffset;
      *unscaled = act * linear;
      *dact = dact_base * linear;
      *dlinear = dlinear_mask ? act : 0.0f;
      return;
    }
    case ScaledActivationCase::kSReLU:
      *unscaled = test::srelu(act_in);
      *dact = test::dsrelu(act_in);
      *dlinear = 0.0f;
      return;
  }
}

template <typename DataT, typename ScaleT>
void compute_reference(ScaledActivationCase activation, const DataT *input, const ScaleT *scales,
                       const DataT *grad_output, DataT *output, DataT *grad_input,
                       ScaleT *grad_scales, const size_t rows, const size_t hidden,
                       const int64_t interleave, const bool compute_grad_scales) {
  const bool is_gated = activation != ScaledActivationCase::kSReLU;
  const size_t input_cols = is_gated ? hidden * 2 : hidden;
  std::fill(grad_input, grad_input + rows * input_cols, static_cast<DataT>(0.0f));

  for (size_t row = 0; row < rows; ++row) {
    const float scale = static_cast<float>(scales[row]);
    float scale_grad = 0.0f;
    for (size_t col = 0; col < hidden; ++col) {
      const size_t out_idx = row * hidden + col;
      float unscaled = 0.0f;
      float dact = 0.0f;
      float dlinear = 0.0f;
      if (is_gated) {
        size_t act_idx = 0;
        size_t linear_idx = 0;
        glu_indices(row, col, hidden, interleave, &act_idx, &linear_idx);
        const float act_in = static_cast<float>(input[act_idx]);
        const float linear_in = static_cast<float>(input[linear_idx]);
        gated_grads(activation, act_in, linear_in, &dact, &dlinear, &unscaled);

        const float scaled_grad = static_cast<float>(grad_output[out_idx]) * scale;
        grad_input[act_idx] = static_cast<DataT>(scaled_grad * dact);
        grad_input[linear_idx] = static_cast<DataT>(scaled_grad * dlinear);
      } else {
        const float x = static_cast<float>(input[out_idx]);
        unscaled = test::srelu(x);
        const float scaled_grad = static_cast<float>(grad_output[out_idx]) * scale;
        grad_input[out_idx] = static_cast<DataT>(scaled_grad * test::dsrelu(x));
      }

      output[out_idx] = static_cast<DataT>(unscaled * scale);
      scale_grad += static_cast<float>(grad_output[out_idx]) * unscaled;
    }
    if (compute_grad_scales) {
      grad_scales[row] = static_cast<ScaleT>(scale_grad);
    }
  }
}

template <typename DataT, typename ScaleT>
void run_scaled_activation_test(ScaledActivationCase activation, const size_t rows,
                                const size_t hidden, const int64_t interleave,
                                const bool compute_grad_scales) {
  using namespace test;
  const DType data_type = TypeInfo<DataT>::dtype;
  const DType scale_type = TypeInfo<ScaleT>::dtype;
  const bool is_gated = activation != ScaledActivationCase::kSReLU;
  const size_t input_cols = is_gated ? hidden * 2 : hidden;

  Tensor input("input", std::vector<size_t>{rows, input_cols}, data_type);
  Tensor scales("act_scales", std::vector<size_t>{rows}, scale_type);
  Tensor output("output", std::vector<size_t>{rows, hidden}, data_type);
  Tensor grad_output("grad_output", std::vector<size_t>{rows, hidden}, data_type);
  Tensor grad_input("grad_input", std::vector<size_t>{rows, input_cols}, data_type);
  Tensor grad_scales("grad_scales", std::vector<size_t>{rows}, scale_type);

  fillUniform(&input);
  fillUniform(&scales);
  fillUniform(&grad_output);

  std::unique_ptr<DataT[]> ref_output = std::make_unique<DataT[]>(rows * hidden);
  std::unique_ptr<DataT[]> ref_grad_input = std::make_unique<DataT[]>(rows * input_cols);
  std::unique_ptr<ScaleT[]> ref_grad_scales = std::make_unique<ScaleT[]>(rows);

  compute_reference(activation, input.rowwise_cpu_dptr<DataT>(), scales.rowwise_cpu_dptr<ScaleT>(),
                    grad_output.rowwise_cpu_dptr<DataT>(), ref_output.get(), ref_grad_input.get(),
                    ref_grad_scales.get(), rows, hidden, interleave, compute_grad_scales);

  switch (activation) {
    case ScaledActivationCase::kSwiGLU:
      nvte_scaled_swiglu(input.data(), scales.data(), output.data(), interleave, 0);
      nvte_scaled_dswiglu(grad_output.data(), input.data(), scales.data(), grad_input.data(),
                          compute_grad_scales ? grad_scales.data() : nullptr, interleave, 0);
      break;
    case ScaledActivationCase::kSiTUGLU:
      nvte_scaled_situglu(input.data(), scales.data(), output.data(), kSiTUBeta1, kSiTUBeta2,
                          interleave, 0);
      nvte_scaled_dsituglu(grad_output.data(), input.data(), scales.data(), grad_input.data(),
                           compute_grad_scales ? grad_scales.data() : nullptr, kSiTUBeta1,
                           kSiTUBeta2, interleave, 0);
      break;
    case ScaledActivationCase::kClampedSwiGLU:
      nvte_scaled_clamped_swiglu(input.data(), scales.data(), output.data(), kClampedLimit,
                                 kClampedAlpha, kClampedLinearOffset, interleave, 0);
      nvte_scaled_clamped_dswiglu(grad_output.data(), input.data(), scales.data(),
                                  grad_input.data(),
                                  compute_grad_scales ? grad_scales.data() : nullptr, kClampedLimit,
                                  kClampedAlpha, kClampedLinearOffset, interleave, 0);
      break;
    case ScaledActivationCase::kSReLU:
      nvte_scaled_srelu(input.data(), scales.data(), output.data(), 0);
      nvte_scaled_dsrelu(grad_output.data(), input.data(), scales.data(), grad_input.data(),
                         compute_grad_scales ? grad_scales.data() : nullptr, 0);
      break;
  }

  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  auto [atol, rtol] = getTolerances(data_type);
  if (data_type == DType::kFloat32) {
    atol = 5e-5;
    rtol = 5e-5;
  }
  compareResults("scaled_activation_output", output, ref_output.get(), true, atol, rtol);
  compareResults("scaled_activation_grad_input", grad_input, ref_grad_input.get(), true, atol,
                 rtol);
  if (compute_grad_scales) {
    // Scale gradients are floating-point reductions, so their CUDA and CPU summation orders can
    // differ. Use a wider absolute tolerance near zero while retaining the dtype-relative bound.
    constexpr double kGradScaleAtol = 5e-5;
    compareResults("scaled_activation_grad_scales", grad_scales, ref_grad_scales.get(), true,
                   std::max(atol, kGradScaleAtol), rtol);
  }
}

class ScaledActivationTest
    : public ::testing::TestWithParam<std::tuple<ScaledActivationCase, DType, DType,
                                                 std::pair<size_t, size_t>, int64_t, bool>> {};

std::string test_name_generator(
    const testing::TestParamInfo<ScaledActivationTest::ParamType> &info) {
  const auto activation = std::get<0>(info.param);
  const auto data_type = std::get<1>(info.param);
  const auto scale_type = std::get<2>(info.param);
  const auto shape = std::get<3>(info.param);
  const auto interleave = std::get<4>(info.param);
  const auto compute_grad_scales = std::get<5>(info.param);
  return std::string(activation_name(activation)) + "_data_" + test::typeName(data_type) +
         "_scale_" + test::typeName(scale_type) + "_m_" + std::to_string(shape.first) + "_h_" +
         std::to_string(shape.second) + "_interleave_" + std::to_string(interleave) +
         (compute_grad_scales ? "_with_scale_grad" : "_no_scale_grad");
}

// A [rows, cols] device buffer as an unquantized grouped tensor. With group metadata,
// tensor_offsets[num_tensors] marks where the groups end.
NVTEGroupedTensor make_grouped_tensor(void *dptr, const DType dtype, const size_t rows,
                                      const size_t cols, const size_t num_tensors,
                                      int64_t *first_dims, int64_t *tensor_offsets) {
  std::vector<size_t> shape_vec = {rows, cols};
  const NVTEShape shape = nvte_make_shape(shape_vec.data(), shape_vec.size());
  NVTEGroupedTensor tensor =
      nvte_create_grouped_tensor(NVTE_DELAYED_TENSOR_SCALING, num_tensors, shape);
  std::vector<size_t> data_shape_vec = {rows * cols};
  NVTEBasicTensor data = {dptr, static_cast<NVTEDType>(dtype),
                          nvte_make_shape(data_shape_vec.data(), 1)};
  nvte_set_grouped_tensor_param(tensor, kNVTEGroupedRowwiseData, &data, sizeof(data));
  if (first_dims != nullptr) {
    std::vector<size_t> dims_shape_vec = {num_tensors};
    std::vector<size_t> offsets_shape_vec = {num_tensors + 1};
    NVTEBasicTensor dims = {first_dims, kNVTEInt64, nvte_make_shape(dims_shape_vec.data(), 1)};
    NVTEBasicTensor offsets = {tensor_offsets, kNVTEInt64,
                               nvte_make_shape(offsets_shape_vec.data(), 1)};
    nvte_set_grouped_tensor_param(tensor, kNVTEGroupedFirstDims, &dims, sizeof(dims));
    nvte_set_grouped_tensor_param(tensor, kNVTEGroupedTensorOffsets, &offsets, sizeof(offsets));
  }
  return tensor;
}

// Grouped scaled SwiGLU over a buffer with unused_rows past its groups: the groups' rows match
// nvte_scaled_swiglu / nvte_scaled_dswiglu bit for bit, and the rows past them are not written.
template <typename DataT, typename ScaleT>
void run_grouped_scaled_swiglu_test(const std::vector<int64_t> &split_sizes,
                                    const size_t unused_rows, const size_t hidden,
                                    const bool compute_grad_scales) {
  using namespace test;
  const DType data_type = TypeInfo<DataT>::dtype;
  const DType scale_type = TypeInfo<ScaleT>::dtype;
  const size_t num_tensors = split_sizes.size();
  const size_t rows = std::accumulate(split_sizes.begin(), split_sizes.end(), size_t{0});
  const size_t total_rows = rows + unused_rows;

  Tensor input("input", std::vector<size_t>{total_rows, 2 * hidden}, data_type);
  Tensor scales("act_scales", std::vector<size_t>{total_rows}, scale_type);
  Tensor grad_output("grad_output", std::vector<size_t>{total_rows, hidden}, data_type);
  Tensor ref_output("ref_output", std::vector<size_t>{total_rows, hidden}, data_type);
  Tensor ref_grad_input("ref_grad_input", std::vector<size_t>{total_rows, 2 * hidden}, data_type);
  Tensor ref_grad_scales("ref_grad_scales", std::vector<size_t>{total_rows}, scale_type);
  Tensor output("output", std::vector<size_t>{total_rows, hidden}, data_type);
  Tensor grad_input("grad_input", std::vector<size_t>{total_rows, 2 * hidden}, data_type);
  Tensor grad_scales("grad_scales", std::vector<size_t>{total_rows}, scale_type);
  fillUniform(&input);
  fillUniform(&scales);
  fillUniform(&grad_output);

  // Dense kernels over every row give the expected values of the groups' rows.
  nvte_scaled_swiglu(input.data(), scales.data(), ref_output.data(), 0, 0);
  nvte_scaled_dswiglu(grad_output.data(), input.data(), scales.data(), ref_grad_input.data(),
                      compute_grad_scales ? ref_grad_scales.data() : nullptr, 0, 0);

  // Sentinel bytes in the grouped outputs show which rows were written.
  constexpr int kSentinel = 0x5A;
  const size_t data_size = typeToNumBits(data_type) / 8;
  const size_t scale_size = typeToNumBits(scale_type) / 8;
  NVTE_CHECK_CUDA(cudaMemset(output.rowwise_dptr(), kSentinel, total_rows * hidden * data_size));
  NVTE_CHECK_CUDA(
      cudaMemset(grad_input.rowwise_dptr(), kSentinel, total_rows * 2 * hidden * data_size));
  NVTE_CHECK_CUDA(cudaMemset(grad_scales.rowwise_dptr(), kSentinel, total_rows * scale_size));

  std::vector<int64_t> output_offsets(num_tensors + 1, 0);
  std::vector<int64_t> grad_input_offsets(num_tensors + 1, 0);
  for (size_t i = 0; i < num_tensors; ++i) {
    output_offsets[i + 1] = output_offsets[i] + split_sizes[i] * static_cast<int64_t>(hidden);
    grad_input_offsets[i + 1] =
        grad_input_offsets[i] + split_sizes[i] * static_cast<int64_t>(2 * hidden);
  }
  auto first_dims_d = cuda_alloc<int64_t>(num_tensors * sizeof(int64_t));
  auto output_offsets_d = cuda_alloc<int64_t>((num_tensors + 1) * sizeof(int64_t));
  auto grad_input_offsets_d = cuda_alloc<int64_t>((num_tensors + 1) * sizeof(int64_t));
  NVTE_CHECK_CUDA(cudaMemcpy(first_dims_d.get(), split_sizes.data(),
                             num_tensors * sizeof(int64_t), cudaMemcpyHostToDevice));
  NVTE_CHECK_CUDA(cudaMemcpy(output_offsets_d.get(), output_offsets.data(),
                             (num_tensors + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));
  NVTE_CHECK_CUDA(cudaMemcpy(grad_input_offsets_d.get(), grad_input_offsets.data(),
                             (num_tensors + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));

  NVTEGroupedTensor grouped_input = make_grouped_tensor(
      input.rowwise_dptr(), data_type, total_rows, 2 * hidden, num_tensors, nullptr, nullptr);
  NVTEGroupedTensor grouped_grad_output = make_grouped_tensor(
      grad_output.rowwise_dptr(), data_type, total_rows, hidden, num_tensors, nullptr, nullptr);
  NVTEGroupedTensor grouped_output =
      make_grouped_tensor(output.rowwise_dptr(), data_type, total_rows, hidden, num_tensors,
                          first_dims_d.get(), output_offsets_d.get());
  NVTEGroupedTensor grouped_grad_input =
      make_grouped_tensor(grad_input.rowwise_dptr(), data_type, total_rows, 2 * hidden,
                          num_tensors, first_dims_d.get(), grad_input_offsets_d.get());
  nvte_group_scaled_swiglu(grouped_input, scales.data(), grouped_output, 0);
  nvte_group_scaled_dswiglu(grouped_grad_output, grouped_input, scales.data(), grouped_grad_input,
                            compute_grad_scales ? grad_scales.data() : nullptr, 0);
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);
  for (NVTEGroupedTensor t :
       {grouped_input, grouped_grad_output, grouped_output, grouped_grad_input}) {
    nvte_destroy_grouped_tensor(t);
  }

  auto check = [&](Tensor &actual, Tensor &expected, const size_t row_bytes, const char *name) {
    actual.to_cpu();
    expected.to_cpu();
    const auto *actual_bytes =
        reinterpret_cast<const unsigned char *>(actual.rowwise_cpu_dptr<DataT>());
    const auto *expected_bytes =
        reinterpret_cast<const unsigned char *>(expected.rowwise_cpu_dptr<DataT>());
    ASSERT_EQ(std::memcmp(actual_bytes, expected_bytes, rows * row_bytes), 0)
        << name << ": the groups' rows differ from the dense kernel";
    for (size_t i = rows * row_bytes; i < total_rows * row_bytes; ++i) {
      ASSERT_EQ(actual_bytes[i], kSentinel) << name << ": byte " << i << " past the groups";
    }
  };
  check(output, ref_output, hidden * data_size, "output");
  check(grad_input, ref_grad_input, 2 * hidden * data_size, "grad_input");
  if (compute_grad_scales) {
    grad_scales.to_cpu();
    ref_grad_scales.to_cpu();
    const auto *actual =
        reinterpret_cast<const unsigned char *>(grad_scales.rowwise_cpu_dptr<ScaleT>());
    const auto *expected =
        reinterpret_cast<const unsigned char *>(ref_grad_scales.rowwise_cpu_dptr<ScaleT>());
    ASSERT_EQ(std::memcmp(actual, expected, rows * scale_size), 0)
        << "grad_scales: the groups' rows differ from the dense kernel";
    for (size_t i = rows * scale_size; i < total_rows * scale_size; ++i) {
      ASSERT_EQ(actual[i], kSentinel) << "grad_scales: byte " << i << " past the groups";
    }
  }
}

class GroupedScaledSwiGLUTest
    : public ::testing::TestWithParam<std::tuple<DType, DType, std::vector<int64_t>, size_t,
                                                 size_t, bool>> {};

}  // namespace

TEST_P(ScaledActivationTest, ForwardBackward) {
  const auto activation = std::get<0>(GetParam());
  const auto data_type = std::get<1>(GetParam());
  const auto scale_type = std::get<2>(GetParam());
  const auto shape = std::get<3>(GetParam());
  const auto interleave = std::get<4>(GetParam());
  const auto compute_grad_scales = std::get<5>(GetParam());

  if (activation == ScaledActivationCase::kSReLU && interleave != 0) {
    GTEST_SKIP() << "Interleave has no meaning for SReLU.";
  }
  if (activation != ScaledActivationCase::kSReLU && interleave > 0 &&
      shape.second % static_cast<size_t>(interleave) != 0) {
    GTEST_SKIP() << "Hidden size must be divisible by GLU interleave.";
  }

  using namespace test;
  TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(data_type, DataT, {
    TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(scale_type, ScaleT, {
      run_scaled_activation_test<DataT, ScaleT>(activation, shape.first, shape.second, interleave,
                                                compute_grad_scales);
    });
  });
}

// Test axes (the six tuple elements consumed by ScaledActivationTest):
//   1. Activation         : SwiGLU and ClampedSwiGLU are gated (input is [M, 2H]);
//                           SReLU is unary (input is [M, H], no gate split).
//   2. Data dtype         : dtype of the activation input/output tensors.
//   3. Scale dtype        : dtype of act_scales / grad_act_scales.
//   4. Shape {rows, hidden}: rows = M (tokens), hidden = H (output width; gated input is 2H).
//   5. GLU interleave      : 0 = contiguous [a | b]; 32 = interleaved a/b blocks. Only valid
//                            for gated activations with hidden % 32 == 0; SReLU skips != 0.
//   6. compute_grad_scales : whether the backward also reduces grad_act_scales.

// Interleave is swept over {0, 32}; invalid combinations -- SReLU with any nonzero interleave, or
// a gated activation whose hidden is not divisible by the interleave -- are skipped at runtime by
// the GTEST_SKIP guards in the test body.
INSTANTIATE_TEST_SUITE_P(
    OperatorTest_ScaledActivation, ScaledActivationTest,
    ::testing::Combine(
        ::testing::Values(ScaledActivationCase::kSwiGLU, ScaledActivationCase::kSiTUGLU,
                          ScaledActivationCase::kClampedSwiGLU, ScaledActivationCase::kSReLU),
        ::testing::Values(DType::kFloat32, DType::kBFloat16),      // data dtype
        ::testing::Values(DType::kFloat32, DType::kBFloat16),      // scale dtype
        ::testing::Values(std::pair<size_t, size_t>{17, 64},       // aligned + interleaved
                          std::pair<size_t, size_t>{13, 100},      // scalar fallback
                          std::pair<size_t, size_t>{1024, 2048}),  // large FFN-ish width
        ::testing::Values(0, 32),                                  // contiguous + interleaved
        ::testing::Values(false, true)),                           // grad_act_scales off / on
    test_name_generator);

// Keep FP16 coverage focused on representative aligned and scalar-fallback shapes instead of
// multiplying it across the full shape matrix above.
INSTANTIATE_TEST_SUITE_P(
    OperatorTest_ScaledActivation_FP16, ScaledActivationTest,
    ::testing::Combine(::testing::Values(ScaledActivationCase::kSwiGLU,
                                         ScaledActivationCase::kSiTUGLU,
                                         ScaledActivationCase::kClampedSwiGLU,
                                         ScaledActivationCase::kSReLU),
                       ::testing::Values(DType::kFloat16),                   // data dtype
                       ::testing::Values(DType::kFloat32, DType::kFloat16),  // scale dtype
                       ::testing::Values(std::pair<size_t, size_t>{17, 64},  // aligned/interleaved
                                         std::pair<size_t, size_t>{13, 100}),  // scalar fallback
                       ::testing::Values(0, 32),         // contiguous + interleaved
                       ::testing::Values(false, true)),  // grad_act_scales off / on
    test_name_generator);

TEST_P(GroupedScaledSwiGLUTest, UnusedRows) {
  const auto data_type = std::get<0>(GetParam());
  const auto scale_type = std::get<1>(GetParam());
  const auto split_sizes = std::get<2>(GetParam());
  const auto unused_rows = std::get<3>(GetParam());
  const auto hidden = std::get<4>(GetParam());
  const auto compute_grad_scales = std::get<5>(GetParam());

  if (std::accumulate(split_sizes.begin(), split_sizes.end(), size_t{0}) + unused_rows == 0) {
    GTEST_SKIP() << "Empty buffer.";
  }

  using namespace test;
  TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(data_type, DataT, {
    TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(scale_type, ScaleT, {
      run_grouped_scaled_swiglu_test<DataT, ScaleT>(split_sizes, unused_rows, hidden,
                                                    compute_grad_scales);
    });
  });
}

// Test axes: data dtype, scale dtype, group sizes, rows past the last group, hidden (64 is
// vectorized, 100 takes the scalar fallback), and whether the backward reduces grad_act_scales.
INSTANTIATE_TEST_SUITE_P(
    OperatorTest_GroupedScaledSwiGLU, GroupedScaledSwiGLUTest,
    ::testing::Combine(::testing::Values(DType::kFloat32, DType::kBFloat16),
                       ::testing::Values(DType::kFloat32, DType::kBFloat16),
                       ::testing::Values(std::vector<int64_t>{64, 0, 37, 128},
                                         std::vector<int64_t>{16, 16},
                                         std::vector<int64_t>{0, 0}),
                       ::testing::Values(size_t{0}, size_t{51}),
                       ::testing::Values(size_t{64}, size_t{100}),
                       ::testing::Values(false, true)),
    [](const testing::TestParamInfo<GroupedScaledSwiGLUTest::ParamType> &info) {
      std::string groups;
      for (const auto size : std::get<2>(info.param)) {
        groups += "_" + std::to_string(size);
      }
      return std::string("data_") + test::typeName(std::get<0>(info.param)) + "_scale_" +
             test::typeName(std::get<1>(info.param)) + "_groups" + groups + "_unused_" +
             std::to_string(std::get<3>(info.param)) + "_h_" +
             std::to_string(std::get<4>(info.param)) +
             (std::get<5>(info.param) ? "_with_scale_grad" : "_no_scale_grad");
    });
