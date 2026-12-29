/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <omp.h>

#include <transformer_engine/activation.h>
#include <transformer_engine/transpose.h>
#include "../test_common.h"

using namespace transformer_engine;
using namespace test;

namespace {

template <typename IType, typename OType>
void compute_ref_cast_dgated_swiglu(const IType * const grad,
                                    const IType * const input,
                                    const float scale,
                                    OType * const output,
                                    float * const amax_ptr,
                                    const size_t rows,
                                    const size_t cols) {
  float amax = 0;
  const size_t stride = cols * 2;

  #pragma omp parallel for reduction(max: amax) proc_bind(spread)
  for (size_t i = 0; i < rows; i++) {
    for (size_t j = 0; j < cols; j++) {
      float grad_elt = static_cast<float>(grad[i * cols + j]);
      float silu_elt = static_cast<float>(input[i * stride + j]);
      float gate_elt = static_cast<float>(input[i * stride + cols + j]);

      float after_dsilu = dsilu(silu_elt) * grad_elt * gate_elt;
      float after_dgate = grad_elt * silu(silu_elt);

      if (abs(after_dsilu) > amax) { amax = abs(after_dsilu); }
      if (abs(after_dgate) > amax) { amax = abs(after_dgate); }

      output[i * stride + j] = static_cast<OType>(scale * after_dsilu);
      output[i * stride + cols + j] = static_cast<OType>(scale * after_dgate);
    }
  }

  *amax_ptr = amax;
}

template <typename IType, typename OType>
void performTest(const std::vector<size_t>& shape) {
  using namespace test;

  DType itype = TypeInfo<IType>::dtype;
  DType otype = TypeInfo<OType>::dtype;

  std::vector<size_t> input_shape = shape;
  input_shape[input_shape.size() - 1] *= 2;

  const size_t input_size = product(input_shape);

  const size_t rows = first_dimension(shape);
  const size_t cols = last_dimension(shape);

  Tensor grad("grad", shape, itype);
  Tensor input("input", input_shape, itype);
  Tensor output_c("output_c", input_shape, otype);

  fillUniform(&grad);
  fillUniform(&input);
  setRandomScale(&output_c);
  const float ref_scale = isFp8Type(otype) ? output_c.scale() : 1.0f;

  std::unique_ptr<OType[]> ref_output_c = std::make_unique<OType[]>(input_size);

  nvte_dswiglu(grad.data(), input.data(), output_c.data(), 0);
  cudaDeviceSynchronize();

  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  float ref_amax;
  compute_ref_cast_dgated_swiglu(grad.rowwise_cpu_dptr<IType>(),
                                 input.rowwise_cpu_dptr<IType>(),
                                 ref_scale,
                                 ref_output_c.get(),
                                 &ref_amax,
                                 rows,
                                 cols);

  if (isFp8Type(otype)) {
    auto [atol_amax, rtol_amax] = getTolerances(DType::kFloat32);
    compareResults("amax", output_c.amax(), ref_amax, atol_amax, rtol_amax);
    float ref_scale_inv = 1.f / ref_scale;
    compareResults("scale_inv", output_c.rowwise_scale_inv(), ref_scale_inv, atol_amax, rtol_amax);
  }

  auto [atol, rtol] = getTolerances(otype);
  compareResults("output_c", output_c, ref_output_c.get(), true, atol, rtol);
}

std::vector<std::vector<size_t>> test_cases = {
  {128, 128},
  {256, 256},
  {768, 1024},
  {256, 65536},
  {2048, 12288},
  {65536, 128},
  {217, 256},
  {1296},
  {5, 4, 3, 160},
};

}  // namespace

class CastSwiGLUTestSuite
    : public ::testing::TestWithParam<std::tuple<
          transformer_engine::DType, transformer_engine::DType, std::vector<size_t>>> {};

TEST_P(CastSwiGLUTestSuite, TestCastSwiGLU) {
  using namespace transformer_engine;
  using namespace test;
  // Skip tests for pre-Blackwell architectures
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
      GTEST_SKIP();
  }

  const DType input_type = std::get<0>(GetParam());
  const DType output_type = std::get<1>(GetParam());
  const auto size = std::get<2>(GetParam());

  if (size.back() % 32 != 0) {
      GTEST_SKIP();
  }

  TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(
      input_type, InputType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(
          output_type, OutputType, performTest<InputType, OutputType>(size);););
}

TEST(CastSwiGLUEdgeTest, ExtremeInputsMatchReference) {
  using namespace transformer_engine;
  using namespace test;
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP();
  }

  // Cover boundary values around y = 1 + exp(-x) >= 2^126 (x <= -87.3365), large positive x,
  // subnormals, signed zeros, infinities, NaN, and normal ranges on Blackwell's TMA gated
  // backward kernel. Direct bitwise verification of fast-math sigmoidf across all architectures
  // lives in tests/cpp/util/test_sigmoidf.cu.
  constexpr size_t rows = 128;
  constexpr size_t cols = 128;
  constexpr size_t num_elems = rows * cols;

  Tensor grad("grad", std::vector<size_t>{rows, cols}, DType::kFloat32);
  Tensor input("input", std::vector<size_t>{rows, cols * 2}, DType::kFloat32);
  Tensor output("output", std::vector<size_t>{rows, cols * 2}, DType::kFloat32);

  const float edge_vals[] = {
      0.0f, -0.0f, 1e-38f, -1e-38f, -1.0f, 1.0f, -10.0f, 10.0f,
      -87.0f, -87.3365f, -87.3366f, -88.0f, -88.7228f, -89.0f, -100.0f, 100.0f,
      INFINITY, -INFINITY, NAN,
  };
  constexpr size_t n_edges = sizeof(edge_vals) / sizeof(edge_vals[0]);

  float *grad_h = grad.rowwise_cpu_dptr<float>();
  float *input_h = input.rowwise_cpu_dptr<float>();
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      const float v = edge_vals[(i * cols + j) % n_edges];
      grad_h[i * cols + j] = 1.0f;
      input_h[i * cols * 2 + j] = v;
      input_h[i * cols * 2 + cols + j] = 1.0f;
    }
  }
  grad.from_cpu();
  input.from_cpu();

  nvte_dswiglu(grad.data(), input.data(), output.data(), 0);
  cudaDeviceSynchronize();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  output.to_cpu();

  std::unique_ptr<float[]> ref(new float[num_elems * 2]);
  float ref_amax = 0.0f;
  compute_ref_cast_dgated_swiglu<float, float>(
      grad_h, input_h, 1.0f, ref.get(), &ref_amax, rows, cols);

  // Check element-by-element with pure relative tolerance on normal non-zero outputs (including
  // ~1e-36 boundary values at x = -87.0f, -87.3365f where atol = 1e-6 would mask returning zero)
  // and explicit NaN / +/-Inf matching. kRtol = 1e-4 accommodates __expf(-x)'s documented
  // O(|x|) ULP bound (~100 ULP ~= 1.2e-5 relative error at x = -87.3365) while rejecting 0.
  const float *got = output.rowwise_cpu_dptr<float>();
  constexpr float kRtol = 1e-4f;
  constexpr float kFltMin = 0x1p-126f;
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      const float x = input_h[i * cols * 2 + j];
      const bool input_subnormal = (x != 0.0f) && (std::fabs(x) < kFltMin);
      const bool recip_subnormal = std::isfinite(x) && (1.0f + std::exp(-x) >= 0x1p126f);
      for (size_t half = 0; half < 2; ++half) {
        const size_t idx = i * cols * 2 + half * cols + j;
        const float g = got[idx];
        const float r = ref[idx];
        if (std::isnan(r)) {
          ASSERT_TRUE(std::isnan(g)) << "Expected NaN for x=" << x << " half=" << half
                                     << ", got " << g;
        } else if (std::isinf(r)) {
          ASSERT_TRUE(std::isinf(g) && std::signbit(g) == std::signbit(r))
              << "Expected " << r << " for x=" << x << " half=" << half << ", got " << g;
        } else if (r == 0.0f) {
          ASSERT_EQ(g, 0.0f) << "Expected 0 for x=" << x << " half=" << half << ", got " << g;
        } else {
          // Under NVTE_BUILD_ACTIVATION_WITH_FAST_MATH=ON (FTZ), subnormal inputs or subnormal
          // reciprocals (y >= 2^126) flush to 0; under IEEE builds they match ref within kRtol.
          const bool ftz_zero_allowed =
              recip_subnormal || (input_subnormal && half == 1);
          const bool matches_ref = std::fabs(g - r) <= kRtol * std::fabs(r);
          ASSERT_TRUE(matches_ref || (ftz_zero_allowed && g == 0.0f))
              << "Mismatch for x=" << x << " half=" << half << ": got " << g << " vs ref " << r;
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest, CastSwiGLUTestSuite,
    ::testing::Combine(
        ::testing::Values(DType::kFloat32, DType::kBFloat16, DType::kFloat16),
        ::testing::Values(DType::kFloat8E4M3, DType::kFloat8E5M2),
        ::testing::ValuesIn(test_cases)),
    [](const testing::TestParamInfo<CastSwiGLUTestSuite::ParamType> &info) {
      std::string name = test::typeName(std::get<0>(info.param)) + "X" +
                         test::typeName(std::get<1>(info.param));
      const auto& shape = std::get<2>(info.param);
      for ( const auto& s: shape) {
        name += "X" + std::to_string(s);
      }
      return name;
    });
