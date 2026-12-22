/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <transformer_engine/softmax.h>
#include "../test_common.h"

using namespace transformer_engine;

namespace {

template <typename Type>
void ref_softmax_row(Type *out, const Type *in, const uint8_t *mask, int cols, float scale) {
  float max_value = -std::numeric_limits<float>::infinity();
  bool has_unmasked = false;
  for (int j = 0; j < cols; ++j) {
    if (mask != nullptr && mask[j] == 1) continue;
    max_value = std::max(max_value, static_cast<float>(in[j]) * scale);
    has_unmasked = true;
  }
  if (!has_unmasked) {
    for (int j = 0; j < cols; ++j) {
      out[j] = static_cast<Type>(0.0f);
    }
    return;
  }
  float sum = 0.0f;
  for (int j = 0; j < cols; ++j) {
    if (mask != nullptr && mask[j] == 1) {
      out[j] = static_cast<Type>(0.0f);
      continue;
    }
    const float val = std::exp(static_cast<float>(in[j]) * scale - max_value);
    sum += val;
    out[j] = static_cast<Type>(val);
  }
  for (int j = 0; j < cols; ++j) {
    out[j] = static_cast<Type>(static_cast<float>(out[j]) / sum);
  }
}

template <typename Type>
void ref_softmax_bwd(Type *grad_in, const Type *grad, const Type *softmax, int cols, float scale) {
  float sum = 0.0f;
  for (int j = 0; j < cols; ++j) {
    sum += static_cast<float>(grad[j]) * static_cast<float>(softmax[j]);
  }
  for (int j = 0; j < cols; ++j) {
    grad_in[j] =
        static_cast<Type>(scale * (static_cast<float>(grad[j]) - sum) *
                          static_cast<float>(softmax[j]));
  }
}

template <typename Type>
void ref_upper_row(Type *out, const Type *in, int row, int cols, float scale) {
  float max_value = -10000.0f;
  for (int j = 0; j <= row; ++j) {
    max_value = std::max(max_value, static_cast<float>(in[j]) * scale);
  }
  float sum = 0.0f;
  for (int j = 0; j < cols; ++j) {
    if (j <= row) {
      const float val = std::exp(static_cast<float>(in[j]) * scale - max_value);
      sum += val;
      out[j] = static_cast<Type>(val);
    } else {
      out[j] = static_cast<Type>(0.0f);
    }
  }
  for (int j = 0; j <= row; ++j) {
    out[j] = static_cast<Type>(static_cast<float>(out[j]) / sum);
  }
}

template <typename Type>
void test_scaled_softmax(DType dtype, size_t cols) {
  using namespace test;
  constexpr size_t batches = 2;
  constexpr size_t heads = 2;
  constexpr size_t rows = 8;
  constexpr float scale = 0.7f;
  const size_t elements_total = batches * heads * rows * cols;
  Tensor input("input", std::vector<size_t>{batches, heads, rows, cols}, dtype);
  Tensor softmax("softmax", std::vector<size_t>{batches, heads, rows, cols}, dtype);
  Tensor grad("grad", std::vector<size_t>{batches, heads, rows, cols}, dtype);
  Tensor grad_out("grad_out", std::vector<size_t>{batches, heads, rows, cols}, dtype);
  fillUniform(&input);
  fillUniform(&grad);
  nvte_scaled_softmax_forward(input.data(), softmax.data(), scale, 0);
  nvte_scaled_softmax_backward(grad.data(), softmax.data(), grad_out.data(), scale, 0);
  cudaDeviceSynchronize();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  std::unique_ptr<Type[]> ref = std::make_unique<Type[]>(elements_total);
  std::unique_ptr<Type[]> ref_grad = std::make_unique<Type[]>(elements_total);
  const Type *input_cpu = input.rowwise_cpu_dptr<Type>();
  const Type *grad_cpu = grad.rowwise_cpu_dptr<Type>();
  for (size_t row = 0; row < elements_total / cols; ++row) {
    ref_softmax_row(ref.get() + row * cols, input_cpu + row * cols, nullptr, cols, scale);
    ref_softmax_bwd(ref_grad.get() + row * cols, grad_cpu + row * cols, ref.get() + row * cols,
                    cols, scale);
  }
  auto [atol, rtol] = getTolerances(dtype);
  // Fused fp16/bf16 softmax backward differs from the fp32 reference by a few ULP.
  atol = (dtype == DType::kBFloat16) ? 2e-3 : 1e-4;
  compareResults("scaled_softmax_fwd", softmax, ref.get(), true, atol, rtol);
  compareResults("scaled_softmax_bwd", grad_out, ref_grad.get(), true, atol, rtol);
}

template <typename Type>
void test_masked_softmax(DType dtype, size_t cols) {
  using namespace test;
  constexpr size_t batches = 2;
  constexpr size_t heads = 2;
  constexpr size_t rows = 8;
  constexpr float scale = -0.3f;
  const size_t elements_total = batches * heads * rows * cols;
  Tensor input("input", std::vector<size_t>{batches, heads, rows, cols}, dtype);
  Tensor mask("mask", std::vector<size_t>{1, 1, rows, cols}, DType::kByte);
  Tensor softmax("softmax", std::vector<size_t>{batches, heads, rows, cols}, dtype);
  Tensor grad("grad", std::vector<size_t>{batches, heads, rows, cols}, dtype);
  Tensor grad_out("grad_out", std::vector<size_t>{batches, heads, rows, cols}, dtype);
  fillUniform(&input);
  fillUniform(&grad);
  uint8_t *mask_cpu = mask.rowwise_cpu_dptr<uint8_t>();
  for (size_t i = 0; i < rows * cols; ++i) {
    mask_cpu[i] = (i % 7 == 0) ? 1 : 0;
  }
  mask.from_cpu();
  nvte_scaled_masked_softmax_forward(input.data(), mask.data(), softmax.data(), scale, 0);
  nvte_scaled_masked_softmax_backward(grad.data(), softmax.data(), grad_out.data(), scale, 0);
  cudaDeviceSynchronize();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  std::unique_ptr<Type[]> ref = std::make_unique<Type[]>(elements_total);
  std::unique_ptr<Type[]> ref_grad = std::make_unique<Type[]>(elements_total);
  const Type *input_cpu = input.rowwise_cpu_dptr<Type>();
  const Type *grad_cpu = grad.rowwise_cpu_dptr<Type>();
  for (int row = 0; row < batches * heads * rows; ++row) {
    const int mask_row = row % rows;
    ref_softmax_row(ref.get() + row * cols, input_cpu + row * cols, mask_cpu + mask_row * cols,
                    cols, scale);
    ref_softmax_bwd(ref_grad.get() + row * cols, grad_cpu + row * cols, ref.get() + row * cols,
                    cols, scale);
  }
  auto [atol, rtol] = getTolerances(dtype);
  // Fused fp16/bf16 softmax backward differs from the fp32 reference by a few ULP.
  atol = (dtype == DType::kBFloat16) ? 2e-3 : 1e-4;
  compareResults("masked_softmax_fwd", softmax, ref.get(), true, atol, rtol);
  compareResults("masked_softmax_bwd", grad_out, ref_grad.get(), true, atol, rtol);
}

template <typename Type>
void test_upper_softmax(DType dtype, size_t seq) {
  using namespace test;
  // attn_batches must be a multiple of the kernel's batches_per_block (up to 8).
  constexpr size_t attn_batches = 8;
  constexpr float scale = 1.2f;
  const size_t elements_total = attn_batches * seq * seq;
  Tensor input("input", std::vector<size_t>{attn_batches, seq, seq}, dtype);
  Tensor softmax("softmax", std::vector<size_t>{attn_batches, seq, seq}, dtype);
  Tensor grad("grad", std::vector<size_t>{attn_batches, seq, seq}, dtype);
  Tensor grad_out("grad_out", std::vector<size_t>{attn_batches, seq, seq}, dtype);
  fillUniform(&input);
  fillUniform(&grad);
  nvte_scaled_upper_triang_masked_softmax_forward(input.data(), softmax.data(), scale, 0);
  nvte_scaled_upper_triang_masked_softmax_backward(grad.data(), softmax.data(), grad_out.data(),
                                                   scale, 0);
  cudaDeviceSynchronize();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  std::unique_ptr<Type[]> ref = std::make_unique<Type[]>(elements_total);
  std::unique_ptr<Type[]> ref_grad = std::make_unique<Type[]>(elements_total);
  const Type *input_cpu = input.rowwise_cpu_dptr<Type>();
  const Type *grad_cpu = grad.rowwise_cpu_dptr<Type>();
  for (int batch = 0; batch < attn_batches; ++batch) {
    for (int row = 0; row < seq; ++row) {
      const size_t offset = (batch * seq + row) * seq;
      ref_upper_row(ref.get() + offset, input_cpu + offset, row, seq, scale);
      ref_softmax_bwd(ref_grad.get() + offset, grad_cpu + offset, ref.get() + offset, seq, scale);
      for (int col = row + 1; col < seq; ++col) {
        ref_grad[offset + col] = static_cast<Type>(0.0f);
      }
    }
  }
  auto [atol, rtol] = getTolerances(dtype);
  // Upper-triangular backward diverges more near the causal diagonal; looser atol.
  atol = (dtype == DType::kBFloat16) ? 1e-2 : 2e-3;
  compareResults("upper_softmax_fwd", softmax, ref.get(), true, atol, rtol);
  compareResults("upper_softmax_bwd", grad_out, ref_grad.get(), true, atol, rtol);
}

template <typename Type>
void test_masked_softmax_large_negative_and_full_mask(DType dtype, size_t cols) {
  using namespace test;
  constexpr size_t batches = 1;
  constexpr size_t heads = 1;
  constexpr size_t rows = 16;
  const size_t elements_total = batches * heads * rows * cols;
  Tensor input("input", std::vector<size_t>{batches, heads, rows, cols}, dtype);
  Tensor mask("mask", std::vector<size_t>{1, 1, rows, cols}, DType::kByte);
  Tensor softmax("softmax", std::vector<size_t>{batches, heads, rows, cols}, dtype);

  // Exercise exact -9999 (-101 * 99), -10000 (-100 * 100), -12000 (-120 * 100),
  // and fully masked rows across both FP16 and BF16.
  struct Case {
    float val;
    float scale;
    bool all_masked;
  };
  const Case cases[] = {
      {-101.0f, 99.0f, false},
      {-100.0f, 100.0f, false},
      {-120.0f, 100.0f, false},
      {1.0f, 1.0f, true},
  };
  for (const auto &c : cases) {
    Type *in_cpu = input.rowwise_cpu_dptr<Type>();
    uint8_t *mask_cpu = mask.rowwise_cpu_dptr<uint8_t>();
    for (size_t r = 0; r < rows; ++r) {
      for (size_t j = 0; j < cols; ++j) {
        in_cpu[r * cols + j] = static_cast<Type>(c.val);
        mask_cpu[r * cols + j] = (c.all_masked || j >= cols / 2) ? 1 : 0;
      }
    }
    input.from_cpu();
    mask.from_cpu();
    nvte_scaled_masked_softmax_forward(input.data(), mask.data(), softmax.data(), c.scale, 0);
    cudaDeviceSynchronize();
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    std::unique_ptr<Type[]> ref = std::make_unique<Type[]>(elements_total);
    for (size_t r = 0; r < rows; ++r) {
      ref_softmax_row(ref.get() + r * cols, in_cpu + r * cols, mask_cpu + r * cols, cols, c.scale);
    }
    softmax.to_cpu();
    const Type *out_cpu = softmax.rowwise_cpu_dptr<Type>();
    for (size_t i = 0; i < elements_total; ++i) {
      ASSERT_TRUE(std::isfinite(static_cast<float>(out_cpu[i])))
          << "Non-finite output at index " << i
          << ", val=" << c.val << ", scale=" << c.scale
          << ", all_masked=" << c.all_masked;
    }

    auto [atol, rtol] = getTolerances(dtype);
    compareResults("masked_softmax_large_neg", softmax, ref.get(), true, atol, rtol,
                   /*if_on_gpus=*/false);
  }
}

}  // namespace

// Dispatch a 16-bit float dtype to a templated test body. Mirrors
// TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT but uses the test harness's own fp16/bf16
// aliases so we don't have to include common.h here -- doing so would make the
// test's Tensor type ambiguous with transformer_engine::Tensor.
#define SOFTMAX_TEST_DISPATCH_16BIT(dtype, fn, cols)         \
  switch (dtype) {                                           \
    case DType::kFloat16:                                    \
      fn<test::fp16>(dtype, cols);                           \
      break;                                                 \
    case DType::kBFloat16:                                   \
      fn<test::bf16>(dtype, cols);                           \
      break;                                                 \
    default:                                                 \
      GTEST_FAIL() << "Unsupported 16-bit dtype for test";   \
  }

using SoftmaxTestParams = std::tuple<DType, int>;

class SoftmaxApiTestSuite : public ::testing::TestWithParam<SoftmaxTestParams> {};

TEST_P(SoftmaxApiTestSuite, ScaledSoftmax) {
  const auto [dtype, cols] = GetParam();
  SOFTMAX_TEST_DISPATCH_16BIT(dtype, test_scaled_softmax, cols);
}

TEST_P(SoftmaxApiTestSuite, MaskedSoftmax) {
  const auto [dtype, cols] = GetParam();
  SOFTMAX_TEST_DISPATCH_16BIT(dtype, test_masked_softmax, cols);
}

TEST_P(SoftmaxApiTestSuite, MaskedSoftmaxLargeNegativeAndFullMask) {
  const auto [dtype, cols] = GetParam();
  SOFTMAX_TEST_DISPATCH_16BIT(dtype, test_masked_softmax_large_negative_and_full_mask, cols);
}

TEST_P(SoftmaxApiTestSuite, UpperTriangularSoftmax) {
  const auto [dtype, cols] = GetParam();
  SOFTMAX_TEST_DISPATCH_16BIT(dtype, test_upper_softmax, cols);
}

INSTANTIATE_TEST_SUITE_P(OperatorTest, SoftmaxApiTestSuite,
                         ::testing::Combine(
                             ::testing::Values(DType::kFloat16, DType::kBFloat16),
                             ::testing::Values(32, 112, 1024)),
                         [](const testing::TestParamInfo<SoftmaxTestParams> &info) {
                           const DType dtype = std::get<0>(info.param);
                           const int cols = std::get<1>(info.param);
                           return test::typeName(dtype) + "_Cols" + std::to_string(cols);
                         });
