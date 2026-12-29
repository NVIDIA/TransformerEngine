/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

// Direct bitwise verification that transformer_engine::sigmoidf's branch-free PTX reciprocal
// matches __frcp_rn(1.0f + __expf(-x)) under --use_fast_math across all GPU architectures.
// This translation unit is compiled unconditionally with --use_fast_math and -DNVTE_FAST_MATH=1
// so the fast-math path is tested even when libtransformer_engine is built with
// NVTE_BUILD_ACTIVATION_WITH_FAST_MATH=OFF.

#ifndef NVTE_FAST_MATH
#error "test_sigmoidf.cu must be compiled with --use_fast_math and -DNVTE_FAST_MATH=1"
#endif

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <vector>

#include "util/math.h"

namespace {

constexpr int kBlockSize = 256;

__device__ inline float sigmoidf_reference(const float x) {
  return __frcp_rn(1.0f + __expf(-x));
}

// Under --use_fast_math (FTZ), __frcp_rn(2^127) flushes subnormal 2^-127 to +0.0f;
// in IEEE mode (without --use_fast_math) it returns 0x00400000u.
__global__ void check_ftz_active_kernel(uint32_t *out_bits) {
  volatile float v = 0x1p127f;
  *out_bits = __float_as_uint(__frcp_rn(v));
}

__global__ void check_bits_array_kernel(const uint32_t *inputs, uint32_t *got_out,
                                        uint32_t *ref_out, const size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = __uint_as_float(inputs[i]);
  got_out[i] = __float_as_uint(transformer_engine::sigmoidf(x));
  ref_out[i] = __float_as_uint(sigmoidf_reference(x));
}

struct SweepStats {
  unsigned long long mismatches;
  unsigned long long fast_path;
  unsigned long long slow_path;
  uint32_t first_x;
  uint32_t first_got;
  uint32_t first_ref;
};

__global__ void sweep_strided_kernel(const uint32_t start_bits, const uint32_t stride,
                                     const uint32_t count, SweepStats *stats) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const uint32_t bits_x = start_bits + idx * stride;
  const float x = __uint_as_float(bits_x);
  const uint32_t got = __float_as_uint(transformer_engine::sigmoidf(x));
  const uint32_t ref = __float_as_uint(sigmoidf_reference(x));
  const bool mis = (got != ref);
  const float y = 1.0f + __expf(-x);
  const bool slow = !(y < 0x1p126f);

  if (mis) {
    if (atomicCAS(&stats->first_x, 0xffffffffu, bits_x) == 0xffffffffu) {
      stats->first_got = got;
      stats->first_ref = ref;
    }
  }
  const unsigned active = __activemask();
  const unsigned mis_mask = __ballot_sync(active, mis);
  const unsigned slow_mask = __ballot_sync(active, slow);
  const unsigned fast_mask = __ballot_sync(active, !slow);
  const int leader = __ffs(active) - 1;
  if ((threadIdx.x & 31) == leader) {
    if (mis_mask) atomicAdd(&stats->mismatches, static_cast<unsigned long long>(__popc(mis_mask)));
    if (slow_mask) atomicAdd(&stats->slow_path, static_cast<unsigned long long>(__popc(slow_mask)));
    if (fast_mask) atomicAdd(&stats->fast_path, static_cast<unsigned long long>(__popc(fast_mask)));
  }
}

uint32_t float_to_bits(const float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

SweepStats run_sweep(const uint32_t start_bits, const uint32_t stride, const uint32_t count) {
  SweepStats init{0, 0, 0, 0xffffffffu, 0, 0};
  SweepStats *d_stats = nullptr;
  EXPECT_EQ(cudaMalloc(&d_stats, sizeof(SweepStats)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d_stats, &init, sizeof(SweepStats), cudaMemcpyHostToDevice), cudaSuccess);

  const uint32_t grid = (count + kBlockSize - 1) / kBlockSize;
  sweep_strided_kernel<<<grid, kBlockSize>>>(start_bits, stride, count, d_stats);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  SweepStats h_stats{};
  EXPECT_EQ(cudaMemcpy(&h_stats, d_stats, sizeof(SweepStats), cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(d_stats);
  return h_stats;
}

}  // namespace

TEST(SigmoidfFastMathTest, FastMathFtzActive) {
  uint32_t *d_bits = nullptr;
  ASSERT_EQ(cudaMalloc(&d_bits, sizeof(uint32_t)), cudaSuccess);
  check_ftz_active_kernel<<<1, 1>>>(d_bits);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t h_bits = 0xffffffffu;
  ASSERT_EQ(cudaMemcpy(&h_bits, d_bits, sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(d_bits);
  ASSERT_EQ(h_bits, 0x00000000u)
      << "Expected FTZ (--use_fast_math) to flush __frcp_rn(2^127) to +0.0f";
}

TEST(SigmoidfFastMathTest, EdgeValuesBitwiseMatch) {
  std::vector<uint32_t> inputs = {
      float_to_bits(0.0f),
      float_to_bits(-0.0f),
      float_to_bits(FLT_TRUE_MIN),
      float_to_bits(-FLT_TRUE_MIN),
      float_to_bits(1e-38f),
      float_to_bits(-1e-38f),
      float_to_bits(FLT_MIN),
      float_to_bits(-FLT_MIN),
      float_to_bits(-1.0f),
      float_to_bits(1.0f),
      float_to_bits(-10.0f),
      float_to_bits(10.0f),
      float_to_bits(-87.0f),
      float_to_bits(-87.3365f),
      float_to_bits(-87.33654f),
      float_to_bits(-87.33655f),
      float_to_bits(-87.3366f),
      float_to_bits(-88.0f),
      float_to_bits(-88.7228f),
      float_to_bits(-88.72284f),
      float_to_bits(-89.0f),
      float_to_bits(-100.0f),
      float_to_bits(100.0f),
      float_to_bits(FLT_MAX),
      float_to_bits(-FLT_MAX),
      float_to_bits(INFINITY),
      float_to_bits(-INFINITY),
      float_to_bits(NAN),
      float_to_bits(-NAN),
      0x7f800001u,  // signaling NaN
      0x7fc00001u,  // quiet NaN with payload
      0xffc00001u,  // negative quiet NaN with payload
  };

  const size_t n = inputs.size();
  uint32_t *d_in = nullptr;
  uint32_t *d_got = nullptr;
  uint32_t *d_ref = nullptr;
  ASSERT_EQ(cudaMalloc(&d_in, n * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_got, n * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ref, n * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_in, inputs.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice),
            cudaSuccess);

  check_bits_array_kernel<<<1, static_cast<unsigned>(n)>>>(d_in, d_got, d_ref, n);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint32_t> h_got(n), h_ref(n);
  ASSERT_EQ(cudaMemcpy(h_got.data(), d_got, n * sizeof(uint32_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(h_ref.data(), d_ref, n * sizeof(uint32_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(d_in);
  cudaFree(d_got);
  cudaFree(d_ref);

  for (size_t i = 0; i < n; ++i) {
    EXPECT_EQ(h_got[i], h_ref[i])
        << "Mismatch at index " << i << " (x bits 0x" << std::hex << std::setw(8)
        << std::setfill('0') << inputs[i] << "): got 0x" << std::setw(8) << h_got[i]
        << " vs ref 0x" << std::setw(8) << h_ref[i] << std::dec;
  }
}

TEST(SigmoidfFastMathTest, TransitionBoundaryExhaustiveBitwiseMatch) {
  // Negative floats are ordered monotonically by uint32 bit pattern (larger bits = more negative).
  // Exhaustively cover every FP32 ULP in [-90.0f, -86.0f], spanning both the y = 2^126 select
  // threshold (x ~= -87.3365448f) and the exp(-x) overflow boundary (x ~= -88.7228394f).
  const uint32_t lo_bits = float_to_bits(-86.0f);
  const uint32_t hi_bits = float_to_bits(-90.0f);
  ASSERT_GT(hi_bits, lo_bits);
  const uint32_t count = hi_bits - lo_bits + 1;

  const SweepStats stats = run_sweep(lo_bits, 1u, count);
  EXPECT_GT(stats.fast_path, 0ULL) << "Expected fast-path inputs (y < 2^126) in [-90, -86]";
  EXPECT_GT(stats.slow_path, 0ULL) << "Expected slow-path inputs (y >= 2^126) in [-90, -86]";
  EXPECT_EQ(stats.mismatches, 0ULL)
      << "First mismatch: x=0x" << std::hex << std::setw(8) << std::setfill('0') << stats.first_x
      << " got=0x" << std::setw(8) << stats.first_got << " ref=0x" << std::setw(8)
      << stats.first_ref << std::dec;
}

TEST(SigmoidfFastMathTest, DenseSweepBitwiseMatch) {
  // Sweep 2^24 (16,777,216) inputs (every 256th FP32 bit pattern across the full 2^32 space).
  constexpr uint32_t kStride = 256u;
  constexpr uint32_t kCount = 1u << 24;

  const SweepStats stats = run_sweep(0u, kStride, kCount);
  EXPECT_GT(stats.fast_path, 0ULL);
  EXPECT_GT(stats.slow_path, 0ULL);
  EXPECT_EQ(stats.mismatches, 0ULL)
      << "First mismatch: x=0x" << std::hex << std::setw(8) << std::setfill('0') << stats.first_x
      << " got=0x" << std::setw(8) << stats.first_got << " ref=0x" << std::setw(8)
      << stats.first_ref << std::dec;
}
