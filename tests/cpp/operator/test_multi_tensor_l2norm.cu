/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "multi_tensor/l2norm.cuh"

namespace {

using transformer_engine::multi_tensor_l2norm::cleanup_v2_device;
using transformer_engine::multi_tensor_l2norm::kBlockSize;
using transformer_engine::multi_tensor_l2norm::MaxNormFunctor;
using transformer_engine::multi_tensor_l2norm::reduce_block_into_lanes_max_op;

template <typename T>
struct DeviceBuffer {
  T *ptr = nullptr;

  explicit DeviceBuffer(size_t count) {
    EXPECT_EQ(cudaMalloc(&ptr, count * sizeof(T)), cudaSuccess);
  }
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

template <typename T>
T from_float(float v);

template <>
float from_float<float>(float v) {
  return v;
}

template <>
__half from_float<__half>(float v) {
  return __float2half(v);
}

template <>
__nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

__global__ void test_cleanup_v2_kernel(float *output, float *output_per_tensor, float *ret,
                                       float *ret_per_tensor, bool per_tensor,
                                       int max_chunks_per_tensor, int norm_type, float alpha,
                                       float beta) {
  cleanup_v2_device(output, output_per_tensor, ret, ret_per_tensor, per_tensor,
                    max_chunks_per_tensor, norm_type, alpha, beta);
}

template <typename T>
__global__ void test_max_norm_functor_kernel(int64_t chunk_size, int *noop_gmem,
                                             TensorListMetadata<1> tl, float *output,
                                             float *output_per_tensor, bool per_tensor,
                                             int max_chunks_per_tensor) {
  MaxNormFunctor<T>()(chunk_size, noop_gmem, tl, output, output_per_tensor, per_tensor,
                      max_chunks_per_tensor);
}

__global__ void test_reduce_block_single_warp_kernel(const float *in, float *out) {
  __shared__ float vals[32];
  float final = reduce_block_into_lanes_max_op(vals, in[threadIdx.x]);
  if (threadIdx.x == 0) {
    *out = final;
  }
}

void run_cleanup_v2_once(const std::vector<float> &h_output,
                         const std::vector<float> &h_output_per_tensor, float *ret_out,
                         float *ret_per_tensor_out) {
  DeviceBuffer<float> d_output(h_output.size());
  DeviceBuffer<float> d_output_per_tensor(h_output_per_tensor.size());
  DeviceBuffer<float> d_ret(1);
  DeviceBuffer<float> d_ret_per_tensor(1);
  ASSERT_TRUE(d_output.ptr && d_output_per_tensor.ptr && d_ret.ptr && d_ret_per_tensor.ptr);

  ASSERT_EQ(cudaMemcpy(d_output.ptr, h_output.data(), h_output.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_output_per_tensor.ptr, h_output_per_tensor.data(),
                       h_output_per_tensor.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ret.ptr, 0, sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ret_per_tensor.ptr, 0, sizeof(float)), cudaSuccess);

  test_cleanup_v2_kernel<<<1, kBlockSize>>>(d_output.ptr, d_output_per_tensor.ptr, d_ret.ptr,
                                            d_ret_per_tensor.ptr, true,
                                            static_cast<int>(h_output_per_tensor.size()), 0, 0.0f,
                                            1.0f);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  ASSERT_EQ(cudaMemcpy(ret_out, d_ret.ptr, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(ret_per_tensor_out, d_ret_per_tensor.ptr, sizeof(float), cudaMemcpyDeviceToHost),
      cudaSuccess);
}

template <typename T>
void run_max_norm_case(const std::vector<float> &h_vals, bool aligned, float init_output,
                       float *output_out, float *output_per_tensor_out, int *noop_out) {
  const size_t offset = aligned ? 0 : 1;
  std::vector<T> h_buf(h_vals.size() + offset, from_float<T>(0.0f));
  for (size_t i = 0; i < h_vals.size(); ++i) {
    h_buf[i + offset] = from_float<T>(h_vals[i]);
  }

  DeviceBuffer<T> d_buf(h_buf.size());
  DeviceBuffer<int> d_noop(1);
  DeviceBuffer<float> d_output(1);
  DeviceBuffer<float> d_output_per_tensor(1);
  ASSERT_TRUE(d_buf.ptr && d_noop.ptr && d_output.ptr && d_output_per_tensor.ptr);

  ASSERT_EQ(cudaMemcpy(d_buf.ptr, h_buf.data(), h_buf.size() * sizeof(T), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(d_noop.ptr, 0, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_output.ptr, &init_output, sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(d_output_per_tensor.ptr, 0, sizeof(float)), cudaSuccess);

  TensorListMetadata<1> tl{};
  tl.addresses[0][0] = d_buf.ptr + offset;
  tl.sizes[0] = static_cast<int64_t>(h_vals.size());
  tl.block_to_tensor[0] = 0;
  tl.block_to_chunk[0] = 0;
  tl.start_tensor_this_launch = 0;

  const int64_t chunk_size = aligned ? static_cast<int64_t>(h_vals.size()) : 1029;
  test_max_norm_functor_kernel<T><<<1, kBlockSize>>>(chunk_size, d_noop.ptr, tl, d_output.ptr,
                                                     d_output_per_tensor.ptr, true, 1);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  ASSERT_EQ(cudaMemcpy(output_out, d_output.ptr, sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(output_per_tensor_out, d_output_per_tensor.ptr, sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(noop_out, d_noop.ptr, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
}

template <typename T>
void check_max_norm_type() {
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();

  for (bool aligned : {true, false}) {
    const size_t n = aligned ? 2048 : 1029;
    SCOPED_TRACE(aligned ? "aligned" : "unaligned");

    float out = 0.0f;
    float out_pt = 0.0f;
    int noop = -1;

    // Finite negative values produce a positive maximum and keep noop == 0.
    {
      std::vector<float> vals(n, -1.0f);
      vals[n - 1] = -7.5f;
      ASSERT_NO_FATAL_FAILURE(run_max_norm_case<T>(vals, aligned, 0.0f, &out, &out_pt, &noop));
      EXPECT_FLOAT_EQ(out, 7.5f);
      EXPECT_FLOAT_EQ(out_pt, 7.5f);
      EXPECT_EQ(noop, 0);
    }

    // NaN at low and high indices mixed with finite values must propagate.
    for (size_t nan_idx : {size_t{0}, size_t{97}}) {
      std::vector<float> vals(n, 2.0f);
      vals[nan_idx] = kNaN;
      ASSERT_NO_FATAL_FAILURE(run_max_norm_case<T>(vals, aligned, 0.0f, &out, &out_pt, &noop));
      EXPECT_TRUE(std::isnan(out)) << "nan_idx=" << nan_idx;
      EXPECT_TRUE(std::isnan(out_pt)) << "nan_idx=" << nan_idx;
      EXPECT_EQ(noop, 1) << "nan_idx=" << nan_idx;
    }

    // Both Inf + NaN and NaN + Inf orderings must preserve NaN.
    for (bool nan_first : {false, true}) {
      std::vector<float> vals(n, 1.0f);
      vals[0] = nan_first ? kNaN : kInf;
      vals[1] = nan_first ? kInf : kNaN;
      ASSERT_NO_FATAL_FAILURE(run_max_norm_case<T>(vals, aligned, 0.0f, &out, &out_pt, &noop));
      EXPECT_TRUE(std::isnan(out)) << "nan_first=" << nan_first;
      EXPECT_TRUE(std::isnan(out_pt)) << "nan_first=" << nan_first;
      EXPECT_EQ(noop, 1) << "nan_first=" << nan_first;
    }

    // Pre-existing NaN in output[0] must survive a finite chunk reduction.
    {
      std::vector<float> vals(n, 3.0f);
      ASSERT_NO_FATAL_FAILURE(run_max_norm_case<T>(vals, aligned, kNaN, &out, &out_pt, &noop));
      EXPECT_TRUE(std::isnan(out));
      EXPECT_FLOAT_EQ(out_pt, 3.0f);
      EXPECT_EQ(noop, 0);
    }

    // +Inf without NaN propagates Inf and sets noop == 1.
    {
      std::vector<float> vals(n, 1.0f);
      vals[17] = kInf;
      ASSERT_NO_FATAL_FAILURE(run_max_norm_case<T>(vals, aligned, 0.0f, &out, &out_pt, &noop));
      EXPECT_TRUE(std::isinf(out));
      EXPECT_TRUE(std::isinf(out_pt));
      EXPECT_EQ(noop, 1);
    }
  }
}

TEST(MultiTensorL2NormMaxOpTest, CleanupV2MaxOpPerTensorNoRace) {
  std::vector<float> h_output(320);
  std::vector<float> h_output_per_tensor(512);
  for (size_t i = 0; i < h_output.size(); ++i) {
    h_output[i] = static_cast<float>(i + 1);
  }
  for (size_t i = 0; i < h_output_per_tensor.size(); ++i) {
    h_output_per_tensor[i] = static_cast<float>(i + 1);
  }

  for (int iter = 0; iter < 50; ++iter) {
    float ret = 0.0f;
    float ret_pt = 0.0f;
    ASSERT_NO_FATAL_FAILURE(run_cleanup_v2_once(h_output, h_output_per_tensor, &ret, &ret_pt));
    EXPECT_FLOAT_EQ(ret, 320.0f) << "iter=" << iter;
    EXPECT_FLOAT_EQ(ret_pt, 512.0f) << "iter=" << iter;
  }
}

TEST(MultiTensorL2NormMaxOpTest, CleanupV2MaxOpPropagatesNaN) {
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();

  for (size_t idx : {size_t{0}, size_t{31}, size_t{319}}) {
    std::vector<float> h_output(320, 2.0f);
    std::vector<float> h_output_per_tensor(512, 4.0f);
    h_output[idx] = kNaN;
    float ret = 0.0f;
    float ret_pt = 0.0f;
    ASSERT_NO_FATAL_FAILURE(run_cleanup_v2_once(h_output, h_output_per_tensor, &ret, &ret_pt));
    EXPECT_TRUE(std::isnan(ret)) << "output nan idx=" << idx;
    EXPECT_FLOAT_EQ(ret_pt, 4.0f) << "output nan idx=" << idx;
  }

  for (size_t idx : {size_t{0}, size_t{31}, size_t{511}}) {
    std::vector<float> h_output(320, 2.0f);
    std::vector<float> h_output_per_tensor(512, 4.0f);
    h_output_per_tensor[idx] = kNaN;
    float ret = 0.0f;
    float ret_pt = 0.0f;
    ASSERT_NO_FATAL_FAILURE(run_cleanup_v2_once(h_output, h_output_per_tensor, &ret, &ret_pt));
    EXPECT_FLOAT_EQ(ret, 2.0f) << "per_tensor nan idx=" << idx;
    EXPECT_TRUE(std::isnan(ret_pt)) << "per_tensor nan idx=" << idx;
  }

  {
    std::vector<float> h_output(320, 2.0f);
    std::vector<float> h_output_per_tensor(512, 4.0f);
    h_output[5] = kInf;
    h_output[200] = kNaN;
    h_output_per_tensor[7] = kNaN;
    h_output_per_tensor[400] = kInf;
    float ret = 0.0f;
    float ret_pt = 0.0f;
    ASSERT_NO_FATAL_FAILURE(run_cleanup_v2_once(h_output, h_output_per_tensor, &ret, &ret_pt));
    EXPECT_TRUE(std::isnan(ret));
    EXPECT_TRUE(std::isnan(ret_pt));
  }
}

TEST(MultiTensorL2NormMaxOpTest, MaxNormFunctorPropagatesNaNAndInf) {
  {
    SCOPED_TRACE("float");
    check_max_norm_type<float>();
  }
  {
    SCOPED_TRACE("half");
    check_max_norm_type<__half>();
  }
  {
    SCOPED_TRACE("bfloat16");
    check_max_norm_type<__nv_bfloat16>();
  }
}

TEST(MultiTensorL2NormMaxOpTest, ReduceBlockSingleWarpMaxOp) {
  DeviceBuffer<float> d_in(32);
  DeviceBuffer<float> d_out(1);
  ASSERT_TRUE(d_in.ptr && d_out.ptr);

  std::vector<float> h_in(32);
  for (int i = 0; i < 32; ++i) {
    h_in[i] = -static_cast<float>(i + 1);
  }
  ASSERT_EQ(cudaMemcpy(d_in.ptr, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  test_reduce_block_single_warp_kernel<<<1, 32>>>(d_in.ptr, d_out.ptr);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  float h_out = 0.0f;
  ASSERT_EQ(cudaMemcpy(&h_out, d_out.ptr, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_FLOAT_EQ(h_out, 32.0f);

  h_in[19] = std::numeric_limits<float>::quiet_NaN();
  ASSERT_EQ(cudaMemcpy(d_in.ptr, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  test_reduce_block_single_warp_kernel<<<1, 32>>>(d_in.ptr, d_out.ptr);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  ASSERT_EQ(cudaMemcpy(&h_out, d_out.ptr, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_TRUE(std::isnan(h_out));
}

}  // namespace
