/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cublasmp.h>
#include <cuda.h>
#include <gtest/gtest.h>
#include <mpi.h>
#include <nccl.h>
#include <transformer_engine/comm_gemm.h>
#include <transformer_engine/comm_gemm_overlap.h>
#include <transformer_engine/gemm.h>
#include <transformer_engine/transformer_engine.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "../cpp/test_common.h"
#include "common.h"

using transformer_engine::DType;
using transformer_engine::TypeInfo;

namespace {

// Single-GPU reference GEMM with an optional bias and GELU epilogue. In the backward pass
// (grad=true), bias receives the bias gradient and pre_gelu_out provides the GELU input.
void ReferenceGemm(NVTETensor a, NVTETensor b, NVTETensor d, NVTETensor bias,
                   NVTETensor pre_gelu_out, bool transa, bool transb, bool grad,
                   NVTETensor workspace, bool accumulate, cudaStream_t stream) {
  const bool with_gelu = nvte_tensor_data(pre_gelu_out) != nullptr;
  transformer_engine::MatmulConfigWrapper config;
  if (grad) {
    config.set_dbias_tensor(bias);
    config.set_with_dgelu_epilogue(with_gelu);
  } else {
    config.set_bias_tensor(bias);
    config.set_with_gelu_epilogue(with_gelu);
  }
  config.set_epilogue_aux_tensor(pre_gelu_out);
  const float alpha = 1.0f;
  const float beta = accumulate ? 1.0f : 0.0f;
  nvte_cublas_gemm(transa, transb, &alpha, a, b, &beta, accumulate ? d : nullptr, d, workspace,
                   config, stream);
}

template <typename T>
int OrderedHalfBits(T value) {
  unsigned short bits;
  if constexpr (std::is_same_v<T, test::fp16>) {
    bits = __half_as_ushort(value);
  } else {
    static_assert(std::is_same_v<T, test::bf16>);
    bits = __bfloat16_as_ushort(value);
  }
  const int magnitude = bits & 0x7fff;
  return bits & 0x8000 ? -magnitude : magnitude;
}

template <typename T>
bool WithinOneOutputUlp(T actual, float expected) {
  return std::isfinite(static_cast<float>(actual)) && std::isfinite(expected) &&
         std::abs(OrderedHalfBits(actual) - OrderedHalfBits(static_cast<T>(expected))) <= 1;
}

}  // namespace

#define CHECK_MPI(expr)                                              \
  do {                                                               \
    int err = (expr);                                                \
    if (err != MPI_SUCCESS) {                                        \
      char err_str[MPI_MAX_ERROR_STRING + 1]{};                      \
      int _len{};                                                    \
      MPI_Error_string(err, err_str, &_len);                         \
      EXPECT_TRUE(false) << "MPI error: " << err << ": " << err_str; \
    }                                                                \
  } while (false)

#define CHECK_NCCL(expr)                                                              \
  do {                                                                                \
    ncclResult_t err = (expr);                                                        \
    if (err != ncclSuccess) {                                                         \
      EXPECT_TRUE(false) << "NCCL error: " << err << ": " << ncclGetErrorString(err); \
    }                                                                                 \
  } while (false)

#define CHECK_CU(expr)                                          \
  do {                                                          \
    CUresult err = (expr);                                      \
    if (err != CUDA_SUCCESS) {                                  \
      const char* str{};                                        \
      CUresult e_str = cuGetErrorString(err, &str);             \
      if (e_str != CUDA_SUCCESS) str = "(unknown)";             \
      EXPECT_TRUE(false) << "CU error: " << err << ": " << str; \
    }                                                           \
  } while (false)

class CublasMpEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override {
    if (!nvte_built_with_cublasmp()) {
      GTEST_SKIP() << "test_comm_gemm requires TE/Common to be built with "
                      "NVTE_WITH_CUBLASMP=1.";
    }
  }
};

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  CHECK_MPI(MPI_Init(&argc, &argv));
  ::testing::AddGlobalTestEnvironment(new CublasMpEnvironment);
  auto ret = RUN_ALL_TESTS();
  CHECK_MPI(MPI_Finalize());
  return ret;
}

int GetDeviceComputeCapability(int device_id) {
  int major{};
  int minor{};
  CHECK_CU(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_id));
  CHECK_CU(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_id));
  return major * 10 + minor;
}

template <typename T>
bool IsDTypeSupported(int /* device_id */) {
  return true;
}

template <>
bool IsDTypeSupported<test::fp8e5m2>(int device_id) {
  return GetDeviceComputeCapability(device_id) >= 89;
}

template <>
bool IsDTypeSupported<test::fp8e4m3>(int device_id) {
  return GetDeviceComputeCapability(device_id) >= 89;
}

template <typename... Ts>
bool AllDTypesSupported(int device_id) {
  return (IsDTypeSupported<Ts>(device_id) && ...);
}

template <typename T>
std::vector<T> CopyMatrix(const std::vector<T>& data, size_t mstart, size_t nstart, size_t msize,
                          size_t nsize, size_t ld) {
  std::vector<T> ret(msize * nsize);
  size_t dst = 0;
  for (size_t j = nstart; j < nstart + nsize; ++j) {
    for (size_t i = mstart; i < mstart + msize; ++i) {
      ret[dst++] = data[j * ld + i];
    }
  }
  return ret;
}

template <typename T>
std::vector<float> CastToFloat(const std::vector<T>& in) {
  std::vector<float> out(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    out[i] = static_cast<float>(in[i]);
  }
  return out;
}

template <typename T>
ncclDataType_t NcclDataType();

template <>
ncclDataType_t NcclDataType<test::fp16>() {
  return ncclFloat16;
}

template <>
ncclDataType_t NcclDataType<test::bf16>() {
  return ncclBfloat16;
}

template <>
ncclDataType_t NcclDataType<test::fp32>() {
  return ncclFloat;
}

template <>
ncclDataType_t NcclDataType<test::fp8e4m3>() {
  return ncclFloat8e4m3;
}

template <>
ncclDataType_t NcclDataType<test::fp8e5m2>() {
  return ncclFloat8e5m2;
}



template <typename T>
std::vector<T> AllGatherColsSharded(const std::vector<T>& local, int64_t rows, int64_t local_cols,
                                    int64_t global_cols) {
  std::vector<int64_t> cols_per_rank{};
  int nranks{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  cols_per_rank.resize(nranks);
  CHECK_MPI(MPI_Allgather(&local_cols, 1, MPI_INT64_T, cols_per_rank.data(), 1, MPI_INT64_T,
                          MPI_COMM_WORLD));

  std::vector<int> counts(nranks);
  std::vector<int> displs(nranks, 0);
  for (int r = 0; r < nranks; ++r) {
    counts[r] = static_cast<int>(cols_per_rank[r] * rows * sizeof(T));
    if (r > 0) displs[r] = displs[r - 1] + counts[r - 1];
  }

  std::vector<T> gathered(rows * global_cols);
  CHECK_MPI(MPI_Allgatherv(local.data(), static_cast<int>(local.size() * sizeof(T)), MPI_BYTE,
                           gathered.data(), counts.data(), displs.data(), MPI_BYTE,
                           MPI_COMM_WORLD));
  return gathered;
}

template <typename T>
std::vector<T> AllGatherRowsSharded(const std::vector<T>& local, int64_t local_rows, int64_t cols,
                                    int64_t global_rows) {
  std::vector<int64_t> rows_per_rank{};
  int nranks{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  rows_per_rank.resize(nranks);
  CHECK_MPI(MPI_Allgather(&local_rows, 1, MPI_INT64_T, rows_per_rank.data(), 1, MPI_INT64_T,
                          MPI_COMM_WORLD));

  std::vector<int> counts(nranks);
  std::vector<int> displs(nranks, 0);
  for (int r = 0; r < nranks; ++r) {
    counts[r] = static_cast<int>(rows_per_rank[r] * sizeof(T));
    if (r > 0) displs[r] = displs[r - 1] + counts[r - 1];
  }

  std::vector<T> gathered(global_rows * cols);
  for (int64_t col = 0; col < cols; ++col) {
    const auto* send = reinterpret_cast<const uint8_t*>(local.data() + col * local_rows);
    auto* recv = reinterpret_cast<uint8_t*>(gathered.data() + col * global_rows);
    CHECK_MPI(MPI_Allgatherv(send, static_cast<int>(local_rows * sizeof(T)), MPI_BYTE, recv,
                             counts.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD));
  }
  return gathered;
}

template <typename T>
test::Tensor Make(size_t m, size_t n, float scale) {
  test::Tensor ret("", std::vector{n, m}, TypeInfo<T>::dtype);
  if (test::isFp8Type(TypeInfo<T>::dtype)) {
    ret.set_scale(scale);
    ret.set_scale_inv(1.0 / scale);
  }
  return ret;
}

template <typename T>
test::Tensor MakeFromData(const std::vector<T>& data, size_t mstart, size_t nstart, size_t msize,
                          size_t nsize, size_t ld, float scale) {
  test::Tensor ret("", std::vector{nsize, msize}, TypeInfo<T>::dtype);
  if (test::isFp8Type(TypeInfo<T>::dtype)) {
    ret.set_scale(scale);
    ret.set_scale_inv(1.0 / scale);
  }
  auto local = CopyMatrix(data, mstart, nstart, msize, nsize, ld);
  NVTE_CHECK_CUDA(cudaMemcpy(ret.rowwise_dptr(), local.data(), local.size() * sizeof local[0],
                             cudaMemcpyDefault));
  return ret;
}

template <typename T>
float GetScale(float amax) {
  if constexpr (sizeof(T) > 1) return 1.0;
  return static_cast<float>(static_cast<T>(std::numeric_limits<float>::max())) / amax;
}

struct Params {
  DType a_type;
  DType b_type;
  DType d_type;
  bool transa;
  bool transb;
  size_t m;
  size_t n;
  size_t k;
  float tol;
};

class CommGemmFixure : public ::testing::TestWithParam<Params> {
 protected:
  enum class OverlapType {
    kAllGather,
    kReduceScatter,
    kAllReduce,
  };

  CommGemmFixure() {
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks_));
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank_));
    NVTE_CHECK_CUDA(cudaSetDevice(rank_));
    ncclUniqueId id{};
    if (rank_ == 0) CHECK_NCCL(ncclGetUniqueId(&id));
    CHECK_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    CHECK_NCCL(ncclCommInitRank(&comm_, nranks_, id, rank_));
    ctx_ = nvte_comm_gemm_ctx_create(comm_, nranks_, rank_);
  }
  ~CommGemmFixure() {
    nvte_comm_gemm_ctx_destroy(ctx_);
    ncclCommDestroy(comm_);
  }

  struct PatternDims {
    int64_t a_rows_start;
    int64_t a_rows_num;
    int64_t a_cols_start;
    int64_t a_cols_num;
    int64_t b_rows_start;
    int64_t b_rows_num;
    int64_t b_cols_start;
    int64_t b_cols_num;
    int64_t d_rows_start;
    int64_t d_rows_num;
    int64_t d_cols_start;
    int64_t d_cols_num;
  };

  virtual PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) = 0;

  virtual OverlapType overlap_type() const = 0;

  virtual void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                        const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                        bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                        cudaStream_t stream) = 0;

  template <typename AType, typename BType, typename DType, typename BiasType>
  void Run(bool transa, bool transb, size_t m, size_t n, size_t k, float tol) {
    if (!AllDTypesSupported<AType, BType, DType, BiasType>(rank_))
      GTEST_SKIP() << "FP8 is not supported on device " << rank_;

    cudaStream_t stream{};
    NVTE_CHECK_CUDA(cudaStreamCreate(&stream));

    constexpr float MAX_IN = 1.0;
    std::mt19937 rng(12);
    std::uniform_real_distribution<float> dist(0.0, MAX_IN);

    float a_scale = GetScale<AType>(MAX_IN);
    float b_scale = GetScale<BType>(MAX_IN);
    float d_scale = GetScale<DType>(MAX_IN * MAX_IN * k);
    float bias_scale = GetScale<BiasType>(MAX_IN);

    std::vector<AType> adata(m * k);
    std::generate(adata.begin(), adata.end(),
                  [&rng, &dist, a_scale] { return static_cast<AType>(dist(rng) * a_scale); });
    std::vector<BType> bdata(k * n);
    std::generate(bdata.begin(), bdata.end(),
                  [&rng, &dist, b_scale] { return static_cast<BType>(dist(rng) * b_scale); });
    std::vector<BiasType> biasdata(m);
    std::generate(biasdata.begin(), biasdata.end(), [&rng, &dist, bias_scale] {
      return static_cast<BiasType>(dist(rng) * bias_scale);
    });

    auto dims = DistributeTensors(m, n, k);
    auto a = transa ? MakeFromData<AType>(adata, dims.a_rows_start, dims.a_cols_start,
                                          dims.a_rows_num, dims.a_cols_num, k, a_scale)
                    : MakeFromData<AType>(adata, dims.a_cols_start, dims.a_rows_start,
                                          dims.a_cols_num, dims.a_rows_num, m, a_scale);
    auto b = transb ? MakeFromData<BType>(bdata, dims.b_cols_start, dims.b_rows_start,
                                          dims.b_cols_num, dims.b_rows_num, n, b_scale)
                    : MakeFromData<BType>(bdata, dims.b_rows_start, dims.b_cols_start,
                                          dims.b_rows_num, dims.b_cols_num, k, b_scale);
    auto bias = MakeFromData<BiasType>(biasdata, dims.d_rows_start, 0, dims.d_rows_num, 1, m,
                                       bias_scale);
    auto d = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
    auto aux = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);

    bool grad = false;
    bool accumulate = false;
    CommGemm(m, n, k, a.data(), b.data(), d.data(), bias.data(), aux.data(), transa, transb, grad,
             accumulate, 0 /*comm_sm_count*/, stream);
    auto workspace = Make<uint8_t>(1, 32 << 20, 1.0);

    std::vector<float> out_golden{};
    const bool all_gather = overlap_type() == OverlapType::kAllGather;
    if (all_gather) {
      // Build AG reference input by explicitly all-gathering the sharded input operand.
      std::vector<BType> b_global_data{};
      if (transb) {
        auto b_local = CopyMatrix(bdata, dims.b_cols_start, dims.b_rows_start, dims.b_cols_num,
                                  dims.b_rows_num, n);
        b_global_data = AllGatherRowsSharded(b_local, dims.b_cols_num, k, n);
      } else {
        auto b_local = CopyMatrix(bdata, dims.b_rows_start, dims.b_cols_start, dims.b_rows_num,
                                  dims.b_cols_num, k);
        b_global_data = AllGatherColsSharded(b_local, k, dims.b_cols_num, n);
      }

      auto b_ref =
          transb ? MakeFromData<BType>(b_global_data, 0, 0, n, k, n, b_scale)
                 : MakeFromData<BType>(b_global_data, 0, 0, k, n, k, b_scale);
      auto d_ref = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
      auto aux_ref = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
      ReferenceGemm(a.data(), b_ref.data(), d_ref.data(), bias.data(), aux_ref.data(), transa,
                    transb, grad, workspace.data(), accumulate, stream);

      std::vector<DType> out_ref(dims.d_rows_num * dims.d_cols_num);
      NVTE_CHECK_CUDA(cudaMemcpy(out_ref.data(), d_ref.rowwise_dptr(),
                                 out_ref.size() * sizeof(out_ref[0]), cudaMemcpyDefault));
      out_golden = CastToFloat(out_ref);
    } else {
      transformer_engine::TensorWrapper empty_bias(nullptr, std::vector<size_t>{0},
                                                   TypeInfo<BiasType>::dtype);
      auto d_partial = Make<DType>(m, n, d_scale);
      auto aux_partial = Make<DType>(m, n, d_scale);
      ReferenceGemm(a.data(), b.data(), d_partial.data(), empty_bias.data(), aux_partial.data(),
                    transa, transb, grad, workspace.data(), accumulate, stream);

      std::vector<DType> partial_host(m * n);
      NVTE_CHECK_CUDA(cudaMemcpy(partial_host.data(), d_partial.rowwise_dptr(),
                                 partial_host.size() * sizeof(partial_host[0]),
                                 cudaMemcpyDefault));
      std::vector<float> partial_float = CastToFloat(partial_host);

      auto d_partial_float = Make<float>(m, n, 1.0f);
      NVTE_CHECK_CUDA(cudaMemcpy(d_partial_float.rowwise_dptr(), partial_float.data(),
                                 partial_float.size() * sizeof(float), cudaMemcpyDefault));

      std::vector<float> reduced;
      if (overlap_type() == OverlapType::kReduceScatter) {
        auto d_reduced_float = Make<float>(dims.d_rows_num, dims.d_cols_num, 1.0f);
        CHECK_NCCL(ncclReduceScatter(d_partial_float.rowwise_dptr(), d_reduced_float.rowwise_dptr(),
                                     dims.d_rows_num * dims.d_cols_num, ncclFloat, ncclSum,
                                     comm_, stream));

        reduced.resize(dims.d_rows_num * dims.d_cols_num);
        NVTE_CHECK_CUDA(cudaMemcpy(reduced.data(), d_reduced_float.rowwise_dptr(),
                                   reduced.size() * sizeof(float), cudaMemcpyDefault));
      } else {
        CHECK_NCCL(ncclAllReduce(d_partial_float.rowwise_dptr(), d_partial_float.rowwise_dptr(),
                                 m * n, ncclFloat, ncclSum, comm_, stream));

        reduced.resize(m * n);
        NVTE_CHECK_CUDA(cudaMemcpy(reduced.data(), d_partial_float.rowwise_dptr(),
                                   reduced.size() * sizeof(float), cudaMemcpyDefault));
      }

      for (size_t col = 0; col < dims.d_cols_num; ++col) {
        for (size_t row = 0; row < m; ++row) {
          reduced[col * m + row] += static_cast<float>(biasdata[row]);
        }
      }
      out_golden = std::move(reduced);
    }

    NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
    NVTE_CHECK_CUDA(cudaStreamDestroy(stream));
    std::vector<DType> out(dims.d_rows_num * dims.d_cols_num);
    NVTE_CHECK_CUDA(
        cudaMemcpy(out.data(), d.rowwise_dptr(), out.size() * sizeof out[0], cudaMemcpyDefault));
    NVTE_CHECK(out.size() == out_golden.size());
    constexpr bool is_fp16_or_bf16_gemm =
        std::is_same_v<AType, DType> && std::is_same_v<BType, DType> &&
        (std::is_same_v<DType, test::fp16> || std::is_same_v<DType, test::bf16>);
    // On SM120, cuBLASMp can store split-K partials in FP16/BF16. This can
    // shift outputs by one ULP relative to the cuBLASLt reference's FP32 partials.
    const bool allow_one_output_ulp =
        is_fp16_or_bf16_gemm && all_gather && GetDeviceComputeCapability(rank_) == 120;
    for (size_t i = 0; i < out.size(); ++i) {
      if constexpr (is_fp16_or_bf16_gemm) {
        if (allow_one_output_ulp && WithinOneOutputUlp(out[i], out_golden[i])) continue;
      }
      EXPECT_NEAR(static_cast<float>(out[i]), out_golden[i], tol);
    }
  }

  NVTECommGemmCtx* ctx_{};
  int nranks_{};
  int rank_{};
  ncclComm_t comm_{};
};

struct AgGemm : public CommGemmFixure {
  OverlapType overlap_type() const override { return OverlapType::kAllGather; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    auto a_cols_num = nvte_comm_gemm_numroc(ctx_, m);
    auto b_cols_num = nvte_comm_gemm_numroc(ctx_, n);

    int64_t a_cols_start{};
    int64_t b_cols_start{};
    MPI_Exscan(&a_cols_num, &a_cols_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Exscan(&b_cols_num, &b_cols_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    return PatternDims{
        .a_rows_start = 0,
        .a_rows_num = k,
        .a_cols_start = a_cols_start,
        .a_cols_num = a_cols_num,
        .b_rows_start = 0,
        .b_rows_num = k,
        .b_cols_start = b_cols_start,
        .b_cols_num = b_cols_num,
        .d_rows_start = a_cols_start,
        .d_rows_num = a_cols_num,
        .d_cols_start = 0,
        .d_cols_num = n,
    };
  }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_all_gather_gemm(ctx_, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                         accumulate, comm_sm_count, stream, kNVTECommGemmAlgoDefault);
  }
};

struct GemmRs : public CommGemmFixure {
  OverlapType overlap_type() const override { return OverlapType::kReduceScatter; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    auto rows_num = nvte_comm_gemm_numroc(ctx_, k);
    auto d_cols_num = nvte_comm_gemm_numroc(ctx_, n);

    int64_t rows_start{};
    int64_t d_cols_start{};
    MPI_Exscan(&rows_num, &rows_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Exscan(&d_cols_num, &d_cols_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    return PatternDims{
        .a_rows_start = rows_start,
        .a_rows_num = rows_num,
        .a_cols_start = 0,
        .a_cols_num = m,
        .b_rows_start = rows_start,
        .b_rows_num = rows_num,
        .b_cols_start = 0,
        .b_cols_num = n,
        .d_rows_start = 0,
        .d_rows_num = m,
        .d_cols_start = d_cols_start,
        .d_cols_num = d_cols_num,
    };
  }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_gemm_reduce_scatter(ctx_, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                             accumulate, comm_sm_count, stream, kNVTECommGemmAlgoDefault);
  }
};

#if CUBLASMP_VERSION >= 900
struct GemmAr : public CommGemmFixure {
  OverlapType overlap_type() const override { return OverlapType::kAllReduce; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    auto rows_num = nvte_comm_gemm_numroc(ctx_, k);

    int64_t rows_start{};
    MPI_Exscan(&rows_num, &rows_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    return PatternDims{
        .a_rows_start = rows_start,
        .a_rows_num = rows_num,
        .a_cols_start = 0,
        .a_cols_num = m,
        .b_rows_start = rows_start,
        .b_rows_num = rows_num,
        .b_cols_start = 0,
        .b_cols_num = n,
        .d_rows_start = 0,
        .d_rows_num = m,
        .d_cols_start = 0,
        .d_cols_num = n,
    };
  }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_gemm_all_reduce(ctx_, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                         accumulate, comm_sm_count, stream, kNVTECommGemmAlgoDefault);
  }
};
#endif  // CUBLASMP_VERSION >= 900

TEST_P(AgGemm, Gemm) {
  auto [a_type, b_type, d_type, transa, transb, m, n, k, tol] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
}

TEST_P(GemmRs, Gemm) {
  auto [a_type, b_type, d_type, transa, transb, m, n, k, tol] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
}

#if CUBLASMP_VERSION >= 900
TEST_P(GemmAr, Gemm) {
  auto [a_type, b_type, d_type, transa, transb, m, n, k, tol] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
}
#endif  // CUBLASMP_VERSION >= 900

std::string ParamSuffix(const testing::TestParamInfo<Params>& info) {
  const auto [a_type, b_type, d_type, transa, transb, m, n, k, _tol] = info.param;
  std::ostringstream ss;
  ss << static_cast<int>(a_type) << "_" << static_cast<int>(b_type) << "_"
     << static_cast<int>(d_type) << "_" << (transa ? "T" : "N") << (transb ? "T" : "N") << "_" << m
     << "x" << n << "x" << k;
  return ss.str();
}

INSTANTIATE_TEST_SUITE_P(AgGemm, AgGemm,
                         testing::Values(Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, false, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, true, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                true, false, 256, 128, 64, 1e-3},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, false, 256, 128, 64, 1e-3},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, true, 256, 128, 64, 1e-3},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, true, false, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat8E4M3, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat8E4M3, DType::kFloat8E5M2,
                                                DType::kFloat16, true, false, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat8E5M2, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 256, 128, 64, 1e-3}),
                         &ParamSuffix);

INSTANTIATE_TEST_SUITE_P(GemmRs, GemmRs,
                         testing::Values(Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, false, 64, 128, 256, 7e-2},
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, true, 64, 128, 256, 7e-2},
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                true, false, 64, 128, 256, 7e-2},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, false, 64, 128, 256, 6e-1},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, true, 64, 128, 256, 6e-1},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, true, false, 64, 128, 256, 6e-1},
                                         Params{DType::kFloat8E4M3, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 64, 128, 256, 1e-1},
                                         Params{DType::kFloat8E4M3, DType::kFloat8E5M2,
                                                DType::kFloat16, true, false, 64, 128, 256, 7e-2},
                                         Params{DType::kFloat8E5M2, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 64, 128, 256, 7e-2}),
                         &ParamSuffix);

#if CUBLASMP_VERSION >= 900
INSTANTIATE_TEST_SUITE_P(
    GemmAr, GemmAr,
    testing::Values(Params{DType::kFloat16, DType::kFloat16, DType::kFloat16, true, false, 64,
                           64 * 4, 64 * 4, 7e-2},
                    Params{DType::kBFloat16, DType::kBFloat16, DType::kBFloat16, true, false, 64,
                           64 * 4, 64 * 4, 6e-1},
                    Params{DType::kFloat8E5M2, DType::kFloat8E4M3, DType::kFloat16, true, false,
                           128, 128 * 4, 128 * 4, 1.5e-1},
                    Params{DType::kFloat8E4M3, DType::kFloat8E5M2, DType::kFloat16, true, false,
                           128, 128 * 4, 128 * 4, 1.5e-1},
                    Params{DType::kFloat8E4M3, DType::kFloat8E4M3, DType::kFloat16, true, false,
                           128, 128 * 4, 128 * 4, 1.5e-1}),
    &ParamSuffix);
#endif  // CUBLASMP_VERSION >= 900
