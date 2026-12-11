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
#include <transformer_engine/cast.h>
#include <transformer_engine/comm_gemm.h>
#include <transformer_engine/gemm.h>
#include <transformer_engine/transformer_engine.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <string>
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

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  CHECK_MPI(MPI_Init(&argc, &argv));
  auto ret = RUN_ALL_TESTS();
  CHECK_MPI(MPI_Finalize());
  return ret;
}

// Whether TE/Common was built with `backend`.
bool IsBackendAvailable(NVTECommGemmBackend backend) {
  return backend != kNVTECommGemmBackendCublasMp || nvte_cublasmp_version() != 0;
}

constexpr const char* kCublasMpUnavailable =
    "The cuBLASMp backend requires TE/Common to be built with NVTE_WITH_CUBLASMP=1.";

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

// `source` quantized to MXFP8 `dtype` with GEMM-swizzled scales.
test::Tensor QuantizeMxfp8(const test::Tensor& source, DType dtype, cudaStream_t stream) {
  test::Tensor ret("", source.rowwise_shape(), dtype, true, false, NVTE_MXFP8_1D_SCALING);
  ret.set_with_gemm_swizzled_scales(true);
  nvte_quantize(source.data(), ret.data(), nullptr, stream);
  return ret;
}

// The values of a row-major [rows, cols] tensor, quantized to MXFP8 `dtype` and dequantized.
template <typename T>
std::vector<T> QuantizeDequantizeMxfp8(const std::vector<T>& values, size_t rows, size_t cols,
                                       DType dtype) {
  test::Tensor tensor("", std::vector{rows, cols}, TypeInfo<T>::dtype);
  NVTE_CHECK_CUDA(cudaMemcpy(tensor.rowwise_dptr(), values.data(), values.size() * sizeof values[0],
                             cudaMemcpyDefault));
  auto quantized = QuantizeMxfp8(tensor, dtype, 0);
  nvte_dequantize(quantized.data(), tensor.data(), 0);
  std::vector<T> ret(values.size());
  NVTE_CHECK_CUDA(
      cudaMemcpy(ret.data(), tensor.rowwise_dptr(), ret.size() * sizeof ret[0], cudaMemcpyDefault));
  return ret;
}

struct Params {
  NVTECommGemmBackend backend;
  NVTECommGemmAlgoType algo;
  bool aggregate;
  DType a_type;
  DType b_type;
  DType d_type;
  bool transa;
  bool transb;
  size_t m;
  size_t n;
  size_t k;
  float tol;
  bool n_per_rank = false;  // The global n is n * nranks.
  // With MXFP8, A and B are BF16 values quantized to MXFP8 a_type and b_type for the comm+GEMM.
  NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING;
};

// Rank counts that the Userbuffers collective kernels support: those of the pipelined
// reduce-scatter and of the bulk overlaps.
bool IsUbCollectiveRankCount(int nranks) {
  return nranks == 2 || nranks == 4 || nranks == 8 || nranks == 16 || nranks == 32;
}

class CommGemmFixure : public ::testing::TestWithParam<Params> {
 protected:
  enum class OverlapType {
    kAllGather,
    kReduceScatter,
    kAllReduce,
    kNone,  // A bulk overlap: the GEMM is local, and the communication is independent of it.
  };

  void SetUp() override {
    if (!IsBackendAvailable(GetParam().backend)) GTEST_SKIP() << kCublasMpUnavailable;
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks_));
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank_));
    NVTE_CHECK_CUDA(cudaSetDevice(rank_));
    ncclUniqueId id{};
    if (rank_ == 0) CHECK_NCCL(ncclGetUniqueId(&id));
    CHECK_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    CHECK_NCCL(ncclCommInitRank(&comm_, nranks_, id, rank_));
    ctx_ = nvte_comm_gemm_ctx_create_v2(comm_, nranks_, rank_, GetParam().backend);
    if (GetParam().aggregate) {
      const uint8_t aggregate = 1;
      nvte_comm_gemm_ctx_set_attribute(ctx_, kNVTECommGemmAttrAggregate, &aggregate,
                                       sizeof aggregate);
    }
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
    const bool mxfp8 = GetParam().scaling_mode == NVTE_MXFP8_1D_SCALING;
    if (mxfp8 && test::getDeviceComputeCapability() < test::blackwellComputeCapability)
      GTEST_SKIP() << "MXFP8 requires compute capability 10.0+";

    cudaStream_t stream{};
    NVTE_CHECK_CUDA(cudaStreamCreate(&stream));

    // The Userbuffers reduce-scatter fuses the bias only, and its pipelined kernels sum the
    // partials in BF16. Its operands are drawn from {0, 1} and each rank's bias from integers in
    // [1, 4] plus the rank, so for up to 8 ranks every partial and every sum of partials is an
    // integer <= k + 60, which BF16 represents exactly for k <= 196 whatever the reduction order.
    const bool ub_reduce_scatter = overlap_type() == OverlapType::kReduceScatter &&
                                   GetParam().backend == kNVTECommGemmBackendUserbuffers;
    // cuBLASLt rejects MXFP8 GEMMs whose epilogue outputs the GELU input in BF16 (GELU_AUX), so
    // MXFP8 GEMMs fuse the bias only.
    const bool fuse_gelu = !ub_reduce_scatter && !mxfp8;
    // The GEMM of a bulk overlap leaves SMs to the communication, so cuBLAS may pick another
    // algorithm than for the reference. Its operands are drawn from {0, 1} too, which makes the
    // sums exact in any order.
    const bool exact_operands = ub_reduce_scatter || overlap_type() == OverlapType::kNone;

    constexpr float MAX_IN = 1.0;
    std::mt19937 rng(12);
    std::uniform_real_distribution<float> dist(0.0, MAX_IN);
    std::bernoulli_distribution coin{};
    // MXFP8 operands are integers in [0, 14] times 1/2, 1 or 2. MXFP8 represents them exactly and
    // their products sum exactly in FP32 in any order, so the MXFP8 GEMM computes the reference.
    std::uniform_int_distribution<int> mxfp8_value(0, 14);
    std::uniform_int_distribution<int> mxfp8_exponent(-1, 1);
    auto draw = [&] {
      if (exact_operands) return static_cast<float>(coin(rng));
      if (mxfp8) return std::ldexp(static_cast<float>(mxfp8_value(rng)), mxfp8_exponent(rng));
      return dist(rng);
    };

    float a_scale = GetScale<AType>(MAX_IN);
    float b_scale = GetScale<BType>(MAX_IN);
    float d_scale = GetScale<DType>(MAX_IN * MAX_IN * k);
    float bias_scale = GetScale<BiasType>(MAX_IN);

    std::vector<AType> adata(m * k);
    std::generate(adata.begin(), adata.end(),
                  [&draw, a_scale] { return static_cast<AType>(draw() * a_scale); });
    std::vector<BType> bdata(k * n);
    std::generate(bdata.begin(), bdata.end(),
                  [&draw, b_scale] { return static_cast<BType>(draw() * b_scale); });
    std::vector<BiasType> biasdata(m);
    if (overlap_type() == OverlapType::kReduceScatter) {
      // Each rank adds its own bias, which differs between even and odd ranks. A bias of at least 1
      // exceeds every tolerance, so a reduction that drops the bias of a rank or adds it more than
      // once fails. The rank term stays at most 1, which keeps the summed bias small at any number
      // of ranks.
      std::uniform_int_distribution<int> bias_value(1, 4);
      std::generate(biasdata.begin(), biasdata.end(), [this, &rng, &bias_value, bias_scale] {
        return static_cast<BiasType>((bias_value(rng) + rank_ % 2) * bias_scale);
      });
    } else {
      std::generate(biasdata.begin(), biasdata.end(), [&rng, &dist, bias_scale] {
        return static_cast<BiasType>(dist(rng) * bias_scale);
      });
    }
    if (mxfp8) {
      // A [m, k] and B [n, k], quantized along k.
      NVTE_CHECK(transa && !transb, "The MXFP8 cases use the TN layout");
      adata = QuantizeDequantizeMxfp8(adata, m, k, GetParam().a_type);
      bdata = QuantizeDequantizeMxfp8(bdata, n, k, GetParam().b_type);
    }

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
    transformer_engine::TensorWrapper empty_bias(nullptr, std::vector<size_t>{0},
                                                 TypeInfo<BiasType>::dtype);
    transformer_engine::TensorWrapper empty_aux(nullptr, std::vector<size_t>{0},
                                                TypeInfo<DType>::dtype);
    bool grad = false;
    bool accumulate = false;
    // The comm+GEMM takes the MXFP8 operands, and the reference uses their values in a and b.
    test::Tensor a_mxfp8;
    test::Tensor b_mxfp8;
    if (mxfp8) {
      a_mxfp8 = QuantizeMxfp8(a, GetParam().a_type, stream);
      b_mxfp8 = QuantizeMxfp8(b, GetParam().b_type, stream);
    }
    CommGemm(m, n, k, mxfp8 ? a_mxfp8.data() : a.data(), mxfp8 ? b_mxfp8.data() : b.data(),
             d.data(), bias.data(), fuse_gelu ? aux.data() : empty_aux.data(), transa, transb,
             grad, accumulate, 0 /*comm_sm_count*/, stream);
    auto workspace = Make<uint8_t>(1, 32 << 20, 1.0);

    std::vector<float> out_golden{};
    if (overlap_type() == OverlapType::kAllGather || overlap_type() == OverlapType::kNone) {
      // Build AG reference input by explicitly all-gathering the sharded input operand. The GEMM of
      // a bulk overlap is local, and every rank holds all of B.
      std::vector<BType> b_global_data = bdata;
      if (overlap_type() == OverlapType::kAllGather) {
        if (transb) {
          auto b_local = CopyMatrix(bdata, dims.b_cols_start, dims.b_rows_start, dims.b_cols_num,
                                    dims.b_rows_num, n);
          b_global_data = AllGatherRowsSharded(b_local, dims.b_cols_num, k, n);
        } else {
          auto b_local = CopyMatrix(bdata, dims.b_rows_start, dims.b_cols_start, dims.b_rows_num,
                                    dims.b_cols_num, k);
          b_global_data = AllGatherColsSharded(b_local, k, dims.b_cols_num, n);
        }
      }

      auto b_ref =
          transb ? MakeFromData<BType>(b_global_data, 0, 0, n, k, n, b_scale)
                 : MakeFromData<BType>(b_global_data, 0, 0, k, n, k, b_scale);
      auto d_ref = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
      auto aux_ref = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
      ReferenceGemm(a.data(), b_ref.data(), d_ref.data(), bias.data(),
                    fuse_gelu ? aux_ref.data() : empty_aux.data(), transa, transb, grad,
                    workspace.data(), accumulate, stream);

      std::vector<DType> out_ref(dims.d_rows_num * dims.d_cols_num);
      NVTE_CHECK_CUDA(cudaMemcpy(out_ref.data(), d_ref.rowwise_dptr(),
                                 out_ref.size() * sizeof(out_ref[0]), cudaMemcpyDefault));
      out_golden = CastToFloat(out_ref);
    } else {
      auto d_partial = Make<DType>(m, n, d_scale);
      auto aux_partial = Make<DType>(m, n, d_scale);
      ReferenceGemm(a.data(), b.data(), d_partial.data(), empty_bias.data(),
                    fuse_gelu ? aux_partial.data() : empty_aux.data(), transa, transb, grad,
                    workspace.data(), accumulate, stream);

      std::vector<DType> partial_host(m * n);
      NVTE_CHECK_CUDA(cudaMemcpy(partial_host.data(), d_partial.rowwise_dptr(),
                                 partial_host.size() * sizeof(partial_host[0]),
                                 cudaMemcpyDefault));
      std::vector<float> partial_float = CastToFloat(partial_host);

      auto d_partial_float = Make<float>(m, n, 1.0f);
      NVTE_CHECK_CUDA(cudaMemcpy(d_partial_float.rowwise_dptr(), partial_float.data(),
                                 partial_float.size() * sizeof(float), cudaMemcpyDefault));

      std::vector<float> reduced;
      std::vector<float> bias_golden = CastToFloat(biasdata);
      if (overlap_type() == OverlapType::kReduceScatter) {
        auto d_reduced_float = Make<float>(dims.d_rows_num, dims.d_cols_num, 1.0f);
        CHECK_NCCL(ncclReduceScatter(d_partial_float.rowwise_dptr(), d_reduced_float.rowwise_dptr(),
                                     dims.d_rows_num * dims.d_cols_num, ncclFloat, ncclSum,
                                     comm_, stream));

        reduced.resize(dims.d_rows_num * dims.d_cols_num);
        NVTE_CHECK_CUDA(cudaMemcpy(reduced.data(), d_reduced_float.rowwise_dptr(),
                                   reduced.size() * sizeof(float), cudaMemcpyDefault));
        // D = RS(AB + bias) adds the sum of the biases of all ranks.
        CHECK_MPI(MPI_Allreduce(MPI_IN_PLACE, bias_golden.data(), static_cast<int>(m), MPI_FLOAT,
                                MPI_SUM, MPI_COMM_WORLD));
      } else {
        CHECK_NCCL(ncclAllReduce(d_partial_float.rowwise_dptr(), d_partial_float.rowwise_dptr(),
                                 m * n, ncclFloat, ncclSum, comm_, stream));

        reduced.resize(m * n);
        NVTE_CHECK_CUDA(cudaMemcpy(reduced.data(), d_partial_float.rowwise_dptr(),
                                   reduced.size() * sizeof(float), cudaMemcpyDefault));
      }

      for (size_t col = 0; col < dims.d_cols_num; ++col) {
        for (size_t row = 0; row < m; ++row) {
          reduced[col * m + row] += bias_golden[row];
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
    for (size_t i = 0; i < out.size(); ++i) {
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
                         accumulate, comm_sm_count, stream, GetParam().algo);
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
                             accumulate, comm_sm_count, stream, GetParam().algo);
  }
};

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
                         accumulate, comm_sm_count, stream, GetParam().algo);
  }
};

TEST_P(AgGemm, Gemm) {
  auto [backend, algo, aggregate, a_type, b_type, d_type, transa, transb, m, n, k, tol,
        n_per_rank, scaling_mode] = GetParam();
  if (aggregate && nranks_ % 2 != 0) {
    GTEST_SKIP() << "kNVTECommGemmAttrAggregate needs an even number of ranks (got " << nranks_
                 << ")";
  }
  const size_t global_n = n_per_rank ? n * nranks_ : n;
  // Run draws the values of MXFP8 operands in BF16.
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      mxfp8 ? DType::kBFloat16 : a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          mxfp8 ? DType::kBFloat16 : b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType,
              Run<AType, BType, DType, DType>(transa, transb, m, global_n, k, tol);)));
}

TEST_P(GemmRs, Gemm) {
  auto [backend, algo, aggregate, a_type, b_type, d_type, transa, transb, m, n, k, tol,
        n_per_rank, scaling_mode] = GetParam();
  if (backend == kNVTECommGemmBackendUserbuffers && algo != kNVTECommGemmAlgoSplitP2P &&
      !IsUbCollectiveRankCount(nranks_)) {
    GTEST_SKIP() << "The Userbuffers pipelined reduce-scatter needs 2, 4, 8, 16 or 32 ranks (got "
                 << nranks_ << ")";
  }
  const size_t global_n = n_per_rank ? n * nranks_ : n;
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType,
              Run<AType, BType, DType, DType>(transa, transb, m, global_n, k, tol);)));
}

TEST_P(GemmAr, Gemm) {
  auto [backend, algo, aggregate, a_type, b_type, d_type, transa, transb, m, n, k, tol,
        n_per_rank, scaling_mode] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
}

std::string ParamSuffix(const testing::TestParamInfo<Params>& info) {
  const auto [backend, algo, aggregate, a_type, b_type, d_type, transa, transb, m, n, k, _tol,
              n_per_rank, scaling_mode] = info.param;
  std::ostringstream ss;
  ss << static_cast<int>(a_type) << "_" << static_cast<int>(b_type) << "_"
     << static_cast<int>(d_type) << "_" << (transa ? "T" : "N") << (transb ? "T" : "N") << "_" << m
     << "x" << n << (n_per_rank ? "xP" : "") << "x" << k
     << (backend == kNVTECommGemmBackendCublasMp ? "_cublasmp" : "_ub")
     << "_algo" << static_cast<int>(algo) << (aggregate ? "_agg" : "")
     << (scaling_mode == NVTE_MXFP8_1D_SCALING ? "_mxfp8" : "");
  return ss.str();
}

INSTANTIATE_TEST_SUITE_P(
    AgGemm, AgGemm,
    testing::Values(
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, false, false, 256, 128, 64, 1e-3},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, false, true, 256, 128, 64, 1e-3},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, true, false, 256, 128, 64, 1e-3},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, false, false, 256, 128, 64, 1e-3},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, false, true, 256, 128, 64, 1e-3},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 256, 128, 64, 1e-3},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat8E4M3,
               DType::kFloat8E4M3, DType::kFloat16, true, false, 256, 128, 64, 1e-3},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat8E4M3,
               DType::kFloat8E5M2, DType::kFloat16, true, false, 256, 128, 64, 1e-3},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat8E5M2,
               DType::kFloat8E4M3, DType::kFloat16, true, false, 256, 128, 64, 1e-3},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, true, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, false, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, false, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, true, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, false, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, true, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, true, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, true, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, true, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, false, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, false, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, true, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, false, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false,
               DType::kFloat8E4M3, DType::kFloat8E4M3, DType::kBFloat16, true, false, 256, 128,
               128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false,
               DType::kFloat8E4M3, DType::kFloat8E4M3, DType::kBFloat16, true, false, 256, 128,
               128, 1e-3, true, NVTE_MXFP8_1D_SCALING}),
    &ParamSuffix);

INSTANTIATE_TEST_SUITE_P(
    GemmRs, GemmRs,
    testing::Values(
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, false, false, 64, 128, 256, 7e-2},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, false, true, 64, 128, 256, 7e-2},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, true, false, 64, 128, 256, 7e-2},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, false, false, 64, 128, 256, 6e-1},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, false, true, 64, 128, 256, 6e-1},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 64, 128, 256, 6e-1},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat8E4M3,
               DType::kFloat8E4M3, DType::kFloat16, true, false, 64, 128, 256, 1e-1},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat8E4M3,
               DType::kFloat8E5M2, DType::kFloat16, true, false, 64, 128, 256, 7e-2},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat8E5M2,
               DType::kFloat8E4M3, DType::kFloat16, true, false, 64, 128, 256, 7e-2},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoSplitP2P, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, true, false, 64, 128, 256, 7e-2},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoSplitP2P, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 64, 128, 256, 6e-1},
        // The Userbuffers reduce-scatter supports BF16 output only, and its pipelined method
        // (Default, SplitMulticast) chunks A along m, which needs transa. m divides by the
        // default kNVTECommGemmAttrNumSplits (3). Its operands make the result exact (see Run),
        // hence a tolerance of 0.
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 192, 128, 128, 0.0, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 192, 128, 128, 0.0, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitMulticast, false,
               DType::kBFloat16, DType::kBFloat16, DType::kBFloat16, true, false, 192, 128, 128,
               0.0, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoSplitP2P, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, false, false, 192, 128, 128, 0.0, true}),
    &ParamSuffix);

INSTANTIATE_TEST_SUITE_P(
    GemmAr, GemmAr,
    testing::Values(
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat16,
               DType::kFloat16, DType::kFloat16, true, false, 64, 64 * 4, 64 * 4, 7e-2},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 64, 64 * 4, 64 * 4, 6e-1},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat8E5M2,
               DType::kFloat8E4M3, DType::kFloat16, true, false, 128, 128 * 4, 128 * 4, 1.5e-1},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat8E4M3,
               DType::kFloat8E5M2, DType::kFloat16, true, false, 128, 128 * 4, 128 * 4, 1.5e-1},
        Params{kNVTECommGemmBackendCublasMp, kNVTECommGemmAlgoDefault, false, DType::kFloat8E4M3,
               DType::kFloat8E4M3, DType::kFloat16, true, false, 128, 128 * 4, 128 * 4, 1.5e-1}),
    &ParamSuffix);

// A BF16 all-gather GEMM in the TN layout over MPI_COMM_WORLD: the local A is [m / nranks, k], the
// local B is [n / nranks, k] and the local D is [n, m / nranks]. The reference is a local GEMM with
// the gathered B.
class AgGemmProblem {
 public:
  AgGemmProblem(size_t m, size_t n, size_t k) : m_(m), n_(n), k_(k) {
    int nranks{};
    int rank{};
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    const size_t m_local = m / nranks;
    const size_t n_local = n / nranks;

    // Every rank draws the same global [m, k] A and [n, k] B, and takes its rows of each.
    std::mt19937 rng(12);
    std::uniform_real_distribution<float> dist(0.0, 1.0);
    std::vector<test::bf16> a_data(m * k);
    std::vector<test::bf16> b_data(n * k);
    for (auto& x : a_data) x = static_cast<test::bf16>(dist(rng));
    for (auto& x : b_data) x = static_cast<test::bf16>(dist(rng));
    a_ = MakeFromData<test::bf16>(a_data, 0, rank * m_local, k, m_local, k, 1.0f);
    b_ = MakeFromData<test::bf16>(b_data, 0, rank * n_local, k, n_local, k, 1.0f);
    d_ = Make<test::bf16>(m_local, n, 1.0f);

    auto b_global = MakeFromData<test::bf16>(b_data, 0, 0, k, n, k, 1.0f);
    auto d_ref = Make<test::bf16>(m_local, n, 1.0f);
    auto workspace = Make<uint8_t>(1, 32 << 20, 1.0);
    ReferenceGemm(a_.data(), b_global.data(), d_ref.data(), none_.data(), none_.data(),
                  true /*transa*/, false /*transb*/, false /*grad*/, workspace.data(),
                  false /*accumulate*/, 0 /*stream*/);
    std::vector<test::bf16> ref(m_local * n);
    NVTE_CHECK_CUDA(cudaMemcpy(ref.data(), d_ref.rowwise_dptr(), ref.size() * sizeof ref[0],
                               cudaMemcpyDefault));
    ref_ = CastToFloat(ref);
  }

  void Launch(NVTECommGemmCtx* ctx, cudaStream_t stream,
              NVTECommGemmAlgoType algo = kNVTECommGemmAlgoDefault) {
    nvte_all_gather_gemm(ctx, m_, n_, k_, a_.data(), b_.data(), d_.data(), none_.data(),
                         none_.data(), true /*transa*/, false /*transb*/, false /*grad*/,
                         false /*accumulate*/, 0 /*comm_sm_count*/, stream, algo);
  }

  void ClearOutput(cudaStream_t stream) {
    NVTE_CHECK_CUDA(
        cudaMemsetAsync(d_.rowwise_dptr(), 0, ref_.size() * sizeof(test::bf16), stream));
  }

  void ExpectMatchesReference(cudaStream_t stream) const {
    NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<test::bf16> out(ref_.size());
    NVTE_CHECK_CUDA(
        cudaMemcpy(out.data(), d_.rowwise_dptr(), out.size() * sizeof out[0], cudaMemcpyDefault));
    for (size_t i = 0; i < out.size(); ++i) {
      EXPECT_NEAR(static_cast<float>(out[i]), ref_[i], 1e-3);
    }
  }

 private:
  size_t m_;
  size_t n_;
  size_t k_;
  test::Tensor a_;
  test::Tensor b_;
  test::Tensor d_;
  transformer_engine::TensorWrapper none_{nullptr, std::vector<size_t>{0}, DType::kBFloat16};
  std::vector<float> ref_;
};

// Many UB contexts alive at once on one NCCL communicator, each with its own UB communicator.
TEST(UbContext, ManyLiveContexts) {
  int nranks{};
  int rank{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  NVTE_CHECK_CUDA(cudaSetDevice(rank));
  ncclUniqueId id{};
  if (rank == 0) CHECK_NCCL(ncclGetUniqueId(&id));
  CHECK_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
  ncclComm_t comm{};
  CHECK_NCCL(ncclCommInitRank(&comm, nranks, id, rank));
  auto free_mem = [] {
    size_t free{};
    size_t total{};
    NVTE_CHECK_CUDA(cudaMemGetInfo(&free, &total));
    return static_cast<int64_t>(free);
  };
  AgGemmProblem problem(256, 128 * nranks, 128);
  cudaStream_t stream{};
  NVTE_CHECK_CUDA(cudaStreamCreate(&stream));

  // 16 contexts alive at once, each setting up its buffer in an all-gather GEMM, destroyed in
  // reverse order, then one more created and destroyed.
  auto create_and_destroy_contexts = [&] {
    std::vector<NVTECommGemmCtx*> ctxs;
    for (int i = 0; i < 16; ++i) {
      ctxs.push_back(
          nvte_comm_gemm_ctx_create_v2(comm, nranks, rank, kNVTECommGemmBackendUserbuffers));
    }
    for (NVTECommGemmCtx* ctx : ctxs) {
      problem.ClearOutput(stream);
      problem.Launch(ctx, stream);
      problem.ExpectMatchesReference(stream);
    }
    for (auto it = ctxs.rbegin(); it != ctxs.rend(); ++it) {
      nvte_comm_gemm_ctx_destroy(*it);
    }
    nvte_comm_gemm_ctx_destroy(
        nvte_comm_gemm_ctx_create_v2(comm, nranks, rank, kNVTECommGemmBackendUserbuffers));
  };

  // The CUDA driver keeps the memory of destroyed streams for reuse, and NCCL connects lazily on
  // its first collectives, so memory is measured around a second round.
  create_and_destroy_contexts();
  const int64_t free_mem_before = free_mem();
  create_and_destroy_contexts();
  const int64_t free_mem_after_destroy = free_mem();
  EXPECT_LT(free_mem_before - free_mem_after_destroy, 64 << 20);  // no leak beyond 64 MiB

  NVTE_CHECK_CUDA(cudaStreamDestroy(stream));
  CHECK_NCCL(ncclCommDestroy(comm));
}

// UB contexts of different TP groups created at the same time. Their communicators exchange file
// descriptors over node-local IPC sockets, whose names must not collide.
TEST(UbContext, ConcurrentTpGroups) {
  int nranks{};
  int rank{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  if (nranks < 4 || nranks % 2 != 0) {
    GTEST_SKIP() << "Needs >= 4 ranks, an even number, for concurrent TP groups of 2 (got "
                 << nranks << ")";
  }
  constexpr int kTpSize = 2;
  NVTE_CHECK_CUDA(cudaSetDevice(rank));
  MPI_Comm tp_group{};
  CHECK_MPI(MPI_Comm_split(MPI_COMM_WORLD, rank / kTpSize, rank, &tp_group));
  int tp_rank{};
  CHECK_MPI(MPI_Comm_rank(tp_group, &tp_rank));
  ncclUniqueId id{};
  if (tp_rank == 0) CHECK_NCCL(ncclGetUniqueId(&id));
  CHECK_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, tp_group));
  ncclComm_t comm{};
  CHECK_NCCL(ncclCommInitRank(&comm, kTpSize, id, tp_rank));

  // Each round, a world barrier lines up all TP groups right before they bootstrap their UB
  // communicators, so the groups' socket exchanges overlap.
  for (int round = 0; round < 8; ++round) {
    CHECK_MPI(MPI_Barrier(MPI_COMM_WORLD));
    NVTECommGemmCtx* ctx =
        nvte_comm_gemm_ctx_create_v2(comm, kTpSize, tp_rank, kNVTECommGemmBackendUserbuffers);
    nvte_comm_gemm_ctx_destroy(ctx);
  }

  CHECK_NCCL(ncclCommDestroy(comm));
  CHECK_MPI(MPI_Comm_free(&tp_group));
}

// An NCCL communicator over MPI_COMM_WORLD, a comm+GEMM context of `backend` on it, and a stream.
struct WorldCommGemm {
  explicit WorldCommGemm(NVTECommGemmBackend backend) {
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    NVTE_CHECK_CUDA(cudaSetDevice(rank));
    ncclUniqueId id{};
    if (rank == 0) CHECK_NCCL(ncclGetUniqueId(&id));
    CHECK_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    CHECK_NCCL(ncclCommInitRank(&comm, nranks, id, rank));
    ctx = nvte_comm_gemm_ctx_create_v2(comm, nranks, rank, backend);
    // Non-blocking, like the streams PyTorch and JAX capture graphs on. NCCL 2.32 cannot capture
    // the copy-engine puts that cuBLASMp may issue on a blocking stream.
    NVTE_CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~WorldCommGemm() {
    nvte_comm_gemm_ctx_destroy(ctx);
    cudaStreamDestroy(stream);
    ncclCommDestroy(comm);
  }

  int nranks{};
  int rank{};
  ncclComm_t comm{};
  NVTECommGemmCtx* ctx{};
  cudaStream_t stream{};
};

TEST(UbAlgo, UnsupportedAlgosRaise) {
  WorldCommGemm world(kNVTECommGemmBackendUserbuffers);
  const size_t m = 256;
  const size_t n = 128 * world.nranks;
  const size_t k = 128;
  // All-gather: local A [m / nranks, k], local B [n / nranks, k] and local D [n, m / nranks].
  auto ag_a = Make<test::bf16>(k, m / world.nranks, 1.0f);
  auto ag_b = Make<test::bf16>(k, n / world.nranks, 1.0f);
  auto ag_d = Make<test::bf16>(m / world.nranks, n, 1.0f);
  // Reduce-scatter: local A [m, k / nranks], local B [n, k / nranks] and local D [n / nranks, m].
  auto rs_a = Make<test::bf16>(k / world.nranks, m, 1.0f);
  auto rs_b = Make<test::bf16>(k / world.nranks, n, 1.0f);
  auto rs_d = Make<test::bf16>(m, n / world.nranks, 1.0f);
  transformer_engine::TensorWrapper none(nullptr, std::vector<size_t>{0}, DType::kBFloat16);
  auto all_gather_gemm = [&](NVTECommGemmAlgoType algo) {
    nvte_all_gather_gemm(world.ctx, m, n, k, ag_a.data(), ag_b.data(), ag_d.data(), none.data(),
                         none.data(), true /*transa*/, false /*transb*/, false /*grad*/,
                         false /*accumulate*/, 0 /*comm_sm_count*/, world.stream, algo);
  };
  auto gemm_reduce_scatter = [&](NVTECommGemmAlgoType algo) {
    nvte_gemm_reduce_scatter(world.ctx, m, n, k, rs_a.data(), rs_b.data(), rs_d.data(), none.data(),
                             none.data(), true /*transa*/, false /*transb*/, false /*grad*/,
                             false /*accumulate*/, 0 /*comm_sm_count*/, world.stream, algo);
  };

  for (auto algo : {kNVTECommGemmAlgoAtomicP2P, kNVTECommGemmAlgoAtomicMulticast}) {
    EXPECT_THROW(all_gather_gemm(algo), std::runtime_error);
    EXPECT_THROW(gemm_reduce_scatter(algo), std::runtime_error);
  }
  EXPECT_THROW(all_gather_gemm(kNVTECommGemmAlgoSplitMulticast), std::runtime_error);
  // A supported algorithm runs on the same context.
  EXPECT_NO_THROW(all_gather_gemm(kNVTECommGemmAlgoDefault));
  NVTE_CHECK_CUDA(cudaStreamSynchronize(world.stream));
}

class LazySetup : public ::testing::TestWithParam<NVTECommGemmBackend> {
 protected:
  void SetUp() override {
    if (!IsBackendAvailable(GetParam())) GTEST_SKIP() << kCublasMpUnavailable;
    world_.emplace(GetParam());
  }

  std::optional<WorldCommGemm> world_;
};

TEST_P(LazySetup, FirstExecuteUnderCaptureRaises) {
  AgGemmProblem problem(256, 128 * world_->nranks, 128);
  cudaGraph_t graph{};

  NVTE_CHECK_CUDA(cudaStreamBeginCapture(world_->stream, cudaStreamCaptureModeRelaxed));
  try {
    problem.Launch(world_->ctx, world_->stream);
    ADD_FAILURE() << "The first use of a context under capture did not raise";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("outside CUDA graph capture"), std::string::npos)
        << e.what();
  }
  NVTE_CHECK_CUDA(cudaStreamEndCapture(world_->stream, &graph));
  NVTE_CHECK_CUDA(cudaGraphDestroy(graph));

  problem.Launch(world_->ctx, world_->stream);
  problem.ExpectMatchesReference(world_->stream);

  problem.ClearOutput(world_->stream);
  NVTE_CHECK_CUDA(cudaStreamBeginCapture(world_->stream, cudaStreamCaptureModeRelaxed));
  try {
    problem.Launch(world_->ctx, world_->stream);
  } catch (...) {
    // NCCL waits for the operations of an open capture when it destroys its communicators, so a
    // failed launch ends the capture, or the teardown would hang. The capture's error is cleared,
    // so that the next CUDA error check does not report it.
    cudaGraph_t failed_graph{};
    cudaStreamEndCapture(world_->stream, &failed_graph);
    if (failed_graph != nullptr) cudaGraphDestroy(failed_graph);
    static_cast<void>(cudaGetLastError());
    throw;
  }
  NVTE_CHECK_CUDA(cudaStreamEndCapture(world_->stream, &graph));
  cudaGraphExec_t graph_exec{};
  NVTE_CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));
  NVTE_CHECK_CUDA(cudaGraphLaunch(graph_exec, world_->stream));
  problem.ExpectMatchesReference(world_->stream);
  NVTE_CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
  NVTE_CHECK_CUDA(cudaGraphDestroy(graph));
}

TEST_P(LazySetup, MaxNReusesBuffer) {
  const int64_t max_n = 128 * world_->nranks * 2;
  nvte_comm_gemm_ctx_set_attribute(world_->ctx, kNVTECommGemmAttrMaxN, &max_n, sizeof max_n);

  AgGemmProblem below_cap(256, 128 * world_->nranks, 128);
  below_cap.Launch(world_->ctx, world_->stream);
  below_cap.ExpectMatchesReference(world_->stream);
  size_t size_below_cap{};
  void* workspace_below_cap = nvte_comm_gemm_workspace(world_->ctx, &size_below_cap);

  AgGemmProblem at_cap(256, 128 * world_->nranks * 2, 128);
  at_cap.Launch(world_->ctx, world_->stream);
  at_cap.ExpectMatchesReference(world_->stream);
  size_t size_at_cap{};
  void* workspace_at_cap = nvte_comm_gemm_workspace(world_->ctx, &size_at_cap);

  EXPECT_NE(workspace_below_cap, nullptr);
  EXPECT_EQ(workspace_below_cap, workspace_at_cap);
  EXPECT_EQ(size_below_cap, size_at_cap);

  AgGemmProblem above_cap(256, 128 * world_->nranks * 3, 128);
  EXPECT_THROW(above_cap.Launch(world_->ctx, world_->stream), std::runtime_error);
}

INSTANTIATE_TEST_SUITE_P(LazySetup, LazySetup,
                         testing::Values(kNVTECommGemmBackendCublasMp,
                                         kNVTECommGemmBackendUserbuffers),
                         [](const testing::TestParamInfo<NVTECommGemmBackend>& info) {
                           return info.param == kNVTECommGemmBackendCublasMp ? "cublasmp" : "ub";
                         });

// A random [rows, cols] operand: BF16 values in [0, 1), or the values quantized to FP8 with a tensor
// scale of 1 or to MXFP8 with GEMM-swizzled scales.
test::Tensor RandomOperand(size_t rows, size_t cols, DType dtype, NVTEScalingMode scaling_mode,
                           std::mt19937* rng) {
  std::uniform_real_distribution<float> dist(0.0, 1.0);
  std::vector<test::bf16> values(rows * cols);
  for (auto& x : values) x = static_cast<test::bf16>(dist(*rng));
  auto bf16 = MakeFromData<test::bf16>(values, 0, 0, cols, rows, cols, 1.0f);
  if (dtype == DType::kBFloat16) return bf16;
  if (scaling_mode == NVTE_MXFP8_1D_SCALING) return QuantizeMxfp8(bf16, dtype, 0);
  test::Tensor ret("", std::vector{rows, cols}, dtype);
  ret.set_scale(1.0f);
  nvte_quantize(bf16.data(), ret.data(), nullptr, 0);
  return ret;
}

NVTEBasicTensor TensorParam(const NVTETensor tensor, NVTETensorParam param) {
  NVTEBasicTensor ret{};
  nvte_get_tensor_param_v2(tensor, param, &ret, sizeof ret, nullptr);
  return ret;
}

std::vector<size_t> ShapeVector(const NVTEShape& shape) {
  return std::vector<size_t>(shape.data, shape.data + shape.ndim);
}

std::vector<uint8_t> DeviceBytes(const NVTEBasicTensor& tensor) {
  std::vector<uint8_t> ret(test::bytes(tensor.shape, static_cast<DType>(tensor.dtype)));
  NVTE_CHECK_CUDA(cudaMemcpy(ret.data(), tensor.data_ptr, ret.size(), cudaMemcpyDefault));
  return ret;
}

// The bytes of `tensor` on every rank, in rank order.
std::vector<uint8_t> AllGatherDeviceBytes(const NVTEBasicTensor& tensor) {
  int nranks{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  const auto local = DeviceBytes(tensor);
  std::vector<uint8_t> ret(local.size() * nranks);
  CHECK_MPI(MPI_Allgather(local.data(), static_cast<int>(local.size()), MPI_BYTE, ret.data(),
                          static_cast<int>(local.size()), MPI_BYTE, MPI_COMM_WORLD));
  return ret;
}

// Backend, dtype and scaling mode of B, and whether max_n exceeds the n of the all-gather GEMM.
class GatheredInput : public ::testing::TestWithParam<
                          std::tuple<NVTECommGemmBackend, DType, NVTEScalingMode, bool>> {};

TEST_P(GatheredInput, MatchesAllGatherOfLocalShard) {
  const auto [backend, dtype, scaling_mode, below_max_n] = GetParam();
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8 && test::getDeviceComputeCapability() < test::blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 requires compute capability 10.0+";
  }
  if (!IsBackendAvailable(backend)) GTEST_SKIP() << kCublasMpUnavailable;
  WorldCommGemm world(backend);
  const size_t m_local = 128;
  const size_t n_local = 128;
  const size_t k = 128;
  const size_t n = n_local * world.nranks;
  std::mt19937 rng(12 + world.rank);
  auto a = RandomOperand(m_local, k, dtype, scaling_mode, &rng);
  auto b = RandomOperand(n_local, k, dtype, scaling_mode, &rng);
  auto d = Make<test::bf16>(m_local, n, 1.0f);
  // The buffers are then sized for max_n, and the gathered B is a prefix of them.
  if (below_max_n) {
    const int64_t max_n = 2 * n;
    nvte_comm_gemm_ctx_set_attribute(world.ctx, kNVTECommGemmAttrMaxN, &max_n, sizeof max_n);
  }
  transformer_engine::TensorWrapper none(nullptr, std::vector<size_t>{0}, DType::kBFloat16);
  nvte_all_gather_gemm(world.ctx, m_local * world.nranks, n, k, a.data(), b.data(), d.data(),
                       none.data(), none.data(), true /*transa*/, false /*transb*/, false /*grad*/,
                       false /*accumulate*/, 0 /*comm_sm_count*/, world.stream,
                       kNVTECommGemmAlgoDefault);
  NVTE_CHECK_CUDA(cudaStreamSynchronize(world.stream));

  transformer_engine::TensorWrapper gathered(NVTE_DELAYED_TENSOR_SCALING);
  nvte_comm_gemm_gathered_input(world.ctx, gathered.data());
  EXPECT_EQ(gathered.scaling_mode(), scaling_mode);
  const NVTEBasicTensor data = gathered.get_rowwise_data();
  EXPECT_EQ(static_cast<DType>(data.dtype), dtype);
  EXPECT_EQ(ShapeVector(data.shape), (std::vector<size_t>{n, k}));
  EXPECT_TRUE(DeviceBytes(data) == AllGatherDeviceBytes(TensorParam(b.data(), kNVTERowwiseData)))
      << "The gathered data is not the local B of every rank in rank order";
  // The workspace begins with the gathered B.
  size_t workspace_size{};
  EXPECT_EQ(nvte_comm_gemm_workspace(world.ctx, &workspace_size), data.data_ptr);
  EXPECT_GE(workspace_size, test::bytes(data.shape, dtype));
  if (mxfp8) {
    const NVTEBasicTensor scale_inv = gathered.get_rowwise_scale_inv();
    const NVTEBasicTensor local_scale_inv = TensorParam(b.data(), kNVTERowwiseScaleInv);
    EXPECT_TRUE(gathered.get_with_gemm_swizzled_scales());
    EXPECT_EQ(static_cast<DType>(scale_inv.dtype), DType::kFloat8E8M0);
    EXPECT_EQ(ShapeVector(scale_inv.shape),
              (std::vector<size_t>{static_cast<size_t>(world.nranks) * local_scale_inv.shape.data[0],
                                   local_scale_inv.shape.data[1]}));
    EXPECT_TRUE(DeviceBytes(scale_inv) == AllGatherDeviceBytes(local_scale_inv))
        << "The gathered scale-inverses are not the local ones of every rank in rank order";
  }
}

std::string GatheredInputName(const testing::TestParamInfo<GatheredInput::ParamType>& info) {
  const auto [backend, dtype, scaling_mode, below_max_n] = info.param;
  std::string name = backend == kNVTECommGemmBackendCublasMp ? "cublasmp" : "ub";
  if (dtype == DType::kBFloat16) {
    name += "_bf16";
  } else {
    name += scaling_mode == NVTE_MXFP8_1D_SCALING ? "_mxfp8" : "_fp8";
  }
  return below_max_n ? name + "_below_max_n" : name;
}

INSTANTIATE_TEST_SUITE_P(
    GatheredInput, GatheredInput,
    testing::Values(
        std::tuple{kNVTECommGemmBackendUserbuffers, DType::kBFloat16, NVTE_DELAYED_TENSOR_SCALING,
                   false},
        std::tuple{kNVTECommGemmBackendUserbuffers, DType::kFloat8E4M3,
                   NVTE_DELAYED_TENSOR_SCALING, false},
        std::tuple{kNVTECommGemmBackendUserbuffers, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING,
                   false},
        std::tuple{kNVTECommGemmBackendUserbuffers, DType::kBFloat16, NVTE_DELAYED_TENSOR_SCALING,
                   true},
        std::tuple{kNVTECommGemmBackendCublasMp, DType::kBFloat16, NVTE_DELAYED_TENSOR_SCALING,
                   false},
        std::tuple{kNVTECommGemmBackendCublasMp, DType::kFloat8E4M3, NVTE_DELAYED_TENSOR_SCALING,
                   false},
        std::tuple{kNVTECommGemmBackendCublasMp, DType::kFloat8E4M3, NVTE_MXFP8_1D_SCALING, false},
        std::tuple{kNVTECommGemmBackendCublasMp, DType::kBFloat16, NVTE_DELAYED_TENSOR_SCALING,
                   true}),
    &GatheredInputName);

// A local shard that a wgrad path all-gathers: an operand as RandomOperand makes it, except that an
// MXFP8 one holds column-wise data with compact scales.
test::Tensor WgradShard(size_t rows, size_t cols, DType dtype, NVTEScalingMode scaling_mode,
                        std::mt19937* rng) {
  if (scaling_mode != NVTE_MXFP8_1D_SCALING) {
    return RandomOperand(rows, cols, dtype, scaling_mode, rng);
  }
  auto bf16 = RandomOperand(rows, cols, DType::kBFloat16, NVTE_DELAYED_TENSOR_SCALING, rng);
  test::Tensor ret("", std::vector{rows, cols}, dtype, false /*rowwise*/, true /*columnwise*/,
                   NVTE_MXFP8_1D_SCALING);
  nvte_quantize(bf16.data(), ret.data(), nullptr, 0);
  return ret;
}

// Expects the gathered input of `ctx` to be `shard` of every rank, in rank order: the row-wise data
// of a tensor-scaled shard, or the data and scale-inverses of the one usage an MXFP8 shard holds.
void ExpectGatheredShards(NVTECommGemmCtx* ctx, const test::Tensor& shard) {
  int nranks{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  const bool columnwise = TensorParam(shard.data(), kNVTERowwiseData).data_ptr == nullptr;
  const NVTETensorParam data_param = columnwise ? kNVTEColumnwiseData : kNVTERowwiseData;
  const NVTETensorParam scale_inv_param =
      columnwise ? kNVTEColumnwiseScaleInv : kNVTERowwiseScaleInv;

  transformer_engine::TensorWrapper gathered(NVTE_DELAYED_TENSOR_SCALING);
  nvte_comm_gemm_gathered_input(ctx, gathered.data());
  EXPECT_EQ(gathered.scaling_mode(), shard.scaling_mode());
  const NVTEBasicTensor local_data = TensorParam(shard.data(), data_param);
  const NVTEBasicTensor data = TensorParam(gathered.data(), data_param);
  EXPECT_EQ(data.dtype, local_data.dtype);
  EXPECT_EQ(ShapeVector(data.shape),
            (std::vector<size_t>{static_cast<size_t>(nranks) * local_data.shape.data[0],
                                 local_data.shape.data[1]}));
  EXPECT_TRUE(DeviceBytes(data) == AllGatherDeviceBytes(local_data))
      << "The gathered data is not the local shard of every rank in rank order";
  EXPECT_EQ(TensorParam(gathered.data(), columnwise ? kNVTERowwiseData : kNVTEColumnwiseData)
                .data_ptr,
            nullptr)
      << "The gathered input describes a usage that was not gathered";
  // The workspace begins with the gathered data.
  size_t workspace_size{};
  EXPECT_EQ(nvte_comm_gemm_workspace(ctx, &workspace_size), data.data_ptr);
  EXPECT_GE(workspace_size, test::bytes(data.shape, static_cast<DType>(data.dtype)));
  if (shard.scaling_mode() == NVTE_MXFP8_1D_SCALING) {
    uint8_t swizzled{};
    nvte_get_tensor_param_v2(shard.data(), kNVTEWithGEMMSwizzledScales, &swizzled, sizeof swizzled,
                             nullptr);
    EXPECT_EQ(gathered.get_with_gemm_swizzled_scales(), static_cast<bool>(swizzled));
    const NVTEBasicTensor local_scale_inv = TensorParam(shard.data(), scale_inv_param);
    const NVTEBasicTensor scale_inv = TensorParam(gathered.data(), scale_inv_param);
    EXPECT_EQ(static_cast<DType>(scale_inv.dtype), DType::kFloat8E8M0);
    EXPECT_EQ(ShapeVector(scale_inv.shape),
              (std::vector<size_t>{static_cast<size_t>(nranks) * local_scale_inv.shape.data[0],
                                   local_scale_inv.shape.data[1]}));
    EXPECT_TRUE(DeviceBytes(scale_inv) == AllGatherDeviceBytes(local_scale_inv))
        << "The gathered scale-inverses are not the local ones of every rank in rank order";
  }
}

// A bulk overlap on a UB context: a GEMM of local operands, which Run checks against a local GEMM,
// overlapped with a collective of an independent operand.
struct BulkGemm : public CommGemmFixure {
  OverlapType overlap_type() const override { return OverlapType::kNone; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    return PatternDims{
        .a_rows_start = 0,
        .a_rows_num = k,
        .a_cols_start = 0,
        .a_cols_num = m,
        .b_rows_start = 0,
        .b_rows_num = k,
        .b_cols_start = 0,
        .b_cols_num = n,
        .d_rows_start = 0,
        .d_rows_num = m,
        .d_cols_start = 0,
        .d_cols_num = n,
    };
  }
};

struct BulkAgGemm : public BulkGemm {
  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_gemm_bulk_all_gather(ctx_, a, b, d, bias, pre_act_out, transa, transb, grad, accumulate,
                              comm_sm_count, ag_input_.data(), stream);
  }

  test::Tensor ag_input_;
};

struct BulkRsGemm : public BulkGemm {
  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_gemm_bulk_reduce_scatter(ctx_, a, b, d, bias, pre_act_out, transa, transb, grad,
                                  accumulate, comm_sm_count, rs_input_.data(), rs_output_.data(),
                                  stream);
  }

  test::Tensor rs_input_;
  test::Tensor rs_output_;
};

// The all-gathered and reduce-scattered operands of the bulk overlaps: kBulkRows rows per rank, and
// kBulkCols columns, which span two 128-column tiles of column-wise MXFP8 scales.
constexpr size_t kBulkRows = 128;
constexpr size_t kBulkCols = 256;

TEST_P(BulkAgGemm, Gemm) {
  auto [backend, algo, aggregate, a_type, b_type, d_type, transa, transb, m, n, k, tol,
        n_per_rank, scaling_mode] = GetParam();
  if (!IsUbCollectiveRankCount(nranks_)) {
    GTEST_SKIP() << "The Userbuffers bulk all-gather needs 2, 4, 8, 16 or 32 ranks (got "
                 << nranks_ << ")";
  }
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8 && test::getDeviceComputeCapability() < test::blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 requires compute capability 10.0+";
  }
  // The gathered operand takes the first half of a buffer sized for twice its rows.
  const int64_t max_n = 2 * kBulkRows * nranks_;
  nvte_comm_gemm_ctx_set_attribute(ctx_, kNVTECommGemmAttrMaxN, &max_n, sizeof max_n);
  std::mt19937 rng(34 + rank_);
  ag_input_ = WgradShard(kBulkRows, kBulkCols, b_type, scaling_mode, &rng);
  // Run draws the values of MXFP8 operands in BF16.
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      mxfp8 ? DType::kBFloat16 : a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          mxfp8 ? DType::kBFloat16 : b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
  ExpectGatheredShards(ctx_, ag_input_);
}

TEST_P(BulkRsGemm, Gemm) {
  auto [backend, algo, aggregate, a_type, b_type, d_type, transa, transb, m, n, k, tol,
        n_per_rank, scaling_mode] = GetParam();
  if (!IsUbCollectiveRankCount(nranks_)) {
    GTEST_SKIP() << "The Userbuffers bulk reduce-scatter needs 2, 4, 8, 16 or 32 ranks (got "
                 << nranks_ << ")";
  }
  // Values in {0, 1}, whose sums over ranks BF16 represents exactly in any order. That is the
  // tolerance of the UB GemmRs cases, 0.
  const size_t rows = kBulkRows * nranks_;
  std::mt19937 rng(56 + rank_);
  std::bernoulli_distribution coin{};
  std::vector<test::bf16> rs_input(rows * kBulkCols);
  for (auto& x : rs_input) x = static_cast<test::bf16>(coin(rng) ? 1.0f : 0.0f);
  rs_input_ = MakeFromData<test::bf16>(rs_input, 0, 0, kBulkCols, rows, kBulkCols, 1.0f);
  rs_output_ = Make<test::bf16>(kBulkCols, kBulkRows, 1.0f);
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));

  const std::vector<float> local = CastToFloat(rs_input);
  std::vector<float> ref(kBulkRows * kBulkCols);
  CHECK_MPI(MPI_Reduce_scatter_block(local.data(), ref.data(), static_cast<int>(ref.size()),
                                     MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD));
  std::vector<test::bf16> out(ref.size());
  NVTE_CHECK_CUDA(cudaMemcpy(out.data(), rs_output_.rowwise_dptr(), out.size() * sizeof out[0],
                             cudaMemcpyDefault));
  for (size_t i = 0; i < out.size(); ++i) {
    EXPECT_EQ(static_cast<float>(out[i]), ref[i]);
  }
}

INSTANTIATE_TEST_SUITE_P(
    BulkAgGemm, BulkAgGemm,
    testing::Values(
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, false, false, 256, 128, 128, 1e-3},
        // FP8 GEMMs with row-wise operands need the TN layout on Hopper, and Run builds MXFP8 ones
        // in TN.
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false,
               DType::kFloat8E4M3, DType::kFloat8E4M3, DType::kBFloat16, true, false, 256, 128,
               128, 1e-3},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false,
               DType::kFloat8E4M3, DType::kFloat8E4M3, DType::kBFloat16, true, false, 256, 128,
               128, 1e-3, false, NVTE_MXFP8_1D_SCALING}),
    &ParamSuffix);

INSTANTIATE_TEST_SUITE_P(BulkRsGemm, BulkRsGemm,
                         testing::Values(Params{kNVTECommGemmBackendUserbuffers,
                                                kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
                                                DType::kBFloat16, DType::kBFloat16, false, true,
                                                256, 128, 128, 1e-3}),
                         &ParamSuffix);

// An external all-gather on a second UB context, on the streams of the ring-exchange all-gather
// GEMM on ctx_ that it overlaps.
struct ExternalAg : public AgGemm {
  void SetUp() override {
    AgGemm::SetUp();
    if (IsSkipped()) return;
    ag_ctx_ = nvte_comm_gemm_ctx_create_v2(comm_, nranks_, rank_, kNVTECommGemmBackendUserbuffers);
  }
  ~ExternalAg() { nvte_comm_gemm_ctx_destroy(ag_ctx_); }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    AgGemm::CommGemm(m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad, accumulate,
                     comm_sm_count, stream);
    nvte_gemm_external_all_gather(ag_ctx_, ctx_, ag_input_.data(), stream);
  }

  NVTECommGemmCtx* ag_ctx_{};
  test::Tensor ag_input_;
};

TEST_P(ExternalAg, AfterRingExchangeGemm) {
  auto [backend, algo, aggregate, a_type, b_type, d_type, transa, transb, m, n, k, tol,
        n_per_rank, scaling_mode] = GetParam();
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8 && test::getDeviceComputeCapability() < test::blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 requires compute capability 10.0+";
  }
  std::mt19937 rng(78 + rank_);
  ag_input_ = WgradShard(kBulkRows, kBulkCols, b_type, scaling_mode, &rng);
  // The external all-gather reads ag_input on streams that the GEMM forked from its stream.
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  const size_t global_n = n_per_rank ? n * nranks_ : n;
  // Run draws the values of MXFP8 operands in BF16.
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      mxfp8 ? DType::kBFloat16 : a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          mxfp8 ? DType::kBFloat16 : b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType,
              Run<AType, BType, DType, DType>(transa, transb, m, global_n, k, tol);)));
  ExpectGatheredShards(ag_ctx_, ag_input_);
}

INSTANTIATE_TEST_SUITE_P(
    ExternalAg, ExternalAg,
    testing::Values(
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false, DType::kBFloat16,
               DType::kBFloat16, DType::kBFloat16, true, false, 256, 128, 128, 1e-3, true},
        Params{kNVTECommGemmBackendUserbuffers, kNVTECommGemmAlgoDefault, false,
               DType::kFloat8E4M3, DType::kFloat8E4M3, DType::kBFloat16, true, false, 256, 128,
               128, 1e-3, true, NVTE_MXFP8_1D_SCALING}),
    &ParamSuffix);
