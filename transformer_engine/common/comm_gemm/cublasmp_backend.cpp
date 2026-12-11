/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime.h>
#include <transformer_engine/recipe.h>

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../common.h"
#include "../util/logging.h"
#include "./comm_gemm_internal.h"

#ifdef NVTE_WITH_CUBLASMP

#include <cublasmp.h>

using namespace transformer_engine;

namespace {

// TODO: log warnings on failures of the *Destroy calls below, once TE has such ability.
// For now, just silently ignoring the errors, since the only diag available in TE is throwing
// exceptions, but these calls will typically be made from destructors, so cannot throw.

template <typename HandlePtr, typename CreateFn, typename DestroyFn, typename... Args>
auto CreateWithCudaCheck(CreateFn create_fn, DestroyFn destroy_fn, Args&&... args) {
  using Handle = std::remove_pointer_t<HandlePtr>;
  HandlePtr raw{};
  NVTE_CHECK_CUDA(create_fn(&raw, std::forward<Args>(args)...));
  return std::unique_ptr<Handle, DestroyFn>(raw, destroy_fn);
}

using CudaStream =
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>;

CudaStream CudaStreamCreate() {
  return CreateWithCudaCheck<cudaStream_t>(cudaStreamCreate, cudaStreamDestroy);
}

using CudaEvent = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>;

CudaEvent CudaEventCreate(unsigned flags) {
  return CreateWithCudaCheck<cudaEvent_t>(cudaEventCreateWithFlags, cudaEventDestroy, flags);
}

template <bool raw_last, typename HandlePtr, typename CreateFn, typename DestroyFn,
          typename... Args>
auto CreateWithCublasMpCheck(CreateFn create_fn, DestroyFn destroy_fn, Args&&... args) {
  using Handle = std::remove_pointer_t<HandlePtr>;
  HandlePtr raw{};
  if constexpr (raw_last) {
    NVTE_CHECK_CUBLASMP(create_fn(std::forward<Args>(args)..., &raw));
  } else {
    NVTE_CHECK_CUBLASMP(create_fn(&raw, std::forward<Args>(args)...));
  }
  return std::unique_ptr<Handle, DestroyFn>(raw, destroy_fn);
}

using CublasMp =
    std::unique_ptr<std::remove_pointer_t<cublasMpHandle_t>, decltype(&cublasMpDestroy)>;

CublasMp CublasMpCreate(cudaStream_t stream) {
  return CreateWithCublasMpCheck<false, cublasMpHandle_t>(cublasMpCreate, cublasMpDestroy, stream);
}

using CublasMpGrid =
    std::unique_ptr<std::remove_pointer_t<cublasMpGrid_t>, decltype(&cublasMpGridDestroy)>;

CublasMpGrid CublasMpGridCreate(int64_t nprow, int64_t npcol, cublasMpGridLayout_t layout,
                                ncclComm_t comm) {
  return CreateWithCublasMpCheck<true, cublasMpGrid_t>(cublasMpGridCreate, cublasMpGridDestroy,
                                                       nprow, npcol, layout, comm);
}

using CublasMpMatrixDesc = std::unique_ptr<std::remove_pointer_t<cublasMpMatrixDescriptor_t>,
                                           decltype(&cublasMpMatrixDescriptorDestroy)>;

CublasMpMatrixDesc CublasMpMatrixDescCreate(int64_t m, int64_t n, int64_t mb, int64_t nb,
                                            int64_t rsrc, int64_t csrc, int64_t lld,
                                            cudaDataType_t type, cublasMpGrid_t grid) {
  return CreateWithCublasMpCheck<true, cublasMpMatrixDescriptor_t>(
      cublasMpMatrixDescriptorCreate, cublasMpMatrixDescriptorDestroy, m, n, mb, nb, rsrc, csrc,
      lld, type, grid);
}

using CublasMpMatmulDesc = std::unique_ptr<std::remove_pointer_t<cublasMpMatmulDescriptor_t>,
                                           decltype(&cublasMpMatmulDescriptorDestroy)>;

CublasMpMatmulDesc CublasMpMatmulDescCreate(cublasComputeType_t compute_type) {
  return CreateWithCublasMpCheck<false, cublasMpMatmulDescriptor_t>(
      cublasMpMatmulDescriptorCreate, cublasMpMatmulDescriptorDestroy, compute_type);
}

using CudaDeviceFloats = std::unique_ptr<float, decltype(&cudaFree)>;

// GEMM scalars in device memory for cuBLASMp's device pointer mode: the NVFP4 alpha, which is
// computed on the stream from the tensors' global scales, followed by the betas 0 and 1.
constexpr size_t kAlphaIndex = 0;
constexpr size_t kBetaZeroIndex = 1;
constexpr size_t kBetaOneIndex = 2;

CudaDeviceFloats DeviceScalarsCreate() {
  const float values[] = {1.0f, 0.0f, 1.0f};
  float* raw{};
  NVTE_CHECK_CUDA(cudaMalloc(&raw, sizeof values));
  CudaDeviceFloats scalars(raw, cudaFree);
  NVTE_CHECK_CUDA(cudaMemcpy(scalars.get(), values, sizeof values, cudaMemcpyHostToDevice));
  return scalars;
}

}  // namespace

struct CublasMpState {
  CudaStream stream;
  CudaEvent event;
  CublasMp cublas_mp;
  CublasMpGrid grid_col_major;
  CublasMpGrid grid_row_major;
  CublasMpMatrixDesc a_desc;
  CublasMpMatrixDesc b_desc;
  CublasMpMatrixDesc d_desc;
  CublasMpMatmulDesc matmul_desc;
  CudaDeviceFloats device_scalars;
  void* workspace;
  size_t workspace_size;
  // Workspaces that a larger one replaced, which CUDA graphs captured before may still use.
  std::vector<void*> replaced_workspaces;
  // Sum of the ranks' biases for GEMM+reduce-scatter, and the buffers that a larger one replaced.
  void* bias_sum;
  size_t bias_sum_size;
  std::vector<void*> replaced_bias_sums;

  ~CublasMpState() {
    // Errors cannot be thrown from a destructor.
    auto release = [this](void* buffer) {
      cublasMpBufferDeregister(grid_row_major.get(), buffer);
      cublasMpFree(grid_col_major.get(), buffer);
    };
    if (workspace) release(workspace);
    for (void* buffer : replaced_workspaces) release(buffer);
    if (bias_sum) cudaFree(bias_sum);
    for (void* buffer : replaced_bias_sums) cudaFree(buffer);
  }
};

void CommGemmStateDeleter::operator()(CublasMpState* state) const { delete state; }

namespace {

int64_t block_size(NVTECommGemmCtx* ctx, int64_t global_size) {
  // Use non-cyclic layout to maximize opportunity for comm overlap.
  return (global_size + ctx->nranks - 1) / ctx->nranks;
}

void AgGemmInitMatrices(NVTECommGemmCtx* ctx, int64_t* ldd, int64_t m, int64_t n, int64_t k,
                        const Tensor* a, const Tensor* b, const Tensor* d, bool transa, bool transb,
                        bool check_n) {
  const auto [a0, a1] = a->flat_2d_dims();
  const auto [b0, b1] = b->flat_2d_dims();
  const auto [d0, d1] = d->flat_2d_dims();

  if (transa) {
    NVTE_CHECK(a1 == k, "Unsupported tensor dimension in A: expected ", k, ", got ", a1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        k, m, k, block_size(ctx, m), 0, 0, k, get_cuda_dtype(a->dtype()),
        ctx->cublasmp->grid_row_major.get(), ctx->cublasmp->a_desc.get()));
  } else {
    NVTE_CHECK(a0 == k, "Unsupported tensor dimension in A: expected ", k, ", got ", a0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        m, k, block_size(ctx, m), k, 0, 0, block_size(ctx, m), get_cuda_dtype(a->dtype()),
        ctx->cublasmp->grid_col_major.get(), ctx->cublasmp->a_desc.get()));
  }
  if (transb) {
    NVTE_CHECK(b0 == k, "Unsupported tensor dimensionin B: expected ", k, ", got ", b0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        n, k, block_size(ctx, n), k, 0, 0, block_size(ctx, n), get_cuda_dtype(b->dtype()),
        ctx->cublasmp->grid_col_major.get(), ctx->cublasmp->b_desc.get()));
  } else {
    NVTE_CHECK(b1 == k, "Unsupported tensor dimension in B: expected ", k, ", got ", b1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        k, n, k, block_size(ctx, n), 0, 0, k, get_cuda_dtype(b->dtype()),
        ctx->cublasmp->grid_row_major.get(), ctx->cublasmp->b_desc.get()));
  }
  NVTE_CHECK(!check_n || d0 == n, "Unsupported tensor dimension in D: expected ", n, ", got ", d0);
  *ldd = block_size(ctx, m);
  NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
      m, n, block_size(ctx, m), block_size(ctx, n), 0, 0, *ldd, get_cuda_dtype(d->dtype()),
      ctx->cublasmp->grid_col_major.get(), ctx->cublasmp->d_desc.get()));
}

void GemmRsInitMatrices(NVTECommGemmCtx* ctx, int64_t* ldd, int64_t m, int64_t n, int64_t k,
                        const Tensor* a, const Tensor* b, const Tensor* d, bool transa, bool transb,
                        bool check_n) {
  const auto [a0, a1] = a->flat_2d_dims();
  const auto [b0, b1] = b->flat_2d_dims();
  const auto [d0, d1] = d->flat_2d_dims();

  if (transa) {
    NVTE_CHECK(a0 == m, "Unsupported tensor dimension in A: expected ", m, ", got ", a0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        k, m, block_size(ctx, k), m, 0, 0, block_size(ctx, k), get_cuda_dtype(a->dtype()),
        ctx->cublasmp->grid_col_major.get(), ctx->cublasmp->a_desc.get()));
  } else {
    NVTE_CHECK(a1 == m, "Unsupported tensor dimension in A: expected ", m, ", got ", a1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        m, k, m, block_size(ctx, k), 0, 0, m, get_cuda_dtype(a->dtype()),
        ctx->cublasmp->grid_row_major.get(), ctx->cublasmp->a_desc.get()));
  }
  // B is (K/P, N) local -- K is distributed across ranks, N is fully replicated.
  if (transb) {
    NVTE_CHECK(!check_n || b1 == n, "Unsupported tensor dimension in B: expected ", n, ", got ",
               b1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        n, k, block_size(ctx, n), block_size(ctx, k), 0, 0, n, get_cuda_dtype(b->dtype()),
        ctx->cublasmp->grid_row_major.get(), ctx->cublasmp->b_desc.get()));
  } else {
    NVTE_CHECK(!check_n || b0 == n, "Unsupported tensor dimension in B: expected ", n, ", got ",
               b0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        k, n, block_size(ctx, k), block_size(ctx, n), 0, 0, block_size(ctx, k),
        get_cuda_dtype(b->dtype()), ctx->cublasmp->grid_col_major.get(),
        ctx->cublasmp->b_desc.get()));
  }
  NVTE_CHECK(d1 == m, "Unsupported tensor dimension in D: expected ", m, ", got ", d1);
  *ldd = m;
  NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
      m, n, m, block_size(ctx, n), 0, 0, *ldd, get_cuda_dtype(d->dtype()),
      ctx->cublasmp->grid_row_major.get(), ctx->cublasmp->d_desc.get()));

  const cudaDataType_t comm_type = get_cuda_dtype(d->dtype());
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_COMMUNICATION_TYPE,
      &comm_type, sizeof comm_type));
}

void GemmArInitMatrices(NVTECommGemmCtx* ctx, int64_t* ldd, int64_t m, int64_t n, int64_t k,
                        const Tensor* a, const Tensor* b, const Tensor* d, bool transa, bool transb,
                        bool check_n) {
  const auto [a0, a1] = a->flat_2d_dims();
  const auto [b0, b1] = b->flat_2d_dims();
  const auto [d0, d1] = d->flat_2d_dims();

  if (transa) {
    NVTE_CHECK(a0 == m, "Unsupported tensor dimension in A: expected ", m, ", got ", a0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        k, m, block_size(ctx, k), m, 0, 0, block_size(ctx, k), get_cuda_dtype(a->dtype()),
        ctx->cublasmp->grid_col_major.get(), ctx->cublasmp->a_desc.get()));
  } else {
    NVTE_ERROR("N transpose flag is not supported for input A");
  }
  if (transb) {
    NVTE_ERROR("T transpose flag is not supported for input B");
  } else {
    NVTE_CHECK(!check_n || b0 == n, "Unsupported tensor dimension in B: expected ", n, ", got ",
               b0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        k, n, block_size(ctx, k), n, 0, 0, block_size(ctx, k), get_cuda_dtype(b->dtype()),
        ctx->cublasmp->grid_col_major.get(), ctx->cublasmp->b_desc.get()));
  }
  NVTE_CHECK(d1 == m, "Unsupported tensor dimension in D: expected ", m, ", got ", d1);
  *ldd = m;
  NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
      m, n * ctx->nranks, m, n, 0, 0, *ldd, get_cuda_dtype(d->dtype()),
      ctx->cublasmp->grid_row_major.get(), ctx->cublasmp->d_desc.get()));

  // OR into the epilogue, which holds the bias and activation flags when the matrices are
  // initialized again for workspace sizing.
  cublasMpMatmulEpilogue_t epilogue{};
  size_t size_read{};
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorGetAttribute(
      ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
      sizeof epilogue, &size_read));
  epilogue = static_cast<cublasMpMatmulEpilogue_t>(epilogue | CUBLASMP_MATMUL_EPILOGUE_ALLREDUCE);
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
      sizeof epilogue));
}

// Initializes the matrix descriptors for global sizes m, n and k, and checks the operands against
// them. check_n false skips the checks against n, to size the workspace for a larger n.
using InitMatricesFn = void (*)(NVTECommGemmCtx*, int64_t*, int64_t, int64_t, int64_t,
                                const Tensor*, const Tensor*, const Tensor*, bool, bool, bool);

cublasMpMatmulAlgoType_t cublasmp_algo(NVTECommGemmAlgoType algo) {
  static const std::unordered_map<NVTECommGemmAlgoType, cublasMpMatmulAlgoType_t> s_map{
      {kNVTECommGemmAlgoDefault, CUBLASMP_MATMUL_ALGO_TYPE_DEFAULT},
      {kNVTECommGemmAlgoSplitP2P, CUBLASMP_MATMUL_ALGO_TYPE_SPLIT_P2P},
      {kNVTECommGemmAlgoSplitMulticast, CUBLASMP_MATMUL_ALGO_TYPE_SPLIT_MULTICAST},
      {kNVTECommGemmAlgoAtomicP2P, CUBLASMP_MATMUL_ALGO_TYPE_ATOMIC_P2P},
      {kNVTECommGemmAlgoAtomicMulticast, CUBLASMP_MATMUL_ALGO_TYPE_ATOMIC_MULTICAST},
  };
  auto it = s_map.find(algo);
  return it != s_map.end() ? it->second : static_cast<cublasMpMatmulAlgoType_t>(algo);
}

void cublasmp_gemm(InitMatricesFn init_matrices_fn, NVTECommGemmCtx* ctx, NVTECommGemmAlgoType algo,
                   int64_t m, int64_t n, int64_t k, const Tensor* a, const Tensor* b, Tensor* d,
                   const Tensor* bias, const Tensor* pre_act_out, bool transa, bool transb,
                   bool grad, bool accumulate, int comm_sm_count, cudaStream_t main_stream) {
  const bool tensor_scaling =
      is_tensor_scaling(a->scaling_mode) && is_tensor_scaling(b->scaling_mode);
  const bool mxfp8 = is_mxfp8_scaling(a->scaling_mode) && is_mxfp8_scaling(b->scaling_mode);
  const bool nvfp4 = is_nvfp_scaling(a->scaling_mode) && is_nvfp_scaling(b->scaling_mode);

  NVTE_CHECK(tensor_scaling || mxfp8 || nvfp4,
             "Unsupported scaling modes: A=", to_string(a->scaling_mode),
             ", B=", to_string(b->scaling_mode));
  NVTE_CHECK(is_tensor_scaling(d->scaling_mode),
             "Unsupported scaling mode for D: ", to_string(d->scaling_mode));

  if (mxfp8) {
    NVTE_CHECK(a->with_gemm_swizzled_scales,
               "MXFP8 scales for A are not in format expected by GEMM");
    NVTE_CHECK(b->with_gemm_swizzled_scales,
               "MXFP8 scales for B are not in format expected by GEMM");
  }

  if (nvfp4) {
    // NVFP4 needs alpha computed on the stream from the global scales, so it needs
    // cuBLASMp's device pointer mode.
    NVTE_CHECK(!a->row_scaled_nvfp4 && !b->row_scaled_nvfp4,
               "cuBLASMp GEMM does not support row-scaled NVFP4 inputs.");
    NVTE_CHECK(a->with_gemm_swizzled_scales,
               "NVFP4 scales for A are not in format expected by GEMM");
    NVTE_CHECK(b->with_gemm_swizzled_scales,
               "NVFP4 scales for B are not in format expected by GEMM");
    NVTE_CHECK(!is_fp8_dtype(d->dtype()) && !is_fp4_dtype(d->dtype()),
               "NVFP4 GEMM with cuBLASMp does not support quantized output (D is ",
               to_string(d->dtype()), ")");
  }

  // Mirror cublaslt_gemm.cu's input canonicalization. Tensor FP8 and NVFP4 columnwise data is a
  // transposed view, while MXFP8 columnwise data keeps the logical shape.
  const bool fp8_needs_tn = !nvte_is_non_tn_fp8_gemm_supported();
  auto canonicalize_input = [fp8_needs_tn](const Tensor* t, bool current_trans, bool is_a,
                                           const char* side) -> std::pair<Tensor, bool> {
    auto use_columnwise = [t](bool new_trans) -> std::pair<Tensor, bool> {
      Tensor view = *t;
      view.data = t->columnwise_data;
      view.scale_inv = t->columnwise_scale_inv;
      view.amax = t->columnwise_amax;
      return {view, new_trans};
    };

    if (is_mxfp8_scaling(t->scaling_mode)) {
      if (is_a) {
        if (current_trans) {
          NVTE_CHECK(t->has_data(), "MXFP8 transposed input A is missing row-wise data");
          return {*t, current_trans};
        }
        NVTE_CHECK(t->has_columnwise_data(),
                   "MXFP8 non-transposed input A is missing column-wise data");
        return use_columnwise(current_trans);
      }
      if (current_trans) {
        NVTE_CHECK(t->has_columnwise_data(),
                   "MXFP8 transposed input B is missing column-wise data");
        return use_columnwise(current_trans);
      }
      NVTE_CHECK(t->has_data(), "MXFP8 non-transposed input B is missing row-wise data");
      return {*t, current_trans};
    }

    if (is_nvfp_scaling(t->scaling_mode)) {
      // NVFP4 GEMMs only support the TN layout.
      if (current_trans == is_a) {
        NVTE_CHECK(t->has_data(), "NVFP4 input ", side, " is missing row-wise data");
        return {*t, current_trans};
      }
      NVTE_CHECK(t->has_columnwise_data(), "NVFP4 input ", side, " is missing column-wise data");
      return use_columnwise(!current_trans);
    }

    if (!is_fp8_dtype(t->dtype())) {
      return {*t, current_trans};
    }

    const bool want_trans = is_a;
    const bool hopper_tn_swap = fp8_needs_tn && current_trans != want_trans;
    const bool blackwell_missing_rowwise = !fp8_needs_tn && !t->has_data();
    if (!hopper_tn_swap && !blackwell_missing_rowwise) {
      return {*t, current_trans};
    }
    NVTE_CHECK(t->has_columnwise_data() && is_fp8_dtype(t->columnwise_data.dtype),
               "cuBLASMp FP8 GEMM input ", side, " is missing column-wise usage");
    return use_columnwise(!current_trans);
  };

  auto [a_used, transa_eff] = canonicalize_input(a, transa, /*is_a=*/true, "A");
  auto [b_used, transb_eff] = canonicalize_input(b, transb, /*is_a=*/false, "B");
  // NVFP4 column-wise data is transposed, so the flag flips when it replaces the row-wise data.
  [[maybe_unused]] const bool a_rowwise = transa_eff == transa;
  [[maybe_unused]] const bool b_rowwise = transb_eff == transb;
  transa = transa_eff;
  transb = transb_eff;

  NVTE_CHECK_CUBLASMP(
      cublasMpMatmulDescriptorInit(ctx->cublasmp->matmul_desc.get(), CUBLAS_COMPUTE_32F));

  int64_t ldd{};
  init_matrices_fn(ctx, &ldd, m, n, k, &a_used, &b_used, d, transa, transb, true /*check_n*/);

  const cublasOperation_t trans_a = transa ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t trans_b = transb ? CUBLAS_OP_T : CUBLAS_OP_N;
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_TRANSA, &trans_a,
      sizeof trans_a));
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_TRANSB, &trans_b,
      sizeof trans_b));
  cublasMpMatmulAlgoType_t algo_attr = cublasmp_algo(algo);
  // The split ReduceScatter and AllReduce algorithms take NVFP4 B scales as one padded tensor per
  // output-column chunk, with one chunk per rank. The rank-local scale tensor passed here has that
  // layout only if the chunks span whole 128-column scale tiles, so otherwise use the default
  // algorithm, which takes the rank-local tensor.
  if (nvfp4 && init_matrices_fn != AgGemmInitMatrices &&
      (algo_attr == CUBLASMP_MATMUL_ALGO_TYPE_SPLIT_P2P ||
       algo_attr == CUBLASMP_MATMUL_ALGO_TYPE_SPLIT_MULTICAST) &&
      (n % ctx->nranks != 0 || (n / ctx->nranks) % 128 != 0)) {
    static std::once_flag warned;
    std::call_once(warned, [&] {
      NVTE_WARN("cuBLASMp NVFP4 comm+GEMM splits the output into ", ctx->nranks, " chunks of ", n,
                " / ", ctx->nranks,
                " columns, which is not a multiple of 128, so it uses the default algorithm.");
    });
    algo_attr = CUBLASMP_MATMUL_ALGO_TYPE_DEFAULT;
  }
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_ALGO_TYPE, &algo_attr,
      sizeof algo_attr));

  const cublasMpMatmulMatrixScale_t scale_mode = CUBLASMP_MATMUL_MATRIX_SCALE_SCALAR_FP32;
  auto get_input_scale_mode = [&](const Tensor& t) {
    if (is_mxfp8_scaling(t.scaling_mode)) {
      return CUBLASMP_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    }
    if (is_nvfp_scaling(t.scaling_mode)) {
      NVTE_CHECK(t.scale_inv.dtype == DType::kFloat8E4M3, "Unsupported dtype for NVFP4 scales (",
                 to_string(t.scale_inv.dtype), ").");
      return CUBLASMP_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    }
    return scale_mode;
  };
  if (is_fp8_dtype(a_used.dtype()) || is_mxfp8_scaling(a_used.scaling_mode) ||
      is_nvfp_scaling(a_used.scaling_mode)) {
    const cublasMpMatmulMatrixScale_t input_scale_mode = get_input_scale_mode(a_used);
    NVTE_CHECK(a_used.scale_inv.dptr, "Scaling must be set for input A");
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_A_SCALE_MODE,
        &input_scale_mode, sizeof input_scale_mode));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_A_SCALE_POINTER,
        &a_used.scale_inv.dptr, sizeof(void*)));
  }
  if (is_fp8_dtype(b_used.dtype()) || is_mxfp8_scaling(b_used.scaling_mode) ||
      is_nvfp_scaling(b_used.scaling_mode)) {
    const cublasMpMatmulMatrixScale_t input_scale_mode = get_input_scale_mode(b_used);
    NVTE_CHECK(b_used.scale_inv.dptr, "Scaling must be set for input B");
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_B_SCALE_MODE,
        &input_scale_mode, sizeof input_scale_mode));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_B_SCALE_POINTER,
        &b_used.scale_inv.dptr, sizeof(void*)));
  }
  if (is_fp8_dtype(d->dtype())) {
    NVTE_CHECK(d->scale.dptr, "Scaling must be set for FP8 dtype");
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_D_SCALE_MODE,
        &scale_mode, sizeof scale_mode));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_D_SCALE_POINTER,
        &d->scale.dptr, sizeof(void*)));
    if (d->amax.dptr) {
      NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
          ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_AMAX_D_POINTER,
          &d->amax.dptr, sizeof(void*)));
    }
  }

  // Might be set to ALLREDUCE before, need to OR with the new flags to set.
  cublasMpMatmulEpilogue_t epilogue{};
  size_t size_read{};
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorGetAttribute(
      ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
      sizeof epilogue, &size_read));
  NVTE_CHECK(size_read == sizeof epilogue);
  // (bias, gelu, grad) -> epilogue
  const std::map<std::tuple<bool, bool, bool>, cublasMpMatmulEpilogue_t> flags_to_epilogue{
      {{true, true, false}, CUBLASMP_MATMUL_EPILOGUE_GELU_AUX_BIAS},
      {{true, true, true}, CUBLASMP_MATMUL_EPILOGUE_DGELU_BGRAD},
      {{true, false, false}, CUBLASMP_MATMUL_EPILOGUE_BIAS},
      {{true, false, true}, CUBLASMP_MATMUL_EPILOGUE_BGRADB},
      {{false, true, false}, CUBLASMP_MATMUL_EPILOGUE_GELU_AUX},
      {{false, true, true}, CUBLASMP_MATMUL_EPILOGUE_DGELU},
  };
  if (auto it =
          flags_to_epilogue.find({bias ? bias->data.dptr != nullptr : false,
                                  pre_act_out ? pre_act_out->data.dptr != nullptr : false, grad});
      it != flags_to_epilogue.end()) {
    epilogue = static_cast<cublasMpMatmulEpilogue_t>(epilogue | it->second);
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
        sizeof epilogue));
  }

  if (bias && bias->data.dptr) {
    cudaDataType_t bias_type = get_cuda_dtype(bias->data.dtype);
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_BIAS_DATA_TYPE,
        &bias_type, sizeof bias_type));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_BIAS_POINTER,
        &bias->data.dptr, sizeof bias->data.dptr));
  }

  if (pre_act_out && pre_act_out->data.dptr) {
    cudaDataType_t aux_type = get_cuda_dtype(pre_act_out->data.dtype);
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(),
        CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_DATA_TYPE, &aux_type, sizeof aux_type));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_POINTER,
        &pre_act_out->data.dptr, sizeof pre_act_out->data.dptr));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_LD,
        &ldd, sizeof ldd));
    if (is_fp8_dtype(pre_act_out->dtype())) {
      NVTE_CHECK(pre_act_out->scale.dptr, "Scaling must be set for FP8 dtype");
      NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
          ctx->cublasmp->matmul_desc.get(),
          CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_SCALE_MODE, &scale_mode,
          sizeof scale_mode));
      NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
          ctx->cublasmp->matmul_desc.get(),
          CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_SCALE_POINTER, &pre_act_out->scale.dptr,
          sizeof(void*)));
      if (pre_act_out->amax.dptr) {
        NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
            ctx->cublasmp->matmul_desc.get(),
            CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_AMAX_POINTER, &pre_act_out->amax.dptr,
            sizeof(void*)));
      }
    }
  }

  if (comm_sm_count) {
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(),
        CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_COMMUNICATION_SM_COUNT, &comm_sm_count,
        sizeof comm_sm_count));
  }

  NVTE_CHECK_CUBLASMP(cublasMpSetStream(ctx->cublasmp->cublas_mp.get(), main_stream));

  size_t wrksp_size_device{};
  size_t wrksp_size_host{};

  float alpha = 1.0;
  float beta = accumulate ? 1.0 : 0.0;
  const void* alpha_ptr = &alpha;
  const void* beta_ptr = &beta;
  if (nvfp4) {
    // Apply the NVFP4 global scales of A and B through alpha, which is computed on the stream
    // from their amaxes. Device pointer mode applies to alpha and beta alike.
    float* alpha_device = ctx->cublasmp->device_scalars.get() + kAlphaIndex;
    TensorWrapper alpha_tensor(alpha_device, std::vector<size_t>{1}, DType::kFloat32);
    nvte_nvfp4_compute_per_tensor_scale(a->nvte_tensor, a_rowwise, b->nvte_tensor, b_rowwise, alpha,
                                        alpha_tensor.data(), main_stream);
    const cublasMpPointerMode_t pointer_mode = CUBLASMP_POINTER_MODE_DEVICE;
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->cublasmp->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_POINTER_MODE,
        &pointer_mode, sizeof pointer_mode));
    alpha_ptr = alpha_device;
    beta_ptr = ctx->cublasmp->device_scalars.get() + (accumulate ? kBetaOneIndex : kBetaZeroIndex);
  }
  std::tuple args{ctx->cublasmp->cublas_mp.get(),
                  ctx->cublasmp->matmul_desc.get(),
                  m,
                  n,
                  k,
                  alpha_ptr,
                  a_used.data.dptr,
                  1,
                  1,
                  ctx->cublasmp->a_desc.get(),
                  b_used.data.dptr,
                  1,
                  1,
                  ctx->cublasmp->b_desc.get(),
                  beta_ptr,
                  accumulate ? d->data.dptr : nullptr,
                  1,
                  1,
                  accumulate ? ctx->cublasmp->d_desc.get() : nullptr,
                  d->data.dptr,
                  1,
                  1,
                  ctx->cublasmp->d_desc.get()};
  NVTE_CHECK_CUBLASMP(
      std::apply(cublasMpMatmul_bufferSize,
                 std::tuple_cat(args, std::tuple{&wrksp_size_device, &wrksp_size_host})));
  if (ctx->cublasmp->workspace == nullptr && ctx->max_n > n) {
    // The first sizing under a cap covers the cap as well, so that later calls up to the cap
    // reuse the workspace.
    int64_t max_n_ldd{};
    init_matrices_fn(ctx, &max_n_ldd, m, ctx->max_n, k, &a_used, &b_used, d, transa, transb,
                     false /*check_n*/);
    auto max_n_args = args;
    std::get<3>(max_n_args) = ctx->max_n;
    size_t max_n_size_device{};
    size_t max_n_size_host{};
    NVTE_CHECK_CUBLASMP(
        std::apply(cublasMpMatmul_bufferSize,
                   std::tuple_cat(max_n_args, std::tuple{&max_n_size_device, &max_n_size_host})));
    init_matrices_fn(ctx, &ldd, m, n, k, &a_used, &b_used, d, transa, transb, true /*check_n*/);
    wrksp_size_device = std::max(wrksp_size_device, max_n_size_device);
  }

  std::vector<uint8_t> workspace_host(wrksp_size_host);
  if (ctx->cublasmp->workspace_size < wrksp_size_device) {
    // Allocation and buffer registration are illegal under capture.
    transformer_engine::check_not_capturing(main_stream);
    // CUDA graphs captured before may use the replaced workspace, so it stays allocated and
    // registered until the context is destroyed.
    void* workspace = nullptr;
    NVTE_CHECK_CUBLASMP(
        cublasMpMalloc(ctx->cublasmp->grid_col_major.get(), &workspace, wrksp_size_device));
    NVTE_CHECK_CUBLASMP(
        cublasMpBufferRegister(ctx->cublasmp->grid_row_major.get(), workspace, wrksp_size_device));
    if (ctx->cublasmp->workspace) {
      ctx->cublasmp->replaced_workspaces.push_back(ctx->cublasmp->workspace);
    }
    ctx->cublasmp->workspace = workspace;
    ctx->cublasmp->workspace_size = wrksp_size_device;
  }

  NVTE_CHECK_CUBLASMP(std::apply(
      cublasMpMatmul,
      std::tuple_cat(args, std::tuple{ctx->cublasmp->workspace, ctx->cublasmp->workspace_size,
                                      workspace_host.data(), workspace_host.size()})));

  // Like cublaslt_gemm.cu: an FP8 output's scale_inv follows the scale the GEMM quantized it with.
  if (is_fp8_dtype(d->dtype()) && d->scale_inv.dptr) {
    update_tensor_scale_inv(d, main_stream);
  }
}

// The gathered B that an all-gather GEMM leaves in the workspace. Per the cublasMpMatmul
// documentation of cuBLASMp 0.12.0 (cublasmp.h), the workspace begins with the local B of every
// rank in rank order, each contiguous, which with transb=false form the gathered [n, k] B. For a
// block-scaled B, the local scale tensors of every rank follow in rank order at the next multiple
// of 256 bytes.
CommGemmGatheredInput AgGemmGatheredInput(const NVTECommGemmCtx* ctx, int64_t n, int64_t k,
                                          const Tensor& b, bool transb) {
  CommGemmGatheredInput gathered;
  if (transb || !b.has_data()) {
    gathered.unsupported =
        "nvte_comm_gemm_gathered_input needs nvte_all_gather_gemm with transb=false and row-wise "
        "B data";
    return gathered;
  }
  gathered.scaling_mode = b.scaling_mode;
  gathered.data = SimpleTensor(ctx->cublasmp->workspace,
                               {static_cast<size_t>(n), static_cast<size_t>(k)}, b.dtype());
  if (is_tensor_scaling(b.scaling_mode)) return gathered;

  if (!is_mxfp8_scaling(b.scaling_mode)) {
    gathered.unsupported = concat_strings(
        "nvte_comm_gemm_gathered_input supports unquantized, FP8 tensor-scaled and MXFP8 B with "
        "cuBLASMp (got ",
        to_string(b.scaling_mode), ")");
    return gathered;
  }
  // The scale tensors of the ranks are padded separately, so in rank order they form the scale
  // tensor of the gathered B only if each covers whole 128-row tiles.
  if (n % ctx->nranks != 0 || (n / ctx->nranks) % 128 != 0) {
    gathered.unsupported = concat_strings(
        "nvte_comm_gemm_gathered_input needs n divisible by 128 * nranks for an MXFP8 B with "
        "cuBLASMp (n=",
        n, ", nranks=", ctx->nranks, ")");
    return gathered;
  }
  const size_t scale_inv_offset = DIVUP_TO_MULTIPLE(gathered.data.buffer_size_bytes(), 256);
  const size_t local_scale_inv_cols = b.scale_inv.shape.back();
  const size_t local_scale_inv_rows = b.scale_inv.numel() / local_scale_inv_cols;
  gathered.scale_inv =
      SimpleTensor(static_cast<char*>(ctx->cublasmp->workspace) + scale_inv_offset,
                   {ctx->nranks * local_scale_inv_rows, local_scale_inv_cols}, b.scale_inv.dtype);
  gathered.with_gemm_swizzled_scales = b.with_gemm_swizzled_scales;
  if (scale_inv_offset + gathered.scale_inv.buffer_size_bytes() > ctx->cublasmp->workspace_size) {
    gathered.unsupported =
        concat_strings("The cuBLASMp workspace (", ctx->cublasmp->workspace_size,
                       " bytes) is too small to hold the gathered scale-inverses of B");
  }
  return gathered;
}

ncclDataType_t nccl_bias_dtype(DType dtype) {
  switch (dtype) {
    case DType::kBFloat16:
      return ncclBfloat16;
    case DType::kFloat16:
      return ncclHalf;
    case DType::kFloat32:
      return ncclFloat;
    default:
      NVTE_ERROR("cuBLASMp GEMM+reduce-scatter does not support a ", to_string(dtype), " bias");
  }
}

}  // namespace

void cublasmp_ctx_init(NVTECommGemmCtx* ctx) {
  // The loaded library can differ from the cuBLASMp headers TE was built with.
  const int version = nvte_cublasmp_version();
  NVTE_CHECK(version >= 1200,
             "Comm+GEMM overlap requires cuBLASMp 0.12.0 or newer, but the loaded ", "cuBLASMp is ",
             version / 10000, ".", version / 100 % 100, ".", version % 100,
             "; put cuBLASMp 0.12.0 or newer first on LD_LIBRARY_PATH");
  auto stream = CudaStreamCreate();
  auto event = CudaEventCreate(cudaEventDisableTiming);
  auto cublas_mp = CublasMpCreate(stream.get());

  auto col_major = CublasMpGridCreate(ctx->nranks, 1, CUBLASMP_GRID_LAYOUT_COL_MAJOR, ctx->comm);
  auto row_major = CublasMpGridCreate(1, ctx->nranks, CUBLASMP_GRID_LAYOUT_ROW_MAJOR, ctx->comm);

  // Pre-creating matrix descriptors here, will be initialized with the actual params later.
  auto a_desc = CublasMpMatrixDescCreate(1, 1, 1, 1, 0, 0, 1, CUDA_R_16F, row_major.get());
  auto b_desc = CublasMpMatrixDescCreate(1, 1, 1, 1, 0, 0, 1, CUDA_R_16F, row_major.get());
  auto d_desc = CublasMpMatrixDescCreate(1, 1, 1, 1, 0, 0, 1, CUDA_R_16F, row_major.get());

  auto matmul_desc = CublasMpMatmulDescCreate(CUBLAS_COMPUTE_32F);
  auto device_scalars = DeviceScalarsCreate();

  ctx->cublasmp.reset(new CublasMpState{
      .stream = std::move(stream),
      .event = std::move(event),
      .cublas_mp = std::move(cublas_mp),
      .grid_col_major = std::move(col_major),
      .grid_row_major = std::move(row_major),
      .a_desc = std::move(a_desc),
      .b_desc = std::move(b_desc),
      .d_desc = std::move(d_desc),
      .matmul_desc = std::move(matmul_desc),
      .device_scalars = std::move(device_scalars),
      .workspace = nullptr,
      .workspace_size = 0,
      .bias_sum = nullptr,
      .bias_sum_size = 0,
  });
}

void cublasmp_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  cublasmp_gemm(AgGemmInitMatrices, ctx, algo, m, n, k, convertNVTETensorCheck(a),
                convertNVTETensorCheck(b), convertNVTETensorCheck(d), convertNVTETensorCheck(bias),
                convertNVTETensorCheck(pre_act_out), transa, transb, grad, accumulate,
                comm_sm_count, main_stream);
  ctx->gathered_input = AgGemmGatheredInput(ctx, n, k, *convertNVTETensorCheck(b), transb);
}

void cublasmp_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                                  const NVTETensor a, const NVTETensor b, const NVTETensor d,
                                  const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                                  bool transb, bool grad, bool accumulate, int comm_sm_count,
                                  cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  const Tensor* bias_tensor = convertNVTETensorCheck(bias);
  Tensor bias_sum_tensor;
  if (bias_tensor->data.dptr != nullptr) {
    // cuBLASMp adds the bias once to the reduced output, so it takes the sum of the ranks' biases.
    CublasMpState& state = *ctx->cublasmp;
    const ncclDataType_t nccl_dtype = nccl_bias_dtype(bias_tensor->data.dtype);
    const size_t bias_bytes = get_buffer_size_bytes(m, bias_tensor->data.dtype);
    if (state.bias_sum_size < bias_bytes) {
      // Allocation is illegal under capture.
      transformer_engine::check_not_capturing(main_stream);
      // CUDA graphs captured before may use the replaced buffer, so it stays allocated until the
      // context is destroyed.
      void* buffer = nullptr;
      NVTE_CHECK_CUDA(cudaMalloc(&buffer, bias_bytes));
      if (state.bias_sum) state.replaced_bias_sums.push_back(state.bias_sum);
      state.bias_sum = buffer;
      state.bias_sum_size = bias_bytes;
    }
    NVTE_CHECK_NCCL(ncclAllReduce(bias_tensor->data.dptr, state.bias_sum, m, nccl_dtype, ncclSum,
                                  ctx->comm, main_stream));
    bias_sum_tensor.data = bias_tensor->data;
    bias_sum_tensor.data.dptr = state.bias_sum;
    bias_tensor = &bias_sum_tensor;
  }
  cublasmp_gemm(GemmRsInitMatrices, ctx, algo, m, n, k, convertNVTETensorCheck(a),
                convertNVTETensorCheck(b), convertNVTETensorCheck(d), bias_tensor,
                convertNVTETensorCheck(pre_act_out), transa, transb, grad, accumulate,
                comm_sm_count, main_stream);
}

void cublasmp_gemm_all_reduce(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  cublasmp_gemm(GemmArInitMatrices, ctx, algo, m, n, k, convertNVTETensorCheck(a),
                convertNVTETensorCheck(b), convertNVTETensorCheck(d), convertNVTETensorCheck(bias),
                convertNVTETensorCheck(pre_act_out), transa, transb, grad, accumulate,
                comm_sm_count, main_stream);
}

void* cublasmp_workspace(NVTECommGemmCtx* ctx, size_t* size) {
  *size = ctx->cublasmp->workspace_size;
  return ctx->cublasmp->workspace;
}

int nvte_cublasmp_version() {
  static const int version = [] {
    int v = 0;
    return cublasMpGetVersion(&v) == CUBLASMP_STATUS_SUCCESS ? v : 0;
  }();
  return version;
}

#else  // NVTE_WITH_CUBLASMP

void CommGemmStateDeleter::operator()(CublasMpState* state) const {}

#define NVTE_CUBLASMP_UNAVAILABLE()                                                       \
  NVTE_ERROR(                                                                             \
      "The cuBLASMp backend is unavailable because Transformer Engine was built without " \
      "NVTE_WITH_CUBLASMP. Rebuild with NVTE_WITH_CUBLASMP=1 or select the Userbuffers backend.")

void cublasmp_ctx_init(NVTECommGemmCtx* ctx) { NVTE_CUBLASMP_UNAVAILABLE(); }

void cublasmp_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  NVTE_CUBLASMP_UNAVAILABLE();
}

void cublasmp_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                                  const NVTETensor a, const NVTETensor b, const NVTETensor d,
                                  const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                                  bool transb, bool grad, bool accumulate, int comm_sm_count,
                                  cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  NVTE_CUBLASMP_UNAVAILABLE();
}

void cublasmp_gemm_all_reduce(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  NVTE_CUBLASMP_UNAVAILABLE();
}

void* cublasmp_workspace(NVTECommGemmCtx* ctx, size_t* size) { NVTE_CUBLASMP_UNAVAILABLE(); }

int nvte_cublasmp_version() { return 0; }

#endif  // NVTE_WITH_CUBLASMP

bool nvte_built_with_cublasmp(void) {
#ifdef NVTE_WITH_CUBLASMP
  return true;
#else
  return false;
#endif
}
