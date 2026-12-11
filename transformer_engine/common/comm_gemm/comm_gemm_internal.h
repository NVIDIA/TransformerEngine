/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_COMM_GEMM_COMM_GEMM_INTERNAL_H_
#define TRANSFORMER_ENGINE_COMMON_COMM_GEMM_COMM_GEMM_INTERNAL_H_

#include <cuda_runtime.h>
#include <transformer_engine/comm_gemm.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "../common.h"

struct CublasMpState;
struct UbState;

// Releases the backend states. The states are incomplete here, so the deleters are defined next
// to the backends.
struct CommGemmStateDeleter {
  void operator()(CublasMpState* state) const;
  void operator()(UbState* state) const;
};

// One field per NVTECommGemmAttribute other than kNVTECommGemmAttrMaxN (NVTECommGemmCtx::max_n);
// std::nullopt means the attribute is unset.
struct CommGemmAttributes {
  std::optional<bool> set_sm_margin, use_ce, aggregate, rs_overlap_first_gemm;
  std::optional<int> num_splits, num_max_streams, cga_size, gemm_priority, comm_priority;
};

// The operand gathered by an all-gather, as nvte_comm_gemm_gathered_input describes it: views of the
// context's buffers.
struct CommGemmGatheredInput {
  NVTEScalingMode scaling_mode = NVTE_DELAYED_TENSOR_SCALING;
  // Whether data and scale_inv are column-wise, which only MXFP8 operands can be gathered as.
  bool columnwise = false;
  transformer_engine::SimpleTensor data;
  transformer_engine::SimpleTensor scale_inv;  // Scale-inverses of block-scaled formats
  bool with_gemm_swizzled_scales = false;
  // Why the operand cannot be described, naming what to change; empty if it can.
  std::string unsupported;
};

struct NVTECommGemmCtx {
  NVTECommGemmBackend backend;
  int64_t nranks;
  int64_t rank;
  ncclComm_t comm;
  int64_t max_n = -1;
  bool used = false;  // Whether an operation has been issued on this context.
  // The operand gathered by the last operation, if that was an all-gather.
  std::optional<CommGemmGatheredInput> gathered_input;
  CommGemmAttributes attrs;
  std::unique_ptr<CublasMpState, CommGemmStateDeleter> cublasmp;
  std::unique_ptr<UbState, CommGemmStateDeleter> ub;
};

namespace transformer_engine {

// Raises if `stream` is being captured into a CUDA graph.
void check_not_capturing(cudaStream_t stream);

}  // namespace transformer_engine

// cuBLASMp backend (cublasmp_backend.cpp). All of these raise when TE is built without
// NVTE_WITH_CUBLASMP.
void cublasmp_ctx_init(NVTECommGemmCtx* ctx);
void cublasmp_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo);
void cublasmp_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                                  const NVTETensor a, const NVTETensor b, const NVTETensor d,
                                  const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                                  bool transb, bool grad, bool accumulate, int comm_sm_count,
                                  cudaStream_t main_stream, NVTECommGemmAlgoType algo);
void cublasmp_gemm_all_reduce(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo);
void* cublasmp_workspace(NVTECommGemmCtx* ctx, size_t* size);

#endif  // TRANSFORMER_ENGINE_COMMON_COMM_GEMM_COMM_GEMM_INTERNAL_H_
