/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file comm_gemm.h
 *  \brief Functions for distributed (multi-GPU) matrix multiplication.
 *
 *  This API dispatches to the cuBLASMp and Userbuffers backends.
 *  Refer here: https://docs.nvidia.com/cuda/cublasmp/usage/tp.html for specific
 *  patterns, which allow communication-computation overlap.
 *
 *  All GEMM functions here have the same computation semantic, as expressed
 *  on global matrices, similar to nvte_cublas_gemm call:
 *  - `D = AB` if both `bias` and `pre_gelu_out` are empty tensors
 *  - `D = AB + bias` if `pre_gelu_out` is empty and `bias` is not empty
 *  - `D = GELU(AB + bias)` if both `bias` and `pre_gelu_out` are not empty tensors
 *
 *  Functions differ in matrix distribution patterns
 *
 *  For NVFP4 inputs, each rank applies the global scales (amaxes) of its local A and B, so the
 *  all-gathered operand of nvte_all_gather_gemm must have the same amax on all ranks.
 */

#ifndef TRANSFORMER_ENGINE_COMMON_COMM_GEMM_H_
#define TRANSFORMER_ENGINE_COMMON_COMM_GEMM_H_

#include <cuda_runtime_api.h>
#include <nccl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "transformer_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NVTECommGemmCtx NVTECommGemmCtx;

typedef enum NVTECommGemmAlgoType {
  kNVTECommGemmAlgoDefault = 0,
  kNVTECommGemmAlgoSplitP2P = 1,
  kNVTECommGemmAlgoSplitMulticast = 2,
  kNVTECommGemmAlgoAtomicP2P = 3,
  kNVTECommGemmAlgoAtomicMulticast = 4
} NVTECommGemmAlgoType;

typedef enum NVTECommGemmBackend {
  kNVTECommGemmBackendCublasMp = 0,
  kNVTECommGemmBackendUserbuffers = 1,
} NVTECommGemmBackend;

/*! \enum NVTECommGemmAttribute
 *  \brief Attribute of a comm-gemm context. Booleans are passed as uint8_t and integers as int32_t,
 *         except kNVTECommGemmAttrMaxN.
 */
typedef enum NVTECommGemmAttribute {
  kNVTECommGemmAttrMaxN = 0,           /*!< int64_t: largest global n of the operations */
  kNVTECommGemmAttrNumSplits,          /*!< int: Userbuffers pipelined reduce-scatter and bulk */
  kNVTECommGemmAttrNumMaxStreams,      /*!< int: Userbuffers */
  kNVTECommGemmAttrCgaSize,            /*!< int: Userbuffers */
  kNVTECommGemmAttrSetSmMargin,        /*!< bool: Userbuffers */
  kNVTECommGemmAttrUseCopyEngine,      /*!< bool: Userbuffers */
  kNVTECommGemmAttrAggregate,          /*!< bool: Userbuffers ring-exchange all-gather */
  kNVTECommGemmAttrGemmPriority,       /*!< int: Userbuffers */
  kNVTECommGemmAttrCommPriority,       /*!< int: Userbuffers */
  kNVTECommGemmAttrRsOverlapFirstGemm, /*!< bool: Userbuffers pipelined reduce-scatter */
  kNVTECommGemmAttrNumAttributes
} NVTECommGemmAttribute;

/*! \brief Create a comm-gemm context with the cuBLASMp backend and default attributes.
 *
 *  \param[in]  comm          NCCL communicator.
 *  \param[in]  nranks        Number of ranks.
 *  \param[in]  rank          Local rank.
 */
NVTECommGemmCtx* nvte_comm_gemm_ctx_create(ncclComm_t comm, int nranks, int rank);

/*! \brief Create a comm-gemm context with default attributes.
 *
 *  \param[in]  comm          NCCL communicator.
 *  \param[in]  nranks        Number of ranks.
 *  \param[in]  rank          Local rank.
 *  \param[in]  backend       Backend.
 */
NVTECommGemmCtx* nvte_comm_gemm_ctx_create_v2(ncclComm_t comm, int nranks, int rank,
                                              NVTECommGemmBackend backend);

/*! \brief Destroy a comm-gemm context.
 *
 *  \param[in]  ctx  Context to destroy.
 *
 *  It's the caller's responsibility to synchronize all streams involved before calling this function.
 */
void nvte_comm_gemm_ctx_destroy(NVTECommGemmCtx* ctx);

/*! \brief Set an attribute of a comm-gemm context.
 *
 *  The setup attributes (kNVTECommGemmAttrMaxN, kNVTECommGemmAttrNumMaxStreams,
 *  kNVTECommGemmAttrGemmPriority and kNVTECommGemmAttrCommPriority) are read when the context sets
 *  up on its first operation, and setting one after that raises. The other attributes apply to the
 *  operations enqueued after the call. A cuBLASMp context ignores the Userbuffers-only attributes.
 *
 *  With kNVTECommGemmAttrMaxN, buffers and workspaces are sized on first use for a global n of up
 *  to max_n. Later operations with n <= max_n reuse them; n > max_n raises. For the bulk and
 *  external operations, max_n bounds the gathered rows of ag_input, or the rows of rs_input.
 *
 *  \param[in,out] ctx           Comm-GEMM context.
 *  \param[in]     attr          Attribute to set.
 *  \param[in]     buf           Value of the attribute.
 *  \param[in]     size_in_bytes Size of the value, which must match the attribute's type.
 */
void nvte_comm_gemm_ctx_set_attribute(NVTECommGemmCtx* ctx, NVTECommGemmAttribute attr,
                                      const void* buf, size_t size_in_bytes);

/*! \brief Perform AllGather communication followed by GEMM
 *
 *  Gathers distributed data from all ranks, then computes matrix multiplication.
 *
 *  \param[in]     ctx           Comm-GEMM context.
 *  \param[in]     m             Global m dimension.
 *  \param[in]     n             Global n dimension.
 *  \param[in]     k             Global k dimension.
 *  \param[in]     a             Local part of A matrix.
 *  \param[in]     b             Local part of B matrix.
 *  \param[in,out] d             Local part of D matrix.
 *  \param[in]     bias          Bias tensor.
 *  \param[in,out] pre_act_out   Local part of output matrix before GELU activation.
 *  \param[in]     transa        Whether A matrix is transposed.
 *  \param[in]     transb        Whether B matrix is transposed.
 *  \param[in]     grad          Whether this operation is part of gradient computation.
 *  \param[in]     accumulate    Whether to accumulate the result into the D matrix.
 *  \param[in]     comm_sm_count Number of GPU SMs to use for communication (default=0: use heuristics)
 *  \param[in]     main_stream   CUDA stream used for computation.
 *  \param[in]     algo          Algorithm to use.
 */
void nvte_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo);

/*! \brief Perform GEMM followed by ReduceScatter communication
 *
 *  Computes matrix multiplication, then distributes results across ranks with reduction.
 *
 *  \param[in]     ctx           Comm-GEMM context.
 *  \param[in]     m             Global m dimension.
 *  \param[in]     n             Global n dimension.
 *  \param[in]     k             Global k dimension.
 *  \param[in]     a             Local part of A matrix.
 *  \param[in]     b             Local part of B matrix.
 *  \param[in,out] d             Local part of D matrix.
 *  \param[in]     bias          Bias tensor of this rank. Each rank's bias is added to its partial
 *                               product before the reduction, so D = RS(AB + bias). Either every
 *                               rank passes a bias, with the same dtype, or none does. Not
 *                               supported with grad=true.
 *  \param[in,out] pre_act_out   Local part of output matrix before GELU activation.
 *  \param[in]     transa        Whether A matrix is transposed.
 *  \param[in]     transb        Whether B matrix is transposed.
 *  \param[in]     grad          Whether this operation is part of gradient computation.
 *  \param[in]     accumulate    Whether to accumulate the result into the D matrix.
 *  \param[in]     comm_sm_count Number of GPU SMs to use for communication (default=0: use heuristics)
 *  \param[in]     main_stream   CUDA stream used for computation.
 *  \param[in]     algo          Algorithm to use.
 */
void nvte_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo);

/*! \brief Perform GEMM followed by AllReduce communication
 *
 *  Computes matrix multiplication, then reduces results across all ranks.
 *
 *  \param[in]     ctx           Comm-GEMM context.
 *  \param[in]     m             Global m dimension.
 *  \param[in]     n             Global n dimension.
 *  \param[in]     k             Global k dimension.
 *  \param[in]     a             Local part of A matrix.
 *  \param[in]     b             Local part of B matrix.
 *  \param[in,out] d             Local part of D matrix.
 *  \param[in]     bias          Bias tensor.
 *  \param[in,out] pre_act_out   Local part of output matrix before GELU activation.
 *  \param[in]     transa        Whether A matrix is transposed.
 *  \param[in]     transb        Whether B matrix is transposed.
 *  \param[in]     grad          Whether this operation is part of gradient computation.
 *  \param[in]     accumulate    Whether to accumulate the result into the D matrix.
 *  \param[in]     comm_sm_count Number of GPU SMs to use for communication (default=0: use heuristics)
 *  \param[in]     main_stream   CUDA stream used for computation.
 *  \param[in]     algo          Algorithm to use.
 */
void nvte_gemm_all_reduce(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo);

/*! \brief GEMM overlapped with an independent all-gather of ag_input (the local shard).
 *
 *  The GEMM takes local operands. Read the gathered ag_input with nvte_comm_gemm_workspace or
 *  nvte_comm_gemm_gathered_input. Userbuffers only; raises for a cuBLASMp context.
 *
 *  \param[in]     ctx           Comm-GEMM context.
 *  \param[in]     a             A matrix.
 *  \param[in]     b             B matrix.
 *  \param[in,out] d             D matrix.
 *  \param[in]     bias          Bias tensor.
 *  \param[in,out] pre_act_out   Output matrix before GELU activation.
 *  \param[in]     transa        Whether A matrix is transposed.
 *  \param[in]     transb        Whether B matrix is transposed.
 *  \param[in]     grad          Whether this operation is part of gradient computation.
 *  \param[in]     accumulate    Whether to accumulate the result into the D matrix.
 *  \param[in]     comm_sm_count Number of GPU SMs to use for communication (default=0: use heuristics)
 *  \param[in]     ag_input      Local shard, gathered along its first dimension: the row-wise data
 *                               of a tensor-scaled tensor, or the one usage of an MXFP8 tensor with
 *                               only row-wise or only column-wise data. MXFP8 column-wise
 *                               scale-inverses must be compact (not GEMM-swizzled).
 *  \param[in]     main_stream   CUDA stream used for computation.
 */
void nvte_gemm_bulk_all_gather(NVTECommGemmCtx* ctx, const NVTETensor a, const NVTETensor b,
                               NVTETensor d, const NVTETensor bias, NVTETensor pre_act_out,
                               bool transa, bool transb, bool grad, bool accumulate,
                               int comm_sm_count, const NVTETensor ag_input,
                               cudaStream_t main_stream);

/*! \brief GEMM overlapped with an independent reduce-scatter of rs_input into rs_output.
 *
 *  The GEMM takes local operands. rs_input is copied into the context's buffer inside the call.
 *  Userbuffers only; raises for a cuBLASMp context.
 *
 *  \param[in]     ctx           Comm-GEMM context.
 *  \param[in]     a             A matrix.
 *  \param[in]     b             B matrix.
 *  \param[in,out] d             D matrix.
 *  \param[in]     bias          Bias tensor.
 *  \param[in,out] pre_act_out   Output matrix before GELU activation.
 *  \param[in]     transa        Whether A matrix is transposed.
 *  \param[in]     transb        Whether B matrix is transposed.
 *  \param[in]     grad          Whether this operation is part of gradient computation.
 *  \param[in]     accumulate    Whether to accumulate the result into the D matrix.
 *  \param[in]     comm_sm_count Number of GPU SMs to use for communication (default=0: use heuristics)
 *  \param[in]     rs_input      BF16 tensor to reduce-scatter along its first dimension.
 *  \param[out]    rs_output     BF16 local part of the reduced rs_input.
 *  \param[in]     main_stream   CUDA stream used for computation.
 */
void nvte_gemm_bulk_reduce_scatter(NVTECommGemmCtx* ctx, const NVTETensor a, const NVTETensor b,
                                   NVTETensor d, const NVTETensor bias, NVTETensor pre_act_out,
                                   bool transa, bool transb, bool grad, bool accumulate,
                                   int comm_sm_count, const NVTETensor rs_input,
                                   NVTETensor rs_output, cudaStream_t main_stream);

/*! \brief All-gather of ag_input on ctx, run on the communication streams of gemm_ctx.
 *
 *  gemm_ctx's ring-exchange GEMM was launched just before: the last operation on gemm_ctx must be
 *  a Userbuffers nvte_all_gather_gemm, which the all-gather overlaps. Read the gathered ag_input
 *  on ctx with nvte_comm_gemm_workspace or nvte_comm_gemm_gathered_input. Userbuffers only;
 *  raises for a cuBLASMp context.
 *
 *  \param[in]     ctx           Comm-GEMM context that gathers ag_input.
 *  \param[in]     gemm_ctx      Comm-GEMM context of the all-gather GEMM to overlap.
 *  \param[in]     ag_input      Local shard, as for nvte_gemm_bulk_all_gather. Its streams are
 *                               those of the GEMM, so it must be complete when the GEMM launches.
 *  \param[in]     main_stream   CUDA stream of the GEMM.
 */
void nvte_gemm_external_all_gather(NVTECommGemmCtx* ctx, NVTECommGemmCtx* gemm_ctx,
                                   const NVTETensor ag_input, cudaStream_t main_stream);

/*! \brief Get local number of rows or columns.
 *
 *  Utility function to get local dimension.
 *  Block size, nranks and local rank is derived from the context ctx.
 *
 *  \param[in]  ctx          Comm-GEMM context.
 *  \param[in]  global_size  Global dimension.
 */
int64_t nvte_comm_gemm_numroc(NVTECommGemmCtx* ctx, int64_t global_size);

/*! \brief Get the device workspace of a comm-gemm context.
 *
 *  After nvte_all_gather_gemm with transb = false completes on its stream, the workspace begins
 *  with the gathered B: the local B of every rank, in rank order, which together form the
 *  gathered (N, K) tensor. After nvte_gemm_bulk_all_gather or nvte_gemm_external_all_gather, it
 *  begins with the data of the gathered ag_input. The data remains valid until the next operation
 *  with the context on any rank, since the other ranks write into the workspace.
 *
 *  \param[in]  ctx   Comm-GEMM context.
 *  \param[out] size  Workspace size in bytes (0 when the function returns nullptr).
 *  \return Workspace pointer, or nullptr before the first operation.
 */
void* nvte_comm_gemm_workspace(NVTECommGemmCtx* ctx, size_t* size);

/*! \brief Describe the operand gathered by the last all-gather on a comm-gemm context.
 *
 *  Fills out with views of the operand gathered by the last all-gather on ctx: data and, for
 *  block-scaled formats, scale-inverses. Valid until the next operation on ctx on any rank. For
 *  nvte_all_gather_gemm, the operand is the gathered (N, K) B, which needs transb = false. For
 *  nvte_gemm_bulk_all_gather and nvte_gemm_external_all_gather, it is the gathered ag_input, with
 *  the usage of ag_input: an MXFP8 ag_input with column-wise data fills the column-wise data and
 *  scale-inverses of out. Raises if the last operation on ctx was not an all-gather or if its
 *  operand cannot be described.
 *
 *  \param[in]     ctx  Comm-GEMM context.
 *  \param[in,out] out  Tensor that receives the views. Its previous contents are discarded.
 */
void nvte_comm_gemm_gathered_input(NVTECommGemmCtx* ctx, NVTETensor out);

/*! \brief Get the version of the cuBLASMp library loaded at run time.
 *
 *  \return MAJOR * 10000 + MINOR * 100 + PATCH (for example, 1100 for 0.11.0), or 0 if
 *          Transformer Engine has not been built with cuBLASMp support.
 */
int nvte_cublasmp_version(void);

/*! \brief Check if Transformer Engine is built with cuBLASMp.
 *
 *  \return True if Transformer Engine is built with cuBLASMp.
 */
bool nvte_built_with_cublasmp(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRANSFORMER_ENGINE_COMM_GEMM_H_
