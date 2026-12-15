/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_COMM_GEMM_USERBUFFERS_BACKEND_H_
#define TRANSFORMER_ENGINE_COMMON_COMM_GEMM_USERBUFFERS_BACKEND_H_

#include <transformer_engine/transformer_engine.h>

#include <memory>

#include "./comm_gemm_internal.h"

// Creates the Userbuffers state of `ctx`: a Userbuffers communicator of its own, bootstrapped over
// ctx->comm, and the events of the overlap methods. Collective over ctx->comm.
std::unique_ptr<UbState, CommGemmStateDeleter> ub_create(NVTECommGemmCtx* ctx);

enum class UbOp { kAllGather, kReduceScatter, kBulkAllGather, kBulkReduceScatter };

// Sets up the registered buffer of `ctx` for `op` with `algo`, sized for `rows` global rows of `cols`
// elements of `dtype`, and, on the first operation, the streams of the overlap methods and the
// cuBLAS workspace of their chunked GEMMs. With `scaling_mode` MXFP8, also sets up a buffer for the
// scale-inverses that all-gathers gather. A buffer that is too small is replaced by a larger one.
// Raises if the buffer was set up for another layout or dtype, and if setup is needed while
// `stream` is being captured. Collective over ctx->comm when it sets up.
void ub_ensure_buffer(NVTECommGemmCtx* ctx, UbOp op, NVTECommGemmAlgoType algo, size_t rows,
                      size_t cols, transformer_engine::DType dtype, NVTEScalingMode scaling_mode,
                      cudaStream_t stream);

void ub_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                        const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                        const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                        bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                        NVTECommGemmAlgoType algo);
void ub_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                            const NVTETensor a, const NVTETensor b, const NVTETensor d,
                            const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                            bool transb, bool grad, bool accumulate, int comm_sm_count,
                            cudaStream_t main_stream, NVTECommGemmAlgoType algo);
void ub_bulk_all_gather(NVTECommGemmCtx* ctx, const NVTETensor a, const NVTETensor b, NVTETensor d,
                        const NVTETensor bias, NVTETensor pre_act_out, bool transa, bool transb,
                        bool grad, bool accumulate, int comm_sm_count, const NVTETensor ag_input,
                        cudaStream_t main_stream);
void ub_bulk_reduce_scatter(NVTECommGemmCtx* ctx, const NVTETensor a, const NVTETensor b,
                            NVTETensor d, const NVTETensor bias, NVTETensor pre_act_out,
                            bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                            const NVTETensor rs_input, NVTETensor rs_output,
                            cudaStream_t main_stream);
void ub_external_all_gather(NVTECommGemmCtx* ctx, NVTECommGemmCtx* gemm_ctx,
                            const NVTETensor ag_input, cudaStream_t main_stream);

// The registered buffer of `ctx`; nullptr and a size of 0 before its first operation.
void* ub_workspace(NVTECommGemmCtx* ctx, size_t* size);

#endif  // TRANSFORMER_ENGINE_COMMON_COMM_GEMM_USERBUFFERS_BACKEND_H_
