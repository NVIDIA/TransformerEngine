/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "transformer_engine/comm_gemm.h"

#include <cuda_runtime.h>

#include <cstring>

#include "../common.h"
#include "../util/logging.h"
#include "./comm_gemm_internal.h"
#include "./userbuffers_backend.h"

namespace {

// Sizes of the user-facing attribute types, indexed by NVTECommGemmAttribute. Booleans are passed
// as uint8_t because the size of bool is implementation-dependent.
constexpr size_t kAttrSizes[] = {
    sizeof(int64_t),  // max_n
    sizeof(int32_t),  // num_splits
    sizeof(int32_t),  // num_max_streams
    sizeof(int32_t),  // cga_size
    sizeof(uint8_t),  // set_sm_margin
    sizeof(uint8_t),  // use_ce
    sizeof(uint8_t),  // aggregate
    sizeof(int32_t),  // gemm_priority
    sizeof(int32_t),  // comm_priority
    sizeof(uint8_t),  // rs_overlap_first_gemm
};
static_assert(sizeof(kAttrSizes) / sizeof(kAttrSizes[0]) == kNVTECommGemmAttrNumAttributes,
              "kAttrSizes must have one entry per NVTECommGemmAttribute");

void check_max_n(const NVTECommGemmCtx* ctx, int64_t n) {
  NVTE_CHECK(ctx->max_n < 0 || n <= ctx->max_n, "n (", n, ") exceeds the max_n (", ctx->max_n,
             ") set with kNVTECommGemmAttrMaxN");
}

// Raises unless `ctx` is a Userbuffers context, for `function`, which only Userbuffers supports.
void check_userbuffers(const NVTECommGemmCtx* ctx, const char* function) {
  NVTE_CHECK(ctx->backend == kNVTECommGemmBackendUserbuffers, function,
             " is only supported by the Userbuffers backend; create the context with "
             "kNVTECommGemmBackendUserbuffers");
}

// The number of rows that gathering `tensor` from every rank of `ctx` forms.
int64_t gathered_rows(const NVTECommGemmCtx* ctx, const NVTETensor tensor) {
  return ctx->nranks *
         static_cast<int64_t>(transformer_engine::convertNVTETensorCheck(tensor)->flat_first_dim());
}

}  // namespace

namespace transformer_engine {

void check_not_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus status{};
  NVTE_CHECK_CUDA(cudaStreamIsCapturing(stream, &status));
  NVTE_CHECK(status == cudaStreamCaptureStatusNone,
             "first use of a comm+GEMM context must happen outside CUDA graph capture; run an "
             "eager warmup iteration");
}

}  // namespace transformer_engine

NVTECommGemmCtx* nvte_comm_gemm_ctx_create_v2(ncclComm_t comm, int nranks, int rank,
                                              NVTECommGemmBackend backend) {
  NVTE_API_CALL(nvte_comm_gemm_ctx_create_v2);
  auto ctx = std::make_unique<NVTECommGemmCtx>();
  ctx->backend = backend;
  ctx->nranks = nranks;
  ctx->rank = rank;
  ctx->comm = comm;
  switch (ctx->backend) {
    case kNVTECommGemmBackendCublasMp:
      cublasmp_ctx_init(ctx.get());
      break;
    case kNVTECommGemmBackendUserbuffers:
      ctx->ub = ub_create(ctx.get());
      break;
    default:
      NVTE_ERROR("Invalid NVTECommGemmBackend (got ", static_cast<int>(ctx->backend), ")");
  }
  return ctx.release();
}

NVTECommGemmCtx* nvte_comm_gemm_ctx_create(ncclComm_t comm, int nranks, int rank) {
  NVTE_API_CALL(nvte_comm_gemm_ctx_create);
  return nvte_comm_gemm_ctx_create_v2(comm, nranks, rank, kNVTECommGemmBackendCublasMp);
}

void nvte_comm_gemm_ctx_destroy(NVTECommGemmCtx* ctx) {
  NVTE_API_CALL(nvte_comm_gemm_ctx_destroy);
  delete ctx;
}

void nvte_comm_gemm_ctx_set_attribute(NVTECommGemmCtx* ctx, NVTECommGemmAttribute attr,
                                      const void* buf, size_t size_in_bytes) {
  NVTE_API_CALL(nvte_comm_gemm_ctx_set_attribute);
  NVTE_CHECK(ctx != nullptr, "Invalid NVTECommGemmCtx (got NULL)");
  NVTE_CHECK(attr >= 0 && attr < kNVTECommGemmAttrNumAttributes,
             "Invalid NVTECommGemmAttribute (got ", static_cast<int>(attr), ")");
  NVTE_CHECK(buf != nullptr, "Invalid buffer (got NULL)");
  NVTE_CHECK(size_in_bytes == kAttrSizes[attr], "Wrong buffer size for comm+GEMM context ",
             "attribute (attribute ", static_cast<int>(attr), " needs ", kAttrSizes[attr],
             " bytes, but buffer has ", size_in_bytes, " bytes)");

  // Raises if the context has set up, for the setup attribute `name`.
  auto check_before_setup = [ctx](const char* name) {
    NVTE_CHECK(!ctx->used, name,
               " is read when the comm+GEMM context sets up on its first operation, so it must be "
               "set before that operation");
  };
  auto& attrs = ctx->attrs;
  auto read_bool = [buf] { return static_cast<bool>(*static_cast<const uint8_t*>(buf)); };
  auto read_int = [buf] {
    int32_t value{};
    std::memcpy(&value, buf, sizeof value);
    return static_cast<int>(value);
  };
  switch (attr) {
    case kNVTECommGemmAttrMaxN: {
      check_before_setup("kNVTECommGemmAttrMaxN");
      int64_t max_n{};
      std::memcpy(&max_n, buf, sizeof max_n);
      NVTE_CHECK(max_n > 0, "kNVTECommGemmAttrMaxN must be positive (got ", max_n, ")");
      ctx->max_n = max_n;
      break;
    }
    case kNVTECommGemmAttrNumSplits:
      attrs.num_splits = read_int();
      break;
    case kNVTECommGemmAttrNumMaxStreams: {
      check_before_setup("kNVTECommGemmAttrNumMaxStreams");
      const int num_max_streams = read_int();
      NVTE_CHECK(num_max_streams > 0, "kNVTECommGemmAttrNumMaxStreams must be positive (got ",
                 num_max_streams, ")");
      attrs.num_max_streams = num_max_streams;
      break;
    }
    case kNVTECommGemmAttrCgaSize:
      attrs.cga_size = read_int();
      break;
    case kNVTECommGemmAttrSetSmMargin:
      attrs.set_sm_margin = read_bool();
      break;
    case kNVTECommGemmAttrUseCopyEngine:
      attrs.use_ce = read_bool();
      break;
    case kNVTECommGemmAttrAggregate:
      attrs.aggregate = read_bool();
      break;
    case kNVTECommGemmAttrGemmPriority:
      check_before_setup("kNVTECommGemmAttrGemmPriority");
      attrs.gemm_priority = read_int();
      break;
    case kNVTECommGemmAttrCommPriority:
      check_before_setup("kNVTECommGemmAttrCommPriority");
      attrs.comm_priority = read_int();
      break;
    case kNVTECommGemmAttrRsOverlapFirstGemm:
      attrs.rs_overlap_first_gemm = read_bool();
      break;
    default:
      NVTE_ERROR("Unsupported NVTECommGemmAttribute (got ", static_cast<int>(attr), ")");
  }
}

void nvte_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_API_CALL(nvte_all_gather_gemm);
  check_max_n(ctx, n);
  ctx->used = true;
  ctx->gathered_input.reset();
  switch (ctx->backend) {
    case kNVTECommGemmBackendCublasMp:
      cublasmp_all_gather_gemm(ctx, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                               accumulate, comm_sm_count, main_stream, algo);
      break;
    default:
      ub_all_gather_gemm(ctx, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad, accumulate,
                         comm_sm_count, main_stream, algo);
  }
}

void nvte_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  NVTE_API_CALL(nvte_gemm_reduce_scatter);
  check_max_n(ctx, n);
  const transformer_engine::Tensor* bias_tensor = transformer_engine::convertNVTETensor(bias);
  NVTE_CHECK(!grad || bias_tensor == nullptr || bias_tensor->data.dptr == nullptr,
             "nvte_gemm_reduce_scatter does not support a bias with grad=true (a bias-gradient "
             "epilogue); pass grad=false to add the bias");
  ctx->used = true;
  ctx->gathered_input.reset();
  switch (ctx->backend) {
    case kNVTECommGemmBackendCublasMp:
      cublasmp_gemm_reduce_scatter(ctx, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                                   accumulate, comm_sm_count, main_stream, algo);
      break;
    default:
      ub_gemm_reduce_scatter(ctx, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                             accumulate, comm_sm_count, main_stream, algo);
  }
}

void nvte_gemm_all_reduce(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_API_CALL(nvte_gemm_all_reduce);
  NVTE_CHECK(ctx->backend == kNVTECommGemmBackendCublasMp,
             "nvte_gemm_all_reduce is only supported by the cuBLASMp backend");
  check_max_n(ctx, n);
  ctx->used = true;
  ctx->gathered_input.reset();
  cublasmp_gemm_all_reduce(ctx, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                           accumulate, comm_sm_count, main_stream, algo);
}

void nvte_gemm_bulk_all_gather(NVTECommGemmCtx* ctx, const NVTETensor a, const NVTETensor b,
                               NVTETensor d, const NVTETensor bias, NVTETensor pre_act_out,
                               bool transa, bool transb, bool grad, bool accumulate,
                               int comm_sm_count, const NVTETensor ag_input,
                               cudaStream_t main_stream) {
  NVTE_API_CALL(nvte_gemm_bulk_all_gather);
  check_userbuffers(ctx, "nvte_gemm_bulk_all_gather");
  check_max_n(ctx, gathered_rows(ctx, ag_input));
  ctx->used = true;
  ctx->gathered_input.reset();
  ub_bulk_all_gather(ctx, a, b, d, bias, pre_act_out, transa, transb, grad, accumulate,
                     comm_sm_count, ag_input, main_stream);
}

void nvte_gemm_bulk_reduce_scatter(NVTECommGemmCtx* ctx, const NVTETensor a, const NVTETensor b,
                                   NVTETensor d, const NVTETensor bias, NVTETensor pre_act_out,
                                   bool transa, bool transb, bool grad, bool accumulate,
                                   int comm_sm_count, const NVTETensor rs_input,
                                   NVTETensor rs_output, cudaStream_t main_stream) {
  NVTE_API_CALL(nvte_gemm_bulk_reduce_scatter);
  check_userbuffers(ctx, "nvte_gemm_bulk_reduce_scatter");
  check_max_n(ctx, static_cast<int64_t>(
                       transformer_engine::convertNVTETensorCheck(rs_input)->flat_first_dim()));
  ctx->used = true;
  ctx->gathered_input.reset();
  ub_bulk_reduce_scatter(ctx, a, b, d, bias, pre_act_out, transa, transb, grad, accumulate,
                         comm_sm_count, rs_input, rs_output, main_stream);
}

void nvte_gemm_external_all_gather(NVTECommGemmCtx* ctx, NVTECommGemmCtx* gemm_ctx,
                                   const NVTETensor ag_input, cudaStream_t main_stream) {
  NVTE_API_CALL(nvte_gemm_external_all_gather);
  check_userbuffers(ctx, "nvte_gemm_external_all_gather");
  check_max_n(ctx, gathered_rows(ctx, ag_input));
  ctx->used = true;
  ctx->gathered_input.reset();
  ub_external_all_gather(ctx, gemm_ctx, ag_input, main_stream);
}

int64_t nvte_comm_gemm_numroc(NVTECommGemmCtx* ctx, int64_t global_size) {
  NVTE_API_CALL(nvte_comm_gemm_numroc);
  // Non-cyclic layout (one block per rank) to maximize opportunity for comm overlap.
  const int64_t block_size = (global_size + ctx->nranks - 1) / ctx->nranks;
  if (block_size == 0) return 0;
  const int64_t num_blocks = global_size / block_size;
  int64_t local_size = (num_blocks / ctx->nranks) * block_size;
  const int64_t num_extra_blocks = num_blocks % ctx->nranks;
  if (ctx->rank < num_extra_blocks) {
    local_size += block_size;
  } else if (ctx->rank == num_extra_blocks) {
    local_size += global_size % block_size;
  }
  return local_size;
}

void* nvte_comm_gemm_workspace(NVTECommGemmCtx* ctx, size_t* size) {
  NVTE_API_CALL(nvte_comm_gemm_workspace);
  if (ctx->backend == kNVTECommGemmBackendUserbuffers) return ub_workspace(ctx, size);
  return cublasmp_workspace(ctx, size);
}

void nvte_comm_gemm_gathered_input(NVTECommGemmCtx* ctx, NVTETensor out) {
  NVTE_API_CALL(nvte_comm_gemm_gathered_input);
  NVTE_CHECK(ctx != nullptr, "Invalid NVTECommGemmCtx (got NULL)");
  NVTE_CHECK(ctx->gathered_input.has_value(),
             "nvte_comm_gemm_gathered_input needs an all-gather as the last operation on the "
             "comm+GEMM context");
  const CommGemmGatheredInput& gathered = *ctx->gathered_input;
  NVTE_CHECK(gathered.unsupported.empty(), gathered.unsupported);
  transformer_engine::Tensor& tensor = *transformer_engine::convertNVTETensorCheck(out);
  tensor.clear();
  tensor.scaling_mode = gathered.scaling_mode;
  if (gathered.columnwise) {
    tensor.columnwise_data = gathered.data;
    tensor.columnwise_scale_inv = gathered.scale_inv;
  } else {
    tensor.data = gathered.data;
    tensor.scale_inv = gathered.scale_inv;
  }
  tensor.with_gemm_swizzled_scales = gathered.with_gemm_swizzled_scales;
}
