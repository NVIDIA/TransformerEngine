/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "./userbuffers_backend.h"

#include <cuda_runtime.h>
#include <nccl.h>
#include <transformer_engine/gemm.h>

#include <algorithm>
#include <exception>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "../common.h"
#include "../gemm/config.h"
#include "../util/cuda_runtime.h"
#include "../util/logging.h"
#include "../util/system.h"
#include "./userbuffers/userbuffers.h"

using transformer_engine::DType;
using transformer_engine::Tensor;
using transformer_engine::TensorWrapper;

namespace {

// How a call uses the registered buffer, which is sized for the largest n so far, or for max_n.
// Ring exchange splits a prefix of it into chunks of [n / nranks, cols]: one per rank for
// all-gather, and 2 * nranks - 1 for reduce-scatter, whose last nranks chunks hold the partial
// outputs to reduce. The other methods use an [n, cols] prefix.
enum class UbBufferLayout { kRingAllGather, kRingReduceScatter, kCollective };

}  // namespace

struct UbState {
  communicator* ub_comm = nullptr;
  // Streams, created by ub_ensure_buffer on the first operation.
  std::vector<cudaStream_t> compute_streams;  // GEMM priority
  std::vector<cudaStream_t> send_streams;     // Communication priority, one per compute stream
  cudaStream_t recv_stream = nullptr;         // Communication priority
  cudaStream_t comm_stream = nullptr;         // Communication priority
  cudaEvent_t start_compute = nullptr;
  cudaEvent_t stop_compute = nullptr;
  cudaEvent_t start_comm = nullptr;
  cudaEvent_t stop_comm = nullptr;
  cudaEvent_t stop_send = nullptr;
  cudaEvent_t stop_recv = nullptr;
  // Recorded when a communication kernel launches; null when not needed (see ub_create).
  cudaEvent_t comm_launch_event = nullptr;
  // Registered buffer, set up by ub_ensure_buffer.
  void* buffer = nullptr;
  size_t buffer_bytes = 0;
  int buffer_handle = -1;
  UbBufferLayout buffer_layout{};
  DType buffer_dtype{};
  // Scale-inverses gathered by MXFP8 all-gathers, set up by ub_ensure_buffer.
  void* scale_inv_buffer = nullptr;
  size_t scale_inv_buffer_bytes = 0;
  // Scale buffers that a larger one replaced, which CUDA graphs captured before may still use.
  std::vector<void*> replaced_scale_inv_buffers;
  // cuBLAS workspace of the chunked GEMMs, one slice per compute stream.
  void* gemm_workspace = nullptr;
  size_t gemm_workspace_slice_bytes = 0;
  // Whether the last operation issued on the context was an all-gather GEMM, whose send and receive
  // streams an external all-gather may run on.
  bool last_op_all_gather_gemm = false;

  ~UbState() {
    // Errors cannot be thrown from a destructor.
    for (cudaEvent_t event : {start_compute, stop_compute, start_comm, stop_comm, stop_send,
                              stop_recv, comm_launch_event}) {
      if (event != nullptr) cudaEventDestroy(event);
    }
    for (cudaStream_t stream : compute_streams) cudaStreamDestroy(stream);
    for (cudaStream_t stream : send_streams) cudaStreamDestroy(stream);
    if (recv_stream != nullptr) cudaStreamDestroy(recv_stream);
    if (comm_stream != nullptr) cudaStreamDestroy(comm_stream);
    if (gemm_workspace != nullptr) cudaFree(gemm_workspace);
    if (scale_inv_buffer != nullptr) cudaFree(scale_inv_buffer);
    for (void* buffer : replaced_scale_inv_buffers) cudaFree(buffer);
    // Destroying the communicator frees the registered buffers.
    if (ub_comm != nullptr) {
      try {
        destroy_communicator(ub_comm);
      } catch (const std::exception& e) {
        NVTE_WARN("Error destroying the Userbuffers communicator, cleanup may be incomplete:\n",
                  e.what());
      }
    }
  }
};

void CommGemmStateDeleter::operator()(UbState* state) const { delete state; }

namespace {

// Number of compute and send streams when kNVTECommGemmAttrNumMaxStreams is unset.
constexpr int kDefaultNumMaxStreams = 3;

// Number of compute and send streams of `ctx`.
int num_max_streams(const NVTECommGemmCtx* ctx) {
  const int num_max_streams = ctx->attrs.num_max_streams.value_or(kDefaultNumMaxStreams);
  NVTE_CHECK(num_max_streams > 0, "kNVTECommGemmAttrNumMaxStreams must be positive (got ",
             num_max_streams, ")");
  return num_max_streams;
}

// Runs `collective(buffer, stream)` with a device staging buffer of `bytes` bytes on a private
// stream, and waits for it to finish.
template <typename Collective>
void run_bootstrap_collective(size_t bytes, Collective&& collective) {
  cudaStream_t stream{};
  NVTE_CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> stream_guard(
      stream, &cudaStreamDestroy);
  // Stream-ordered allocation, since cudaFree would synchronize the device.
  void* buffer{};
  NVTE_CHECK_CUDA(cudaMallocAsync(&buffer, bytes, stream));
  auto free_buffer = [stream](void* ptr) { cudaFreeAsync(ptr, stream); };
  std::unique_ptr<void, decltype(free_buffer)> buffer_guard(buffer, free_buffer);
  collective(static_cast<char*>(buffer), stream);
  NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
}

// Userbuffers' bootstrap collectives on an NCCL communicator. Userbuffers exchanges host arrays,
// which NCCL cannot access, so they are staged through device memory.
ExtAllgatherOp nccl_allgather(ncclComm_t comm, int nranks, int rank) {
  return [comm, nranks, rank](void* global_data, size_t global_bytes, void* local_data,
                              size_t local_bytes, ExtComm) {
    NVTE_CHECK(global_bytes == local_bytes * nranks, "Userbuffers all-gather expects ",
               local_bytes * nranks, " output bytes, got ", global_bytes);
    run_bootstrap_collective(global_bytes, [&](char* buffer, cudaStream_t stream) {
      char* local_chunk = buffer + rank * local_bytes;
      NVTE_CHECK_CUDA(
          cudaMemcpyAsync(local_chunk, local_data, local_bytes, cudaMemcpyHostToDevice, stream));
      NVTE_CHECK_NCCL(ncclAllGather(local_chunk, buffer, local_bytes, ncclChar, comm, stream));
      NVTE_CHECK_CUDA(
          cudaMemcpyAsync(global_data, buffer, global_bytes, cudaMemcpyDeviceToHost, stream));
    });
  };
}

ExtBarrierOp nccl_barrier(ncclComm_t comm) {
  return [comm](ExtComm) {
    run_bootstrap_collective(sizeof(int), [comm](char* buffer, cudaStream_t stream) {
      NVTE_CHECK_NCCL(ncclAllReduce(buffer, buffer, 1, ncclInt, ncclSum, comm, stream));
    });
  };
}

cudaStream_t create_stream(int priority) {
  cudaStream_t stream{};
  NVTE_CHECK_CUDA(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, priority));
  return stream;
}

// Creates the compute and communication streams of `ctx`. They are stored once all exist, so that
// a failure leaves the context without streams rather than with some.
void create_streams(NVTECommGemmCtx* ctx) {
  const CommGemmAttributes& attrs = ctx->attrs;
  int gemm_priority = attrs.gemm_priority.value_or(0);
  int comm_priority = attrs.comm_priority.value_or(0);
  if (gemm_priority == 0 && comm_priority == 0) {
    // GEMMs get the device's lowest stream priority and communication its highest.
    transformer_engine::cuda::stream_priority_range(&gemm_priority, &comm_priority);
  }
  std::vector<cudaStream_t> compute_streams;
  std::vector<cudaStream_t> send_streams;
  for (int i = 0; i < num_max_streams(ctx); ++i) {
    compute_streams.push_back(create_stream(gemm_priority));
    send_streams.push_back(create_stream(comm_priority));
  }
  cudaStream_t recv_stream = create_stream(comm_priority);
  cudaStream_t comm_stream = create_stream(comm_priority);
  UbState& ub = *ctx->ub;
  ub.compute_streams = std::move(compute_streams);
  ub.send_streams = std::move(send_streams);
  ub.recv_stream = recv_stream;
  ub.comm_stream = comm_stream;
}

// Communication SMs of the last pipelined reduce-scatter chunk, which no GEMM overlaps.
constexpr int kLastChunkCommSms = 32;

enum class UbMethod { kRingExchange, kPipelined, kBulk };

UbMethod ub_method(UbOp op, NVTECommGemmAlgoType algo) {
  if (op == UbOp::kBulkAllGather || op == UbOp::kBulkReduceScatter) return UbMethod::kBulk;
  switch (algo) {
    case kNVTECommGemmAlgoDefault:
      return op == UbOp::kAllGather ? UbMethod::kRingExchange : UbMethod::kPipelined;
    case kNVTECommGemmAlgoSplitP2P:
      return UbMethod::kRingExchange;
    case kNVTECommGemmAlgoSplitMulticast:
      NVTE_CHECK(op == UbOp::kReduceScatter,
                 "Userbuffers has no all-gather for kNVTECommGemmAlgoSplitMulticast; use "
                 "kNVTECommGemmAlgoDefault or kNVTECommGemmAlgoSplitP2P");
      return UbMethod::kPipelined;
    default:
      NVTE_ERROR("Userbuffers does not support NVTECommGemmAlgoType ", static_cast<int>(algo),
                 "; use kNVTECommGemmAlgoDefault, kNVTECommGemmAlgoSplitP2P or "
                 "kNVTECommGemmAlgoSplitMulticast");
  }
}

// Settings of one call: the context's attributes, with defaults that depend on the method.
struct UbCallConfig {
  int num_splits;
  int num_streams;  // Compute streams the call uses
  int math_sms;
  bool aggregate;
  bool rs_overlap_first_gemm;
};

// Resolves the settings of a call and sets the kernel settings of the Userbuffers communicator.
// A positive `comm_sm_count` overrides the method's number of communication SMs.
UbCallConfig ub_call_config(NVTECommGemmCtx* ctx, UbMethod method, int comm_sm_count) {
  const CommGemmAttributes& attrs = ctx->attrs;
  UbState& ub = *ctx->ub;
  const bool ring = method == UbMethod::kRingExchange;
  const int num_comm_sm = comm_sm_count > 0 ? comm_sm_count : (ring ? 1 : 16);
  const bool set_sm_margin = attrs.set_sm_margin.value_or(!ring);
  ub.ub_comm->use_ce = attrs.use_ce.value_or(ring);
  ub.ub_comm->sms = num_comm_sm;
  ub.ub_comm->cga_size = attrs.cga_size.value_or(ring ? 1 : 2);

  UbCallConfig call{};
  // Ring exchange runs one GEMM chunk per rank.
  call.num_splits = ring ? static_cast<int>(ctx->nranks) : attrs.num_splits.value_or(3);
  NVTE_CHECK(call.num_splits > 0, "kNVTECommGemmAttrNumSplits must be positive (got ",
             call.num_splits, ")");
  call.num_streams = std::min(num_max_streams(ctx), call.num_splits);
  const int sm_count = transformer_engine::cuda::sm_count();
  call.math_sms = (set_sm_margin ? sm_count - num_comm_sm : sm_count) -
                  transformer_engine::getenv<int>("NVTE_EXT_MARGIN_SM", 0);
  call.aggregate = attrs.aggregate.value_or(false);
  call.rs_overlap_first_gemm = attrs.rs_overlap_first_gemm.value_or(false);
  return call;
}

void check_dims(const char* name, const NVTETensor tensor, size_t rows, size_t cols) {
  const auto [tensor_rows, tensor_cols] =
      transformer_engine::convertNVTETensorCheck(tensor)->flat_2d_dims();
  NVTE_CHECK(tensor_rows == rows && tensor_cols == cols, "Expected ", name, " of shape (", rows,
             ", ", cols, "), got (", tensor_rows, ", ", tensor_cols, ")");
}

bool has_data(const NVTETensor tensor) {
  const Tensor* t = transformer_engine::convertNVTETensor(tensor);
  return t != nullptr && t->data.dptr != nullptr;
}

// GEMM with an optional bias and GELU epilogue, accumulating into d if requested. In the backward
// pass (grad=true), bias receives the bias gradient and pre_gelu_out provides the GELU input.
void launch_gemm(const NVTETensor a, const NVTETensor b, NVTETensor d, NVTETensor bias,
                 NVTETensor pre_gelu_out, bool transa, bool transb, bool grad, NVTETensor workspace,
                 bool accumulate, int sm_count, cudaStream_t stream) {
  using transformer_engine::convertNVTETensorCheck;
  using transformer_engine::is_nvfp_scaling;
  NVTE_CHECK(!is_nvfp_scaling(convertNVTETensorCheck(a)->scaling_mode) &&
                 !is_nvfp_scaling(convertNVTETensorCheck(b)->scaling_mode),
             "Comm+GEMM overlap does not support NVFP4 data.");
  const bool with_gelu = has_data(pre_gelu_out);
  transformer_engine::MatmulConfig config;
  if (grad) {
    config.dbias_tensor = bias;
    config.with_dgelu_epilogue = with_gelu;
  } else {
    config.bias_tensor = bias;
    config.with_gelu_epilogue = with_gelu;
  }
  config.epilogue_aux_tensor = pre_gelu_out;
  config.sm_count = sm_count;
  const float alpha = 1.0f;
  const float beta = accumulate ? 1.0f : 0.0f;
  nvte_cublas_gemm(transa, transb, &alpha, a, b, &beta, accumulate ? d : nullptr, d, workspace,
                   &config, stream);
}

// A view of `chunk_shape` elements of `source`, starting `chunk_offset` elements into its data,
// with the matching scale-inverses for MXFP8.
TensorWrapper tensor_chunk(const NVTETensor source, size_t chunk_offset,
                           const std::vector<size_t>& chunk_shape) {
  const Tensor& tensor = *transformer_engine::convertNVTETensorCheck(source);
  const NVTEScalingMode scaling_mode = tensor.scaling_mode;
  NVTE_CHECK(scaling_mode == NVTE_DELAYED_TENSOR_SCALING || scaling_mode == NVTE_MXFP8_1D_SCALING,
             "Unsupported tensor format (", transformer_engine::to_string(scaling_mode), ").");
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  NVTE_CHECK(!mxfp8 || tensor.with_gemm_swizzled_scales,
             "Expected MXFP8 tensor to have scales in GEMM swizzled format.");

  const auto [height, width] = tensor.flat_2d_dims();
  size_t chunk_height = 1;
  for (size_t i = 0; i + 1 < chunk_shape.size(); ++i) chunk_height *= chunk_shape[i];
  const size_t chunk_width = chunk_shape.back();
  NVTE_CHECK(chunk_height > 0 && chunk_width > 0 && chunk_height <= height && chunk_width <= width,
             "Invalid tensor chunk (tensor dims=(", height, ", ", width, "), chunk dims=(",
             chunk_height, ", ", chunk_width, "))");
  // MXFP8 scale-inverses are padded to dims that are divisible by 128, which chunks don't handle.
  NVTE_CHECK(!mxfp8 || (height % 128 == 0 && width % 128 == 0 && chunk_height % 128 == 0 &&
                        chunk_width % 128 == 0),
             "Userbuffers requires MXFP8 tensor and chunk dims that are divisible by 128 (tensor "
             "dims=(",
             height, ", ", width, "), chunk dims=(", chunk_height, ", ", chunk_width, "))");

  TensorWrapper chunk(scaling_mode);
  chunk.set_with_gemm_swizzled_scales(tensor.with_gemm_swizzled_scales);
  for (int id = kNVTERowwiseData; id <= kNVTEColumnwiseAmax; ++id) {
    const auto param_type = static_cast<NVTETensorParam>(id);
    NVTEBasicTensor param{};
    nvte_get_tensor_param(source, param_type, &param, sizeof(param), nullptr);
    if (param.data_ptr == nullptr) continue;
    char* dptr = static_cast<char*>(param.data_ptr);
    const auto dtype = static_cast<DType>(param.dtype);
    if (param_type == kNVTERowwiseData || param_type == kNVTEColumnwiseData) {
      dptr += transformer_engine::get_buffer_size_bytes(chunk_offset, dtype);
      std::vector<size_t> shape = chunk_shape;
      if (param_type == kNVTEColumnwiseData && !mxfp8) {
        // Column-wise data of tensor-scaled FP8 is transposed.
        std::rotate(shape.rbegin(), shape.rbegin() + 1, shape.rend());
      }
      chunk.set_parameter(param_type, dptr, dtype, shape);
    } else if (mxfp8 &&
               (param_type == kNVTERowwiseScaleInv || param_type == kNVTEColumnwiseScaleInv)) {
      dptr += transformer_engine::get_buffer_size_bytes(chunk_offset / 32, dtype);
      const std::vector<size_t> shape = param_type == kNVTERowwiseScaleInv
                                            ? std::vector<size_t>{chunk_height, chunk_width / 32}
                                            : std::vector<size_t>{chunk_height / 32, chunk_width};
      chunk.set_parameter(param_type, dptr, dtype, shape);
    } else {
      chunk.set_parameter(param_type, dptr, dtype, param.shape);
    }
  }
  return chunk;
}

// Slice `stream_id` of the GEMM workspace.
TensorWrapper gemm_workspace(const UbState& ub, int stream_id) {
  return TensorWrapper(
      static_cast<char*>(ub.gemm_workspace) + stream_id * ub.gemm_workspace_slice_bytes,
      std::vector<size_t>{ub.gemm_workspace_slice_bytes}, DType::kByte);
}

// Makes `streams` wait for the work issued so far on `main_stream`.
void fork_streams(const UbState& ub, cudaStream_t main_stream,
                  const std::vector<cudaStream_t>& streams) {
  NVTE_CHECK_CUDA(cudaEventRecord(ub.start_compute, main_stream));
  for (cudaStream_t stream : streams) {
    NVTE_CHECK_CUDA(cudaStreamWaitEvent(stream, ub.start_compute, 0));
  }
}

// Makes `main_stream` wait for the work issued so far on `streams`.
void join_streams(const UbState& ub, cudaStream_t main_stream,
                  const std::vector<cudaStream_t>& streams) {
  for (cudaStream_t stream : streams) {
    NVTE_CHECK_CUDA(cudaEventRecord(ub.stop_compute, stream));
    NVTE_CHECK_CUDA(cudaStreamWaitEvent(main_stream, ub.stop_compute, 0));
  }
}

// Raises unless the peer-to-peer transfers of `function` can move chunks of `chunk_bytes` bytes, to
// and from offsets that are multiples of it. Without the copy engine, Userbuffers moves 16-byte
// vectors, so it would drop the rest of a chunk and misalign the next.
void check_p2p_bytes(const char* function, size_t chunk_bytes, bool use_ce) {
  NVTE_CHECK(use_ce || chunk_bytes % 16 == 0, function, " moves chunks of ", chunk_bytes,
             " bytes, which peer-to-peer transfers without the copy engine require to be a "
             "multiple of 16; set kNVTECommGemmAttrUseCopyEngine to true");
}

// Raises unless the in-place collective kernels of Userbuffers, which `function` runs, can gather
// or scatter chunks of `chunk_bytes` bytes between `nranks` ranks. They exist for some rank counts
// only, move 16-byte vectors, count 2-byte elements in an int, and skip fewer than 64 elements.
void check_collective(const char* function, int nranks, size_t chunk_bytes) {
  NVTE_CHECK(nranks == 2 || nranks == 4 || nranks == 8 || nranks == 16 || nranks == 32, function,
             " requires 2, 4, 8, 16 or 32 ranks (got ", nranks, ")");
  const size_t elements = nranks * chunk_bytes / 2;
  NVTE_CHECK(chunk_bytes % 16 == 0 && elements >= 64 &&
                 elements <= static_cast<size_t>(std::numeric_limits<int>::max()),
             function,
             " requires a multiple of 16 bytes per rank, and 128 bytes to 4 GiB in all (got ",
             chunk_bytes, " bytes per rank)");
}

// Bytes of the padded MXFP8 scale-inverses of a [rows, cols] operand: one E8M0 per 32 elements of
// a row. Column-wise ones, one per 32 elements of a column, take as many bytes once padded.
size_t mxfp8_scale_inv_bytes(size_t rows, size_t cols) {
  using transformer_engine::DIVUP;
  using transformer_engine::DIVUP_TO_MULTIPLE;
  return DIVUP_TO_MULTIPLE(rows, transformer_engine::scale_tensor_alignment_Y_rowwise) *
         DIVUP_TO_MULTIPLE(DIVUP(cols, size_t{32}),
                           transformer_engine::scale_tensor_alignment_X_rowwise);
}

// The local shard that an all-gather of an operand gathers along its first dimension.
struct UbGatherShard {
  NVTEScalingMode scaling_mode;
  bool columnwise;  // Whether it is the column-wise data and scale-inverses of an MXFP8 operand
  transformer_engine::SimpleTensor data;
  transformer_engine::SimpleTensor scale_inv;  // MXFP8 only
  bool with_gemm_swizzled_scales;
  size_t rows;
  size_t cols;
};

// The shard of `ag_input` that `function` gathers: the row-wise data of a tensor-scaled operand, or
// the one usage of an MXFP8 operand. With rows divisible by 128, MXFP8 scale-inverses have no
// padding along the rows, so those of every rank, in rank order, are those of the gathered operand
// if they are compact. That also holds for GEMM-swizzled row-wise ones, whose 128-row tiles are
// contiguous, but not for GEMM-swizzled column-wise ones, whose tiles span 128 columns.
UbGatherShard gather_shard(const char* function, const NVTETensor ag_input) {
  const Tensor& tensor = *transformer_engine::convertNVTETensorCheck(ag_input);
  const bool mxfp8 = tensor.scaling_mode == NVTE_MXFP8_1D_SCALING;
  NVTE_CHECK(tensor.scaling_mode == NVTE_DELAYED_TENSOR_SCALING || mxfp8, function,
             " requires a tensor-scaled or MXFP8 ag_input (got ",
             transformer_engine::to_string(tensor.scaling_mode), ")");
  if (mxfp8) {
    NVTE_CHECK(tensor.has_data() != tensor.has_columnwise_data(), function,
               " gathers one usage of an MXFP8 ag_input; pass one with only row-wise or only "
               "column-wise data");
  } else {
    NVTE_CHECK(tensor.has_data(), function,
               " requires the row-wise data of a tensor-scaled ag_input");
  }
  UbGatherShard shard{};
  shard.scaling_mode = tensor.scaling_mode;
  shard.columnwise = !tensor.has_data();
  shard.data = shard.columnwise ? tensor.columnwise_data : tensor.data;
  const auto [rows, cols] = tensor.flat_2d_dims();
  shard.rows = rows;
  shard.cols = cols;
  if (mxfp8) {
    shard.scale_inv = shard.columnwise ? tensor.columnwise_scale_inv : tensor.scale_inv;
    shard.with_gemm_swizzled_scales = tensor.with_gemm_swizzled_scales;
    NVTE_CHECK(rows % 128 == 0, function, " requires the rows of an MXFP8 ag_input (", rows,
               ") divisible by 128");
    NVTE_CHECK(shard.scale_inv.dptr != nullptr, function,
               " requires the scale-inverses of an MXFP8 ag_input");
    const size_t scale_inv_bytes = mxfp8_scale_inv_bytes(rows, cols);
    NVTE_CHECK(shard.scale_inv.numel() == scale_inv_bytes, function, " expects ", scale_inv_bytes,
               " padded scale-inverses for the local MXFP8 ag_input, got ",
               shard.scale_inv.numel());
    NVTE_CHECK(!shard.columnwise || !shard.with_gemm_swizzled_scales, function,
               " requires compact column-wise scale-inverses of an MXFP8 ag_input; pass them "
               "before GEMM swizzling");
  }
  return shard;
}

// Gathers the scale-inverses of an MXFP8 `shard` of every rank, in rank order, into the scale
// buffer of `ctx`.
void gather_scale_inv(NVTECommGemmCtx* ctx, const UbGatherShard& shard, cudaStream_t stream) {
  if (shard.scaling_mode != NVTE_MXFP8_1D_SCALING) return;
  NVTE_CHECK_NCCL(ncclAllGather(shard.scale_inv.dptr, ctx->ub->scale_inv_buffer,
                                shard.scale_inv.numel(), ncclUint8, ctx->comm, stream));
}

// The operand that `shard` of every rank forms, gathered in rank order into the buffers of `ctx`.
CommGemmGatheredInput gathered_shards(const NVTECommGemmCtx* ctx, const UbGatherShard& shard) {
  const UbState& ub = *ctx->ub;
  const size_t nranks = ctx->nranks;
  CommGemmGatheredInput gathered;
  gathered.scaling_mode = shard.scaling_mode;
  gathered.columnwise = shard.columnwise;
  gathered.data = transformer_engine::SimpleTensor(ub.buffer, {nranks * shard.rows, shard.cols},
                                                   shard.data.dtype);
  if (shard.scaling_mode == NVTE_MXFP8_1D_SCALING) {
    const size_t scale_inv_cols = shard.scale_inv.shape.back();
    gathered.scale_inv = transformer_engine::SimpleTensor(
        ub.scale_inv_buffer, {nranks * shard.scale_inv.numel() / scale_inv_cols, scale_inv_cols},
        DType::kFloat8E8M0);
    gathered.with_gemm_swizzled_scales = shard.with_gemm_swizzled_scales;
  }
  return gathered;
}

}  // namespace

std::unique_ptr<UbState, CommGemmStateDeleter> ub_create(NVTECommGemmCtx* ctx) {
  std::unique_ptr<UbState, CommGemmStateDeleter> state(new UbState);

  // One node holding exactly the ranks of ctx->comm. The communicator is stored only once complete,
  // since a partially created one cannot be destroyed.
  const int nranks = static_cast<int>(ctx->nranks);
  const int rank = static_cast<int>(ctx->rank);
  communicator* ub_comm = nullptr;
  create_communicator_grouped2(&ub_comm, rank, nranks, rank, nranks, /*mynode=*/0, /*numnodes=*/1,
                               nccl_allgather(ctx->comm, nranks, rank), nccl_barrier(ctx->comm),
                               /*pipegpus=*/1, /*pipenodes=*/1, /*tensorgpus=*/nranks,
                               /*tensornodes=*/1);
  state->ub_comm = ub_comm;
  // Userbuffers' setup ends with a buffer registration, in which each rank opens its peers'
  // buffers. Wait until every rank has, so that none can destroy its context and free its buffers
  // before a peer opens them.
  ub_comm->_barrier(ub_comm->comm_world);

  for (cudaEvent_t* event : {&state->start_compute, &state->stop_compute, &state->start_comm,
                             &state->stop_comm, &state->stop_send, &state->stop_recv}) {
    NVTE_CHECK_CUDA(cudaEventCreate(event));
  }
  // On Hopper, a GEMM's persistent CTAs can occupy the SMs a concurrent communication kernel needs.
  // With more than one device connection, the GEMM waits for the communication kernel's launch.
  if (transformer_engine::cuda::cudart_version() >= 12030 &&
      transformer_engine::cuda::sm_arch() / 10 == 9 &&
      transformer_engine::getenv<int>("CUDA_DEVICE_MAX_CONNECTIONS", 8) > 1) {
    NVTE_CHECK_CUDA(cudaEventCreateWithFlags(&state->comm_launch_event, cudaEventDisableTiming));
  }
  return state;
}

void ub_ensure_buffer(NVTECommGemmCtx* ctx, UbOp op, NVTECommGemmAlgoType algo, size_t rows,
                      size_t cols, DType dtype, NVTEScalingMode scaling_mode, cudaStream_t stream) {
  UbState& ub = *ctx->ub;
  const size_t nranks = ctx->nranks;
  UbBufferLayout layout = UbBufferLayout::kCollective;
  size_t buffer_rows = rows;
  if (ub_method(op, algo) == UbMethod::kRingExchange) {
    const bool all_gather = op == UbOp::kAllGather;
    layout = all_gather ? UbBufferLayout::kRingAllGather : UbBufferLayout::kRingReduceScatter;
    buffer_rows = (all_gather ? nranks : 2 * nranks - 1) * transformer_engine::DIVUP(rows, nranks);
  }
  const size_t bytes = transformer_engine::get_buffer_size_bytes(buffer_rows, cols, dtype);
  // An MXFP8 all-gather gathers the padded scale-inverses of the [rows / nranks, cols] chunk of
  // every rank.
  const size_t scale_inv_bytes =
      scaling_mode == NVTE_MXFP8_1D_SCALING
          ? nranks * mxfp8_scale_inv_bytes(transformer_engine::DIVUP(rows, nranks), cols)
          : 0;
  NVTE_CHECK(ub.buffer == nullptr || (ub.buffer_layout == layout && ub.buffer_dtype == dtype),
             "A Userbuffers comm+GEMM context cannot change its buffer layout (all-gather or "
             "reduce-scatter, ring-exchange or not) or dtype; use a separate context for each");
  if (ub.buffer_bytes >= bytes && ub.scale_inv_buffer_bytes >= scale_inv_bytes &&
      ub.gemm_workspace != nullptr) {
    return;
  }

  // Allocation and buffer registration are illegal under capture.
  transformer_engine::check_not_capturing(stream);
  if (ub.compute_streams.empty()) create_streams(ctx);
  if (ub.gemm_workspace == nullptr) {
    // Per-stream size of the frontends' cuBLAS GEMM workspaces.
    ub.gemm_workspace_slice_bytes =
        transformer_engine::cuda::sm_arch() >= 90 ? (32 << 20) + 1024 : 4 << 20;
    NVTE_CHECK_CUDA(
        cudaMalloc(&ub.gemm_workspace, ub.gemm_workspace_slice_bytes * ub.compute_streams.size()));
  }
  if (ub.buffer_bytes < bytes) {
    // Userbuffers releases buffers only when its communicator is destroyed, so a replaced buffer
    // stays allocated until then.
    void* buffer = nullptr;
    const int handle = register_user_buffer_collective(&buffer, bytes, ub.ub_comm, true /*alloc*/);
    NVTE_CHECK(handle >= 0,
               "Userbuffers ran out of buffer registrations on this comm+GEMM context; set its "
               "largest n with kNVTECommGemmAttrMaxN so that its buffer is set up once");
    // With multicast, each rank binds its buffer to the multicast object, and a collective's
    // multicast stores reach only the ranks that have bound theirs.
    ub.ub_comm->_barrier(ub.ub_comm->comm_world);
    ub.buffer = buffer;
    ub.buffer_bytes = bytes;
    ub.buffer_handle = handle;
    ub.buffer_layout = layout;
    ub.buffer_dtype = dtype;
  }
  if (ub.scale_inv_buffer_bytes < scale_inv_bytes) {
    // CUDA graphs captured before may use the replaced buffer, so, like a replaced Userbuffers
    // buffer, it stays allocated until the context is destroyed.
    void* scale_inv_buffer = nullptr;
    NVTE_CHECK_CUDA(cudaMalloc(&scale_inv_buffer, scale_inv_bytes));
    if (ub.scale_inv_buffer != nullptr) {
      ub.replaced_scale_inv_buffers.push_back(ub.scale_inv_buffer);
    }
    ub.scale_inv_buffer = scale_inv_buffer;
    ub.scale_inv_buffer_bytes = scale_inv_bytes;
  }
}

void ub_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                        const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                        const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                        bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                        NVTECommGemmAlgoType algo) {
  UbState& ub = *ctx->ub;
  ub.last_op_all_gather_gemm = false;
  const UbCallConfig call = ub_call_config(ctx, ub_method(UbOp::kAllGather, algo), comm_sm_count);
  const int nranks = static_cast<int>(ctx->nranks);
  const int rank = static_cast<int>(ctx->rank);
  const Tensor& b_tensor = *transformer_engine::convertNVTETensorCheck(b);
  const bool mxfp8 = b_tensor.scaling_mode == NVTE_MXFP8_1D_SCALING;
  NVTE_CHECK(!transb, "Userbuffers all-gather GEMM requires transb=false");
  NVTE_CHECK((b_tensor.scaling_mode == NVTE_DELAYED_TENSOR_SCALING || mxfp8) &&
                 b_tensor.data.dptr != nullptr,
             "Userbuffers all-gather GEMM requires the row-wise data of a tensor-scaled or MXFP8 B "
             "(got ",
             transformer_engine::to_string(b_tensor.scaling_mode), ")");
  NVTE_CHECK(n % nranks == 0, "Userbuffers all-gather GEMM requires n (", n,
             ") divisible by the number of ranks (", nranks, ")");
  NVTE_CHECK(!call.aggregate || nranks % 2 == 0,
             "kNVTECommGemmAttrAggregate requires an even number of ranks (got ", nranks, ")");
  const size_t n_chunk = n / nranks;
  const size_t m_local = nvte_comm_gemm_numroc(ctx, m);
  check_dims("local A", a, transa ? m_local : k, transa ? k : m_local);
  check_dims("local B", b, n_chunk, k);
  check_dims("D", d, n, m_local);
  // MXFP8 B has one E8M0 scale-inverse per 32 elements of a row. With n / nranks and k divisible by
  // 128 they are unpadded, and GEMM-swizzled scales store their 128-row tiles one after another, so
  // those of every rank, in rank order, are those of the gathered B.
  const size_t scale_inv_chunk_bytes = n_chunk * k / 32;
  if (mxfp8) {
    NVTE_CHECK(n_chunk % 128 == 0 && k % 128 == 0,
               "Userbuffers all-gather GEMM requires n / nranks (", n_chunk, ") and k (", k,
               ") divisible by 128 for an MXFP8 B");
    NVTE_CHECK(b_tensor.with_gemm_swizzled_scales,
               "Userbuffers all-gather GEMM requires an MXFP8 B with GEMM-swizzled scales");
    NVTE_CHECK(
        b_tensor.scale_inv.dptr != nullptr && b_tensor.scale_inv.numel() == scale_inv_chunk_bytes,
        "Expected ", scale_inv_chunk_bytes, " row-wise scale-inverses for the local MXFP8 B, got ",
        b_tensor.scale_inv.numel());
  }

  const size_t comm_bytes = transformer_engine::get_buffer_size_bytes(n_chunk, k, b_tensor.dtype());
  check_p2p_bytes("Userbuffers all-gather GEMM", comm_bytes, ub.ub_comm->use_ce != 0);

  const size_t rows = ctx->max_n > 0 ? ctx->max_n : n;
  ub_ensure_buffer(ctx, UbOp::kAllGather, algo, rows, k, b_tensor.dtype(), b_tensor.scaling_mode,
                   main_stream);

  // Chunk r of the buffer receives the local B of rank r, so that the buffer begins with the
  // gathered [n, k] B.
  char* buffer = static_cast<char*>(ub.buffer);
  NVTE_CHECK_CUDA(cudaMemcpyAsync(buffer + rank * comm_bytes, b_tensor.data.dptr, comm_bytes,
                                  cudaMemcpyDeviceToDevice, main_stream));
  CommGemmGatheredInput gathered;
  gathered.scaling_mode = b_tensor.scaling_mode;
  gathered.data = transformer_engine::SimpleTensor(
      ub.buffer, {static_cast<size_t>(n), static_cast<size_t>(k)}, b_tensor.dtype());
  TensorWrapper gathered_b(b_tensor.scaling_mode);
  gathered_b.set_rowwise_data(gathered.data.dptr, gathered.data.dtype, gathered.data.shape);
  if (mxfp8) {
    // The chunk GEMMs use the scale-inverses of the gathered B.
    NVTE_CHECK_NCCL(ncclAllGather(b_tensor.scale_inv.dptr, ub.scale_inv_buffer,
                                  scale_inv_chunk_bytes, ncclUint8, ctx->comm, main_stream));
    gathered.scale_inv = transformer_engine::SimpleTensor(
        ub.scale_inv_buffer, {static_cast<size_t>(n), static_cast<size_t>(k) / 32},
        DType::kFloat8E8M0);
    gathered.with_gemm_swizzled_scales = true;
    gathered_b.set_rowwise_scale_inv(gathered.scale_inv.dptr, gathered.scale_inv.dtype,
                                     gathered.scale_inv.shape);
    gathered_b.set_with_gemm_swizzled_scales(true);
  } else {
    const NVTEBasicTensor b_scale_inv = b_tensor.scale_inv;
    gathered_b.set_rowwise_scale_inv(b_scale_inv.data_ptr, static_cast<DType>(b_scale_inv.dtype),
                                     b_scale_inv.shape);
  }

  const bool do_gelu = has_data(pre_act_out);
  const int next_rank = (rank + 1) % nranks;
  const int prev_rank = (nranks + rank - 1) % nranks;
  std::vector<cudaStream_t> streams(ub.compute_streams.begin(),
                                    ub.compute_streams.begin() + call.num_streams);
  streams.push_back(ub.send_streams[0]);
  streams.push_back(ub.recv_stream);
  fork_streams(ub, main_stream, streams);

  // GEMM of the `num_chunks` chunks of B starting at chunk `chunk_id`, on compute stream `step`.
  auto gemm = [&](int step, int chunk_id, size_t num_chunks) {
    const int stream_id = step % call.num_streams;
    auto input_b_chunk = tensor_chunk(gathered_b.data(), chunk_id * n_chunk * k,
                                      {num_chunks * n_chunk, static_cast<size_t>(k)});
    auto output_chunk =
        tensor_chunk(d, chunk_id * n_chunk * m_local, {num_chunks * n_chunk, m_local});
    auto aux_chunk = do_gelu ? tensor_chunk(pre_act_out, chunk_id * n_chunk * m_local,
                                            {num_chunks * n_chunk, m_local})
                             : TensorWrapper();
    launch_gemm(a, input_b_chunk.data(), output_chunk.data(), bias, aux_chunk.data(), transa,
                transb, grad, gemm_workspace(ub, stream_id).data(), accumulate, call.math_sms,
                ub.compute_streams[stream_id]);
  };
  // Sends `num_chunks` chunks starting at chunk `send_chunk_id` to `send_rank`, receives as many
  // starting at chunk `recv_chunk_id` from `recv_rank`, and makes the GEMM of step `next_step`
  // wait for them.
  auto exchange = [&](int send_chunk_id, int send_rank, int recv_chunk_id, int recv_rank,
                      size_t num_chunks, int next_step) {
    const size_t send_offset = comm_bytes * send_chunk_id;
    const size_t recv_offset = comm_bytes * recv_chunk_id;
    userbuffers_send(ub.buffer_handle, send_offset, ub.buffer_handle, send_offset,
                     comm_bytes * num_chunks, ub.ub_comm, send_rank, ub.send_streams[0]);
    userbuffers_recv(ub.buffer_handle, recv_offset, ub.buffer_handle, recv_offset,
                     comm_bytes * num_chunks, ub.ub_comm, recv_rank, ub.recv_stream);
    NVTE_CHECK_CUDA(cudaEventRecord(ub.stop_recv, ub.recv_stream));
    NVTE_CHECK_CUDA(cudaStreamWaitEvent(ub.send_streams[0], ub.stop_recv, 0));
    NVTE_CHECK_CUDA(
        cudaStreamWaitEvent(ub.compute_streams[next_step % call.num_streams], ub.stop_recv, 0));
  };

  if (call.aggregate) {
    // Pairs of ranks exchange their chunks, then each step of the ring moves two chunks.
    const int pair_peer = rank % 2 == 0 ? next_rank : prev_rank;
    const int pair_chunk_id = rank % 2 == 0 ? rank + 1 : rank - 1;
    exchange(rank, pair_peer, pair_chunk_id, pair_peer, 1, 0);
    const int pair_start = rank - rank % 2;
    const int num_steps = nranks / 2;
    for (int i = 0; i < num_steps; i++) {
      const int send_chunk_id = (nranks + pair_start - i * 2) % nranks;
      const int recv_chunk_id = (nranks + pair_start - i * 2 - 2) % nranks;
      gemm(i, send_chunk_id, 2);
      if (i < num_steps - 1) {
        exchange(send_chunk_id, (rank + 2) % nranks, recv_chunk_id, (nranks + rank - 2) % nranks, 2,
                 i + 1);
      }
    }
  } else {
    // At step i, the GEMM uses the chunk of rank - i while that chunk moves on to the next rank.
    for (int i = 0; i < nranks; i++) {
      const int send_chunk_id = (nranks + rank - i) % nranks;
      const int recv_chunk_id = (nranks + rank - i - 1) % nranks;
      gemm(i, send_chunk_id, 1);
      if (i < nranks - 1) {
        exchange(send_chunk_id, next_rank, recv_chunk_id, prev_rank, 1, i + 1);
      }
    }
  }

  join_streams(ub, main_stream, streams);
  ctx->gathered_input = std::move(gathered);
  ub.last_op_all_gather_gemm = true;
}

void ub_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                            const NVTETensor a, const NVTETensor b, const NVTETensor d,
                            const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                            bool transb, bool grad, bool accumulate, int comm_sm_count,
                            cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  UbState& ub = *ctx->ub;
  ub.last_op_all_gather_gemm = false;
  const UbMethod method = ub_method(UbOp::kReduceScatter, algo);
  const UbCallConfig call = ub_call_config(ctx, method, comm_sm_count);
  const int nranks = static_cast<int>(ctx->nranks);
  const int rank = static_cast<int>(ctx->rank);
  const Tensor& d_tensor = *transformer_engine::convertNVTETensorCheck(d);
  const DType d_dtype = d_tensor.dtype();
  // The reductions add BF16 partial outputs.
  NVTE_CHECK(d_dtype == DType::kBFloat16,
             "Userbuffers GEMM+reduce-scatter requires a BF16 output (got ",
             transformer_engine::to_string(d_dtype), ")");
  NVTE_CHECK(!has_data(pre_act_out), "Userbuffers GEMM+reduce-scatter cannot fuse an activation");
  NVTE_CHECK(!accumulate, "Userbuffers GEMM+reduce-scatter does not support accumulate");
  NVTE_CHECK(n % nranks == 0, "Userbuffers GEMM+reduce-scatter requires n (", n,
             ") divisible by the number of ranks (", nranks, ")");
  const size_t n_chunk = n / nranks;
  const size_t k_local = nvte_comm_gemm_numroc(ctx, k);
  check_dims("local A", a, transa ? m : k_local, transa ? k_local : m);
  check_dims("local B", b, transb ? k_local : n, transb ? n : k_local);
  check_dims("local D", d, n_chunk, m);
  if (has_data(bias)) check_dims("bias", bias, 1, m);
  const bool add_bias = has_data(bias);

  const size_t rows = ctx->max_n > 0 ? ctx->max_n : n;
  ub_ensure_buffer(ctx, UbOp::kReduceScatter, algo, rows, m, d_dtype, d_tensor.scaling_mode,
                   main_stream);
  char* buffer = static_cast<char*>(ub.buffer);
  char* rs_output = static_cast<char*>(d_tensor.data.dptr);
  const TensorWrapper no_epilogue;

  if (method == UbMethod::kRingExchange) {
    // Step i computes the partial output for rank + i + 1 into chunk i and sends chunk i - 1 to
    // its rank, which receives it into chunk nranks + i - 1. The last step computes the local
    // partial output into chunk nranks - 1, next to the received ones, and all are reduced.
    NVTE_CHECK(!transb, "Userbuffers ring-exchange GEMM+reduce-scatter requires transb=false");
    NVTE_CHECK((n_chunk * m) % 32 == 0, "Userbuffers ring-exchange GEMM+reduce-scatter requires ",
               "n / nranks * m (", n_chunk * m, ") divisible by 32");
    const size_t comm_bytes = transformer_engine::get_buffer_size_bytes(n_chunk, m, d_dtype);
    check_p2p_bytes("Userbuffers ring-exchange GEMM+reduce-scatter", comm_bytes,
                    ub.ub_comm->use_ce != 0);
    std::vector<cudaStream_t> streams(ub.compute_streams.begin(),
                                      ub.compute_streams.begin() + call.num_streams);
    streams.insert(streams.end(), ub.send_streams.begin(),
                   ub.send_streams.begin() + call.num_streams);
    streams.push_back(ub.recv_stream);
    fork_streams(ub, main_stream, streams);

    // GEMM 1 waits for a tiny delay kernel and GEMM i > 1 for GEMM i - 2, so at most two GEMMs
    // run at once.
    userbuffers_tiny_delay(ub.send_streams[0]);
    NVTE_CHECK_CUDA(cudaEventRecord(ub.start_compute, ub.send_streams[0]));
    for (int i = 0; i < nranks; i++) {
      const int stream_id = i % call.num_streams;
      const int input_b_chunk_id = (rank + i + 1) % nranks;
      auto input_b_chunk =
          tensor_chunk(b, input_b_chunk_id * n_chunk * k_local, {n_chunk, k_local});
      TensorWrapper output_chunk(buffer + i * comm_bytes,
                                 std::vector<size_t>{n_chunk, static_cast<size_t>(m)}, d_dtype);
      if (i == 1) {
        NVTE_CHECK_CUDA(cudaStreamWaitEvent(ub.compute_streams[stream_id], ub.start_compute, 0));
      } else if (i > 1) {
        NVTE_CHECK_CUDA(
            cudaEventRecord(ub.start_compute, ub.compute_streams[(i - 2) % call.num_streams]));
        NVTE_CHECK_CUDA(cudaStreamWaitEvent(ub.compute_streams[stream_id], ub.start_compute, 0));
      }
      // Chunks split the tokens, so each takes the whole bias.
      launch_gemm(a, input_b_chunk.data(), output_chunk.data(),
                  add_bias ? bias : no_epilogue.data(), no_epilogue.data(), transa, transb, grad,
                  gemm_workspace(ub, stream_id).data(), false /*accumulate*/, call.math_sms,
                  ub.compute_streams[stream_id]);

      if (i > 0) {
        const int prev_stream_id = (i - 1) % call.num_streams;
        const size_t send_offset = comm_bytes * (i - 1);
        const size_t recv_offset = comm_bytes * (i - 1 + nranks);
        const int send_rank = (rank + i) % nranks;
        const int recv_rank = (nranks + rank - i) % nranks;
        NVTE_CHECK_CUDA(cudaEventRecord(ub.start_comm, ub.compute_streams[prev_stream_id]));
        NVTE_CHECK_CUDA(cudaStreamWaitEvent(ub.send_streams[prev_stream_id], ub.start_comm, 0));
        NVTE_CHECK_CUDA(cudaStreamWaitEvent(ub.recv_stream, ub.start_comm, 0));
        userbuffers_send(ub.buffer_handle, send_offset, ub.buffer_handle, recv_offset, comm_bytes,
                         ub.ub_comm, send_rank, ub.send_streams[prev_stream_id]);
        userbuffers_recv(ub.buffer_handle, send_offset, ub.buffer_handle, recv_offset, comm_bytes,
                         ub.ub_comm, recv_rank, ub.recv_stream);
      }
    }
    join_streams(ub, main_stream, streams);
    reduce_bf16(buffer + (nranks - 1) * comm_bytes, rs_output, nranks, n_chunk * m, main_stream);
    return;
  }

  // Pipelined: the GEMM of each chunk of m columns writes [n, m_chunk] into the buffer, and a
  // reduce-scatter kernel reduces it into the columns of the local output while the next GEMM
  // runs.
  NVTE_CHECK(transa,
             "Userbuffers pipelined GEMM+reduce-scatter (kNVTECommGemmAlgoDefault, "
             "kNVTECommGemmAlgoSplitMulticast) requires transa=true; use "
             "kNVTECommGemmAlgoSplitP2P");
  NVTE_CHECK(nranks == 2 || nranks == 4 || nranks == 8 || nranks == 16 || nranks == 32,
             "Userbuffers pipelined GEMM+reduce-scatter (kNVTECommGemmAlgoDefault, "
             "kNVTECommGemmAlgoSplitMulticast) requires 2, 4, 8, 16 or 32 ranks (got ",
             nranks, "); use kNVTECommGemmAlgoSplitP2P");
  NVTE_CHECK(m % call.num_splits == 0, "Userbuffers pipelined GEMM+reduce-scatter requires m (", m,
             ") divisible by kNVTECommGemmAttrNumSplits (", call.num_splits, ")");
  const size_t m_chunk = m / call.num_splits;
  // The reduce-scatter kernel moves 16-byte vectors along the rows and skips fewer than 64
  // elements.
  NVTE_CHECK(m_chunk % 8 == 0 && n * m_chunk >= 64,
             "Userbuffers pipelined GEMM+reduce-scatter requires m / kNVTECommGemmAttrNumSplits (",
             m_chunk, ") divisible by 8 and n * m / kNVTECommGemmAttrNumSplits (", n * m_chunk,
             ") of at least 64; use fewer splits or kNVTECommGemmAlgoSplitP2P");
  const size_t output_chunk_bytes = transformer_engine::get_buffer_size_bytes(n, m_chunk, d_dtype);
  std::vector<cudaStream_t> streams(ub.compute_streams.begin(),
                                    ub.compute_streams.begin() + call.num_streams);
  streams.push_back(ub.comm_stream);
  fork_streams(ub, main_stream, streams);

  auto gemm = [&](int i) {
    const int stream_id = i % call.num_streams;
    auto input_a_chunk = tensor_chunk(a, i * m_chunk * k_local, {m_chunk, k_local});
    TensorWrapper output_chunk(buffer + i * output_chunk_bytes,
                               std::vector<size_t>{static_cast<size_t>(n), m_chunk}, d_dtype);
    // Chunks split the features, so each takes its slice of the bias.
    auto bias_chunk = add_bias ? tensor_chunk(bias, i * m_chunk, {m_chunk}) : TensorWrapper();
    launch_gemm(input_a_chunk.data(), b, output_chunk.data(), bias_chunk.data(), no_epilogue.data(),
                transa, transb, grad, gemm_workspace(ub, stream_id).data(), false /*accumulate*/,
                call.math_sms, ub.compute_streams[stream_id]);
  };
  // Reduce-scatter of chunk i once its GEMM, on compute stream `stream_id`, is done. The last
  // chunk, which no GEMM overlaps, gets more SMs.
  auto reduce_scatter = [&](int i, int stream_id) {
    NVTE_CHECK_CUDA(cudaEventRecord(ub.start_comm, ub.compute_streams[stream_id]));
    NVTE_CHECK_CUDA(cudaStreamWaitEvent(ub.comm_stream, ub.start_comm, 0));
    if (i == call.num_splits - 1) ub.ub_comm->sms = kLastChunkCommSms;
    reducescatter2_userbuff_stridedoutput(
        rs_output + transformer_engine::get_buffer_size_bytes(i * m_chunk, d_dtype),
        ub.buffer_handle, i * n * m_chunk, m_chunk, n, m, ub.ub_comm, ub.comm_stream);
  };
  if (call.rs_overlap_first_gemm) {
    // Each GEMM is launched before the reduce-scatter of the chunk before it.
    gemm(0);
    for (int i = 1; i < call.num_splits; i++) {
      gemm(i);
      reduce_scatter(i - 1, (i - 1) % call.num_streams);
    }
    reduce_scatter(call.num_splits - 1, (call.num_splits - 1) % call.num_streams);
  } else {
    for (int i = 0; i < call.num_splits; i++) {
      gemm(i);
      reduce_scatter(i, i % call.num_streams);
    }
  }
  join_streams(ub, main_stream, streams);
}

void ub_bulk_all_gather(NVTECommGemmCtx* ctx, const NVTETensor a, const NVTETensor b, NVTETensor d,
                        const NVTETensor bias, NVTETensor pre_act_out, bool transa, bool transb,
                        bool grad, bool accumulate, int comm_sm_count, const NVTETensor ag_input,
                        cudaStream_t main_stream) {
  constexpr const char* kFunction = "nvte_gemm_bulk_all_gather";
  UbState& ub = *ctx->ub;
  ub.last_op_all_gather_gemm = false;
  const UbCallConfig call = ub_call_config(ctx, UbMethod::kBulk, comm_sm_count);
  const int nranks = static_cast<int>(ctx->nranks);
  const int rank = static_cast<int>(ctx->rank);
  const UbGatherShard shard = gather_shard(kFunction, ag_input);
  const size_t shard_bytes =
      transformer_engine::get_buffer_size_bytes(shard.rows, shard.cols, shard.data.dtype);
  check_collective(kFunction, nranks, shard_bytes);
  const size_t rows = ctx->max_n > 0 ? ctx->max_n : nranks * shard.rows;
  ub_ensure_buffer(ctx, UbOp::kBulkAllGather, kNVTECommGemmAlgoDefault, rows, shard.cols,
                   shard.data.dtype, shard.scaling_mode, main_stream);

  // Chunk r of the buffer receives the shard of rank r, so that the buffer begins with the
  // gathered operand.
  NVTE_CHECK_CUDA(cudaMemcpyAsync(static_cast<char*>(ub.buffer) + rank * shard_bytes,
                                  shard.data.dptr, shard_bytes, cudaMemcpyDeviceToDevice,
                                  main_stream));
  const std::vector<cudaStream_t> streams{ub.compute_streams[0], ub.comm_stream};
  fork_streams(ub, main_stream, streams);
  allgather2_userbuff_inplace(ub.buffer_handle, 0, static_cast<int>(nranks * shard_bytes / 2),
                              ub.ub_comm, ub.comm_stream, ub.comm_launch_event);
  gather_scale_inv(ctx, shard, ub.comm_stream);
  if (ub.comm_launch_event != nullptr) {
    NVTE_CHECK_CUDA(cudaStreamWaitEvent(ub.compute_streams[0], ub.comm_launch_event, 0));
  }
  launch_gemm(a, b, d, bias, pre_act_out, transa, transb, grad, gemm_workspace(ub, 0).data(),
              accumulate, call.math_sms, ub.compute_streams[0]);
  join_streams(ub, main_stream, streams);
  ctx->gathered_input = gathered_shards(ctx, shard);
}

void ub_bulk_reduce_scatter(NVTECommGemmCtx* ctx, const NVTETensor a, const NVTETensor b,
                            NVTETensor d, const NVTETensor bias, NVTETensor pre_act_out,
                            bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                            const NVTETensor rs_input, NVTETensor rs_output,
                            cudaStream_t main_stream) {
  constexpr const char* kFunction = "nvte_gemm_bulk_reduce_scatter";
  UbState& ub = *ctx->ub;
  ub.last_op_all_gather_gemm = false;
  const UbCallConfig call = ub_call_config(ctx, UbMethod::kBulk, comm_sm_count);
  const int nranks = static_cast<int>(ctx->nranks);
  const Tensor& input = *transformer_engine::convertNVTETensorCheck(rs_input);
  const Tensor& output = *transformer_engine::convertNVTETensorCheck(rs_output);
  // The reduction adds BF16 values.
  NVTE_CHECK(input.scaling_mode == NVTE_DELAYED_TENSOR_SCALING && input.has_data() &&
                 input.dtype() == DType::kBFloat16 && output.dtype() == DType::kBFloat16,
             kFunction, " requires BF16 rs_input and rs_output (got ",
             transformer_engine::to_string(input.dtype()), " and ",
             transformer_engine::to_string(output.dtype()), ")");
  const auto [rows, cols] = input.flat_2d_dims();
  NVTE_CHECK(rows % nranks == 0, kFunction, " requires the rows of rs_input (", rows,
             ") divisible by the number of ranks (", nranks, ")");
  check_dims("rs_output", rs_output, rows / nranks, cols);
  const size_t chunk_bytes =
      transformer_engine::get_buffer_size_bytes(rows / nranks, cols, DType::kBFloat16);
  check_collective(kFunction, nranks, chunk_bytes);
  ub_ensure_buffer(ctx, UbOp::kBulkReduceScatter, kNVTECommGemmAlgoDefault,
                   ctx->max_n > 0 ? ctx->max_n : rows, cols, DType::kBFloat16,
                   NVTE_DELAYED_TENSOR_SCALING, main_stream);

  NVTE_CHECK_CUDA(cudaMemcpyAsync(ub.buffer, input.data.dptr, nranks * chunk_bytes,
                                  cudaMemcpyDeviceToDevice, main_stream));
  const std::vector<cudaStream_t> streams{ub.compute_streams[0], ub.comm_stream};
  fork_streams(ub, main_stream, streams);
  reducescatter2_userbuff(output.data.dptr, ub.buffer_handle, 0, static_cast<int>(rows * cols),
                          ub.ub_comm, ub.comm_stream, ub.comm_launch_event);
  if (ub.comm_launch_event != nullptr) {
    NVTE_CHECK_CUDA(cudaStreamWaitEvent(ub.compute_streams[0], ub.comm_launch_event, 0));
  }
  launch_gemm(a, b, d, bias, pre_act_out, transa, transb, grad, gemm_workspace(ub, 0).data(),
              accumulate, call.math_sms, ub.compute_streams[0]);
  join_streams(ub, main_stream, streams);
}

void ub_external_all_gather(NVTECommGemmCtx* ctx, NVTECommGemmCtx* gemm_ctx,
                            const NVTETensor ag_input, cudaStream_t main_stream) {
  constexpr const char* kFunction = "nvte_gemm_external_all_gather";
  NVTE_CHECK(gemm_ctx != nullptr && gemm_ctx->backend == kNVTECommGemmBackendUserbuffers &&
                 gemm_ctx->ub->last_op_all_gather_gemm,
             kFunction,
             " runs on the streams of the all-gather GEMM that it overlaps; pass as gemm_ctx a "
             "Userbuffers context whose last operation was nvte_all_gather_gemm");
  UbState& ub = *ctx->ub;
  ub.last_op_all_gather_gemm = false;
  // The transfers are peer-to-peer, as in the ring exchange, whose defaults they take.
  ub_call_config(ctx, UbMethod::kRingExchange, 0 /*comm_sm_count*/);
  const int nranks = static_cast<int>(ctx->nranks);
  const int rank = static_cast<int>(ctx->rank);
  const UbGatherShard shard = gather_shard(kFunction, ag_input);
  const size_t shard_bytes =
      transformer_engine::get_buffer_size_bytes(shard.rows, shard.cols, shard.data.dtype);
  check_p2p_bytes(kFunction, shard_bytes, ub.ub_comm->use_ce != 0);
  const size_t rows = ctx->max_n > 0 ? ctx->max_n : nranks * shard.rows;
  ub_ensure_buffer(ctx, UbOp::kBulkAllGather, kNVTECommGemmAlgoDefault, rows, shard.cols,
                   shard.data.dtype, shard.scaling_mode, main_stream);

  // The GEMM forked the streams of gemm_ctx from main_stream when it launched, so work issued on
  // them now runs alongside the GEMM, and is ordered after what main_stream held at its launch,
  // ag_input included.
  const UbState& gemm_ub = *gemm_ctx->ub;
  cudaStream_t send_stream = gemm_ub.send_streams[0];
  cudaStream_t recv_stream = gemm_ub.recv_stream;
  // Chunk r of the buffer receives the shard of rank r, so that the buffer begins with the
  // gathered operand.
  NVTE_CHECK_CUDA(cudaMemcpyAsync(static_cast<char*>(ub.buffer) + rank * shard_bytes,
                                  shard.data.dptr, shard_bytes, cudaMemcpyDeviceToDevice,
                                  send_stream));
  for (int i = 1; i < nranks; i++) {
    const int send_rank = (rank + i) % nranks;
    const int recv_rank = (nranks + rank - i) % nranks;
    userbuffers_send(ub.buffer_handle, rank * shard_bytes, ub.buffer_handle, rank * shard_bytes,
                     shard_bytes, ub.ub_comm, send_rank, send_stream);
    userbuffers_recv(ub.buffer_handle, recv_rank * shard_bytes, ub.buffer_handle,
                     recv_rank * shard_bytes, shard_bytes, ub.ub_comm, recv_rank, recv_stream);
  }
  gather_scale_inv(ctx, shard, send_stream);
  join_streams(ub, main_stream, {send_stream, recv_stream});
  ctx->gathered_input = gathered_shards(ctx, shard);
}

void* ub_workspace(NVTECommGemmCtx* ctx, size_t* size) {
  *size = ctx->ub->buffer_bytes;
  return ctx->ub->buffer;
}
