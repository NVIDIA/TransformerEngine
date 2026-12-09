/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/
#include <nccl.h>

#include "../extensions.h"
#include "pybind.h"
#include "transformer_engine/transformer_engine.h"

using namespace torch::indexing;

/***************************************************************************************************
 * CommGemmOverlap
 **************************************************************************************************/

namespace transformer_engine::pytorch {

namespace {

struct CommGemmConfigKey {
  NVTECommGemmAttribute attr;
  bool is_bool;
};

const std::map<std::string, CommGemmConfigKey> &comm_gemm_config_keys() {
  static const std::map<std::string, CommGemmConfigKey> keys = {
      {"num_splits", {kNVTECommGemmAttrNumSplits, false}},
      {"num_max_streams", {kNVTECommGemmAttrNumMaxStreams, false}},
      {"cga_size", {kNVTECommGemmAttrCgaSize, false}},
      {"set_sm_margin", {kNVTECommGemmAttrSetSmMargin, true}},
      {"use_ce", {kNVTECommGemmAttrUseCopyEngine, true}},
      {"aggregate", {kNVTECommGemmAttrAggregate, true}},
      {"gemm_priority", {kNVTECommGemmAttrGemmPriority, false}},
      {"comm_priority", {kNVTECommGemmAttrCommPriority, false}},
      {"rs_overlap_first_gemm", {kNVTECommGemmAttrRsOverlapFirstGemm, true}},
  };
  return keys;
}

void set_comm_gemm_config(NVTECommGemmCtx *ctx, const std::map<std::string, int> &values) {
  const auto &keys = comm_gemm_config_keys();
  for (const auto &[name, value] : values) {
    const auto key = keys.find(name);
    NVTE_CHECK(key != keys.end(), "Unknown comm+GEMM config key ", name);
    if (key->second.is_bool) {
      const uint8_t flag = value != 0;
      nvte_comm_gemm_ctx_set_attribute(ctx, key->second.attr, &flag, sizeof(flag));
    } else {
      const int32_t number = value;
      nvte_comm_gemm_ctx_set_attribute(ctx, key->second.attr, &number, sizeof(number));
    }
  }
}

at::Tensor view_of(const NVTEBasicTensor &tensor, std::vector<int64_t> shape,
                   at::ScalarType dtype) {
  return at::from_blob(
      tensor.data_ptr, shape,
      at::TensorOptions().dtype(dtype).device(torch::kCUDA, c10::cuda::current_device()));
}

std::vector<int64_t> shape_of(const NVTEShape &shape) {
  return std::vector<int64_t>(shape.data, shape.data + shape.ndim);
}

}  // namespace

CommGemmOverlap::CommGemmOverlap(int64_t comm, int nranks, int rank, bool with_cublasmp,
                                 NVTECommGemmAlgoType algo, int comm_sm_count,
                                 const std::map<std::string, int> &config, int64_t max_n)
    : nranks_(nranks), with_cublasmp_(with_cublasmp), algo_(algo), comm_sm_count_(comm_sm_count) {
  ctx_ = nvte_comm_gemm_ctx_create_v2(
      reinterpret_cast<ncclComm_t>(comm), nranks, rank,
      with_cublasmp ? kNVTECommGemmBackendCublasMp : kNVTECommGemmBackendUserbuffers);
  try {
    set_comm_gemm_config(ctx_, config);
    if (max_n >= 0) {
      nvte_comm_gemm_ctx_set_attribute(ctx_, kNVTECommGemmAttrMaxN, &max_n, sizeof(max_n));
    }
  } catch (...) {
    nvte_comm_gemm_ctx_destroy(ctx_);
    throw;
  }
}

CommGemmOverlap::~CommGemmOverlap() {
  try {
    destroy();
  } catch (const std::exception &e) {
    NVTE_WARN("Failed to destroy comm+GEMM context: ", e.what());
  }
}

void CommGemmOverlap::destroy() {
  if (ctx_ == nullptr) return;
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  nvte_comm_gemm_ctx_destroy(ctx_);
  ctx_ = nullptr;
}

NVTECommGemmCtx *CommGemmOverlap::ctx() const {
  NVTE_CHECK(ctx_ != nullptr, "The comm+GEMM context has been destroyed");
  return ctx_;
}

void CommGemmOverlap::execute(const TensorWrapper &A, bool transa, const TensorWrapper &B,
                              bool transb, const TensorWrapper &D, const TensorWrapper &bias,
                              const TensorWrapper &pre_gelu_out, bool grad, bool accumulate,
                              CommOverlapType comm_type, bool bulk_overlap,
                              const TensorWrapper &comm_input, const TensorWrapper &comm_output,
                              cudaStream_t stream) {
  // Local GEMM dims; the C API takes the global dims of the sharded ones.
  const auto [A0, A1] = get_2d_dims(A.shape());
  const auto [B0, B1] = get_2d_dims(B.shape());
  const auto m = static_cast<int64_t>(transa ? A0 : A1);
  const auto k = static_cast<int64_t>(transa ? A1 : A0);
  const auto n = static_cast<int64_t>(transb ? B1 : B0);
  if (bulk_overlap && comm_type == CommOverlapType::AG) {
    nvte_gemm_bulk_all_gather(ctx(), A.data(), B.data(), D.data(), bias.data(), pre_gelu_out.data(),
                              transa, transb, grad, accumulate, comm_sm_count_, comm_input.data(),
                              stream);
  } else if (bulk_overlap) {
    nvte_gemm_bulk_reduce_scatter(ctx(), A.data(), B.data(), D.data(), bias.data(),
                                  pre_gelu_out.data(), transa, transb, grad, accumulate,
                                  comm_sm_count_, comm_input.data(), comm_output.data(), stream);
  } else if (comm_type == CommOverlapType::AG) {
    nvte_all_gather_gemm(ctx(), m * nranks_, n * nranks_, k, A.data(), B.data(), D.data(),
                         bias.data(), pre_gelu_out.data(), transa, transb, grad, accumulate,
                         comm_sm_count_, stream, algo_);
  } else {
    nvte_gemm_reduce_scatter(ctx(), m, n, k * nranks_, A.data(), B.data(), D.data(), bias.data(),
                             pre_gelu_out.data(), transa, transb, grad, accumulate, comm_sm_count_,
                             stream, algo_);
  }
  // The all-gather GEMM has a view of its gathered B only for an unquantized or FP8 tensor-scaled
  // B with transb=false.
  has_gathered_input_ =
      comm_type == CommOverlapType::AG &&
      (bulk_overlap || (!transb && B.scaling_mode() == NVTE_DELAYED_TENSOR_SCALING));
}

py::object CommGemmOverlap::gathered_input(py::handle local) const {
  if (!has_gathered_input_) return py::none();
  init_extension();

  // The local shard with its first dimension gathered from every rank
  std::vector<int64_t> shape = shape_of(makeTransformerEngineTensor(local, py::none()).shape());
  NVTE_CHECK(!shape.empty(), "Gathered tensors need at least 1 dimension");
  shape[0] *= nranks_;
  // Empty GEMMs run no overlap
  if (product(shape) == 0) return py::none();

  TensorWrapper gathered;
  nvte_comm_gemm_gathered_input(ctx(), gathered.data());
  const bool columnwise = gathered.get_columnwise_data().data_ptr != nullptr;
  const NVTEBasicTensor data =
      columnwise ? gathered.get_columnwise_data() : gathered.get_rowwise_data();
  const size_t numel = product(data.shape, 0, data.shape.ndim);
  NVTE_CHECK(static_cast<size_t>(product(shape)) == numel, "Gathered tensor has ", numel,
             " elements, but the local shard gathered from ", nranks_, " ranks has ",
             product(shape));

  if (detail::IsFloat8Tensor(local.ptr())) {
    py::dict kwargs;
    kwargs["data"] = view_of(data, shape, at::kByte);
    kwargs["fp8_scale_inv"] = local.attr("_scale_inv");
    kwargs["fp8_dtype"] = local.attr("_fp8_dtype");
    kwargs["fake_dtype"] = local.attr("_dtype");
    kwargs["quantizer"] = local.attr("_quantizer");
    return py::handle(reinterpret_cast<PyObject *>(Float8TensorStoragePythonClass))(**kwargs);
  }
  if (detail::IsMXFP8Tensor(local.ptr())) {
    const NVTEBasicTensor scale_inv =
        columnwise ? gathered.get_columnwise_scale_inv() : gathered.get_rowwise_scale_inv();
    py::object data_py = py::cast(view_of(data, shape, at::kByte));
    py::object scale_inv_py = py::cast(view_of(scale_inv, shape_of(scale_inv.shape), at::kByte));
    py::dict kwargs;
    kwargs["rowwise_data"] = columnwise ? py::none() : data_py;
    kwargs["rowwise_scale_inv"] = columnwise ? py::none() : scale_inv_py;
    kwargs["columnwise_data"] = columnwise ? data_py : py::none();
    kwargs["columnwise_scale_inv"] = columnwise ? scale_inv_py : py::none();
    kwargs["fp8_dtype"] = local.attr("_fp8_dtype");
    kwargs["quantizer"] = local.attr("_quantizer");
    kwargs["with_gemm_swizzled_scales"] = gathered.get_with_gemm_swizzled_scales();
    kwargs["fake_dtype"] = local.attr("_dtype");
    return py::handle(reinterpret_cast<PyObject *>(MXFP8TensorStoragePythonClass))(**kwargs);
  }
  for (const auto &converter : detail::custom_types_converters) {
    NVTE_CHECK(!std::get<0>(converter)(local.ptr()),
               "Gathered views support unquantized, FP8 tensor-scaled and MXFP8 tensors");
  }
  return py::cast(view_of(data, shape, GetATenDType(static_cast<DType>(data.dtype))));
}

std::pair<uintptr_t, size_t> CommGemmOverlap::workspace() const {
  size_t size = 0;
  void *ptr = nvte_comm_gemm_workspace(ctx(), &size);
  return {reinterpret_cast<uintptr_t>(ptr), size};
}

py::bytes nccl_unique_id() {
  ncclUniqueId id;
  NVTE_CHECK_NCCL(ncclGetUniqueId(&id));
  return py::bytes(id.internal, sizeof(id.internal));
}

int64_t create_nccl_comm(const std::string &unique_id, int nranks, int rank) {
  ncclUniqueId id;
  NVTE_CHECK(unique_id.size() == sizeof(id.internal), "NCCL unique ID must have ",
             sizeof(id.internal), " bytes (got ", unique_id.size(), ")");
  std::memcpy(id.internal, unique_id.data(), sizeof(id.internal));
  ncclComm_t comm;
  NVTE_SCOPED_GIL_RELEASE({ NVTE_CHECK_NCCL(ncclCommInitRank(&comm, nranks, id, rank)); });
  return reinterpret_cast<int64_t>(comm);
}

void destroy_nccl_comm(int64_t comm) {
  NVTE_CHECK_NCCL(ncclCommDestroy(reinterpret_cast<ncclComm_t>(comm)));
}

py::object comm_gemm_external_all_gather(CommGemmOverlap &ag, py::handle ag_input,
                                         const CommGemmOverlap &gemm) {
  const TensorWrapper input = makeTransformerEngineTensor(ag_input, py::none());
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_SCOPED_GIL_RELEASE(
      { nvte_gemm_external_all_gather(ag.ctx(), gemm.ctx(), input.data(), stream); });
  ag.has_gathered_input_ = true;
  return ag.gathered_input(ag_input);
}

}  // namespace transformer_engine::pytorch
