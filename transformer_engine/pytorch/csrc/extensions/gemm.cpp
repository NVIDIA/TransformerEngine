/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <c10/cuda/CUDACachingAllocator.h>
#include <pybind11/pybind11.h>
#include <torch/csrc/autograd/python_variable.h>

#include <optional>
#include <string>

#include "../extensions.h"
#include "common/util/cuda_runtime.h"
#include "common/util/system.h"
#include "pybind.h"
#include "transformer_engine/swizzle.h"
#include "transformer_engine/transformer_engine.h"
#include "util.h"

namespace {

at::Device gemm_device(pybind11::handle tensor) {
  NVTE_CHECK(!tensor.is_none(), "Tensor A has not been provided");
  // Avoid a Python property lookup for ordinary tensors. Quantized storage
  // objects expose the device of their underlying data through .device.
  const auto device = THPVariable_CheckExact(tensor.ptr())
                          ? THPVariable_Unpack(tensor.ptr()).device()
                          : tensor.attr("device").cast<at::Device>();
  NVTE_CHECK(device.is_cuda(), "GEMM expects CUDA operands");
  return device;
}

size_t cublas_workspace_bytes(int device_id) {
  // Keep each grouped-workspace slice 256-byte aligned.
  return transformer_engine::cuda::sm_arch(device_id) >= 90 ? 32 * 1024 * 1024 + 1024 : 4194304;
}

void check_workspace(const at::Tensor& workspace, size_t size, at::Device device) {
  NVTE_CHECK(
      workspace.device() == device && workspace.is_contiguous() && size <= workspace.nbytes(),
      "Workspace must be a contiguous tensor on ", device.str(), " with at least ", size, " bytes");
}

void* get_data_ptr(transformer_engine::pytorch::MaybeTensor tensor) {
  if (tensor.has_value()) return tensor->data_ptr();
  return nullptr;
}

size_t get_size(transformer_engine::pytorch::MaybeTensor tensor, int dim) {
  if (tensor.has_value()) return static_cast<size_t>(tensor->size(dim));
  return 0;
}

// Whether FP8 block scaling must be emulated with MXFP8 for these operands: on Blackwell and
// newer, cuBLASLt has no native FP8 block-scaling (grouped) GEMM. All operands must agree.
bool needs_fp8_block_scaling_emulation(const std::vector<NVTEScalingMode>& modes) {
  if (transformer_engine::cuda::sm_arch() < 100) {
    return false;
  }
  bool any = false;
  bool all = true;
  for (const auto mode : modes) {
    const bool fp8_block = mode == NVTE_BLOCK_SCALING_1D || mode == NVTE_BLOCK_SCALING_2D;
    any = any || fp8_block;
    all = all && fp8_block;
  }
  NVTE_CHECK(!any || all, "Either all tensors or no tensor must be FP8 block scaling tensors");
  return any;
}

}  // namespace

namespace transformer_engine::pytorch {

namespace detail {

// Compact rowwise scales are a transport format, not a cuBLAS scale layout.
TensorWrapper make_gemm_operand(py::handle tensor, bool rowwise) {
  auto operand = makeTransformerEngineTensor(tensor, py::none());
  if (rowwise && operand.scaling_mode() == NVTE_BLOCK_SCALING_1D) {
    NVTE_CHECK(tensor.attr("_block_scaling_rowwise_scale_layout").cast<int>() ==
                   static_cast<int>(
                       transformer_engine::detail::FP8BlockwiseRowwiseOption::ROWWISE_GEMM_READY),
               "FP8 blockwise GEMM requires GEMM-ready rowwise scales, not compact scales.");
  }
  return operand;
}

GroupedTensorWrapper make_grouped_gemm_operand(py::handle tensor, bool rowwise) {
  auto operand = GroupedTensorFromPyTorchGroupedTensor(tensor);
  if (rowwise && operand.scaling_mode() == NVTE_BLOCK_SCALING_1D) {
    NVTE_CHECK(operand.get_block_scaling_rowwise_scale_layout() ==
                   static_cast<uint8_t>(
                       transformer_engine::detail::FP8BlockwiseRowwiseOption::ROWWISE_GEMM_READY),
               "Run group_requantize_inplace before grouped GEMM with compact rowwise scales.");
  }
  return operand;
}

bool is_low_precision(const DType type) {
  return type == DType::kFloat8E4M3 || type == DType::kFloat8E5M2;
}

std::vector<size_t> getGemmOutputShape(const NVTEShape& A_shape, const bool transa,
                                       const NVTEShape& B_shape, const bool transb,
                                       size_t tp_size = 1, size_t tp_dim = 0) {
  // Flatten outer dims to get 2D matrices
  const auto [A0, A1] = get_2d_dims(A_shape);
  const auto [B0, B1] = get_2d_dims(B_shape);

  // Check matrix dims
  NVTE_CHECK((transa ? A1 : A0) == (transb ? B0 : B1), "Invalid matrix dimensions for GEMM (A=(",
             A0, ",", A1, "), transa=", transa, ", B=(", B0, ",", B1, "), transb=", transb, ")");

  // Construct output dims
  std::vector<size_t> ret;
  if (transb) {
    ret.emplace_back(B1);
  } else {
    // Unflatten B0
    for (size_t i = 0; i < B_shape.ndim - 1; ++i) {
      ret.emplace_back(B_shape.data[i]);
    }
  }
  if (transa) {
    ret.emplace_back(A0);
  } else {
    ret.emplace_back(A1);
  }

  // Correct output dims for comm+GEMM overlap if needed
  if (tp_size > 1) {
    if (tp_dim == 0) {
      // Outer dim is sharded, comm+GEMM overlap would need to do all-gather
      ret[0] *= tp_size;
    } else {
      // Inner dim is sharded, comm+GEMM overlap would need to do reduce-scatter
      NVTE_CHECK(ret[0] % tp_size == 0,
                 "First output dimension must be divisible by tensor parallel size");
      ret[0] /= tp_size;
    }
  }
  return ret;
}

bool checkGemmShape(const std::vector<size_t>& expected, const NVTEShape& actual,
                    size_t tp_size = 1, size_t tp_dim = 0) {
  if (expected.size() != actual.ndim) return false;
  for (size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] != actual.data[i]) return false;
  }
  return true;
}

struct GroupedGemmConfig {
  TensorWrapper te_alpha;
  TensorWrapper te_beta;
  TensorWrapper te_workspace_setup;
  TensorWrapper te_workspace_cublas;
  std::optional<transformer_engine::GroupedMatmulConfigWrapper> matmul_config;
};

GroupedGemmConfig prepare_grouped_gemm_config(std::optional<at::Tensor> alpha,
                                              std::optional<at::Tensor> beta, bool accumulate,
                                              at::Tensor workspace_setup,
                                              at::Tensor workspace_cublas, size_t num_tensors,
                                              int math_sm_count) {
  NVTE_CHECK(alpha.has_value() == beta.has_value(),
             "Grouped GEMM expects alpha and beta to be both provided or both omitted.");
  // Without alpha/beta tensors, alpha = 1 and beta = 1 to accumulate (0 otherwise) come from host
  // memory, which lets cuBLAS specialize the GEMM epilogue on beta.
  static float one = 1.0f;
  static float zero = 0.0f;
  const bool alpha_beta_on_device = alpha.has_value();
  if (alpha_beta_on_device) {
    const bool per_group = (alpha->numel() == static_cast<int64_t>(num_tensors));
    const bool scalar = (alpha->numel() == 1);
    NVTE_CHECK(per_group || scalar, "Grouped GEMM expects alpha to have 1 or num_tensors (",
               num_tensors, ") elements, got ", alpha->numel());
    NVTE_CHECK(beta->numel() == alpha->numel(),
               "Grouped GEMM expects beta to have the same number of elements as alpha (",
               alpha->numel(), "), got ", beta->numel());
  }

  GroupedGemmConfig grouped_gemm_config{
      alpha_beta_on_device
          ? makeTransformerEngineTensor(*alpha)
          : makeTransformerEngineTensor(&one, std::vector<size_t>{1}, DType::kFloat32),
      alpha_beta_on_device ? makeTransformerEngineTensor(*beta)
                           : makeTransformerEngineTensor(accumulate ? &one : &zero,
                                                         std::vector<size_t>{1}, DType::kFloat32),
      makeTransformerEngineTensor(workspace_setup.data_ptr(),
                                  std::vector<size_t>{static_cast<size_t>(workspace_setup.numel())},
                                  DType::kByte),
      makeTransformerEngineTensor(
          workspace_cublas.data_ptr(),
          std::vector<size_t>{static_cast<size_t>(workspace_cublas.numel())}, DType::kByte),
      std::nullopt,
  };

  if (math_sm_count > 0 || !alpha_beta_on_device) {
    grouped_gemm_config.matmul_config.emplace();
    if (math_sm_count > 0) {
      grouped_gemm_config.matmul_config->set_sm_count(math_sm_count);
    }
    grouped_gemm_config.matmul_config->set_alpha_beta_on_device(alpha_beta_on_device);
  }

  return grouped_gemm_config;
}

}  // namespace detail

std::pair<TensorWrapper, py::object> createOutputTensor(const std::vector<size_t>& shape,
                                                        DType dtype, py::handle quantizer) {
  std::unique_ptr<Quantizer> my_quantizer = convert_quantizer(quantizer);
  return my_quantizer->create_tensor(shape, dtype);
}

std::vector<py::object> gemm(py::handle A, bool transa, py::handle B, bool transb, py::object D,
                             py::handle quantizer, std::optional<DType> out_dtype, MaybeTensor bias,
                             DType bias_type, bool gelu, MaybeTensor gelu_in, bool grad,
                             MaybeTensor workspace, size_t workspaceSize, bool accumulate,
                             CommOverlapCore* comm_overlap,
                             std::optional<CommOverlapType> comm_type, MaybeTensor extra_output,
                             bool bulk_overlap, float alpha, std::optional<float> beta,
                             MaybeTensor C) {
  using namespace transformer_engine::pytorch::detail;

  at::cuda::CUDAGuard device_guard(gemm_device(A));
  if (workspace) {
    check_workspace(*workspace, workspaceSize, device_guard.current_device());
  } else {
    NVTE_CHECK(comm_overlap == nullptr, "Communication overlap requires an explicit workspace");
    NVTE_CHECK(workspaceSize == 0, "workspace_size must be zero when workspace is None");
    workspaceSize = cublas_workspace_bytes(device_guard.current_device().index());
  }

  // Input tensors
  NVTE_CHECK(!A.is_none(), "Tensor A has not been provided");
  NVTE_CHECK(!B.is_none(), "Tensor B has not been provided");
  auto none = py::none();
  TensorWrapper A_tensor = detail::make_gemm_operand(A, transa);
  TensorWrapper B_tensor = detail::make_gemm_operand(B, !transb);

  const bool low_precision =
      detail::is_low_precision(A_tensor.dtype()) || detail::is_low_precision(B_tensor.dtype());
  const bool fp8_block_scaling = A_tensor.scaling_mode() == NVTE_BLOCK_SCALING_1D ||
                                 A_tensor.scaling_mode() == NVTE_BLOCK_SCALING_2D ||
                                 B_tensor.scaling_mode() == NVTE_BLOCK_SCALING_1D ||
                                 B_tensor.scaling_mode() == NVTE_BLOCK_SCALING_2D;
  // Get TP info for comm+GEMM overlap
  size_t tp_size = 1;
  size_t tp_dim = 0;
  if (comm_overlap && !bulk_overlap && comm_overlap->with_cublasmp()) {
    NVTE_CHECK(comm_type.has_value(), "Comm+GEMM overlap requires a communication type");
    tp_size = comm_overlap->get_tp_size();
    tp_dim = (comm_type.value() == CommOverlapType::AG) ? 0 : 1;
  }
  // Check tensor dimensions
  const auto& A_shape = A_tensor.shape();
  const auto& B_shape = B_tensor.shape();
  NVTE_CHECK(A_shape.ndim >= 1, "Tensor A needs to have at least 1 dimension");
  NVTE_CHECK(B_shape.ndim >= 1, "Tensor B needs to have at least 1 dimension");
  if (comm_overlap && !bulk_overlap) {
    NVTE_CHECK(comm_type.has_value(), "Comm+GEMM overlap requires a communication type");
    NVTE_CHECK(A_shape.ndim >= 2 && B_shape.ndim >= 2,
               "Comm+GEMM overlap does not support 1-dimensional operands");
    if (comm_type.value() == CommOverlapType::RS) {
      const auto unsharded_shape = detail::getGemmOutputShape(A_shape, transa, B_shape, transb);
      const auto overlap_tp_size = comm_overlap->get_tp_size();
      NVTE_CHECK(unsharded_shape[0] % overlap_tp_size == 0, "First output dimension (",
                 unsharded_shape[0], ") must be divisible by tensor parallel size (",
                 overlap_tp_size, ") for reduce-scatter overlap");
    }
  }
  const auto D_shape =
      detail::getGemmOutputShape(A_shape, transa, B_shape, transb, tp_size, tp_dim);

  // Check scaling factors
  if (accumulate) {
    if (!beta) {
      beta = 1.0f;
    }
  } else {
    if (!beta) {
      beta = 0.0f;
    }
    NVTE_CHECK(beta == 0.0, "Trying to use non-zero beta while not accumulating ",
               "into D tensor. Beta has nothing to be applied to.");
  }

  DType output_dtype = out_dtype ? *out_dtype : A_tensor.dtype();
  // Unfused quantization is needed in the following cases
  // 1. Inputs: BF16, Output: FP8 (GEMM output has to be BF16, so FP8 quantization needed after that)
  // 2. Inputs: FP8, Output: FP8 (For any quantization apart from delayed scaling,
  // GEMM Output needs to be in BF16, to allow for unfused quantization)
  bool unfused_quantization_needed = !quantizer.is_none();
  if (low_precision) {
    // At the moment, only use-case for fused GEMM:
    // Delayed scaling quantizer with per-tensor scaling inputs
    bool is_per_tensor_scaling_input = IsFloat8Tensor(A.ptr()) || IsFloat8Tensor(B.ptr());
    if (IsFloat8Quantizers(quantizer.ptr()) && is_per_tensor_scaling_input) {
      NVTE_CHECK(
          !convert_quantizer(quantizer)->columnwise_usage || nvte_is_non_tn_fp8_gemm_supported(),
          "Fused FP8 GEMM cannot produce a separate columnwise output. "
          "Set columnwise_usage=False or quantize the GEMM output separately.");
      unfused_quantization_needed = false;
    }
  }

  // Output tensor
  TensorWrapper D_tensor;
  if (D.is_none()) {
    std::tie(D_tensor, D) = createOutputTensor(D_shape, output_dtype, quantizer);
  } else {
    std::tie(D_tensor, D) = convert_quantizer(quantizer)->convert_and_update_tensor(D);
    NVTE_CHECK(detail::checkGemmShape(D_shape, D_tensor.shape()),
               "GEMM output has invalid dims (expected ", std::to_string(D_shape), ", got ",
               std::to_string(D_tensor.shape()), ")");
    if (out_dtype) {
      NVTE_CHECK(*out_dtype == D_tensor.dtype(), "GEMM output has invalid dtype (expected ",
                 static_cast<int>(*out_dtype), ", found ", static_cast<int>(D_tensor.dtype()), ")");
    }
  }

  // maintain unquantized tensor in case we need unfused quantization support.
  TensorWrapper unquantized_D_tensor;
  py::object unquantized_out;
  if (unfused_quantization_needed) {
    NoneQuantizer q{none};
    std::tie(unquantized_D_tensor, unquantized_out) = q.create_tensor(D_shape, output_dtype);
  }
  TensorWrapper& out_tensor = unfused_quantization_needed ? unquantized_D_tensor : D_tensor;

  // Accumulation input that is read instead of D's contents: D = alpha * op(A) op(B) + beta * C
  TensorWrapper C_tensor;
  if (C.has_value()) {
    NVTE_CHECK(accumulate, "GEMM input C requires accumulation.");
    NVTE_CHECK(quantizer.is_none(), "GEMM input C requires an unquantized output.");
    NVTE_CHECK(comm_overlap == nullptr, "GEMM input C is not supported with comm+GEMM overlap.");
    if (!C->is_contiguous()) {
      C = C->contiguous();
    }
    C_tensor = makeTransformerEngineTensor(*C);
  }

  // Bias tensor
  TensorWrapper bias_tensor;
  MaybeTensor bias_grad = std::nullopt;
  if (bias.has_value()) {
    if (grad) {
      auto opts =
          torch::TensorOptions().dtype(GetATenDType(out_tensor.dtype())).device(torch::kCUDA);
      bias_grad = at::empty({static_cast<int64_t>(B_shape.data[B_shape.ndim - 1])}, opts);
      bias_tensor = makeTransformerEngineTensor(*bias_grad);
    } else {
      if (!bias->is_contiguous()) {
        bias = bias->contiguous();
      }
      bias_tensor = makeTransformerEngineTensor(*bias);
    }
  }

  // Activation input tensor
  MaybeTensor pre_gelu_out = std::nullopt;
  DType gelu_type = low_precision ? bias_type : out_tensor.dtype();
  if (gelu) {
    if (!grad) {
      auto dtype = GetATenDType(gelu_type);
      auto opts = torch::TensorOptions().dtype(dtype).device(torch::kCUDA);
      std::vector<int64_t> torch_shape;
      for (auto v : D_shape) {
        torch_shape.push_back(v);
      }
      pre_gelu_out = at::empty(torch_shape, opts);
    } else {
      if (gelu_in.has_value()) {
        pre_gelu_out = *gelu_in;
      }
    }
  }
  const auto gelu_shape = gelu ? D_shape : std::vector<size_t>{0};

  auto te_pre_gelu_out =
      makeTransformerEngineTensor(get_data_ptr(pre_gelu_out), gelu_shape, gelu_type);

  // Allocate workspace if needed
  c10::DataPtr workspace_owner;
  if (!workspace) {
    workspace_owner = c10::cuda::CUDACachingAllocator::get()->allocate(workspaceSize);
  }
  auto te_workspace =
      makeTransformerEngineTensor(workspace ? workspace->data_ptr() : workspace_owner.get(),
                                  std::vector<size_t>{workspaceSize}, DType::kByte);

  // Set an external SM Margin to all the GEMMs.
  // This comes in handy when DP is overlapped with GEMMs
  const int device_id = at::cuda::current_device();
  const int sm_count = transformer_engine::cuda::sm_count(device_id);
  int num_math_sms = sm_count - transformer_engine::getenv<int>("NVTE_EXT_MARGIN_SM", sm_count);

  // Construct GEMM config
  transformer_engine::MatmulConfigWrapper config;
  if (grad) {
    config.set_dbias_tensor(bias_tensor.data());
    config.set_with_dgelu_epilogue(gelu);
  } else {
    config.set_bias_tensor(bias_tensor.data());
    config.set_with_gelu_epilogue(gelu);
  }
  config.set_epilogue_aux_tensor(te_pre_gelu_out.data());
  config.set_sm_count(num_math_sms);

  // Keep the swizzled scaling factor tensors alive during the GEMM.
  std::vector<std::optional<at::Tensor>> swizzled_scale_inverses_list;
  auto main_stream = at::cuda::getCurrentCUDAStream();
  if (A_tensor.numel() != 0 && B_tensor.numel() != 0) {
    // Optionally swizzle the scaling factors
    auto [A_row_scales, A_col_scales] = swizzle_scales_for_gemm(A_tensor, transa, !transa);
    auto [B_row_scales, B_col_scales] = swizzle_scales_for_gemm(B_tensor, !transb, transb);
    swizzled_scale_inverses_list.emplace_back(std::move(A_row_scales));
    swizzled_scale_inverses_list.emplace_back(std::move(A_col_scales));
    swizzled_scale_inverses_list.emplace_back(std::move(B_row_scales));
    swizzled_scale_inverses_list.emplace_back(std::move(B_col_scales));

    // Emulate the FP8 block scaling recipe with MXFP8 on Blackwell and newer
    // as it is not natively supported by cublasLt
    if (fp8_block_scaling && transformer_engine::cuda::sm_arch() >= 100) {
      // Convert tensors to mxfp8 and swizzle their scaling factors
      swizzled_scale_inverses_list.emplace_back(
          std::move(convert_block_scaling_to_mxfp8_tensor(A_tensor, transa)));
      swizzled_scale_inverses_list.emplace_back(
          std::move(convert_block_scaling_to_mxfp8_tensor(B_tensor, !transb)));
      // Use TN GEMM to avoid having to transpose data.
      transa = true;
      transb = false;
    }

    if (comm_overlap) {
      // Prepare extra output tensor
      TensorWrapper extra_output_tensor;
      if (extra_output.has_value()) {
        extra_output_tensor = makeTransformerEngineTensor(*extra_output);
      } else {
        extra_output_tensor =
            makeTransformerEngineTensor(nullptr, std::vector<size_t>{0}, DType::kByte);
      }

      // Direct GEMM call to the correct overlap
      if (bulk_overlap) {
        NVTE_SCOPED_GIL_RELEASE({
          comm_overlap->bulk_overlap(A_tensor, transa, B_tensor, transb, out_tensor, bias_tensor,
                                     te_pre_gelu_out, te_workspace, grad, accumulate,
                                     comm_type.value(), extra_output_tensor, main_stream);
        });
      } else if (comm_type.value() == CommOverlapType::AG) {
        if (comm_overlap->is_atomic_gemm()) {
          NVTE_SCOPED_GIL_RELEASE({
            comm_overlap->atomic_gemm_overlap_ag(A_tensor, transa, B_tensor, transb, out_tensor,
                                                 bias_tensor, te_pre_gelu_out, te_workspace, grad,
                                                 accumulate, extra_output_tensor, main_stream);
          });
        } else {
          NVTE_SCOPED_GIL_RELEASE({
            comm_overlap->split_overlap_ag(A_tensor, transa, B_tensor, transb, out_tensor,
                                           bias_tensor, te_pre_gelu_out, te_workspace, grad,
                                           accumulate, extra_output_tensor, main_stream);
          });
        }
      } else {
        if (comm_overlap->is_atomic_gemm()) {
          NVTE_SCOPED_GIL_RELEASE({
            comm_overlap->atomic_gemm_overlap_rs(A_tensor, transa, B_tensor, transb, out_tensor,
                                                 bias_tensor, te_pre_gelu_out, te_workspace, grad,
                                                 accumulate, extra_output_tensor, main_stream);
          });
        } else {
          NVTE_SCOPED_GIL_RELEASE({
            comm_overlap->split_overlap_rs(A_tensor, transa, B_tensor, transb, out_tensor,
                                           bias_tensor, te_pre_gelu_out, te_workspace, grad,
                                           accumulate, extra_output_tensor, main_stream);
          });
        }
      }
    } else {
      // Launch GEMM, accumulating C or, in-place, D if needed
      NVTETensor accumulation_input = nullptr;
      if (C.has_value()) {
        accumulation_input = C_tensor.data();
      } else if (accumulate) {
        accumulation_input = out_tensor.data();
      }
      NVTE_SCOPED_GIL_RELEASE({
        nvte_cublas_gemm(transa, transb, &alpha, A_tensor.data(), B_tensor.data(), &beta.value(),
                         accumulation_input, out_tensor.data(), te_workspace.data(), config,
                         main_stream);
      });
    }
  } else {
    if (out_tensor.numel() != 0 && C.has_value()) {
      // The product is empty, so D = beta * C
      at::Tensor D_data = D.cast<at::Tensor>();
      D_data.copy_(C->reshape(D_data.sizes()));
      if (*beta != 1.0f) {
        D_data.mul_(*beta);
      }
    } else if (out_tensor.numel() != 0 && !accumulate) {
      out_tensor.zero_(main_stream);
    }
    if (bias.has_value()) {
      if (bias->numel() != 0 && grad) {
        bias_grad->zero_();
      }
    }
  }
  if (unfused_quantization_needed) {
    // Quantize the output
    std::unique_ptr<Quantizer> my_quantizer = convert_quantizer(quantizer);
    my_quantizer->quantize(unquantized_D_tensor, D_tensor);
  }
  // Pack outputs
  std::vector<py::object> out;
  out.emplace_back(std::move(D));
  out.emplace_back(py::cast(bias_grad));
  if (gelu && !grad) {
    out.emplace_back(py::cast(*pre_gelu_out));
  } else {
    out.emplace_back(py::none());
  }
  if (extra_output.has_value()) {
    out.emplace_back(py::cast(extra_output));
  } else {
    out.emplace_back(py::none());
  }
  return out;
}

namespace {

/* MXFP8 operand for strided batched GEMM
 *
 * scale_inv holds E8M0 scaling factors that are packed by batch and
 * GEMM-swizzled.
 */
struct PackedMXFP8Operand {
  TensorWrapper data;
  at::Tensor scale_inv;
  TensorWrapper scale_inv_tensor;
};

/* Pack MXFP8 scales for strided batched GEMM
 *
 * The operand is a batch of row-major matrices, with the same
 * batch_dim convention as nvte_cublas_gemm_strided_batched. As a
 * special case, 2D data with batch_dim=-2 is always interpreted as a
 * [rows, batch_size*cols] view of a [rows, batch_size, cols] tensor.
 * Quantizing with this view keeps MXFP8 column-wise scaling blocks
 * from mixing batch entries. A 2D [batch_size, cols] tensor (one row
 * per batch entry) has the same layout with batch_dim=0, so callers
 * should pass batch_dim=0 or a 3D tensor in that case.
 */
PackedMXFP8Operand pack_mxfp8_operand(py::handle operand, const TensorWrapper& operand_tensor,
                                      bool rowwise, int64_t batch_dim, int64_t batch_size,
                                      const char* name) {
  NVTE_CHECK(!operand_tensor.get_with_gemm_swizzled_scales(),
             "strided_batched_gemm expects compact MXFP8 scales for ", name, ".");

  // Data and compact scales
  const char* data_attr = rowwise ? "_rowwise_data" : "_columnwise_data";
  const char* scale_attr = rowwise ? "_rowwise_scale_inv" : "_columnwise_scale_inv";
  const py::object data_py = operand.attr(data_attr);
  const py::object scale_py = operand.attr(scale_attr);
  NVTE_CHECK(!data_py.is_none() && !scale_py.is_none(), "MXFP8 strided_batched_gemm requires ",
             rowwise ? "row-wise" : "column-wise", " data and scales for ", name, ".");
  const at::Tensor data = data_py.cast<at::Tensor>();
  const at::Tensor scale_inv = scale_py.cast<at::Tensor>();
  NVTE_CHECK(data.scalar_type() == torch::kUInt8 && scale_inv.scalar_type() == torch::kUInt8,
             "MXFP8 strided_batched_gemm expects byte data and E8M0 scales for ", name, ".");
  NVTE_CHECK(data.is_contiguous() && scale_inv.is_contiguous(),
             "MXFP8 strided_batched_gemm requires contiguous ", name, " data and scales.");
  NVTE_CHECK(data.dim() >= 2, "MXFP8 strided_batched_gemm requires at least 2D data for ", name,
             ".");

  // Logical 3D shape
  const bool batch_in_features = batch_dim == -2 && data.dim() == 2;
  int64_t rows = 0;
  int64_t cols = data.size(-1);
  if (batch_in_features) {
    NVTE_CHECK(cols % batch_size == 0, "MXFP8 ", name, " with shape ", data.sizes(),
               " and batch_dim=-2 is interpreted as a [rows, batch_size*cols] view, but its ",
               "last dim is not divisible by batch_size=", batch_size,
               ". For a [batch_size, cols] tensor, use batch_dim=0.");
    rows = data.size(0);
    cols /= batch_size;
  } else {
    NVTE_CHECK(data.size(batch_dim) == batch_size, "MXFP8 ", name, " has shape ", data.sizes(),
               ", which doesn't match batch_size=", batch_size, " at batch_dim=", batch_dim, ".");
    NVTE_CHECK(rowwise || batch_dim == 0, "Column-wise MXFP8 ", name,
               " with batch_dim=-2 must be quantized as a 2D [rows, batch_size*cols] view.");
    rows = data.numel() / (batch_size * cols);
  }
  const std::vector<size_t> logical_shape =
      batch_dim == 0
          ? std::vector<size_t>{static_cast<size_t>(batch_size), static_cast<size_t>(rows),
                                static_cast<size_t>(cols)}
          : std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(batch_size),
                                static_cast<size_t>(cols)};
  const auto input_data =
      rowwise ? operand_tensor.get_rowwise_data() : operand_tensor.get_columnwise_data();

  // Pack and swizzle scales
  TensorWrapper compact_tensor(NVTE_MXFP8_1D_SCALING);
  PackedMXFP8Operand packed;
  int64_t output_numel = 0;
  if (rowwise) {
    NVTE_CHECK(cols % 32 == 0, "Row-wise MXFP8 ", name, " column count must be divisible by 32.");
    output_numel = batch_size * static_cast<int64_t>(roundup(rows, 128) * roundup(cols / 32, 4));
    compact_tensor.set_rowwise_data(input_data.data_ptr, static_cast<DType>(input_data.dtype),
                                    logical_shape);
    compact_tensor.set_rowwise_scale_inv(scale_inv.data_ptr(), DType::kFloat8E8M0,
                                         getTensorShape(scale_inv));
  } else {
    NVTE_CHECK(rows % 32 == 0, "Column-wise MXFP8 ", name, " row count must be divisible by 32.");
    output_numel = batch_size * static_cast<int64_t>(roundup(rows / 32, 4) * roundup(cols, 128));
    compact_tensor.set_columnwise_data(input_data.data_ptr, static_cast<DType>(input_data.dtype),
                                       logical_shape);
    compact_tensor.set_columnwise_scale_inv(scale_inv.data_ptr(), DType::kFloat8E8M0,
                                            getTensorShape(scale_inv));
  }
  packed.data = makeTransformerEngineTensor(input_data.data_ptr, logical_shape,
                                            static_cast<DType>(input_data.dtype));
  packed.scale_inv = at::empty({output_numel}, scale_inv.options());
  packed.scale_inv_tensor = makeTransformerEngineTensor(
      packed.scale_inv.data_ptr(), getTensorShape(packed.scale_inv), DType::kFloat8E8M0);
  const int64_t pack_batch_dim = batch_dim == 0 ? 0 : 1;
  NVTE_SCOPED_GIL_RELEASE({
    if (rowwise) {
      nvte_pack_mxfp8_scales_for_batched_gemm(compact_tensor.data(), packed.scale_inv_tensor.data(),
                                              pack_batch_dim, static_cast<int>(batch_in_features),
                                              at::cuda::getCurrentCUDAStream());
    } else {
      nvte_pack_mxfp8_columnwise_scales_for_batched_gemm(
          compact_tensor.data(), packed.scale_inv_tensor.data(), pack_batch_dim,
          at::cuda::getCurrentCUDAStream());
    }
  });
  return packed;
}

}  // namespace

at::Tensor strided_batched_gemm(py::handle A, bool transa, int64_t batch_dim_a, py::handle B,
                                bool transb, int64_t batch_dim_b, at::Tensor D, int64_t batch_dim_d,
                                at::Tensor workspace, bool accumulate, int math_sm_count,
                                float alpha, std::optional<float> beta) {
  NVTE_CHECK(!A.is_none(), "Tensor A has not been provided");
  NVTE_CHECK(!B.is_none(), "Tensor B has not been provided");
  for (const auto batch_dim : {batch_dim_a, batch_dim_b, batch_dim_d}) {
    NVTE_CHECK(batch_dim == 0 || batch_dim == -2,
               "strided_batched_gemm supports batch_dim=0 or batch_dim=-2 (got ", batch_dim, ").");
  }
  NVTE_CHECK(D.is_cuda(), "Output tensor D must be on CUDA.");
  NVTE_CHECK(D.is_contiguous(), "Output tensor D must be contiguous.");
  NVTE_CHECK(D.dim() >= 2, "Output tensor D must have at least 2 dims.");
  NVTE_CHECK(workspace.is_cuda(), "cuBLASLt workspace must be on CUDA.");
  NVTE_CHECK(workspace.device() == D.device(),
             "cuBLASLt workspace must be on the same device as D.");
  NVTE_CHECK(workspace.is_contiguous(), "cuBLASLt workspace must be contiguous.");

  at::cuda::CUDAGuard device_guard(D.device());

  if (accumulate) {
    beta = beta.value_or(1.0f);
  } else {
    beta = beta.value_or(0.0f);
    NVTE_CHECK(beta.value() == 0.0f,
               "Trying to use non-zero beta while not accumulating into D tensor.");
  }
  TensorWrapper A_tensor = detail::make_gemm_operand(A, transa);
  TensorWrapper B_tensor = detail::make_gemm_operand(B, !transb);
  TensorWrapper D_tensor = makeTransformerEngineTensor(D);
  auto te_workspace = makeTransformerEngineTensor(
      workspace.data_ptr(), std::vector<size_t>{workspace.nbytes()}, DType::kByte);
  NVTE_CHECK(is_high_precision_dtype(D_tensor.dtype()),
             "strided_batched_gemm currently expects a high-precision output tensor.");

  const bool high_precision_inputs =
      is_high_precision_dtype(A_tensor.dtype()) && is_high_precision_dtype(B_tensor.dtype());
  const bool mxfp8_inputs = A_tensor.scaling_mode() == NVTE_MXFP8_1D_SCALING &&
                            B_tensor.scaling_mode() == NVTE_MXFP8_1D_SCALING &&
                            is_fp8_dtype(A_tensor.dtype()) && is_fp8_dtype(B_tensor.dtype());
  NVTE_CHECK(high_precision_inputs || mxfp8_inputs,
             "strided_batched_gemm supports only high-precision or MXFP8 A and B tensor pairs.");
  auto check_buffer = [&](const at::Tensor& tensor, const char* name) {
    NVTE_CHECK(tensor.is_cuda() && tensor.device() == D.device(), "strided_batched_gemm requires ",
               name, " on the same CUDA device as D.");
    NVTE_CHECK(tensor.is_contiguous(), "strided_batched_gemm requires contiguous ", name, ".");
  };
  auto check_operand = [&](py::handle operand, bool rowwise, const char* name) {
    if (high_precision_inputs) {
      check_buffer(operand.cast<at::Tensor>(), name);
    } else {
      const py::object data = operand.attr(rowwise ? "_rowwise_data" : "_columnwise_data");
      const py::object scales =
          operand.attr(rowwise ? "_rowwise_scale_inv" : "_columnwise_scale_inv");
      NVTE_CHECK(!data.is_none() && !scales.is_none(),
                 "MXFP8 strided_batched_gemm requires data and scales for ", name, ".");
      check_buffer(data.cast<at::Tensor>(), name);
      check_buffer(scales.cast<at::Tensor>(), name);
    }
  };
  // Validate both operands before either scale-packing kernel is launched.
  check_operand(A, transa, "A data and scales");
  check_operand(B, !transb, "B data and scales");

  transformer_engine::MatmulConfigWrapper config;
  config.set_sm_count(math_sm_count);

  if (mxfp8_inputs) {
    // MXFP8 scales are along the reduction dim, so pack the
    // row-wise scales for TN layouts and column-wise otherwise.
    const int64_t batch_size = D.size(batch_dim_d);
    NVTE_CHECK(batch_size > 0, "MXFP8 strided_batched_gemm requires a non-empty batch.");
    const auto packed_A = pack_mxfp8_operand(A, A_tensor, transa, batch_dim_a, batch_size, "A");
    const auto packed_B = pack_mxfp8_operand(B, B_tensor, !transb, batch_dim_b, batch_size, "B");
    NVTE_SCOPED_GIL_RELEASE({
      nvte_cublas_gemm_strided_batched_mxfp8(
          transa, transb, &alpha, packed_A.data.data(), packed_A.scale_inv_tensor.data(),
          batch_dim_a, packed_B.data.data(), packed_B.scale_inv_tensor.data(), batch_dim_b,
          &beta.value(), D_tensor.data(), D_tensor.data(), batch_dim_d, te_workspace.data(), config,
          at::cuda::getCurrentCUDAStream());
    });
  } else {
    NVTE_SCOPED_GIL_RELEASE({
      nvte_cublas_gemm_strided_batched(transa, transb, &alpha, A_tensor.data(), batch_dim_a,
                                       B_tensor.data(), batch_dim_b, &beta.value(), D_tensor.data(),
                                       D_tensor.data(), batch_dim_d, te_workspace.data(), config,
                                       at::cuda::getCurrentCUDAStream());
    });
  }
  return D;
}

void te_atomic_gemm(at::Tensor A, at::Tensor A_scale_inverse, DType A_type,
                    std::vector<int64_t> A_scaling_mode, bool transa, at::Tensor B,
                    at::Tensor B_scale_inverse, DType B_type, std::vector<int64_t> B_scaling_mode,
                    bool transb, at::Tensor D, at::Tensor D_scale, DType D_type, at::Tensor D_amax,
                    at::Tensor bias, DType bias_type, at::Tensor pre_gelu_out, bool grad,
                    at::Tensor workspace, size_t workspaceSize, bool accumulate, int math_sm_count,
                    int m_split, int n_split, bool gemm_producer, at::Tensor counter) {
  // Ensure that cublasLt handle is created on the correct device,
  // overriding torch.cuda.set_device calls from user side.
  // Assumes all tensors passed are on the same device.
  at::cuda::CUDAGuard device_guard(workspace.device());

  // TODO: Handle scaling modes
  NVTEScalingMode nvte_scaling_modeA = NVTE_DELAYED_TENSOR_SCALING;
  NVTEScalingMode nvte_scaling_modeB = NVTE_DELAYED_TENSOR_SCALING;

  auto te_A = makeTransformerEngineTensor(
      A.data_ptr(), {static_cast<size_t>(A.size(0)), static_cast<size_t>(A.size(1))}, A_type,
      nullptr, nullptr, A_scale_inverse.data_ptr(), getTensorShape(A_scale_inverse),
      nvte_scaling_modeA);
  auto te_B = makeTransformerEngineTensor(
      B.data_ptr(), {static_cast<size_t>(B.size(0)), static_cast<size_t>(B.size(1))}, B_type,
      nullptr, nullptr, B_scale_inverse.data_ptr(), getTensorShape(B_scale_inverse),
      nvte_scaling_modeB);
  // TODO: D_scale_inv cannot be nullptr when D_type is FP8.
  auto te_D = makeTransformerEngineTensor(
      D.data_ptr(),
      std::vector<size_t>{static_cast<size_t>(D.size(0)), static_cast<size_t>(D.size(1))}, D_type,
      D_amax.data_ptr(), D_scale.data_ptr(), nullptr);
  auto te_bias = makeTransformerEngineTensor(
      bias.data_ptr(), std::vector<size_t>{static_cast<size_t>(bias.size(0))}, bias_type);
  auto te_counter = makeTransformerEngineTensor(
      counter.data_ptr(), std::vector<size_t>{static_cast<size_t>(counter.size(0))}, DType::kInt32);

  const auto gelu_shape = pre_gelu_out.data_ptr() == nullptr
                              ? std::vector<size_t>{static_cast<size_t>(pre_gelu_out.size(0))}
                              : std::vector<size_t>{static_cast<size_t>(pre_gelu_out.size(0)),
                                                    static_cast<size_t>(pre_gelu_out.size(1))};
  auto te_pre_gelu_out = makeTransformerEngineTensor(
      pre_gelu_out.data_ptr(), gelu_shape, GetTransformerEngineDType(pre_gelu_out.scalar_type()));
  auto te_workspace = makeTransformerEngineTensor(workspace.data_ptr(),
                                                  std::vector<size_t>{workspaceSize}, DType::kByte);

  NVTE_SCOPED_GIL_RELEASE({
    nvte_cublas_atomic_gemm(te_A.data(), te_B.data(), te_D.data(), te_bias.data(),
                            te_pre_gelu_out.data(), transa, transb, grad, te_workspace.data(),
                            accumulate, math_sm_count, m_split, n_split, gemm_producer,
                            te_counter.data(), at::cuda::getCurrentCUDAStream());
  });
}

std::optional<std::vector<at::Tensor>> te_general_grouped_gemm(
    std::vector<py::handle> A, bool transa, std::vector<py::handle> B, bool transb,
    std::optional<std::vector<at::Tensor>> D, DType D_type, std::vector<int64_t> m_splits,
    std::vector<at::Tensor> bias, DType bias_type, bool single_output,
    std::vector<at::Tensor> pre_gelu_out, bool grad,
    std::optional<std::vector<at::Tensor>> workspace, size_t workspaceSize, bool accumulate,
    int math_sm_count) {
  if (single_output && D == std::nullopt) {
    NVTE_ERROR("not implemented, D should be allocated for single output case.");
  }

  NVTE_CHECK(!A.empty(), "Grouped GEMM expects at least one operand");
  at::cuda::CUDAGuard device_guard(gemm_device(A[0]));

  const size_t num_workspaces = nvte_get_num_compute_streams();
  NVTE_CHECK(!workspace || workspace->size() == num_workspaces,
             "Grouped GEMM expects one workspace per compute stream");
  if (workspace) {
    for (const auto& buffer : *workspace) {
      check_workspace(buffer, workspaceSize, device_guard.current_device());
    }
  } else {
    NVTE_CHECK(workspaceSize == 0, "workspace_size must be zero when workspace is None");
    workspaceSize = cublas_workspace_bytes(device_guard.current_device().index());
  }

  void* output_data_ptr = nullptr;
  if (single_output) {
    output_data_ptr = (*D)[0].data_ptr();
  }

  std::vector<TensorWrapper> te_A_wrappers, te_B_wrappers, te_D_wrappers, te_bias_wrappers,
      te_pre_gelu_out_wrappers;
  std::vector<at::Tensor> D_vectors;
  for (size_t i = 0; i < A.size(); i++) {
    auto te_A = detail::make_gemm_operand(A[i], transa);
    auto te_B = detail::make_gemm_operand(B[i], !transb);

    // if there is single output
    at::Tensor out_tensor;
    auto size_t_shape =
        pytorch::detail::getGemmOutputShape(te_A.shape(), transa, te_B.shape(), transb);
    bool D_numel_is_zero = false;
    std::vector<int64_t> D_shape;
    for (size_t t : size_t_shape) {
      D_shape.push_back(t);
      if (t == 0) {
        D_numel_is_zero = true;
      }
    }
    auto dtype = GetATenDType(D_type);
    auto opts = torch::TensorOptions().dtype(dtype).device(torch::kCUDA);
    if (single_output) {
      if (output_data_ptr == nullptr) {
        out_tensor = at::empty(D_shape, opts);
      } else {
        // We need to check !D_numel_is_zero because if the final input portion has zero elements,
        // output_data_ptr would point beyond the allocated memory of D. This would cause
        // at::from_blob to fail as it would reference memory not allocated by CUDA.
        if (!D_numel_is_zero) {
          out_tensor = at::from_blob(output_data_ptr, D_shape, opts);
        }
      }
      char* char_ptr = reinterpret_cast<char*>(output_data_ptr);
      char_ptr += D_shape[0] * D_shape[1] * (*D)[0].element_size();
      output_data_ptr = reinterpret_cast<void*>(char_ptr);
      D_vectors.emplace_back(out_tensor);
    } else {
      if (D == std::nullopt) {
        auto opts = torch::TensorOptions().dtype(dtype).device(torch::kCUDA);
        out_tensor = at::empty(D_shape, opts);
        D_vectors.emplace_back(out_tensor);
      } else {
        out_tensor = (*D)[i];
      }
    }

    if (te_A.numel() == 0 || te_B.numel() == 0) {
      if (out_tensor.numel() != 0 && !accumulate) out_tensor.zero_();
      if (bias[i].numel() != 0 && grad) {
        bias[i].zero_();
      }
      if (pre_gelu_out[i].numel() != 0) pre_gelu_out[i].zero_();
      continue;
    }

    auto te_D = makeTransformerEngineTensor(out_tensor);
    auto te_bias = makeTransformerEngineTensor(bias[i]);
    auto te_pre_gelu_out = makeTransformerEngineTensor(pre_gelu_out[i]);

    const auto gelu_shape = pre_gelu_out[i].data_ptr() == nullptr
                                ? std::vector<size_t>{static_cast<size_t>(te_pre_gelu_out.size(0))}
                                : std::vector<size_t>{static_cast<size_t>(te_pre_gelu_out.size(0)),
                                                      static_cast<size_t>(te_pre_gelu_out.size(1))};

    DType gelu_type = bias_type;
    te_pre_gelu_out =
        makeTransformerEngineTensor(get_data_ptr(pre_gelu_out[i]), gelu_shape, gelu_type);

    te_A_wrappers.emplace_back(std::move(te_A));
    te_B_wrappers.emplace_back(std::move(te_B));
    te_D_wrappers.emplace_back(std::move(te_D));
    te_bias_wrappers.emplace_back(std::move(te_bias));
    te_pre_gelu_out_wrappers.emplace_back(std::move(te_pre_gelu_out));
  }

  if (te_A_wrappers.empty()) {
    return bias;
  }

  // Keep the swizzled scaling factor tensors alive during the GEMM.
  std::vector<std::optional<at::Tensor>> swizzled_scale_inverses_list;

  // Optionally swizzle the scaling factors
  swizzled_scale_inverses_list.emplace_back(
      multi_tensor_swizzle_scales_for_gemm(te_A_wrappers, transa, !transa));
  swizzled_scale_inverses_list.emplace_back(
      multi_tensor_swizzle_scales_for_gemm(te_B_wrappers, !transb, transb));

  // Emulate the FP8 block scaling recipe with MXFP8 on Blackwell and newer
  // as it is not natively supported by cublasLt
  if (transformer_engine::cuda::sm_arch() >= 100) {
    // Check if is using FP8 block scaling
    bool exists_tensor_using_fp8_block_scaling = false;
    bool exists_tensor_not_using_fp8_block_scaling = false;
    for (const auto& tensor_wrappers : {&te_A_wrappers, &te_B_wrappers}) {
      for (const TensorWrapper& tensor : *tensor_wrappers) {
        const NVTEScalingMode scaling_mode = tensor.scaling_mode();
        if (scaling_mode == NVTE_BLOCK_SCALING_1D || scaling_mode == NVTE_BLOCK_SCALING_2D)
          exists_tensor_using_fp8_block_scaling = true;
        else
          exists_tensor_not_using_fp8_block_scaling = true;
      }
    }
    if (exists_tensor_using_fp8_block_scaling) {
      NVTE_CHECK(!exists_tensor_not_using_fp8_block_scaling,
                 "Either all tensors or no tensor must be FP8 block scaling tensors");
      // Convert tensors to mxfp8 and swizzle their scaling factors
      swizzled_scale_inverses_list.emplace_back(
          convert_block_scaling_to_mxfp8_tensors(te_A_wrappers, transa));
      swizzled_scale_inverses_list.emplace_back(
          convert_block_scaling_to_mxfp8_tensors(te_B_wrappers, !transb));
      // Use TN GEMM to avoid having to transpose data.
      transa = true;
      transb = false;
    }
  }

  std::vector<NVTETensor> te_A_vector, te_B_vector, te_D_vector, te_bias_vector,
      te_pre_gelu_out_vector;
  for (size_t i = 0; i < te_A_wrappers.size(); i++) {
    te_A_vector.emplace_back(te_A_wrappers[i].data());
    te_B_vector.emplace_back(te_B_wrappers[i].data());
    te_D_vector.emplace_back(te_D_wrappers[i].data());
    te_bias_vector.emplace_back(te_bias_wrappers[i].data());
    te_pre_gelu_out_vector.emplace_back(te_pre_gelu_out_wrappers[i].data());
  }

  std::vector<NVTETensor> te_workspace_vector;
  std::vector<TensorWrapper> te_workspace_wrappers;
  c10::DataPtr workspace_owner;
  if (!workspace) {
    workspace_owner =
        c10::cuda::CUDACachingAllocator::get()->allocate(workspaceSize * num_workspaces);
  }
  for (size_t i = 0; i < num_workspaces; i++) {
    void* data = workspace ? (*workspace)[i].data_ptr()
                           : static_cast<char*>(workspace_owner.get()) + i * workspaceSize;
    auto wsp = makeTransformerEngineTensor(data, std::vector<size_t>{workspaceSize}, DType::kByte);
    te_workspace_vector.emplace_back(wsp.data());
    te_workspace_wrappers.emplace_back(std::move(wsp));
  }

  // For now, we only have multi-stream cublas backend.
  NVTE_SCOPED_GIL_RELEASE({
    nvte_multi_tensor_gemm(te_A_vector.data(), te_B_vector.data(), te_D_vector.data(),
                           te_bias_vector.data(), te_pre_gelu_out_vector.data(), te_A_vector.size(),
                           transa, transb, grad, te_workspace_vector.data(), accumulate,
                           math_sm_count, at::cuda::getCurrentCUDAStream());
  });
  return bias;
}

py::object te_general_grouped_gemm_for_grouped_tensor(
    py::handle A, bool transa, py::handle B, bool transb, py::handle D, py::object bias,
    std::optional<at::Tensor> bias_scale, std::optional<at::Tensor> alpha,
    std::optional<at::Tensor> beta, at::Tensor workspace_setup, at::Tensor workspace_cublas,
    int math_sm_count, bool accumulate) {
  using namespace transformer_engine::pytorch::detail;

  init_extension();

  // Ensure that cublasLt handle is created on the correct device,
  // overriding torch.cuda.set_device calls from user side.
  // Assumes all tensors passed are on the same device.
  at::cuda::CUDAGuard device_guard(workspace_cublas.device());

  auto grouped_A = make_grouped_gemm_operand(A, transa);
  auto grouped_B = make_grouped_gemm_operand(B, !transb);
  auto grouped_D = GroupedTensorFromPyTorchGroupedTensor(D);

  const size_t num_tensors = grouped_A.num_tensors();
  NVTE_CHECK(num_tensors > 0, "Grouped GEMM requires non-empty inputs.");
  NVTE_CHECK(grouped_B.num_tensors() == num_tensors,
             "Grouped GEMM requires A and B to have the same num_tensors.");
  NVTE_CHECK(grouped_D.num_tensors() == num_tensors,
             "Grouped GEMM requires D to have the same num_tensors as inputs.");

  auto gemm_config = prepare_grouped_gemm_config(alpha, beta, accumulate, workspace_setup,
                                                 workspace_cublas, num_tensors, math_sm_count);

  [[maybe_unused]] auto swizzled_scales_A =
      maybe_swizzle_grouped_tensor(grouped_A, transa, !transa);
  [[maybe_unused]] auto swizzled_scales_B =
      maybe_swizzle_grouped_tensor(grouped_B, !transb, transb);

  // Emulate the FP8 block scaling recipe with MXFP8 on Blackwell and newer as it is not
  // natively supported by cublasLt grouped GEMM (mirrors generic_gemm).
  // Keep the converted scaling factor tensors alive during the GEMM.
  std::vector<at::Tensor> mxfp8_emulation_scales;
  if (needs_fp8_block_scaling_emulation({grouped_A.scaling_mode(), grouped_B.scaling_mode()})) {
    mxfp8_emulation_scales.emplace_back(
        convert_grouped_block_scaling_to_mxfp8_tensor(grouped_A, transa));
    mxfp8_emulation_scales.emplace_back(
        convert_grouped_block_scaling_to_mxfp8_tensor(grouped_B, !transb));
    // Use TN GEMM to avoid having to transpose data.
    transa = true;
    transb = false;
  }

  NVTE_SCOPED_GIL_RELEASE({
    nvte_grouped_gemm(grouped_A.data(), transa, grouped_B.data(), transb, grouped_D.data(),
                      grouped_D.data(), gemm_config.te_alpha.data(), gemm_config.te_beta.data(),
                      gemm_config.te_workspace_setup.data(), gemm_config.te_workspace_cublas.data(),
                      gemm_config.matmul_config.has_value()
                          ? static_cast<NVTEGroupedMatmulConfig>(*gemm_config.matmul_config)
                          : nullptr,
                      at::cuda::getCurrentCUDAStream());
  });

  if (!bias.is_none()) {
    auto grouped_bias = GroupedTensorFromPyTorchGroupedTensor(bias);
    if (bias_scale.has_value()) {
      auto te_bias_scale = makeTransformerEngineTensor(*bias_scale);
      NVTE_SCOPED_GIL_RELEASE({
        nvte_grouped_scaled_bias_add(grouped_D.data(), grouped_bias.data(), te_bias_scale.data(),
                                     at::cuda::getCurrentCUDAStream());
      });
    } else {
      NVTE_SCOPED_GIL_RELEASE({
        nvte_grouped_bias_add(grouped_D.data(), grouped_bias.data(),
                              at::cuda::getCurrentCUDAStream());
      });
    }
  }

  return py::reinterpret_borrow<py::object>(D);
}

py::object te_general_grouped_gemm_for_discrete_in(
    py::handle A, bool transa, py::handle B, bool transb, py::handle D, py::object bias,
    std::optional<at::Tensor> bias_scale, std::optional<at::Tensor> alpha,
    std::optional<at::Tensor> beta, at::Tensor workspace_setup, at::Tensor workspace_cublas,
    int math_sm_count, bool accumulate) {
  using namespace transformer_engine::pytorch::detail;

  init_extension();

  // Ensure that cublasLt handle is created on the correct device,
  // overriding torch.cuda.set_device calls from user side.
  // Assumes all tensors passed are on the same device.
  at::cuda::CUDAGuard device_guard(workspace_cublas.device());

  auto grouped_B = make_grouped_gemm_operand(B, !transb);
  auto grouped_D = GroupedTensorFromPyTorchGroupedTensor(D);

  const auto A_list = py::cast<std::vector<py::object>>(A);
  const size_t num_tensors = grouped_B.num_tensors();
  NVTE_CHECK(num_tensors > 0, "Grouped GEMM requires non-empty inputs.");
  NVTE_CHECK(A_list.size() == num_tensors,
             "Grouped GEMM requires A_list to have num_tensors elements.");
  NVTE_CHECK(grouped_D.num_tensors() == num_tensors,
             "Grouped GEMM requires D to have the same num_tensors as inputs.");

  auto gemm_config = prepare_grouped_gemm_config(alpha, beta, accumulate, workspace_setup,
                                                 workspace_cublas, num_tensors, math_sm_count);

  std::vector<TensorWrapper> te_A_wrappers;
  std::vector<NVTETensor> te_A_vector;
  te_A_wrappers.reserve(num_tensors);
  te_A_vector.reserve(num_tensors);
  for (const auto& tensor : A_list) {
    te_A_wrappers.emplace_back(detail::make_gemm_operand(tensor, transa));
    te_A_vector.emplace_back(te_A_wrappers.back().data());
  }

  std::vector<std::optional<at::Tensor>> swizzled_scale_inverses_list;
  swizzled_scale_inverses_list.emplace_back(
      multi_tensor_swizzle_scales_for_gemm(te_A_wrappers, transa, !transa));

  [[maybe_unused]] auto swizzled_scales_B =
      maybe_swizzle_grouped_tensor(grouped_B, !transb, transb);

  // Emulate the FP8 block scaling recipe with MXFP8 on Blackwell and newer as it is not
  // natively supported by cublasLt grouped GEMM (mirrors generic_gemm).
  std::vector<NVTEScalingMode> operand_modes{grouped_B.scaling_mode()};
  for (const auto& A_tensor : te_A_wrappers) {
    operand_modes.push_back(A_tensor.scaling_mode());
  }
  // Keep the converted scaling factor tensors alive during the GEMM.
  std::vector<at::Tensor> mxfp8_emulation_scales;
  if (needs_fp8_block_scaling_emulation(operand_modes)) {
    mxfp8_emulation_scales.emplace_back(
        convert_block_scaling_to_mxfp8_tensors(te_A_wrappers, transa));
    mxfp8_emulation_scales.emplace_back(
        convert_grouped_block_scaling_to_mxfp8_tensor(grouped_B, !transb));
    // The wrappers were replaced in place, so refresh the raw handles passed to the GEMM.
    for (size_t i = 0; i < te_A_wrappers.size(); ++i) {
      te_A_vector[i] = te_A_wrappers[i].data();
    }
    // Use TN GEMM to avoid having to transpose data.
    transa = true;
    transb = false;
  }

  NVTE_SCOPED_GIL_RELEASE({
    nvte_grouped_gemm_with_discrete_inputA(
        te_A_vector.data(), num_tensors, transa, grouped_B.data(), transb, grouped_D.data(),
        grouped_D.data(), gemm_config.te_alpha.data(), gemm_config.te_beta.data(),
        gemm_config.te_workspace_setup.data(), gemm_config.te_workspace_cublas.data(),
        gemm_config.matmul_config.has_value()
            ? static_cast<NVTEGroupedMatmulConfig>(*gemm_config.matmul_config)
            : nullptr,
        at::cuda::getCurrentCUDAStream());
  });

  if (!bias.is_none()) {
    auto grouped_bias = GroupedTensorFromPyTorchGroupedTensor(bias);
    if (bias_scale.has_value()) {
      auto te_bias_scale = makeTransformerEngineTensor(*bias_scale);
      NVTE_SCOPED_GIL_RELEASE({
        nvte_grouped_scaled_bias_add(grouped_D.data(), grouped_bias.data(), te_bias_scale.data(),
                                     at::cuda::getCurrentCUDAStream());
      });
    } else {
      NVTE_SCOPED_GIL_RELEASE({
        nvte_grouped_bias_add(grouped_D.data(), grouped_bias.data(),
                              at::cuda::getCurrentCUDAStream());
      });
    }
  }

  return py::reinterpret_borrow<py::object>(D);
}

py::object te_general_grouped_gemm_for_discrete_out(
    py::handle A, bool transa, py::handle B, bool transb, py::handle D, py::object bias,
    std::optional<at::Tensor> bias_scale, std::optional<at::Tensor> alpha,
    std::optional<at::Tensor> beta, at::Tensor workspace_setup, at::Tensor workspace_cublas,
    int math_sm_count, bool accumulate) {
  using namespace transformer_engine::pytorch::detail;

  init_extension();

  // Ensure that cublasLt handle is created on the correct device,
  // overriding torch.cuda.set_device calls from user side.
  // Assumes all tensors passed are on the same device.
  at::cuda::CUDAGuard device_guard(workspace_cublas.device());

  NVTE_CHECK(bias.is_none(), "Bias is not supported for discrete output grouped GEMM.");

  auto grouped_A = make_grouped_gemm_operand(A, transa);
  auto grouped_B = make_grouped_gemm_operand(B, !transb);

  const auto D_list = py::cast<std::vector<py::object>>(D);
  const size_t num_tensors = grouped_A.num_tensors();
  NVTE_CHECK(num_tensors > 0, "Grouped GEMM requires non-empty inputs.");
  NVTE_CHECK(grouped_B.num_tensors() == num_tensors,
             "Grouped GEMM requires A and B to have the same num_tensors.");
  NVTE_CHECK(D_list.size() == num_tensors,
             "Grouped GEMM requires D_list to have num_tensors elements.");

  auto gemm_config = prepare_grouped_gemm_config(alpha, beta, accumulate, workspace_setup,
                                                 workspace_cublas, num_tensors, math_sm_count);

  std::vector<TensorWrapper> te_D_wrappers;
  std::vector<NVTETensor> te_D_vector;
  te_D_wrappers.reserve(num_tensors);
  te_D_vector.reserve(num_tensors);
  const auto none = py::none();
  for (const auto& tensor : D_list) {
    te_D_wrappers.emplace_back(makeTransformerEngineTensor(tensor, none));
    te_D_vector.emplace_back(te_D_wrappers.back().data());
  }

  [[maybe_unused]] auto swizzled_scales_A =
      maybe_swizzle_grouped_tensor(grouped_A, transa, !transa);
  [[maybe_unused]] auto swizzled_scales_B =
      maybe_swizzle_grouped_tensor(grouped_B, !transb, transb);

  // Emulate the FP8 block scaling recipe with MXFP8 on Blackwell and newer as it is not
  // natively supported by cublasLt grouped GEMM (mirrors generic_gemm).
  // Keep the converted scaling factor tensors alive during the GEMM.
  std::vector<at::Tensor> mxfp8_emulation_scales;
  if (needs_fp8_block_scaling_emulation({grouped_A.scaling_mode(), grouped_B.scaling_mode()})) {
    mxfp8_emulation_scales.emplace_back(
        convert_grouped_block_scaling_to_mxfp8_tensor(grouped_A, transa));
    mxfp8_emulation_scales.emplace_back(
        convert_grouped_block_scaling_to_mxfp8_tensor(grouped_B, !transb));
    // Use TN GEMM to avoid having to transpose data.
    transa = true;
    transb = false;
  }

  NVTE_SCOPED_GIL_RELEASE({
    nvte_grouped_gemm_with_discrete_out(
        grouped_A.data(), transa, grouped_B.data(), transb, te_D_vector.data(), num_tensors,
        te_D_vector.data(), num_tensors, gemm_config.te_alpha.data(), gemm_config.te_beta.data(),
        gemm_config.te_workspace_setup.data(), gemm_config.te_workspace_cublas.data(),
        gemm_config.matmul_config.has_value()
            ? static_cast<NVTEGroupedMatmulConfig>(*gemm_config.matmul_config)
            : nullptr,
        at::cuda::getCurrentCUDAStream());
  });

  return py::reinterpret_borrow<py::object>(D);
}
}  // namespace transformer_engine::pytorch
