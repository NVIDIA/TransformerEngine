/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../extensions.h"

namespace transformer_engine::pytorch {

void nvfp4_2d_compute_partial_amax(const at::Tensor& tensor, at::Tensor amax, size_t h, size_t w,
                                   size_t start_offset, size_t block_len) {
  TORCH_CHECK(block_len == 16, "Currently only block_len = 16 is supported for NVFP4 2D");
  TORCH_CHECK(amax.dim() == 2, "amax must be a 2D tensor");
  TORCH_CHECK(amax.scalar_type() == at::ScalarType::Float, "amax must be a float tensor");
  TORCH_CHECK(tensor.scalar_type() == at::ScalarType::Float ||
                  tensor.scalar_type() == at::ScalarType::BFloat16,
              "tensor must be a float or bfloat16 tensor");

  const TensorWrapper tensor_cu = makeTransformerEngineTensor(tensor.contiguous());
  TensorWrapper amax_cu = makeTransformerEngineTensor(amax);

  nvte_nvfp4_2d_compute_partial_amax(tensor_cu.data(), amax_cu.data(), h, w, amax.stride(0),
                                     amax.stride(1), start_offset, block_len,
                                     at::cuda::getCurrentCUDAStream());
}

void nvfp4_2d_partial_cast(const at::Tensor& inp, py::handle out, const at::Tensor& scale,
                           const at::Tensor& global_scale, size_t h, size_t w, size_t start_offset,
                           size_t block_len, const DType scale_dtype) {
  TORCH_CHECK(block_len == 16, "Currently only block_len = 16 is supported for NVFP4 2D");
  TORCH_CHECK(scale.dim() == 2, "scale must be a 2D tensor");
  TORCH_CHECK(scale.scalar_type() == at::ScalarType::Byte,
              "scale must contain encoded NVFP4 inverse scales in uint8 storage");
  TORCH_CHECK(scale.is_contiguous(), "scale must be contiguous");
  TORCH_CHECK(global_scale.numel() == 1, "global_scale must be a scalar tensor");
  TORCH_CHECK(global_scale.scalar_type() == at::ScalarType::Float,
              "global_scale must be a float tensor");
  TORCH_CHECK(
      inp.scalar_type() == at::ScalarType::Float || inp.scalar_type() == at::ScalarType::BFloat16,
      "input must be a float or bfloat16 tensor");

  const auto contiguous_inp = inp.contiguous();
  const TensorWrapper inp_cu = makeTransformerEngineTensor(contiguous_inp);
  const TensorWrapper output_storage = makeTransformerEngineTensor(out, py::none());
  TensorWrapper out_shard;
  out_shard.set_rowwise_data(output_storage.dptr(), DType::kFloat4E2M1,
                             std::vector<size_t>{static_cast<size_t>(inp.numel())});
  TensorWrapper out_full(NVTE_NVFP4_1D_SCALING);
  out_full.set_rowwise_data(nullptr, DType::kFloat4E2M1, std::vector<size_t>{h, w})
      .set_rowwise_scale_inv(scale.data_ptr(), scale_dtype, getTensorShape(scale))
      .set_scale(global_scale.data_ptr(), DType::kFloat32, std::vector<size_t>{1});

  nvte_partial_cast(inp_cu.data(), out_shard.data(), out_full.data(), start_offset,
                    at::cuda::getCurrentCUDAStream());
}

namespace {

// TE tensors for a list of contiguous torch tensors; `wrappers` keeps them alive.
std::vector<NVTETensor> make_te_tensors(const std::vector<at::Tensor>& tensors,
                                        std::vector<TensorWrapper>* wrappers, const char* name) {
  std::vector<NVTETensor> out;
  out.reserve(tensors.size());
  for (const auto& t : tensors) {
    TORCH_CHECK(t.is_contiguous(), name, " tensors must be contiguous");
    wrappers->emplace_back(makeTransformerEngineTensor(t));
    out.push_back(wrappers->back().data());
  }
  return out;
}

std::vector<size_t> to_size_vector(const std::vector<int64_t>& v, size_t n, const char* name) {
  TORCH_CHECK(v.size() == n, name, " size mismatch");
  std::vector<size_t> out(n);
  for (size_t i = 0; i < n; ++i) {
    TORCH_CHECK(v[i] >= 0, name, " must not be negative");
    out[i] = static_cast<size_t>(v[i]);
  }
  return out;
}

}  // namespace

void nvfp4_2d_multi_tensor_partial_amax(const std::vector<at::Tensor>& inp_list,
                                        const std::vector<at::Tensor>& amax_list,
                                        const std::vector<int64_t>& h_list,
                                        const std::vector<int64_t>& w_list,
                                        const std::vector<int64_t>& start_offset_list,
                                        int64_t block_len, const DType cast_dtype) {
  const size_t n = inp_list.size();
  TORCH_CHECK(amax_list.size() == n, "amax_list size mismatch");
  if (n == 0) return;
  const auto h = to_size_vector(h_list, n, "h_list");
  const auto w = to_size_vector(w_list, n, "w_list");
  const auto start = to_size_vector(start_offset_list, n, "start_offset_list");
  std::vector<TensorWrapper> wrappers;
  wrappers.reserve(2 * n);
  auto inp = make_te_tensors(inp_list, &wrappers, "inp_list");
  auto amax = make_te_tensors(amax_list, &wrappers, "amax_list");
  nvte_nvfp4_2d_multi_tensor_partial_amax(
      inp.data(), amax.data(), h.data(), w.data(), start.data(), n, static_cast<size_t>(block_len),
      static_cast<NVTEDType>(cast_dtype), at::cuda::getCurrentCUDAStream());
}

void nvfp4_2d_multi_tensor_global_amax(const std::vector<at::Tensor>& block_amax_list,
                                       const std::vector<at::Tensor>& global_amax_list) {
  const size_t n = block_amax_list.size();
  TORCH_CHECK(global_amax_list.size() == n, "global_amax_list size mismatch");
  if (n == 0) return;
  std::vector<TensorWrapper> wrappers;
  wrappers.reserve(2 * n);
  auto block_amax = make_te_tensors(block_amax_list, &wrappers, "block_amax_list");
  auto global_amax = make_te_tensors(global_amax_list, &wrappers, "global_amax_list");
  nvte_nvfp4_2d_multi_tensor_global_amax(block_amax.data(), global_amax.data(), n,
                                         at::cuda::getCurrentCUDAStream());
}

void nvfp4_2d_multi_tensor_fused_scale(const std::vector<at::Tensor>& block_amax_list,
                                       const std::vector<at::Tensor>& global_amax_list,
                                       const std::vector<at::Tensor>& target_scale_list,
                                       const std::vector<at::Tensor>& target_amax_list,
                                       int64_t block_len, const DType scale_dtype) {
  const size_t n = block_amax_list.size();
  TORCH_CHECK(global_amax_list.size() == n, "global_amax_list size mismatch");
  TORCH_CHECK(target_scale_list.size() == n, "target_scale_list size mismatch");
  TORCH_CHECK(target_amax_list.size() == n, "target_amax_list size mismatch");
  if (n == 0) return;
  for (const auto& t : target_scale_list) {
    TORCH_CHECK(t.scalar_type() == at::kByte, "Target scale must be uint8 scale storage.");
  }
  std::vector<TensorWrapper> wrappers;
  wrappers.reserve(4 * n);
  auto block_amax = make_te_tensors(block_amax_list, &wrappers, "block_amax_list");
  auto global_amax = make_te_tensors(global_amax_list, &wrappers, "global_amax_list");
  auto target_scale = make_te_tensors(target_scale_list, &wrappers, "target_scale_list");
  auto target_amax = make_te_tensors(target_amax_list, &wrappers, "target_amax_list");
  nvte_nvfp4_2d_multi_tensor_fused_scale(block_amax.data(), global_amax.data(), target_scale.data(),
                                         target_amax.data(), n, static_cast<size_t>(block_len),
                                         static_cast<NVTEDType>(scale_dtype),
                                         at::cuda::getCurrentCUDAStream());
}

void nvfp4_2d_multi_tensor_partial_cast(
    const std::vector<at::Tensor>& inp_list, const std::vector<at::Tensor>& out_list,
    const std::vector<at::Tensor>& scale_list, const std::vector<at::Tensor>& global_scale_list,
    const std::vector<int64_t>& h_list, const std::vector<int64_t>& w_list,
    const std::vector<int64_t>& start_offset_list, int64_t block_len, const DType cast_dtype,
    const DType scale_dtype) {
  const size_t n = inp_list.size();
  TORCH_CHECK(out_list.size() == n, "out_list size mismatch");
  TORCH_CHECK(scale_list.size() == n, "scale_list size mismatch");
  TORCH_CHECK(global_scale_list.size() == n, "global_scale_list size mismatch");
  if (n == 0) return;
  const auto h = to_size_vector(h_list, n, "h_list");
  const auto w = to_size_vector(w_list, n, "w_list");
  const auto start = to_size_vector(start_offset_list, n, "start_offset_list");
  TORCH_CHECK(block_len == 16, "Currently only block_len = 16 is supported for NVFP4 2D");
  std::vector<TensorWrapper> wrappers;
  wrappers.reserve(3 * n);
  auto inp = make_te_tensors(inp_list, &wrappers, "inp_list");
  std::vector<NVTETensor> out_shards, out_full;
  out_shards.reserve(n);
  out_full.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    TORCH_CHECK(out_list[i].scalar_type() == at::kByte && out_list[i].is_contiguous(),
                "Output must be contiguous uint8 storage");
    TORCH_CHECK(out_list[i].numel() >= (inp_list[i].numel() + 1) / 2,
                "Output storage is too small for the input shard");
    TORCH_CHECK(scale_list[i].scalar_type() == at::kByte && scale_list[i].is_contiguous(),
                "Inverse scales must be contiguous encoded uint8 storage");
    TORCH_CHECK(
        global_scale_list[i].scalar_type() == at::kFloat && global_scale_list[i].numel() == 1,
        "Global encoding scale must be a float32 scalar");
    wrappers.emplace_back();
    wrappers.back().set_rowwise_data(out_list[i].data_ptr(), DType::kFloat4E2M1,
                                     std::vector<size_t>{static_cast<size_t>(inp_list[i].numel())});
    out_shards.push_back(wrappers.back().data());
    wrappers.emplace_back(NVTE_NVFP4_1D_SCALING);
    wrappers.back()
        .set_rowwise_data(nullptr, DType::kFloat4E2M1, std::vector<size_t>{h[i], w[i]})
        .set_rowwise_scale_inv(scale_list[i].data_ptr(), scale_dtype, getTensorShape(scale_list[i]))
        .set_scale(global_scale_list[i].data_ptr(), DType::kFloat32, std::vector<size_t>{1});
    out_full.push_back(wrappers.back().data());
  }
  nvte_multi_tensor_partial_cast(inp.data(), out_shards.data(), out_full.data(), start.data(), n,
                                 static_cast<NVTEDType>(cast_dtype),
                                 at::cuda::getCurrentCUDAStream());
}

}  // namespace transformer_engine::pytorch
