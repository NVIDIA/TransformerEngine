/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <algorithm>

#include "../../extensions.h"

namespace transformer_engine::pytorch {

namespace {

// Extract (seed, offset) from the default CUDA generator into a CUDA graph-safe int64[2] tensor.
// Each thread processes at most ceil(chunk_size / BLOCK_SIZE) elements (BLOCK_SIZE=512), consuming
// 1 Philox counter per 4 elements (ILP=4), so advancing by ceil(chunk_size / 512) guarantees
// disjoint Philox counters across calls and graph replays.
at::Tensor make_adam_rng_state(int chunk_size, cudaStream_t stream) {
  constexpr size_t kBlockSize = 512;
  const size_t rng_elts_per_thread =
      std::max<size_t>(4, (static_cast<size_t>(chunk_size) + kBlockSize - 1) / kBlockSize);
  auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
      std::nullopt, at::cuda::detail::getDefaultCUDAGenerator());
  at::PhiloxCudaState philox_args = init_philox_state(gen, rng_elts_per_thread);
  auto rng_state_opts = at::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
  at::Tensor rng_state = torch::empty({2}, rng_state_opts);
  nvte_extract_seed_and_offset(static_cast<int64_t *>(rng_state.data_ptr()), philox_args.captured_,
                               philox_args.seed_.ptr, philox_args.seed_.val,
                               philox_args.offset_.ptr, philox_args.offset_.val,
                               philox_args.offset_intragraph_, stream);
  return rng_state;
}

}  // namespace

void multi_tensor_adam_cuda(int chunk_size, at::Tensor noop_flag,
                            std::vector<std::vector<at::Tensor>> tensor_lists, const float lr,
                            const float beta1, const float beta2, const float epsilon,
                            const int step, const int mode, const int bias_correction,
                            const float weight_decay) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);

  nvte_multi_tensor_adam_cuda(chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists,
                              num_tensors, lr, beta1, beta2, epsilon, step, mode, bias_correction,
                              weight_decay, at::cuda::getCurrentCUDAStream());
}

void multi_tensor_adam_sr_cuda(int chunk_size, at::Tensor noop_flag,
                               std::vector<std::vector<at::Tensor>> tensor_lists, const float lr,
                               const float beta1, const float beta2, const float epsilon,
                               const int step, const int mode, const int bias_correction,
                               const float weight_decay) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);
  auto stream = at::cuda::getCurrentCUDAStream();
  at::Tensor rng_state = make_adam_rng_state(chunk_size, stream);
  auto rng_state_cu = makeTransformerEngineTensor(rng_state);

  nvte_multi_tensor_adam_sr_cuda(chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(),
                                 num_lists, num_tensors, lr, beta1, beta2, epsilon, step, mode,
                                 bias_correction, weight_decay, rng_state_cu.data(), stream);
}

void multi_tensor_adam_param_remainder_cuda(int chunk_size, at::Tensor noop_flag,
                                            std::vector<std::vector<at::Tensor>> tensor_lists,
                                            const float lr, const float beta1, const float beta2,
                                            const float epsilon, const int step, const int mode,
                                            const int bias_correction, const float weight_decay) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);

  nvte_multi_tensor_adam_param_remainder_cuda(
      chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists, num_tensors, lr, beta1,
      beta2, epsilon, step, mode, bias_correction, weight_decay, at::cuda::getCurrentCUDAStream());
}

void multi_tensor_adam_param_remainder_sr_cuda(int chunk_size, at::Tensor noop_flag,
                                               std::vector<std::vector<at::Tensor>> tensor_lists,
                                               const float lr, const float beta1, const float beta2,
                                               const float epsilon, const int step, const int mode,
                                               const int bias_correction,
                                               const float weight_decay) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);
  auto stream = at::cuda::getCurrentCUDAStream();
  at::Tensor rng_state = make_adam_rng_state(chunk_size, stream);
  auto rng_state_cu = makeTransformerEngineTensor(rng_state);

  nvte_multi_tensor_adam_param_remainder_sr_cuda(
      chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists, num_tensors, lr, beta1,
      beta2, epsilon, step, mode, bias_correction, weight_decay, rng_state_cu.data(), stream);
}

void multi_tensor_adam_fp8_cuda(int chunk_size, at::Tensor noop_flag,
                                std::vector<std::vector<at::Tensor>> tensor_lists, const float lr,
                                const float beta1, const float beta2, const float epsilon,
                                const int step, const int mode, const int bias_correction,
                                const float weight_decay, DType fp8_dtype) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);

  nvte_multi_tensor_adam_fp8_cuda(chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(),
                                  num_lists, num_tensors, lr, beta1, beta2, epsilon, step, mode,
                                  bias_correction, weight_decay, static_cast<NVTEDType>(fp8_dtype),
                                  at::cuda::getCurrentCUDAStream());
}

void multi_tensor_adam_capturable_cuda(int chunk_size, at::Tensor noop_flag,
                                       std::vector<std::vector<at::Tensor>> tensor_lists,
                                       at::Tensor lr, const float beta1, const float beta2,
                                       const float epsilon, at::Tensor step, const int mode,
                                       const int bias_correction, const float weight_decay,
                                       at::Tensor inv_scale) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);
  auto lr_cu = makeTransformerEngineTensor(lr);
  auto step_cu = makeTransformerEngineTensor(step);
  auto inv_scale_cu = makeTransformerEngineTensor(inv_scale);

  nvte_multi_tensor_adam_capturable_cuda(
      chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists, num_tensors,
      lr_cu.data(), beta1, beta2, epsilon, step_cu.data(), mode, bias_correction, weight_decay,
      inv_scale_cu.data(), at::cuda::getCurrentCUDAStream());
}

void multi_tensor_adam_capturable_sr_cuda(int chunk_size, at::Tensor noop_flag,
                                          std::vector<std::vector<at::Tensor>> tensor_lists,
                                          at::Tensor lr, const float beta1, const float beta2,
                                          const float epsilon, at::Tensor step, const int mode,
                                          const int bias_correction, const float weight_decay,
                                          at::Tensor inv_scale) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);
  auto lr_cu = makeTransformerEngineTensor(lr);
  auto step_cu = makeTransformerEngineTensor(step);
  auto inv_scale_cu = makeTransformerEngineTensor(inv_scale);
  auto stream = at::cuda::getCurrentCUDAStream();
  at::Tensor rng_state = make_adam_rng_state(chunk_size, stream);
  auto rng_state_cu = makeTransformerEngineTensor(rng_state);

  nvte_multi_tensor_adam_capturable_sr_cuda(
      chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists, num_tensors,
      lr_cu.data(), beta1, beta2, epsilon, step_cu.data(), mode, bias_correction, weight_decay,
      inv_scale_cu.data(), rng_state_cu.data(), stream);
}

void multi_tensor_adam_capturable_master_cuda(int chunk_size, at::Tensor noop_flag,
                                              std::vector<std::vector<at::Tensor>> tensor_lists,
                                              at::Tensor lr, const float beta1, const float beta2,
                                              const float epsilon, at::Tensor step, const int mode,
                                              const int bias_correction, const float weight_decay,
                                              at::Tensor inv_scale) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);
  auto lr_cu = makeTransformerEngineTensor(lr);
  auto step_cu = makeTransformerEngineTensor(step);
  auto inv_scale_cu = makeTransformerEngineTensor(inv_scale);

  nvte_multi_tensor_adam_capturable_master_cuda(
      chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists, num_tensors,
      lr_cu.data(), beta1, beta2, epsilon, step_cu.data(), mode, bias_correction, weight_decay,
      inv_scale_cu.data(), at::cuda::getCurrentCUDAStream());
}

void multi_tensor_adam_capturable_master_sr_cuda(int chunk_size, at::Tensor noop_flag,
                                                 std::vector<std::vector<at::Tensor>> tensor_lists,
                                                 at::Tensor lr, const float beta1,
                                                 const float beta2, const float epsilon,
                                                 at::Tensor step, const int mode,
                                                 const int bias_correction,
                                                 const float weight_decay, at::Tensor inv_scale) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);
  auto lr_cu = makeTransformerEngineTensor(lr);
  auto step_cu = makeTransformerEngineTensor(step);
  auto inv_scale_cu = makeTransformerEngineTensor(inv_scale);
  auto stream = at::cuda::getCurrentCUDAStream();
  at::Tensor rng_state = make_adam_rng_state(chunk_size, stream);
  auto rng_state_cu = makeTransformerEngineTensor(rng_state);

  nvte_multi_tensor_adam_capturable_master_sr_cuda(
      chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists, num_tensors,
      lr_cu.data(), beta1, beta2, epsilon, step_cu.data(), mode, bias_correction, weight_decay,
      inv_scale_cu.data(), rng_state_cu.data(), stream);
}

}  // namespace transformer_engine::pytorch
