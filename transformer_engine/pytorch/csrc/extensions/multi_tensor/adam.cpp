/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <algorithm>

#include "../../extensions.h"

namespace transformer_engine::pytorch {

namespace {

// Holds either a host-resident [2] int64 (seed, offset) pair for eager launches (avoiding a
// device allocation and nvte_extract_seed_and_offset<<<1, 1>>> launch) or a CUDA-graph-safe
// device int64[2] tensor populated by nvte_extract_seed_and_offset during stream capture.
// Non-copyable/non-movable so te_tensor's pointer to host_rng always remains valid on the caller's
// stack frame until after the synchronous kernel launch reads (seed, offset) by value.
struct AdamRngStateHolder {
  int64_t host_rng[2] = {0, 0};
  at::Tensor device_rng;
  TensorWrapper te_tensor;

  // Each thread processes at most ceil(chunk_size / BLOCK_SIZE) elements (BLOCK_SIZE=512) and
  // consumes 1 Philox4x32 block (4 x uint32 = 8 x uint16) per 8 elements (two ILP=4 iterations),
  // so advancing by 4 * ceil(elts_per_thread / 8) guarantees disjoint Philox counters across calls
  // and CUDA graph replays.
  AdamRngStateHolder(int chunk_size, cudaStream_t stream) {
    constexpr size_t kBlockSize = 512;
    const size_t elts_per_thread = (static_cast<size_t>(chunk_size) + kBlockSize - 1) / kBlockSize;
    const size_t philox_blocks_per_thread = (elts_per_thread + 7) / 8 + 1;
    const size_t rng_elts_per_thread = 4 * philox_blocks_per_thread;
    auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
        std::nullopt, at::cuda::detail::getDefaultCUDAGenerator());
    at::PhiloxCudaState philox_args = init_philox_state(gen, rng_elts_per_thread);

    if (!philox_args.captured_) {
      host_rng[0] = static_cast<int64_t>(philox_args.seed_.val);
      host_rng[1] = static_cast<int64_t>(philox_args.offset_.val);
      te_tensor = makeTransformerEngineTensor(static_cast<void *>(host_rng), std::vector<size_t>{2},
                                              DType::kInt64);
    } else {
      auto rng_state_opts = at::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
      device_rng = torch::empty({2}, rng_state_opts);
      nvte_extract_seed_and_offset(static_cast<int64_t *>(device_rng.data_ptr()),
                                   philox_args.captured_, philox_args.seed_.ptr,
                                   philox_args.seed_.val, philox_args.offset_.ptr,
                                   philox_args.offset_.val, philox_args.offset_intragraph_, stream);
      te_tensor = makeTransformerEngineTensor(device_rng);
    }
  }

  AdamRngStateHolder(const AdamRngStateHolder &) = delete;
  AdamRngStateHolder &operator=(const AdamRngStateHolder &) = delete;
  AdamRngStateHolder(AdamRngStateHolder &&) = delete;
  AdamRngStateHolder &operator=(AdamRngStateHolder &&) = delete;
};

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
  AdamRngStateHolder rng_holder(chunk_size, stream);

  nvte_multi_tensor_adam_sr_cuda(chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(),
                                 num_lists, num_tensors, lr, beta1, beta2, epsilon, step, mode,
                                 bias_correction, weight_decay, rng_holder.te_tensor.data(),
                                 stream);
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
  AdamRngStateHolder rng_holder(chunk_size, stream);

  nvte_multi_tensor_adam_param_remainder_sr_cuda(
      chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists, num_tensors, lr, beta1,
      beta2, epsilon, step, mode, bias_correction, weight_decay, rng_holder.te_tensor.data(),
      stream);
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
  AdamRngStateHolder rng_holder(chunk_size, stream);

  nvte_multi_tensor_adam_capturable_sr_cuda(
      chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists, num_tensors,
      lr_cu.data(), beta1, beta2, epsilon, step_cu.data(), mode, bias_correction, weight_decay,
      inv_scale_cu.data(), rng_holder.te_tensor.data(), stream);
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

void multi_tensor_adam_capturable_master_sr_cuda(
    int chunk_size, at::Tensor noop_flag, std::vector<std::vector<at::Tensor>> tensor_lists,
    at::Tensor lr, const float beta1, const float beta2, const float epsilon, at::Tensor step,
    const int mode, const int bias_correction, const float weight_decay, at::Tensor inv_scale) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);
  auto lr_cu = makeTransformerEngineTensor(lr);
  auto step_cu = makeTransformerEngineTensor(step);
  auto inv_scale_cu = makeTransformerEngineTensor(inv_scale);
  auto stream = at::cuda::getCurrentCUDAStream();
  AdamRngStateHolder rng_holder(chunk_size, stream);

  nvte_multi_tensor_adam_capturable_master_sr_cuda(
      chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(), num_lists, num_tensors,
      lr_cu.data(), beta1, beta2, epsilon, step_cu.data(), mode, bias_correction, weight_decay,
      inv_scale_cu.data(), rng_holder.te_tensor.data(), stream);
}

}  // namespace transformer_engine::pytorch
