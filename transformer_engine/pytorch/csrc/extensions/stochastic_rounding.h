/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_PYTORCH_CSRC_EXTENSIONS_STOCHASTIC_ROUNDING_H_
#define TRANSFORMER_ENGINE_PYTORCH_CSRC_EXTENSIONS_STOCHASTIC_ROUNDING_H_

#include <cstdint>
#include <vector>

#include "../common.h"

namespace transformer_engine::pytorch {

// Extracts (seed, offset) from PyTorch's default CUDA generator into an NVTETensor suitable for
// TE's stochastic rounding C APIs.
// - In eager mode (!captured_), stores [seed, offset] in a stack-resident host array, avoiding a
//   device allocation and nvte_extract_seed_and_offset<<<1, 1>>> kernel launch; the callee reads
//   (seed, offset) synchronously by value before launching its CUDA kernel.
// - During CUDA graph capture (captured_), allocates a CUDA int64[2] tensor and populates it via
//   nvte_extract_seed_and_offset so replays dynamically advance the Philox offset.
// Non-copyable and non-movable so te_tensor's pointer to host_rng remains valid on the caller's
// stack frame for the duration of the C API call.
struct PhiloxRngStateHolder {
  int64_t host_rng[2] = {0, 0};
  at::Tensor device_rng;
  TensorWrapper te_tensor;

  PhiloxRngStateHolder(size_t rng_elts_per_thread, cudaStream_t stream) {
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

  NVTETensor data() const noexcept { return te_tensor.data(); }

  PhiloxRngStateHolder(const PhiloxRngStateHolder &) = delete;
  PhiloxRngStateHolder &operator=(const PhiloxRngStateHolder &) = delete;
  PhiloxRngStateHolder(PhiloxRngStateHolder &&) = delete;
  PhiloxRngStateHolder &operator=(PhiloxRngStateHolder &&) = delete;
};

}  // namespace transformer_engine::pytorch

#endif  // TRANSFORMER_ENGINE_PYTORCH_CSRC_EXTENSIONS_STOCHASTIC_ROUNDING_H_
