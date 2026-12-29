/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <pybind.h>
#include <transformer_engine/recipe.h>
#include <transformer_engine/transpose.h>

#include <optional>
#include <vector>

#include "../extensions.h"
#include "pybind.h"

namespace transformer_engine {
namespace pytorch {

at::Tensor fp8_transpose(at::Tensor input, DType otype, std::optional<at::Tensor> output) {
  init_extension();

  // Tensor dimensions
  const auto shape = getTensorShape(input);
  std::vector<int64_t> transpose_shape_int64;
  if (shape.size() > 0) {
    transpose_shape_int64.push_back(shape.back());
    for (size_t i = 0; i < shape.size() - 1; ++i) {
      transpose_shape_int64.push_back(shape[i]);
    }
  }
  const auto [M, N] = get_2d_dims(shape);

  // Output tensor
  at::Tensor out;
  if (output.has_value()) {
    out = *output;
  } else {
    const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    out = at::empty(transpose_shape_int64, opts);
  }

  // Return immediately if tensor is empty
  if (M == 0 || N == 0) {
    return out;
  }

  // Compute transpose
  auto input_cu = makeTransformerEngineTensor(input.data_ptr(), std::vector<size_t>{M, N}, otype);
  auto output_cu = makeTransformerEngineTensor(out.data_ptr(), std::vector<size_t>{N, M}, otype);
  nvte_transpose(input_cu.data(), output_cu.data(), at::cuda::getCurrentCUDAStream());

  return out;
}

at::Tensor nvfp4_data_transpose(at::Tensor input, std::optional<at::Tensor> output) {
  init_extension();

  // Input is packed FP4: logical [M, K] stored as [M, K/2] bytes
  // Output is packed FP4: logical [K, M] stored as [K, M/2] bytes
  const auto shape = getTensorShape(input);
  NVTE_CHECK(shape.size() == 2, "NVFP4 transpose expects 2D input (packed storage).");

  const size_t M = shape[0];
  const size_t K_packed = shape[1];
  const size_t K = K_packed * 2;  // logical K
  const size_t M_packed = M / 2;

  NVTE_CHECK(M % 2 == 0, "NVFP4 transpose requires M (", M, ") to be even.");

  // Output shape: [K, M/2]
  std::vector<int64_t> output_shape = {static_cast<int64_t>(K), static_cast<int64_t>(M_packed)};

  // Output tensor
  at::Tensor out;
  if (output.has_value()) {
    out = *output;
    NVTE_CHECK(
        static_cast<size_t>(out.size(0)) == K && static_cast<size_t>(out.size(1)) == M_packed,
        "Output shape mismatch for NVFP4 transpose.");
  } else {
    const auto opts = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    out = at::empty(output_shape, opts);
  }

  // Return immediately if tensor is empty
  if (M == 0 || K == 0) {
    return out;
  }

  // Call the NVFP4 transpose kernel
  auto input_cu =
      makeTransformerEngineTensor(input.data_ptr(), std::vector<size_t>{M, K_packed}, DType::kByte);
  auto output_cu =
      makeTransformerEngineTensor(out.data_ptr(), std::vector<size_t>{K, M_packed}, DType::kByte);
  nvte_nvfp4_data_transpose(input_cu.data(), output_cu.data(), at::cuda::getCurrentCUDAStream());

  return out;
}

void nvfp4_2d_scale_transpose(at::Tensor input, at::Tensor output, int64_t M_tiles,
                              int64_t K_tiles) {
  init_extension();

  // Input: rowwise_scale_inv [M_padded, K_tiles], uint8 (E4M3 stored as bytes)
  // Output: columnwise_scale_inv [K_padded, M_tiles], uint8 (E4M3 stored as bytes)
  const auto in_shape = getTensorShape(input);
  const auto out_shape = getTensorShape(output);
  NVTE_CHECK(in_shape.size() == 2, "NVFP4 scale transpose expects 2D input.");
  NVTE_CHECK(out_shape.size() == 2, "NVFP4 scale transpose expects 2D output.");
  NVTE_CHECK(input.scalar_type() == at::kByte, "NVFP4 scale transpose input must be uint8 (E4M3).");
  NVTE_CHECK(output.scalar_type() == at::kByte,
             "NVFP4 scale transpose output must be uint8 (E4M3).");

  auto input_cu = makeTransformerEngineTensor(
      input.data_ptr(), std::vector<size_t>{in_shape[0], in_shape[1]}, DType::kByte);
  auto output_cu = makeTransformerEngineTensor(
      output.data_ptr(), std::vector<size_t>{out_shape[0], out_shape[1]}, DType::kByte);

  nvte_nvfp4_scale_transpose(input_cu.data(), output_cu.data(), static_cast<size_t>(M_tiles),
                             static_cast<size_t>(K_tiles), at::cuda::getCurrentCUDAStream());
}

void nvfp4_expand_scale_to_fp8(at::Tensor input, at::Tensor output, int64_t tile_rows,
                               int64_t tile_cols, int64_t rows_padded, int64_t block_len,
                               DType scale_dtype) {
  init_extension();

  // Input: per_block_decode_scale [tile_rows, tile_cols], float32
  // Output: target_scale [rows_padded, tile_cols], uint8 scale storage
  const auto in_shape = getTensorShape(input);
  const auto out_shape = getTensorShape(output);
  NVTE_CHECK(in_shape.size() == 2, "NVFP4 expand scale expects 2D input.");
  NVTE_CHECK(out_shape.size() == 2, "NVFP4 expand scale expects 2D output.");
  NVTE_CHECK(input.scalar_type() == at::kFloat, "NVFP4 expand scale input must be float32.");
  NVTE_CHECK(output.scalar_type() == at::kByte,
             "NVFP4 expand scale output must be uint8 scale storage.");

  auto input_cu = makeTransformerEngineTensor(
      input.data_ptr(), std::vector<size_t>{in_shape[0], in_shape[1]}, DType::kFloat32);
  auto output_cu = makeTransformerEngineTensor(
      output.data_ptr(), std::vector<size_t>{out_shape[0], out_shape[1]}, DType::kByte);

  nvte_nvfp4_expand_scale_to_fp8(input_cu.data(), output_cu.data(), static_cast<size_t>(tile_rows),
                                 static_cast<size_t>(tile_cols), static_cast<size_t>(rows_padded),
                                 static_cast<size_t>(block_len),
                                 static_cast<NVTEDType>(scale_dtype),
                                 at::cuda::getCurrentCUDAStream());
}

void nvfp4_compute_per_block_scale(at::Tensor block_amax, at::Tensor scale, at::Tensor global_amax,
                                   const DType scale_dtype) {
  init_extension();

  // block_amax and scale: [tile_rows, tile_cols], float32
  // global_amax: single element tensor, float32 (avoids D2H transfer)
  NVTE_CHECK(block_amax.scalar_type() == at::kFloat, "Block amax must be float32.");
  NVTE_CHECK(scale.scalar_type() == at::kFloat, "Scale must be float32.");
  NVTE_CHECK(global_amax.scalar_type() == at::kFloat, "Global amax must be float32.");
  NVTE_CHECK(global_amax.numel() == 1, "Global amax must be a single element tensor.");

  auto block_amax_cu = makeTransformerEngineTensor(block_amax);
  auto scale_cu = makeTransformerEngineTensor(scale);
  auto global_amax_cu = makeTransformerEngineTensor(global_amax);

  nvte_nvfp4_compute_per_block_scale(block_amax_cu.data(), scale_cu.data(), global_amax_cu.data(),
                                     static_cast<NVTEDType>(scale_dtype),
                                     at::cuda::getCurrentCUDAStream());
}

void nvfp4_fused_scale(at::Tensor block_amax, at::Tensor global_amax, at::Tensor target_scale,
                       at::Tensor target_amax, int64_t tile_rows, int64_t tile_cols,
                       int64_t rows_padded, int64_t block_len, const DType scale_dtype) {
  init_extension();

  // block_amax: [tile_rows, tile_cols], float32
  // global_amax: [1], float32
  // target_scale: [rows_padded, padded_tile_cols], uint8 scale storage
  // target_amax: [1], float32
  NVTE_CHECK(block_amax.scalar_type() == at::kFloat, "Block amax must be float32.");
  NVTE_CHECK(global_amax.scalar_type() == at::kFloat, "Global amax must be float32.");
  NVTE_CHECK(target_scale.scalar_type() == at::kByte, "Target scale must be uint8 scale storage.");
  NVTE_CHECK(target_amax.scalar_type() == at::kFloat, "Target amax must be float32.");
  NVTE_CHECK(global_amax.numel() == 1, "Global amax must be a single element tensor.");
  NVTE_CHECK(target_amax.numel() == 1, "Target amax must be a single element tensor.");

  auto block_amax_cu = makeTransformerEngineTensor(block_amax);
  auto global_amax_cu = makeTransformerEngineTensor(global_amax);
  auto target_scale_cu = makeTransformerEngineTensor(target_scale);
  auto target_amax_cu = makeTransformerEngineTensor(target_amax);

  nvte_nvfp4_fused_scale(block_amax_cu.data(), global_amax_cu.data(), target_scale_cu.data(),
                         target_amax_cu.data(), static_cast<size_t>(tile_rows),
                         static_cast<size_t>(tile_cols), static_cast<size_t>(rows_padded),
                         static_cast<size_t>(block_len), static_cast<NVTEDType>(scale_dtype),
                         at::cuda::getCurrentCUDAStream());
}

void nvfp4_compute_global_scale(at::Tensor global_amax, at::Tensor global_scale,
                                DType scale_dtype) {
  init_extension();

  // global_amax and global_scale: [num_params], float32
  NVTE_CHECK(global_amax.scalar_type() == at::kFloat, "Global amax must be float32.");
  NVTE_CHECK(global_scale.scalar_type() == at::kFloat, "Global scale must be float32.");

  auto global_amax_cu = makeTransformerEngineTensor(global_amax);
  auto global_scale_cu = makeTransformerEngineTensor(global_scale);

  nvte_nvfp4_compute_global_scale(global_amax_cu.data(), global_scale_cu.data(),
                                  static_cast<NVTEDType>(scale_dtype),
                                  at::cuda::getCurrentCUDAStream());
}

at::Tensor swap_first_dims(at::Tensor tensor, std::optional<at::Tensor> out) {
  init_extension();

  // Make sure input is contiguous
  const auto& input = tensor.contiguous();

  // Allocate output tensor if needed
  if (!out) {
    auto in_shape = getTensorShape(input);
    NVTE_CHECK(in_shape.size() >= 2, "Invalid input tensor dimensions (shape=", in_shape, ")");
    std::vector<int64_t> out_shape_int64(in_shape.begin(), in_shape.end());
    out_shape_int64[0] = static_cast<int64_t>(in_shape[1]);
    out_shape_int64[1] = static_cast<int64_t>(in_shape[0]);
    auto opts = at::TensorOptions().dtype(input.dtype()).device(input.device());
    out = at::empty(out_shape_int64, opts);
  }

  // Launch kernel
  const TensorWrapper te_input = makeTransformerEngineTensor(input);
  TensorWrapper te_output = makeTransformerEngineTensor(*out);
  nvte_swap_first_dims(te_input.data(), te_output.data(), at::cuda::getCurrentCUDAStream());

  return std::move(*out);
}

void nvfp4_2d_multi_tensor_transpose(std::vector<at::Tensor> rowwise_data_list,
                                     std::vector<at::Tensor> columnwise_data_list,
                                     std::vector<at::Tensor> rowwise_scale_inv_list,
                                     std::vector<at::Tensor> columnwise_scale_inv_list,
                                     std::vector<int64_t> M_list, std::vector<int64_t> K_list,
                                     std::vector<std::optional<at::Tensor>> amax_rowwise_list,
                                     std::vector<std::optional<at::Tensor>> amax_columnwise_list) {
  init_extension();

  const size_t num_tensors = rowwise_data_list.size();
  NVTE_CHECK(columnwise_data_list.size() == num_tensors, "Tensor list size mismatch");
  NVTE_CHECK(rowwise_scale_inv_list.size() == num_tensors, "Tensor list size mismatch");
  NVTE_CHECK(columnwise_scale_inv_list.size() == num_tensors, "Tensor list size mismatch");
  NVTE_CHECK(M_list.size() == num_tensors, "M_list size mismatch");
  NVTE_CHECK(K_list.size() == num_tensors, "K_list size mismatch");
  const bool has_amax = !amax_rowwise_list.empty() || !amax_columnwise_list.empty();
  if (has_amax) {
    NVTE_CHECK(amax_rowwise_list.size() == num_tensors, "amax_rowwise_list size mismatch");
    NVTE_CHECK(amax_columnwise_list.size() == num_tensors, "amax_columnwise_list size mismatch");
  }

  if (num_tensors == 0) {
    return;
  }

  std::vector<TensorWrapper> rowwise_data_wrappers, columnwise_data_wrappers;
  std::vector<TensorWrapper> rowwise_scale_wrappers, columnwise_scale_wrappers;
  std::vector<TensorWrapper> amax_rowwise_wrappers, amax_columnwise_wrappers;
  std::vector<NVTETensor> rowwise_data_ptrs(num_tensors), columnwise_data_ptrs(num_tensors);
  std::vector<NVTETensor> rowwise_scale_ptrs(num_tensors), columnwise_scale_ptrs(num_tensors);
  std::vector<NVTETensor> amax_rowwise_ptrs(num_tensors, nullptr);
  std::vector<NVTETensor> amax_columnwise_ptrs(num_tensors, nullptr);
  std::vector<size_t> M_sizes(num_tensors), K_sizes(num_tensors);

  rowwise_data_wrappers.reserve(num_tensors);
  columnwise_data_wrappers.reserve(num_tensors);
  rowwise_scale_wrappers.reserve(num_tensors);
  columnwise_scale_wrappers.reserve(num_tensors);
  if (has_amax) {
    amax_rowwise_wrappers.reserve(num_tensors);
    amax_columnwise_wrappers.reserve(num_tensors);
  }

  for (size_t i = 0; i < num_tensors; ++i) {
    const auto& rowwise_data = rowwise_data_list[i];
    auto& columnwise_data = columnwise_data_list[i];
    const auto& rowwise_scale_inv = rowwise_scale_inv_list[i];
    auto& columnwise_scale_inv = columnwise_scale_inv_list[i];
    const int64_t M = M_list[i];
    const int64_t K = K_list[i];

    NVTE_CHECK(M >= 0 && K >= 0 && M % 2 == 0 && K % 2 == 0,
               "NVFP4 transpose requires non-negative even M and K, got (", M, ", ", K, ").");
    const auto data_shape = getTensorShape(rowwise_data);
    NVTE_CHECK(data_shape.size() == 2, "NVFP4 data must be 2D.");
    const size_t M_packed = static_cast<size_t>(M) / 2;
    const size_t K_packed = data_shape[1];

    rowwise_data_wrappers.emplace_back(makeTransformerEngineTensor(
        rowwise_data.data_ptr(), std::vector<size_t>{static_cast<size_t>(M), K_packed},
        DType::kByte));
    columnwise_data_wrappers.emplace_back(makeTransformerEngineTensor(
        columnwise_data.data_ptr(), std::vector<size_t>{static_cast<size_t>(K), M_packed},
        DType::kByte));
    rowwise_data_ptrs[i] = rowwise_data_wrappers.back().data();
    columnwise_data_ptrs[i] = columnwise_data_wrappers.back().data();

    const auto scale_in_shape = getTensorShape(rowwise_scale_inv);
    const auto scale_out_shape = getTensorShape(columnwise_scale_inv);
    NVTE_CHECK(scale_in_shape.size() == 2 && scale_out_shape.size() == 2,
               "NVFP4 scale_inv must be 2D.");
    rowwise_scale_wrappers.emplace_back(makeTransformerEngineTensor(
        rowwise_scale_inv.data_ptr(), std::vector<size_t>{scale_in_shape[0], scale_in_shape[1]},
        DType::kByte));
    columnwise_scale_wrappers.emplace_back(makeTransformerEngineTensor(
        columnwise_scale_inv.data_ptr(),
        std::vector<size_t>{scale_out_shape[0], scale_out_shape[1]}, DType::kByte));
    rowwise_scale_ptrs[i] = rowwise_scale_wrappers.back().data();
    columnwise_scale_ptrs[i] = columnwise_scale_wrappers.back().data();

    if (has_amax) {
      NVTE_CHECK(amax_rowwise_list[i].has_value() == amax_columnwise_list[i].has_value(),
                 "amax_rowwise_list and amax_columnwise_list must both be set or both be None.");
      if (amax_rowwise_list[i].has_value()) {
        amax_rowwise_wrappers.emplace_back(makeTransformerEngineTensor(*amax_rowwise_list[i]));
        amax_columnwise_wrappers.emplace_back(
            makeTransformerEngineTensor(*amax_columnwise_list[i]));
        amax_rowwise_ptrs[i] = amax_rowwise_wrappers.back().data();
        amax_columnwise_ptrs[i] = amax_columnwise_wrappers.back().data();
      }
    }

    M_sizes[i] = static_cast<size_t>(M);
    K_sizes[i] = static_cast<size_t>(K);
  }

  nvte_nvfp4_2d_multi_tensor_transpose(
      rowwise_data_ptrs.data(), columnwise_data_ptrs.data(), rowwise_scale_ptrs.data(),
      columnwise_scale_ptrs.data(), has_amax ? amax_rowwise_ptrs.data() : nullptr,
      has_amax ? amax_columnwise_ptrs.data() : nullptr, M_sizes.data(), K_sizes.data(), num_tensors,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace pytorch
}  // namespace transformer_engine
