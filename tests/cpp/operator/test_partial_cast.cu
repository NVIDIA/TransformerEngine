/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <transformer_engine/recipe.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../test_common.h"

using namespace transformer_engine;

namespace {

void check_partial_cast(NVTEScalingMode mode, DType dtype, size_t h, size_t w, size_t offset,
                        size_t length, DType input_dtype,
                        DType inverse_scale_dtype = DType::kFloat8E4M3, bool batched = false,
                        DType cast_dtype = DType::kNumTypes) {
  if (mode == NVTE_NVFP4_1D_SCALING && test::getDeviceComputeCapability() < 100) {
    GTEST_SKIP() << "NVFP4 conversion requires compute capability 10.0 or newer";
  }
  test::Tensor input("input", std::vector<size_t>{length}, input_dtype);
  std::vector<float> values(length);
  for (size_t i = 0; i < length; ++i) {
    values[i] = static_cast<float>(static_cast<int>(i % 47) - 23) /
                (cast_dtype == DType::kNumTypes ? 8.f : 7.93f);
    if (input_dtype == DType::kBFloat16) {
      input.rowwise_cpu_dptr<__nv_bfloat16>()[i] = __nv_bfloat16(values[i]);
    } else if (input_dtype == DType::kFloat16) {
      input.rowwise_cpu_dptr<__half>()[i] = __half(values[i]);
    } else {
      input.rowwise_cpu_dptr<float>()[i] = values[i];
    }
  }
  input.from_cpu();

  const bool fp4 = mode == NVTE_NVFP4_1D_SCALING;
  const size_t block = fp4 ? 16 : 128;
  const size_t scale_rows = mode == NVTE_MXFP8_1D_SCALING ? ((h + 127) / 128) * 128 : h;
  const size_t scale_cols =
      mode == NVTE_MXFP8_1D_SCALING ? ((w / 32 + 3) / 4) * 4 : (w + block - 1) / block;
  const size_t encoded_rows = mode == NVTE_BLOCK_SCALING_2D ? (h + 127) / 128 : scale_rows;
  const size_t col_rows = ((h / 32 + 3) / 4) * 4;
  const size_t col_cols = ((w + 127) / 128) * 128;
  const DType scale_dtype = mode == NVTE_BLOCK_SCALING_2D ? DType::kFloat32 : DType::kByte;
  test::Tensor scales("scales", std::vector<size_t>{encoded_rows, scale_cols}, scale_dtype);
  test::Tensor col_scales("col_scales", std::vector<size_t>{col_rows, col_cols}, DType::kByte);
  test::Tensor global("global", std::vector<size_t>{1}, DType::kFloat32);
  global.rowwise_cpu_dptr<float>()[0] = 2.f;
  global.from_cpu();
  for (size_t r = 0; r < encoded_rows; ++r) {
    for (size_t c = 0; c < scale_cols; ++c) {
      const size_t i = r * scale_cols + c;
      if (mode == NVTE_BLOCK_SCALING_2D) {
        scales.rowwise_cpu_dptr<float>()[i] = static_cast<float>(1u << ((r + 2 * c) % 3));
      } else if (fp4) {
#if CUDA_VERSION >= 13040
        if (inverse_scale_dtype == DType::kFloat8UE5M3) {
          const __nv_fp8_ue5m3 scale(static_cast<float>(1u << ((r / 16 + c) % 3)));
          scales.rowwise_cpu_dptr<uint8_t>()[i] = *reinterpret_cast<const uint8_t *>(&scale);
          continue;
        }
#endif
        const __nv_fp8_e4m3 scale(static_cast<float>(1u << ((r / 16 + c) % 3)));
        scales.rowwise_cpu_dptr<uint8_t>()[i] = *reinterpret_cast<const uint8_t *>(&scale);
      } else {
        scales.rowwise_cpu_dptr<uint8_t>()[i] = 127 + (r + c) % 3;
      }
    }
  }
  for (size_t i = 0; i < col_rows * col_cols; ++i) {
    col_scales.rowwise_cpu_dptr<uint8_t>()[i] = 127 + (i / col_cols + i % col_cols + 1) % 3;
  }
  scales.from_cpu();
  col_scales.from_cpu();

  test::Tensor row_storage("row_output", std::vector<size_t>{fp4 ? (h * w + 1) / 2 : h * w},
                           DType::kByte);
  test::Tensor col_storage("col_output", std::vector<size_t>{h * w}, DType::kByte);
  std::fill_n(row_storage.rowwise_cpu_dptr<uint8_t>(), fp4 ? (h * w + 1) / 2 : h * w, 0xa5);
  std::fill_n(col_storage.rowwise_cpu_dptr<uint8_t>(), h * w, 0xa5);
  row_storage.from_cpu();
  col_storage.from_cpu();
  TensorWrapper output;
  TensorWrapper full(mode);
  full.set_rowwise_data(nullptr, dtype, std::vector<size_t>{h, w});
  output.set_rowwise_data(
      static_cast<uint8_t *>(row_storage.rowwise_dptr()) + (fp4 ? offset / 2 : offset), dtype,
      std::vector<size_t>{length});
  if (mode == NVTE_BLOCK_SCALING_2D) {
    full.set_scale(scales.rowwise_dptr(), DType::kFloat32,
                   std::vector<size_t>{encoded_rows, scale_cols});
  } else if (fp4) {
    full.set_scale(global.rowwise_dptr(), DType::kFloat32, std::vector<size_t>{1})
        .set_rowwise_scale_inv(scales.rowwise_dptr(), inverse_scale_dtype,
                               std::vector<size_t>{encoded_rows, scale_cols});
  } else {
    output.set_columnwise_data(static_cast<uint8_t *>(col_storage.rowwise_dptr()) + offset, dtype,
                               std::vector<size_t>{length});
    full.set_rowwise_scale_inv(scales.rowwise_dptr(), DType::kFloat8E8M0,
                               std::vector<size_t>{encoded_rows, scale_cols})
        .set_columnwise_scale_inv(col_scales.rowwise_dptr(), DType::kFloat8E8M0,
                                  std::vector<size_t>{col_rows, col_cols});
  }
  if (batched) {
    const NVTETensor inputs[] = {input.data()};
    NVTETensor outputs[] = {output.data()};
    const NVTETensor full_outputs[] = {full.data()};
    nvte_multi_tensor_partial_cast(inputs, outputs, full_outputs, &offset, 1,
                                   static_cast<NVTEDType>(cast_dtype), nullptr);
  } else {
    nvte_partial_cast(input.data(), output.data(), full.data(), offset, nullptr);
  }
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  row_storage.to_cpu();
  col_storage.to_cpu();
  std::vector<uint8_t> row_reference(fp4 ? (length + 1) / 2 : length, 0xa5);
  std::vector<uint8_t> col_reference(mode == NVTE_MXFP8_1D_SCALING ? length : 0);
  for (size_t i = 0; i < length; ++i) {
    const size_t index = offset + i;
    const size_t r = index / w;
    const size_t c = index % w;
    if (cast_dtype == DType::kBFloat16) {
      values[i] = static_cast<float>(__nv_bfloat16(values[i]));
    } else if (cast_dtype == DType::kFloat16) {
      values[i] = static_cast<float>(__half(values[i]));
    }
    float scaled = values[i];
    if (mode == NVTE_BLOCK_SCALING_2D) {
      scaled *= static_cast<float>(1u << ((r / 128 + 2 * (c / 128)) % 3));
    } else if (fp4) {
      scaled *= 2.f / static_cast<float>(1u << ((r / 16 + c / 16) % 3));
    } else {
      scaled /= static_cast<float>(1u << ((r + c / 32) % 3));
    }
    if (fp4) {
#if FP4_TYPE_SUPPORTED
      const test::fp4e2m1x2 expected(float2{scaled, 0.f});
      const uint8_t nibble = *reinterpret_cast<const uint8_t *>(&expected) & 0xf;
      const size_t shift = 4 * (i % 2);
      row_reference[i / 2] = (row_reference[i / 2] & ~(0xf << shift)) | (nibble << shift);
#endif
    } else if (dtype == DType::kFloat8E5M2) {
      const __nv_fp8_e5m2 expected(scaled);
      row_reference[i] = *reinterpret_cast<const uint8_t *>(&expected);
    } else {
      const __nv_fp8_e4m3 expected(scaled);
      row_reference[i] = *reinterpret_cast<const uint8_t *>(&expected);
    }
    if (mode == NVTE_MXFP8_1D_SCALING) {
      const __nv_fp8_e4m3 expected(values[i] / static_cast<float>(1u << ((r / 32 + c + 1) % 3)));
      col_reference[i] = *reinterpret_cast<const uint8_t *>(&expected);
    }
  }
  test::compareResults("row_output",
                       row_storage.rowwise_cpu_dptr<uint8_t>() + (fp4 ? offset / 2 : offset),
                       row_reference.data(), row_reference.size());
  if (mode == NVTE_BLOCK_SCALING_2D) {
    const auto *storage = row_storage.rowwise_cpu_dptr<uint8_t>();
    EXPECT_TRUE(std::all_of(storage, storage + offset, [](uint8_t x) { return x == 0xa5; }));
    EXPECT_TRUE(std::all_of(storage + offset + length, storage + h * w,
                            [](uint8_t x) { return x == 0xa5; }));
  }
  if (mode == NVTE_MXFP8_1D_SCALING) {
    test::compareResults("col_output", col_storage.rowwise_cpu_dptr<uint8_t>() + offset,
                         col_reference.data(), col_reference.size());
  }
}

TEST(PartialCast, BlockFp8) {
  for (bool batched : {false, true}) {
    for (auto input_dtype : {DType::kFloat32, DType::kBFloat16, DType::kFloat16}) {
      for (auto dtype : {DType::kFloat8E4M3, DType::kFloat8E5M2}) {
        check_partial_cast(NVTE_BLOCK_SCALING_2D, dtype, 132, 130, 126, 395, input_dtype,
                           DType::kFloat8E4M3, batched);
        check_partial_cast(NVTE_BLOCK_SCALING_2D, dtype, 132, 132, 132 * 126 + 124, 395,
                           input_dtype, DType::kFloat8E4M3, batched);
        check_partial_cast(NVTE_BLOCK_SCALING_2D, dtype, 132, 1025, 15 * 1025 + 1023, 2051,
                           input_dtype, DType::kFloat8E4M3, batched);
        check_partial_cast(NVTE_BLOCK_SCALING_2D, dtype, 128, 128, 0, 128 * 128, input_dtype,
                           DType::kFloat8E4M3, batched);
      }
    }
  }
}

TEST(PartialCast, Mxfp8) {
  for (bool batched : {false, true}) {
    for (auto input_dtype : {DType::kFloat32, DType::kBFloat16, DType::kFloat16}) {
      check_partial_cast(NVTE_MXFP8_1D_SCALING, DType::kFloat8E4M3, 64, 256, 31, 8193, input_dtype,
                         DType::kFloat8E4M3, batched);
    }
  }
}

TEST(PartialCast, Nvfp4) {
#if CUDA_VERSION >= 12080
  for (bool batched : {false, true}) {
    for (auto input_dtype : {DType::kFloat32, DType::kBFloat16, DType::kFloat16}) {
      check_partial_cast(NVTE_NVFP4_1D_SCALING, DType::kFloat4E2M1, 32, 64, 30, 1043, input_dtype,
                         DType::kFloat8E4M3, batched);
#if CUDA_VERSION >= 13040
      check_partial_cast(NVTE_NVFP4_1D_SCALING, DType::kFloat4E2M1, 32, 64, 30, 1043, input_dtype,
                         DType::kFloat8UE5M3, batched);
#endif
    }
  }
  for (auto cast_dtype : {DType::kBFloat16, DType::kFloat16}) {
    check_partial_cast(NVTE_NVFP4_1D_SCALING, DType::kFloat4E2M1, 32, 64, 30, 1043, DType::kFloat32,
                       DType::kFloat8E4M3, true, cast_dtype);
  }
#else
  GTEST_SKIP() << "NVFP4 conversion requires CUDA 12.8 or newer";
#endif
}

TEST(PartialCast, Nvfp4FusedScalePaddedWidth) {
#if FP4_TYPE_SUPPORTED
  if (test::getDeviceComputeCapability() < 100) {
    GTEST_SKIP() << "NVFP4 conversion requires compute capability 10.0 or newer";
  }
  for (bool batched : {false, true}) {
    constexpr size_t h = 128, w = 96, block = 16;
    constexpr size_t tile_rows = h / block, tile_cols = w / block;
    constexpr size_t scale_cols = 8;
    test::Tensor input("input", std::vector<size_t>{h * w}, DType::kFloat32);
    test::Tensor block_amax("block_amax", std::vector<size_t>{tile_rows, tile_cols},
                            DType::kFloat32);
    test::Tensor global_amax("global_amax", std::vector<size_t>{1}, DType::kFloat32);
    test::Tensor global_scale("global_scale", std::vector<size_t>{1}, DType::kFloat32);
    test::Tensor scales("scales", std::vector<size_t>{h, scale_cols}, DType::kByte);
    test::Tensor output_amax("output_amax", std::vector<size_t>{1}, DType::kFloat32);
    test::Tensor output("output", std::vector<size_t>{h * w / 2}, DType::kByte);

    // The largest tile gives a global encoding scale of 2 and exact E4M3 tile scales.
    for (size_t r = 0; r < tile_rows; ++r) {
      for (size_t c = 0; c < tile_cols; ++c) {
        const float scale = r == tile_rows - 1 && c == tile_cols - 1
                                ? 448.f
                                : static_cast<float>(1u << ((r + c) % 3));
        block_amax.rowwise_cpu_dptr<float>()[r * tile_cols + c] = 3.f * scale;
      }
    }
    global_amax.rowwise_cpu_dptr<float>()[0] = 1344.f;
    global_scale.rowwise_cpu_dptr<float>()[0] = 2.f;
    std::vector<uint8_t> reference(h * w / 2);
    for (size_t i = 0; i < h * w; i += 2) {
      const size_t tile = (i / w / block) * tile_cols + (i % w) / block;
      const float scale = block_amax.rowwise_cpu_dptr<float>()[tile] / 3.f;
      const float x = static_cast<float>(static_cast<int>(i % 7) - 3);
      const float y = static_cast<float>(static_cast<int>((i + 1) % 7) - 3);
      input.rowwise_cpu_dptr<float>()[i] = x * scale;
      input.rowwise_cpu_dptr<float>()[i + 1] = y * scale;
      const test::fp4e2m1x2 expected(float2{2.f * x, 2.f * y});
      reference[i / 2] = *reinterpret_cast<const uint8_t *>(&expected);
    }
    std::vector<uint8_t> scale_reference(h * scale_cols, 0);
    for (size_t r = 0; r < h; ++r) {
      for (size_t c = 0; c < tile_cols; ++c) {
        const __nv_fp8_e4m3 expected(
            block_amax.rowwise_cpu_dptr<float>()[(r / block) * tile_cols + c] / 3.f);
        scale_reference[r * scale_cols + c] = *reinterpret_cast<const uint8_t *>(&expected);
      }
    }
    std::fill_n(scales.rowwise_cpu_dptr<uint8_t>(), h * scale_cols, 0xa5);
    input.from_cpu();
    block_amax.from_cpu();
    global_amax.from_cpu();
    global_scale.from_cpu();
    scales.from_cpu();

    if (batched) {
      const NVTETensor amaxes[] = {block_amax.data()}, global_amaxes[] = {global_amax.data()};
      NVTETensor target_scales[] = {scales.data()}, target_amaxes[] = {output_amax.data()};
      nvte_nvfp4_2d_multi_tensor_fused_scale(amaxes, global_amaxes, target_scales, target_amaxes, 1,
                                             block, kNVTEFloat8E4M3, nullptr);
    } else {
      nvte_nvfp4_fused_scale(block_amax.data(), global_amax.data(), scales.data(),
                             output_amax.data(), tile_rows, tile_cols, h, block, kNVTEFloat8E4M3,
                             nullptr);
    }
    TensorWrapper output_cu;
    output_cu.set_rowwise_data(output.rowwise_dptr(), DType::kFloat4E2M1,
                               std::vector<size_t>{h * w});
    TensorWrapper full(NVTE_NVFP4_1D_SCALING);
    full.set_rowwise_data(nullptr, DType::kFloat4E2M1, std::vector<size_t>{h, w})
        .set_rowwise_scale_inv(scales.rowwise_dptr(), DType::kFloat8E4M3,
                               std::vector<size_t>{h, scale_cols})
        .set_scale(global_scale.rowwise_dptr(), DType::kFloat32, std::vector<size_t>{1});
    if (batched) {
      const NVTETensor inputs[] = {input.data()};
      NVTETensor outputs[] = {output_cu.data()};
      const NVTETensor full_outputs[] = {full.data()};
      const size_t offset = 0;
      nvte_multi_tensor_partial_cast(inputs, outputs, full_outputs, &offset, 1, kNVTENumTypes,
                                     nullptr);
    } else {
      nvte_partial_cast(input.data(), output_cu.data(), full.data(), 0, nullptr);
    }
    NVTE_CHECK_CUDA(cudaDeviceSynchronize());
    output.to_cpu();
    scales.to_cpu();
    output_amax.to_cpu();
    test::compareResults("output", output.rowwise_cpu_dptr<uint8_t>(), reference.data(),
                         reference.size());
    test::compareResults("scales", scales.rowwise_cpu_dptr<uint8_t>(), scale_reference.data(),
                         scale_reference.size());
    test::compareResults("amax", output_amax.rowwise_cpu_dptr<float>()[0], 1344.f, 0, 0);
  }
#else
  GTEST_SKIP() << "NVFP4 conversion requires CUDA 12.8 or newer";
#endif
}

}  // namespace
