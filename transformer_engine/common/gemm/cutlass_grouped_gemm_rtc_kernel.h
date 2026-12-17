/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#pragma once

#include "../util/rtc.h"

namespace transformer_engine::grouped_gemm_rtc {

struct TileConfig;
bool grouped_tensor_headers_available();
std::vector<std::string> actlize_compiler_options();
std::vector<std::string> v900_compiler_options();
bool v900_headers_available();

struct KernelConfig {
  int sm_arch;
  bool trans_a, trans_b;  // CUTLASS layouts, after the TE operand swap.
  DType input_dtype, output_dtype;
  bool grouped_tensor;
  int common_n = 0, common_k = 0;  // Nonzero when every expert shares these weight dimensions.
  bool mx_tma = false;
  int vector_mode = 1;  // 1 generic, 2 complete N panels, 3 complete M/N panels.
  DType weight_dtype = DType::kNumTypes;  // MXFP8 HYBRID can mix E4M3 and E5M2.
  bool dual_m = false;  // Two 64-row MMAs per warpgroup on V900.
  int common_m = 0;  // Uniform output grids admit direct expert addressing.
  bool short_wgrad = false;  // Candidate for one transaction per output tile on V900.
  bool pack_b_scales = false;  // Lane-major B scales in the V900 transpose buffer.
  // For dense V900 MXFP8, modes 4 and 8 split K, and 9 splits N.
  // Mode 3 uses the regular tile order with direct launch parameters.
  bool direct_mx = false;
};

// The process-wide cache owns each module for the lifetime of its CUDA function.
struct CompiledKernel {
  rtc::Kernel module;
  CUfunction function;
  int smem_size;

  CompiledKernel(int device, const std::string& symbol, std::string cubin, int host_smem);
};

const CompiledKernel& get_or_compile(int device, const KernelConfig& kernel, const TileConfig& tile,
                                     int host_smem);

}  // namespace transformer_engine::grouped_gemm_rtc
