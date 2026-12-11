/***************************************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_GEMM_NVFP4_CUTLASS_GROUPED_GEMM_CUH_
#define TRANSFORMER_ENGINE_COMMON_GEMM_NVFP4_CUTLASS_GROUPED_GEMM_CUH_

#include <cuda_runtime_api.h>
#include <transformer_engine/transformer_engine.h>

#include "../common.h"

namespace transformer_engine {
namespace nvfp4_cutlass {

// Pointer arrays use the cuBLAS operand convention.
struct RowScaledGroupedGemmArgs {
  void **A_ptrs;
  void **B_ptrs;
  void **a_scale_inv_ptrs;
  void **b_scale_inv_ptrs;
  void **C_ptrs;
  void **D_ptrs;
  float **alpha_ptrs;
  float **beta_ptrs;
  float **row_scale_ptrs;
  float **col_scale_ptrs;
  void **bias_ptrs;
  DType bias_dtype;
  const int *a_rows;
  const int *a_cols;
  const int *d_rows;
  const int *d_cols;
  bool a_trans;
  int num_groups;
  DType d_dtype;
  bool accumulate;
  void *workspace;
  size_t workspace_bytes;
};

void run_row_scaled_grouped_gemm(const RowScaledGroupedGemmArgs &args, cudaStream_t stream);

}  // namespace nvfp4_cutlass
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_GEMM_NVFP4_CUTLASS_GROUPED_GEMM_CUH_
