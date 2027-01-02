/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <assert.h>
#include <cuda_runtime.h>
#include <transformer_engine/fused_router.h>

#include <algorithm>
#include <cstdint>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/logging.h"
#include "../utils.cuh"
#include "utils.h"

namespace transformer_engine {
namespace fused_router {

// Fixed launch geometry for each input shape bounds scratch to at most 1 KiB.
// Each CTA contributes one FP32 partial sum.
constexpr int kAuxLossMaxReductionBlocks = 256;
constexpr int kAuxLossFwdThreads = 512;
constexpr int kAuxLossFwdWarps = kAuxLossFwdThreads / kThreadsPerWarp;
constexpr int kAuxLossBwdThreads = 256;
constexpr int kAuxLossBwdWarps = kAuxLossBwdThreads / kThreadsPerWarp;

int aux_loss_reduction_blocks(int num_rows) {
  NVTE_CHECK(num_rows >= 0, "num_rows must be nonnegative, got ", num_rows);
  return std::max(1, std::min(num_rows, kAuxLossMaxReductionBlocks));
}

namespace {

// Pick the widest vector byte width in {16, 8, 4, 2, 1} that divides both the
// row byte length and base pointer alignment, returning elements per load/store.
template <typename DataType>
inline int select_aux_loss_vec_elts(const DataType* ptr, int num_cols) {
  const size_t row_bytes = static_cast<size_t>(num_cols) * sizeof(DataType);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  for (size_t vec_bytes : {size_t{16}, size_t{8}, size_t{4}, size_t{2}, size_t{1}}) {
    if (vec_bytes > 16 || vec_bytes % sizeof(DataType) != 0) continue;
    if ((row_bytes % vec_bytes) == 0 && (addr % vec_bytes) == 0) {
      return static_cast<int>(vec_bytes / sizeof(DataType));
    }
  }
  return 1;
}

inline int select_aux_loss_col_threads(int vecs_per_row) {
  return std::max(1, std::min(vecs_per_row, kAuxLossFwdThreads));
}

inline int select_aux_loss_fwd_grid_size(int num_rows, int num_cols, int kVec) {
  const int vecs_per_row = std::max(1, num_cols / kVec);
  const int col_threads = select_aux_loss_col_threads(vecs_per_row);
  const int row_threads = std::max(1, kAuxLossFwdThreads / col_threads);
  const int64_t row_blocks = std::max<int64_t>(
      1, DIVUP(static_cast<int64_t>(num_rows), static_cast<int64_t>(row_threads)));
  return std::min(aux_loss_reduction_blocks(num_rows), static_cast<int>(row_blocks));
}

// Shared vectorized forward reduction body for host-scalar and graph-safe paths.
// Uses 2D thread tiling (col_threads x row_threads) inside a fixed-size CTA so
// small and non-power-of-2 expert counts keep full warp occupancy while wide
// expert counts stream 128-bit coalesced loads over strided CTA row partitions.
template <bool kGraphSafe, typename DataType, typename IndexType, int kVec>
__global__ void __launch_bounds__(kAuxLossFwdThreads)
    fused_moe_aux_loss_forward_vec_kernel(const DataType* __restrict__ probs,
                                          const IndexType* __restrict__ tokens_per_expert,
                                          int total_num_tokens,
                                          const int64_t* __restrict__ total_num_tokens_ptr,
                                          int num_experts, int num_rows, int num_cols, int topk,
                                          float coeff, float* __restrict__ Coeff_buf,
                                          float* __restrict__ partial_sums, int col_threads) {
  const int tid = static_cast<int>(threadIdx.x);
  const int row_threads = kAuxLossFwdThreads / col_threads;
  const int active_threads = row_threads * col_threads;
  const bool is_active = tid < active_threads;
  const int ty = is_active ? (tid / col_threads) : 0;
  const int tx = is_active ? (tid - ty * col_threads) : 0;

  const int64_t vecs_per_row = static_cast<int64_t>(num_cols) / kVec;
  const int64_t row_step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(row_threads);
  const int64_t row_start =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(row_threads) + ty;
  const int64_t total_rows = static_cast<int64_t>(num_rows);
  const size_t col_stride = static_cast<size_t>(num_cols);
  const size_t ptr_step = static_cast<size_t>(row_step) * col_stride;

  using VecT = Vec<DataType, kVec>;
  CompType thread_sum = CompType(0);

  if (is_active) {
    for (int64_t v = tx; v < vecs_per_row; v += col_threads) {
      const int64_t col = v * kVec;
      CompType tpe[kVec];
#pragma unroll
      for (int e = 0; e < kVec; ++e) {
        tpe[e] = static_cast<CompType>(tokens_per_expert[col + e]);
      }

      CompType acc[kVec];
#pragma unroll
      for (int e = 0; e < kVec; ++e) {
        acc[e] = CompType(0);
      }

      int64_t row = row_start;
      const DataType* row_ptr =
          probs + static_cast<size_t>(row) * col_stride + static_cast<size_t>(col);
      for (; row + row_step * 3 < total_rows; row += row_step * 4, row_ptr += ptr_step * 4) {
        VecT v0, v1, v2, v3;
        v0.load_from(row_ptr);
        v1.load_from(row_ptr + ptr_step);
        v2.load_from(row_ptr + ptr_step * 2);
        v3.load_from(row_ptr + ptr_step * 3);
#pragma unroll
        for (int e = 0; e < kVec; ++e) {
          acc[e] += static_cast<CompType>(v0.data.elt[e]);
          acc[e] += static_cast<CompType>(v1.data.elt[e]);
          acc[e] += static_cast<CompType>(v2.data.elt[e]);
          acc[e] += static_cast<CompType>(v3.data.elt[e]);
        }
      }
      for (; row < total_rows; row += row_step, row_ptr += ptr_step) {
        VecT v0;
        v0.load_from(row_ptr);
#pragma unroll
        for (int e = 0; e < kVec; ++e) {
          acc[e] += static_cast<CompType>(v0.data.elt[e]);
        }
      }

#pragma unroll
      for (int e = 0; e < kVec; ++e) {
        thread_sum += acc[e] * tpe[e];
      }
    }
  }

  __shared__ CompType warp_sums[kAuxLossFwdWarps];
  const int warp_id = tid / kThreadsPerWarp;
  const int lane_id = tid % kThreadsPerWarp;

  CompType wsum = warp_allreduce_sum(thread_sum);
  if (lane_id == 0) {
    warp_sums[warp_id] = wsum;
  }
  __syncthreads();

  if (warp_id == 0) {
    CompType val = (lane_id < kAuxLossFwdWarps) ? warp_sums[lane_id] : CompType(0);
    val = warp_allreduce_sum(val);
    if (lane_id == 0) {
      float c_coeff;
      if constexpr (kGraphSafe) {
        (void)total_num_tokens;
        const float total_tokens = static_cast<float>(*total_num_tokens_ptr);
        c_coeff = (static_cast<float>(num_experts) * coeff) / static_cast<float>(topk) /
                  total_tokens / total_tokens;
        if (blockIdx.x == 0) {
          Coeff_buf[0] = c_coeff;
        }
      } else {
        (void)total_num_tokens;
        (void)total_num_tokens_ptr;
        (void)num_experts;
        (void)topk;
        c_coeff = coeff;
        if (blockIdx.x == 0) {
          Coeff_buf[0] = c_coeff;
        }
      }
      partial_sums[blockIdx.x] = static_cast<float>(val * c_coeff);
    }
  }
}

}  // namespace

void populate_aux_loss_workspace_config(Tensor& workspace) {
  if (workspace.data.dptr == nullptr) {
    // This fixed capacity can be reused across all input shapes on a stream.
    workspace.data.shape = {kAuxLossMaxReductionBlocks};
    workspace.data.dtype = DType::kFloat32;
    return;
  }
  NVTE_CHECK(workspace.data.dtype == DType::kFloat32, "Aux-loss workspace must have FP32 dtype.");
  NVTE_CHECK(workspace.numel() >= kAuxLossMaxReductionBlocks, "Aux-loss workspace needs at least ",
             kAuxLossMaxReductionBlocks, " FP32 elements, got ", workspace.numel());
}

void check_aux_loss_const_buffer(const Tensor& const_buf) {
  NVTE_CHECK(const_buf.data.dtype == DType::kFloat32 && const_buf.numel() >= 2,
             "Aux-loss constant buffer must contain at least two FP32 elements.");
}

// One full warp reads fixed, strided slices and combines them with a fixed tree.
// The final FP32 sum is also stored in Coeff_buf[1].
template <typename DataType>
__global__ void reduce_aux_loss_partials(const float* partial_sums, int num_partials,
                                         float* Coeff_buf, DataType* aux_loss) {
  const int lane_id = threadIdx.x;
  float sum = 0.0f;
  for (int i = lane_id; i < num_partials; i += kThreadsPerWarp) {
    sum += partial_sums[i];
  }
  for (int offset = kThreadsPerWarp / 2; offset > 0; offset /= 2) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  if (lane_id == 0) {
    Coeff_buf[1] = sum;
    aux_loss[0] = static_cast<DataType>(sum);
  }
}

template <typename DataType, typename IndexType>
void fused_moe_aux_loss_forward_kernel_launcher(const DataType* probs,
                                                const IndexType* tokens_per_expert,
                                                int total_num_tokens, int num_experts, int num_rows,
                                                int num_cols, int topk, float coeff,
                                                DataType* aux_loss, float* Coeff_buf,
                                                cudaStream_t stream, float* partial_sums) {
  NVTE_CHECK(num_cols > 0, "num_cols must be positive, got ", num_cols);
  NVTE_CHECK(num_experts > 0, "num_experts must be positive, got ", num_experts);
  NVTE_CHECK(static_cast<int64_t>(num_rows) * num_cols <= INT_MAX,
             "num_rows * num_cols exceeds INT_MAX (kernel uses int offsets), got ",
             static_cast<int64_t>(num_rows) * num_cols);
  // Sequence aux loss batches independent sequences along the expert dimension.
  NVTE_CHECK(num_cols % num_experts == 0, "Number of input columns (", num_cols,
             ") must be a multiple of number of experts (", num_experts, ").");

  const int kVec = select_aux_loss_vec_elts(probs, num_cols);
  const int grid_size = select_aux_loss_fwd_grid_size(num_rows, num_cols, kVec);
  const int col_threads = select_aux_loss_col_threads(num_cols / kVec);

  // The forward kernel scales each partial sum by C_coeff before the final reduction.
  const float C_coeff = (static_cast<float>(num_experts) * coeff) / static_cast<float>(topk) /
                        static_cast<float>(total_num_tokens) / static_cast<float>(total_num_tokens);

  auto launch_vec = [&](auto vec_tag) {
    constexpr int kV = decltype(vec_tag)::value;
    fused_moe_aux_loss_forward_vec_kernel<false, DataType, IndexType, kV>
        <<<grid_size, kAuxLossFwdThreads, 0, stream>>>(
            probs, tokens_per_expert, total_num_tokens, nullptr, num_experts, num_rows, num_cols,
            topk, C_coeff, Coeff_buf, partial_sums, col_threads);
  };
  switch (kVec) {
    case 8:
      launch_vec(std::integral_constant<int, 8>{});
      break;
    case 4:
      launch_vec(std::integral_constant<int, 4>{});
      break;
    case 2:
      launch_vec(std::integral_constant<int, 2>{});
      break;
    default:
      launch_vec(std::integral_constant<int, 1>{});
      break;
  }
  NVTE_CHECK_CUDA(cudaGetLastError());

  reduce_aux_loss_partials<DataType>
      <<<1, kThreadsPerWarp, 0, stream>>>(partial_sums, grid_size, Coeff_buf, aux_loss);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void fused_moe_aux_loss_forward(const Tensor& probs, const Tensor& tokens_per_expert,
                                int total_num_tokens, int num_experts, int num_rows, int num_cols,
                                int topk, float coeff, Tensor& aux_loss, Tensor& Coeff_buf,
                                cudaStream_t stream, float* partial_sums) {
  TE_ROUTER_PROBS_TYPE_SWITCH_ALL(
      probs.data.dtype, DataType,
      TE_ROUTER_INDEX_TYPE_SWITCH_ALL(
          tokens_per_expert.data.dtype, IndexType,
          fused_moe_aux_loss_forward_kernel_launcher<DataType, IndexType>(
              reinterpret_cast<DataType*>(probs.data.dptr),
              reinterpret_cast<IndexType*>(tokens_per_expert.data.dptr), total_num_tokens,
              num_experts, num_rows, num_cols, topk, coeff,
              reinterpret_cast<DataType*>(aux_loss.data.dptr),
              reinterpret_cast<float*>(Coeff_buf.data.dptr), stream, partial_sums);););
}

template <typename DataType, typename IndexType>
void fused_moe_aux_loss_forward_kernel_launcher_graph_safe(
    const DataType* probs, const IndexType* tokens_per_expert, const int64_t* total_num_tokens_dev,
    int num_experts, int num_rows, int num_cols, int topk, float coeff, DataType* aux_loss,
    float* Coeff_buf, cudaStream_t stream, float* partial_sums) {
  NVTE_CHECK(num_cols > 0, "num_cols must be positive, got ", num_cols);
  NVTE_CHECK(num_experts > 0, "num_experts must be positive, got ", num_experts);
  NVTE_CHECK(static_cast<int64_t>(num_rows) * num_cols <= INT_MAX,
             "num_rows * num_cols exceeds INT_MAX (kernel uses int offsets), got ",
             static_cast<int64_t>(num_rows) * num_cols);
  NVTE_CHECK(num_cols % num_experts == 0, "Number of input columns (", num_cols,
             ") must be a multiple of number of experts (", num_experts, ").");

  const int kVec = select_aux_loss_vec_elts(probs, num_cols);
  const int grid_size = select_aux_loss_fwd_grid_size(num_rows, num_cols, kVec);
  const int col_threads = select_aux_loss_col_threads(num_cols / kVec);

  auto launch_vec = [&](auto vec_tag) {
    constexpr int kV = decltype(vec_tag)::value;
    fused_moe_aux_loss_forward_vec_kernel<true, DataType, IndexType, kV>
        <<<grid_size, kAuxLossFwdThreads, 0, stream>>>(
            probs, tokens_per_expert, 0, total_num_tokens_dev, num_experts, num_rows, num_cols,
            topk, coeff, Coeff_buf, partial_sums, col_threads);
  };
  switch (kVec) {
    case 8:
      launch_vec(std::integral_constant<int, 8>{});
      break;
    case 4:
      launch_vec(std::integral_constant<int, 4>{});
      break;
    case 2:
      launch_vec(std::integral_constant<int, 2>{});
      break;
    default:
      launch_vec(std::integral_constant<int, 1>{});
      break;
  }
  NVTE_CHECK_CUDA(cudaGetLastError());

  reduce_aux_loss_partials<DataType>
      <<<1, kThreadsPerWarp, 0, stream>>>(partial_sums, grid_size, Coeff_buf, aux_loss);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void fused_moe_aux_loss_forward_graph_safe(const Tensor& probs, const Tensor& tokens_per_expert,
                                           const Tensor& total_num_tokens, int num_experts,
                                           int num_rows, int num_cols, int topk, float coeff,
                                           Tensor& aux_loss, Tensor& Coeff_buf, cudaStream_t stream,
                                           float* partial_sums) {
  NVTE_CHECK(total_num_tokens.data.dtype == DType::kInt64,
             "total_num_tokens must be a 0-dim int64 tensor; got dtype ",
             static_cast<int>(total_num_tokens.data.dtype));
  NVTE_CHECK(total_num_tokens.numel() == 1,
             "total_num_tokens must contain exactly one element; got ", total_num_tokens.numel());
  TE_ROUTER_PROBS_TYPE_SWITCH_ALL(
      probs.data.dtype, DataType,
      TE_ROUTER_INDEX_TYPE_SWITCH_ALL(
          tokens_per_expert.data.dtype, IndexType,
          fused_moe_aux_loss_forward_kernel_launcher_graph_safe<DataType, IndexType>(
              reinterpret_cast<DataType*>(probs.data.dptr),
              reinterpret_cast<IndexType*>(tokens_per_expert.data.dptr),
              reinterpret_cast<const int64_t*>(total_num_tokens.data.dptr), num_experts, num_rows,
              num_cols, topk, coeff, reinterpret_cast<DataType*>(aux_loss.data.dptr),
              reinterpret_cast<float*>(Coeff_buf.data.dptr), stream, partial_sums);););
}

template <typename DataType, typename IndexType, int kVec>
__global__ void __launch_bounds__(kAuxLossBwdThreads)
    fused_moe_aux_loss_backward_vec_kernel(const float* __restrict__ Const_buf,
                                           const IndexType* __restrict__ tokens_per_expert,
                                           int num_rows, int num_cols,
                                           DataType* __restrict__ grad_aux_loss,
                                           DataType* __restrict__ grad_probs) {
  const CompType c_coeff = Const_buf[0];
  const CompType grad_val = static_cast<CompType>(grad_aux_loss[0]);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / kThreadsPerWarp;
  const int lane_id = tid % kThreadsPerWarp;

  const int64_t rows_per_cta =
      (static_cast<int64_t>(num_rows) + static_cast<int64_t>(gridDim.x) - 1) /
      static_cast<int64_t>(gridDim.x);
  const int64_t row_begin = static_cast<int64_t>(blockIdx.x) * rows_per_cta;
  const int64_t row_end = (row_begin + rows_per_cta < static_cast<int64_t>(num_rows))
                              ? (row_begin + rows_per_cta)
                              : static_cast<int64_t>(num_rows);
  if (row_begin >= row_end) return;

  if constexpr (kVec == 0) {
    // Single-column fast path: every element is identical, so stream flat vectorized stores.
    const DataType val =
        static_cast<DataType>((c_coeff * static_cast<CompType>(tokens_per_expert[0])) * grad_val);
    const size_t total_elts = static_cast<size_t>(num_rows);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(grad_probs);
    const size_t global_tid = static_cast<size_t>(blockIdx.x) * kAuxLossBwdThreads + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * kAuxLossBwdThreads;
    if ((addr & 15) == 0) {
      constexpr size_t kFlatVec = 16 / sizeof(DataType);
      const size_t n_vecs = total_elts / kFlatVec;
      using VecT = Vec<DataType, kFlatVec>;
      VecT v;
#pragma unroll
      for (size_t e = 0; e < kFlatVec; ++e) v.data.elt[e] = val;
      for (size_t i = global_tid; i < n_vecs; i += stride) {
        v.store_to(grad_probs + i * kFlatVec);
      }
      const size_t tail_start = n_vecs * kFlatVec;
      if (tail_start + global_tid < total_elts) {
        grad_probs[tail_start + global_tid] = val;
      }
    } else {
      for (size_t i = global_tid; i < total_elts; i += stride) {
        grad_probs[i] = val;
      }
    }
  } else {
    constexpr int kColTile = 2048;
    using VecT = Vec<DataType, kVec>;
    __shared__ alignas(16) DataType smem_row[kColTile];

    const int64_t num_cols64 = static_cast<int64_t>(num_cols);
    for (int64_t col_base = 0; col_base < num_cols64; col_base += kColTile) {
      const int64_t rem = num_cols64 - col_base;
      const int tile_cols = static_cast<int>((rem < kColTile) ? rem : kColTile);
      for (int c = tid; c < tile_cols; c += kAuxLossBwdThreads) {
        smem_row[c] = static_cast<DataType>(
            (c_coeff * static_cast<CompType>(tokens_per_expert[col_base + c])) * grad_val);
      }
      __syncthreads();

      const int vecs_per_tile = tile_cols / kVec;
      for (int64_t row = row_begin + warp_id; row < row_end; row += kAuxLossBwdWarps) {
        DataType* row_out =
            grad_probs + static_cast<size_t>(row) * num_cols + static_cast<size_t>(col_base);
        for (int v = lane_id; v < vecs_per_tile; v += kThreadsPerWarp) {
          VecT out_vec;
          out_vec.load_from(&smem_row[v * kVec]);
          out_vec.store_to(row_out + v * kVec);
        }
      }

      if (col_base + static_cast<int64_t>(kColTile) < num_cols64) {
        __syncthreads();
      }
    }
  }
}

template <typename DataType, typename IndexType>
void fused_moe_aux_loss_backward_kernel_launcher(const float* Const_buf,
                                                 const IndexType* tokens_per_expert, int num_rows,
                                                 int num_cols, DataType* grad_aux_loss,
                                                 DataType* grad_probs, cudaStream_t stream) {
  NVTE_CHECK(static_cast<int64_t>(num_rows) * num_cols <= INT_MAX,
             "num_rows * num_cols exceeds INT_MAX (kernel uses int offsets), got ",
             static_cast<int64_t>(num_rows) * num_cols);
  if (num_rows == 0 || num_cols == 0) return;

  const size_t max_blocks = 8 * static_cast<size_t>(cuda::sm_count());
  auto launch_vec = [&](auto vec_tag) {
    constexpr int kV = decltype(vec_tag)::value;
    const size_t blocks_needed =
        (kV == 0)
            ? DIVUP(static_cast<size_t>(num_rows) / 8 + 1, static_cast<size_t>(kAuxLossBwdThreads))
            : DIVUP(static_cast<size_t>(num_rows), static_cast<size_t>(kAuxLossBwdWarps));
    const int grid_size =
        static_cast<int>(std::max<size_t>(1, std::min(blocks_needed, max_blocks)));
    fused_moe_aux_loss_backward_vec_kernel<DataType, IndexType, kV>
        <<<grid_size, kAuxLossBwdThreads, 0, stream>>>(Const_buf, tokens_per_expert, num_rows,
                                                       num_cols, grad_aux_loss, grad_probs);
  };

  if (num_cols == 1) {
    launch_vec(std::integral_constant<int, 0>{});
  } else {
    const int kVec = select_aux_loss_vec_elts(grad_probs, num_cols);
    switch (kVec) {
      case 8:
        launch_vec(std::integral_constant<int, 8>{});
        break;
      case 4:
        launch_vec(std::integral_constant<int, 4>{});
        break;
      case 2:
        launch_vec(std::integral_constant<int, 2>{});
        break;
      default:
        launch_vec(std::integral_constant<int, 1>{});
        break;
    }
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void fused_moe_aux_loss_backward(const Tensor& Const_buf, const Tensor& tokens_per_expert,
                                 int num_rows, int num_cols, Tensor& grad_aux_loss,
                                 Tensor& grad_probs, cudaStream_t stream) {
  TE_ROUTER_PROBS_TYPE_SWITCH_ALL(
      grad_aux_loss.data.dtype, DataType,
      TE_ROUTER_INDEX_TYPE_SWITCH_ALL(
          tokens_per_expert.data.dtype, IndexType,
          fused_moe_aux_loss_backward_kernel_launcher<DataType, IndexType>(
              reinterpret_cast<float*>(Const_buf.data.dptr),
              reinterpret_cast<IndexType*>(tokens_per_expert.data.dptr), num_rows, num_cols,
              reinterpret_cast<DataType*>(grad_aux_loss.data.dptr),
              reinterpret_cast<DataType*>(grad_probs.data.dptr), stream);););
}

}  // namespace fused_router
}  // namespace transformer_engine

void nvte_fused_moe_aux_loss_forward(const NVTETensor probs, const NVTETensor tokens_per_expert,
                                     int total_num_tokens, int num_experts, int num_rows,
                                     int num_cols, int topk, float coeff, NVTETensor aux_loss,
                                     NVTETensor Const_buf, NVTETensor workspace,
                                     cudaStream_t stream) {
  NVTE_API_CALL(nvte_fused_moe_aux_loss_forward);
  using namespace transformer_engine;
  auto& scratch = *convertNVTETensorCheck(workspace);
  fused_router::populate_aux_loss_workspace_config(scratch);
  if (scratch.data.dptr == nullptr) return;
  auto& constants = *convertNVTETensorCheck(Const_buf);
  fused_router::check_aux_loss_const_buffer(constants);
  fused_router::fused_moe_aux_loss_forward(
      *convertNVTETensorCheck(probs), *convertNVTETensorCheck(tokens_per_expert), total_num_tokens,
      num_experts, num_rows, num_cols, topk, coeff, *convertNVTETensorCheck(aux_loss), constants,
      stream, reinterpret_cast<float*>(scratch.data.dptr));
}

void nvte_fused_moe_aux_loss_forward_graph_safe(const NVTETensor probs,
                                                const NVTETensor tokens_per_expert,
                                                const NVTETensor total_num_tokens, int num_experts,
                                                int num_rows, int num_cols, int topk, float coeff,
                                                NVTETensor aux_loss, NVTETensor Const_buf,
                                                NVTETensor workspace, cudaStream_t stream) {
  NVTE_API_CALL(nvte_fused_moe_aux_loss_forward_graph_safe);
  using namespace transformer_engine;
  auto& scratch = *convertNVTETensorCheck(workspace);
  fused_router::populate_aux_loss_workspace_config(scratch);
  if (scratch.data.dptr == nullptr) return;
  auto& constants = *convertNVTETensorCheck(Const_buf);
  fused_router::check_aux_loss_const_buffer(constants);
  fused_router::fused_moe_aux_loss_forward_graph_safe(
      *convertNVTETensorCheck(probs), *convertNVTETensorCheck(tokens_per_expert),
      *convertNVTETensorCheck(total_num_tokens), num_experts, num_rows, num_cols, topk, coeff,
      *convertNVTETensorCheck(aux_loss), constants, stream,
      reinterpret_cast<float*>(scratch.data.dptr));
}

void nvte_fused_moe_aux_loss_backward(const NVTETensor Const_buf,
                                      const NVTETensor tokens_per_expert, int num_rows,
                                      int num_cols, NVTETensor grad_aux_loss, NVTETensor grad_probs,
                                      cudaStream_t stream) {
  NVTE_API_CALL(nvte_fused_moe_aux_loss_backward);
  using namespace transformer_engine;
  fused_router::fused_moe_aux_loss_backward(*convertNVTETensorCheck(Const_buf),
                                            *convertNVTETensorCheck(tokens_per_expert), num_rows,
                                            num_cols, *convertNVTETensorCheck(grad_aux_loss),
                                            *convertNVTETensorCheck(grad_probs), stream);
}
