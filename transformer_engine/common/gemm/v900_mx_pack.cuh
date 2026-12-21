// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.
#pragma once

#include <cuda_bf16.h>
#include <cstdlib>

#include "cutlass_grouped_gemm_rtc_kernel.h"
#include "nvte/grouped.hpp"
#include "ppu_adaptive_tile.hpp"

namespace transformer_engine::grouped_gemm_rtc {
using cutlass::gemm::kernel::NativeExpert;
using cutlass::gemm::kernel::ScalePair;

// Mode 12 is a distinct RTC cache key for the K48/K48/K32 dW loop.
// Changing the grouping of FP32 partial sums can change their last bits.
constexpr int kV900MxDw48 = 12;

inline bool v900_dw48_enabled() {
  const auto* opt = std::getenv("NVTE_V900_MX_DW_K48");
  return opt && opt[0] == '1' && opt[1] == '\0';
}

inline int v900_smem(const TileConfig& tile, bool mx, bool tma, bool dual_m = false,
                     bool wide_store = false) {
  if (!tma) return (tile.tile_m + tile.tile_n) * 128 * tile.stages;
  // Eight warps, each staging eight rows of packed pairs with one vector of padding.
  const int pitch = dual_m || mx ? 68 : 132;
  const int scratch = dual_m || wide_store ? 8 * 8 * pitch * 4 : tile.tile_m * 32 * 2;
  return ((tile.tile_m + tile.tile_n) * (mx ? 132 : 128) + 16) * tile.stages + scratch;
}

// Both TN maps describe 64x64 panels independently of the output tile.
// A full 256x128 grid can be retiled to 128x256 without changing the
// per-expert work prefixes when N also contains whole 256-column tiles.
inline bool v900_widen_short_wgrad(KernelConfig& kernel, TileConfig& tile) {
  if (!kernel.short_wgrad || !kernel.dual_m || kernel.input_dtype != DType::kBFloat16 ||
      kernel.common_n < 1024 || kernel.common_n % 256 || forced_tile())
    return false;
  tile.tile_m = 128;
  tile.tile_n = 256;
  kernel.dual_m = false;
  return true;
}

// Split the grid into balanced persistent waves. Long reductions benefit
// from extra independent CTAs, while tiny experts amortize startup over two tiles.
inline int v900_grid(int sms, uint64_t tasks, bool tma, bool dual, int m, int n, int k, bool mx,
                     bool short_wgrad) {
  if (!tma || !tasks) return sms * 4;
  if (tasks <= uint64_t(sms)) return int(tasks);
  // The shape averages are only scheduling hints. In particular, ragged
  // reductions always read their exact K from the expert descriptor.
  // One persistent wave amortizes descriptor and barrier initialization.
  // A 142nd long-lived CTA can force a second wave on V900.
  if (short_wgrad || (dual && (k <= 768 || (!mx && k <= 1024)))) return std::min(141, sms);
  const bool tiny = dual && mx && n <= 1024 && m >= 4096 && k >= 4096;
  const bool compact = dual && (k <= 1024 || (mx && k >= 4096 && m >= 4096));
  const uint64_t wave = tiny ? uint64_t(sms) : compact ? std::min<uint64_t>(420, 3ULL * sms)
                                                       : 6ULL * sms;
  const auto iterations = std::max<uint64_t>(2, DIVUP(tasks, wave));
  return int(DIVUP(tasks, iterations));
}

inline void tune_v900_tile(TileConfig& tile, int m, int n, int k, bool mx, bool tma) {
  if (!tma || forced_tile()) return;
  const bool wide = m < 256 || (!mx && n <= 1024 && m >= 768 && k <= 2048);
  tile = {wide ? 128 : 256, wide ? 256 : 128, mx ? 128 : 64, 4};
}

inline bool v900_dual_m(const TileConfig& tile, bool tma, int mode) {
  return tma && mode >= 2 && tile.tile_m == 256 && tile.tile_n == 128 && tile.stages >= 4;
}

inline int v900_threads(const TileConfig& tile, bool tma, bool dual_m) {
  return (dual_m ? 256 : tile.tile_m * 2) + (tma ? 128 : 0);
}

// One byte per element. Keep the packing allocation on the caller's stream.
// A device without stream-ordered allocation can still use the fused transpose.
struct V900Packing {
  cudaStream_t stream;
  unsigned char* data = nullptr;
  explicit V900Packing(cudaStream_t s) : stream(s) {}
  V900Packing(const V900Packing&) = delete;
  V900Packing& operator=(const V900Packing&) = delete;
  bool reserve(size_t bytes) {
    if (!bytes) return true;
    auto err = cudaMallocAsync(reinterpret_cast<void**>(&data), bytes, stream);
    if (err == cudaErrorMemoryAllocation || err == cudaErrorNotSupported) {
      (void)cudaGetLastError();
      data = nullptr;
      return false;
    }
    NVTE_CHECK_CUDA(err);
    return true;
  }
  ~V900Packing() {
    if (data) cudaFreeAsync(data, stream);
  }
};

// Only the last incomplete wave is split. Each boundary tile is assigned a
// contiguous group of workers. Sum their FP32 fragments in ascending K order,
// then permute the accumulator layout and round to BF16 exactly once.
static __global__ void merge_v900_stream_k(const float4* partial, unsigned* out, int nt,
                                           unsigned tiles, unsigned producers) {
  const unsigned r = blockIdx.x, rest = gridDim.x;
  const unsigned first = (r * producers + rest - 1) / rest;
  const unsigned last = ((r + 1) * producers + rest - 1) / rest;
  const unsigned tile = tiles - rest + r;
  constexpr unsigned elements = 256 * 128 / 4;
  // 32 blocks per tile keep narrow grids busy even for only a handful of tails.
  const unsigned stripe = blockIdx.y % 4;
  const int section = blockIdx.y / 8, fragment = blockIdx.y / 4 % 2;
  const int lane = threadIdx.x % 32;
  const int source = section * 64 + threadIdx.x % 64;
  const int row = (threadIdx.x % 64 / 32) * 16 + lane / 4;
  const int j = threadIdx.x / 64;
  const int index = (fragment * 16 + stripe * 4 + j) * 256 + source;
  float4 x = partial[first * elements + index];
#pragma unroll 4
  for (unsigned l = first + 1; l < last; ++l) {
    float4 y = partial[l * elements + index];
    x.x += y.x;
    x.y += y.y;
    x.z += y.z;
    x.w += y.w;
  }
  __shared__ __align__(16) unsigned buf[32][20];
  const auto a = __floats2bfloat162_rn(x.x, x.y);
  const auto c = __floats2bfloat162_rn(x.z, x.w);
  buf[row][j * 4 + lane % 4] = *reinterpret_cast<const unsigned*>(&a);
  buf[row + 8][j * 4 + lane % 4] = *reinterpret_cast<const unsigned*>(&c);
  __syncthreads();
  if (threadIdx.x < 128) {
    const int m = (tile / nt) * 256 + section / 2 * 128 + fragment * 64 + section % 2 * 32;
    const int n = tile % nt * 64 + stripe * 16;
    const int y = threadIdx.x / 4, col = threadIdx.x % 4 * 4;
    *reinterpret_cast<uint4*>(out + int64_t(m + y) * nt * 64 + n + col) =
        *reinterpret_cast<const uint4*>(&buf[y][col]);
  }
}

// Odd multiples of 128 bytes avoid the periodic throughput loss at even
// K-panel strides on V900. Only the packed transpose stride changes. The
// logical TMA bounds, scaling and contraction length remain the original K.
__host__ __device__ inline uint64_t v900_mx_pitch(uint64_t k, bool pad) {
  return pad && k >= 1024 ? (((k + 127) / 128) | 1ULL) * 128 : k;
}

// Convert TE columnwise quantized data to K-major once per operand. A TMA
// tile can then reuse the packed bytes across all M/N tiles. With PackB,
// the B transpose also permutes the 32 vectors in each padded scale panel.
// Both layouts use the same reduction axis and leave TE's inputs untouched.
template <bool PackB>
static __global__ void v900_transpose_mx(const NativeExpert* experts, const ScalePair* scales,
                                         int groups, bool ta, bool tb, bool pad_k) {
  const auto* packed = scales + groups;
  __shared__ unsigned tile[64][17];
  const int x = threadIdx.x % 16, y = threadIdx.x / 16;
  for (int g = blockIdx.y; g < groups; g += gridDim.y) {
    const auto& e = experts[g];
    if (!e.m || !e.n || !e.k) continue;
    uint64_t b = packed[g].b;
    if constexpr (PackB) {
      // The second B pointer holds the original scales. The transposed
      // matrix ends immediately before the new scale panels.
      const auto* src = reinterpret_cast<const uint4*>(b);
      auto* dst = reinterpret_cast<uint4*>(scales[g].b);
      b = scales[g].b - uint64_t(e.n) * e.k;
      const int64_t vectors = int64_t((e.n + 127) / 128) * ((e.k + 127) / 128) * 32;
      const int lane = threadIdx.x % 32;
      for (int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; j < vectors;
           j += int64_t(gridDim.x) * blockDim.x)
        dst[j] = src[j - lane + (lane % 4) * 8 + lane / 4];
    }
    for (int operand = !ta; operand < 2 - int(tb); ++operand) {
      const int rows = e.k, cols = operand ? e.n : e.m;
      const int pitch = v900_mx_pitch(rows, pad_k);
      const int nt = (cols + 63) / 64;
      const auto* src = reinterpret_cast<const char*>(operand ? e.b : e.a);
      auto* dst = reinterpret_cast<char*>(operand ? b : packed[g].a);
      const int64_t tasks = int64_t((rows + 63) / 64) * nt;
      for (int64_t id = blockIdx.x; id < tasks; id += gridDim.x) {
        const int r = int(id / nt) * 64, c = int(id % nt) * 64;
        unsigned word[4]{};
        if (r + y * 4 < rows && c + x * 4 < cols) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            word[j] = *reinterpret_cast<const unsigned*>(
                src + int64_t(r + y * 4 + j) * cols + c + x * 4);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          unsigned lo = __byte_perm(word[0], word[1], 0x40 + 0x11 * j);
          unsigned hi = __byte_perm(word[2], word[3], 0x40 + 0x11 * j);
          tile[x * 4 + j][y] = __byte_perm(lo, hi, 0x5410);
        }
        __syncthreads();
        if (c + y * 4 < cols && r + x * 4 < rows) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            *reinterpret_cast<unsigned*>(dst + int64_t(c + y * 4 + j) * pitch + r + x * 4) =
                tile[y * 4 + j][x];
        }
        __syncthreads();
      }
    }
  }
}

inline void pack_v900_mx(const NativeExpert* experts, const ScalePair* scales, int groups, bool ta,
                         bool tb, int sms, cudaStream_t stream, bool pack_b_scales = false,
                         bool pad_k = false) {
  if (!ta && tb) return;
  dim3 grid(std::max(8, sms * 16 / groups), std::min(65535, groups));
  if (pack_b_scales)
    v900_transpose_mx<true><<<grid, 256, 0, stream>>>(experts, scales, groups, ta, tb, pad_k);
  else
    v900_transpose_mx<false><<<grid, 256, 0, stream>>>(experts, scales, groups, ta, tb, pad_k);
  NVTE_CHECK_CUDA(cudaGetLastError());
}
}  // namespace transformer_engine::grouped_gemm_rtc
