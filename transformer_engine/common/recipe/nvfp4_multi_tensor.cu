/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*
 * ---------------------------------------------------------------------------
 * MULTI-TENSOR NVFP4 2D PARTIAL-SHARD KERNELS
 *
 * Multi-tensor versions of the NVFP4 2D partial amax / fused scale / partial cast helpers in
 * nvfp4.cu, for casting the master-weight shards of a distributed optimizer to NVFP4 model
 * weights. They give the same bytes as those helpers, with these differences:
 *
 * - One launch covers up to kMaxTensorsPerLaunch tensors. Per-tensor metadata is passed as a
 *   kernel parameter, so the calls are CUDA-graph capturable and need no device buffers.
 * - One thread handles one 16x16 tile, with vector loads of tile rows and 8-byte stores of the
 *   FP4 bytes of tiles that the shard covers fully, and only the tile rows the shard touches
 *   are launched. The per-tensor kernels use one 256-thread block per tile of the whole tensor.
 * - Each value is converted to `cast_dtype` in registers, which gives the values of
 *   input.to(cast_dtype) without materializing that copy (for instance an FP32 master shard
 *   cast to a BF16 model weight). For the tile amax, round(max |x|) == max |round(x)| because
 *   round-to-nearest-even is monotonic and symmetric.
 * - The per-tensor global amax is the maximum of the all-reduced tile amaxes (the maximum of
 *   the per-tile maxima is the maximum of the tensor), so it needs no pass over the shard and
 *   no all-reduce of its own.
 * ---------------------------------------------------------------------------
 */

#include <transformer_engine/recipe.h>
#include <transformer_engine/transpose.h>

#include <algorithm>
#include <climits>
#include <type_traits>
#include <vector>

#include "../cast/nvfp4/core_nvfp4.cuh"
#include "../common.h"
#include "../util/ptx_arch_spec.cuh"
#include "../utils.cuh"
#include "partial_cast.h"

namespace transformer_engine {
namespace nvfp4_recipe {
namespace multi_tensor {

#if FP4_TYPE_SUPPORTED

constexpr int kTileDim = 16;
constexpr int kThreadsPerBlock = 256;
// Kernel parameters stay below 4 KB.
constexpr int kMaxTensorsPerLaunch = 24;
constexpr int kMaxGlobalAmaxTensors = 128;
constexpr int kMaxScaleTensors = 48;
constexpr int kMaxTransposeTensors = 32;
constexpr int kTransposeTile = 256;  // 256x256 logical FP4 elements (128 B/row, 16x16 scale tiles)
constexpr int kTransposeTileU32 = 32;                    // 256 / 8 uint32_t words per row
constexpr int64_t kGlobalAmaxMultiCtaThreshold = 65536;  // 256 KB of FP32 block amaxes
constexpr int64_t kGlobalAmaxBlocksPerCta = 32768;       // 128 KB per CTA when splitting
constexpr int kGlobalAmaxMaxCtasPerTensor = 32;

// One tensor's shard as seen by the amax and cast kernels.
struct ShardMeta {
  const void *input;          // shard of the flattened [h, w] tensor, `len` elements
  uint8_t *output;            // packed FP4 bytes; element idx is in output[(idx - start) / 2]
  float *block_amax;          // [tile_rows, tile_cols], contiguous
  const void *decode_scale;   // encoded [rows_padded, scale_stride]
  const float *global_scale;  // [1]
  int64_t len;
  int64_t start;
  int64_t h;
  int64_t w;
  int64_t tile_cols;
  int64_t scale_stride;
  int64_t first_tile_row;  // first tile row the shard touches
  int32_t vec_load;        // whole-tile rows can be read with vector loads
  int32_t vec_store;       // whole-tile rows can be written with 8-byte stores
};

struct ShardArgs {
  ShardMeta meta[kMaxTensorsPerLaunch];
  int64_t tile_offset[kMaxTensorsPerLaunch + 1];  // prefix sum of the tiles each shard touches
  int num_tensors;
};

struct GlobalAmaxArgs {
  const float *block_amax[kMaxGlobalAmaxTensors];
  float *global_amax[kMaxGlobalAmaxTensors];
  int64_t num_blocks[kMaxGlobalAmaxTensors];
  int32_t cta_offset[kMaxGlobalAmaxTensors + 1];  // prefix sum of CTAs assigned per tensor
  int num_tensors;
};
static_assert(sizeof(GlobalAmaxArgs) <= 4096, "GlobalAmaxArgs exceeds 4 KB kernel parameter limit");

struct ScaleMeta {
  const float *block_amax;   // [tile_rows, tile_cols]
  const float *global_amax;  // [1]
  uint8_t *target_scale;     // [rows_padded, scale_stride]
  float *target_amax;        // [1]
  int64_t tile_rows;
  int64_t tile_cols;
  int64_t rows_padded;
  int64_t scale_stride;
  int32_t vec4;  // target_scale rows can be written 4 columns at a time as uint32_t
};

struct ScaleArgs {
  ScaleMeta meta[kMaxScaleTensors];
  // Prefix sum of (row groups of 16 rows of target_scale) x (scale_stride / (vec4 ? 4 : 1)).
  int64_t work_offset[kMaxScaleTensors + 1];
  int num_tensors;
};
static_assert(sizeof(ScaleArgs) <= 4096, "ScaleArgs exceeds 4 KB kernel parameter limit");

struct TransposeMeta {
  const uint32_t *rowwise_data;      // [M, K / 8] packed FP4 (8 elements per uint32_t)
  uint32_t *columnwise_data;         // [K, M / 8] packed FP4
  const uint8_t *rowwise_scale_inv;  // [M_padded, scale_in_stride]
  uint8_t *columnwise_scale_inv;     // [K_padded, scale_out_stride]
  const float *amax_rowwise;         // [1], optional (nullptr if absent)
  float *amax_columnwise;            // [1], optional (nullptr if absent)
  int32_t M;
  int32_t K;
  int32_t M_tiles;
  int32_t K_tiles;
  int32_t scale_in_stride;
  int32_t scale_out_stride;
  int32_t K_padded;
  int32_t grid_m;
  int32_t grid_k;
  int32_t vec_in;       // interior loads can use 16-byte uint4
  int32_t vec_out;      // interior stores can use 16-byte uint4
  int32_t scale_vec4;   // columnwise_scale_inv rows can be written 4 bytes at a time as uint32_t
  int32_t scale_vec16;  // columnwise_scale_inv rows can be written 16 bytes at a time as uint4
};

struct TransposeArgs {
  TransposeMeta meta[kMaxTransposeTensors];
  int64_t cta_offset[kMaxTransposeTensors + 1];  // prefix sum of 256x256 CTAs per tensor
  int num_tensors;
};
static_assert(sizeof(TransposeArgs) <= 4096, "TransposeArgs exceeds 4 KB kernel parameter limit");

template <typename OffsetT>
__device__ __forceinline__ int find_tensor(const OffsetT *offsets, int n, int64_t t) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (static_cast<int64_t>(offsets[mid]) <= t) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// An input value as input.to(CType) gives it, in FP32.
template <typename IType, typename CType>
__device__ __forceinline__ float cast_value(const float x) {
  if constexpr (std::is_same_v<CType, float> || std::is_same_v<CType, IType>) {
    return x;
  } else if constexpr (std::is_same_v<CType, bf16>) {
    return __bfloat162float(__float2bfloat16_rn(x));
  } else {
    static_assert(std::is_same_v<CType, fp16>, "Unsupported cast type");
    return __half2float(__float2half_rn(x));
  }
}

// Four consecutive values, 16-byte aligned for FP32 and 8-byte aligned for 16-bit types.
template <typename IType>
__device__ __forceinline__ void load4(const IType *p, float (&v)[4]) {
  if constexpr (sizeof(IType) == 4) {
    const float4 t = __ldg(reinterpret_cast<const float4 *>(p));
    v[0] = t.x;
    v[1] = t.y;
    v[2] = t.z;
    v[3] = t.w;
  } else {
    static_assert(sizeof(IType) == 2, "Unsupported input type");
    const uint2 t = __ldg(reinterpret_cast<const uint2 *>(p));
    const IType *e = reinterpret_cast<const IType *>(&t);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = static_cast<float>(e[j]);
  }
}

// Tile (tile_row, tile_col) of shard `m` for thread t of the launch.
__device__ __forceinline__ void tile_of(const ShardMeta &m, const int64_t local, int64_t *r0,
                                        int64_t *c0) {
  *r0 = (m.first_tile_row + local / m.tile_cols) * kTileDim;
  *c0 = (local % m.tile_cols) * kTileDim;
}

__device__ __forceinline__ bool tile_in_shard(const ShardMeta &m, const int64_t r0,
                                              const int64_t c0) {
  return (r0 + kTileDim <= m.h) && (c0 + kTileDim <= m.w) && (r0 * m.w + c0 >= m.start) &&
         ((r0 + kTileDim - 1) * m.w + c0 + kTileDim - 1 < m.start + m.len);
}

template <typename IType, typename CType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    partial_amax_kernel(const ShardArgs args, const int64_t total_tiles) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= total_tiles) return;
  const int ti = find_tensor(args.tile_offset, args.num_tensors, t);
  const ShardMeta &m = args.meta[ti];
  int64_t r0, c0;
  tile_of(m, t - args.tile_offset[ti], &r0, &c0);
  const int64_t end = m.start + m.len;
  const IType *in = reinterpret_cast<const IType *>(m.input) - m.start;

  float amax = 0.f;
  if (m.vec_load && tile_in_shard(m, r0, c0)) {
#pragma unroll 4
    for (int r = 0; r < kTileDim; ++r) {
      const IType *row = in + (r0 + r) * m.w + c0;
#pragma unroll
      for (int k = 0; k < kTileDim / 4; ++k) {
        float v[4];
        load4(row + 4 * k, v);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
      }
    }
  } else {
    bool any = false;
    for (int r = 0; r < kTileDim && r0 + r < m.h; ++r) {
      for (int c = 0; c < kTileDim && c0 + c < m.w; ++c) {
        const int64_t idx = (r0 + r) * m.w + c0 + c;
        if (idx >= m.start && idx < end) {
          amax = fmaxf(amax, fabsf(static_cast<float>(in[idx])));
          any = true;
        }
      }
    }
    // Tiles of other ranks are not written; the caller zero-initializes the amax buffer.
    if (!any) return;
  }
  m.block_amax[(r0 / kTileDim) * m.tile_cols + c0 / kTileDim] = cast_value<IType, CType>(amax);
}

// Zero only the global_amax slots that will be reduced across multiple CTAs via atomicMax.
__global__ void zero_multi_cta_amaxes_kernel(const GlobalAmaxArgs args) {
  const int ti = threadIdx.x;
  if (ti < args.num_tensors && args.cta_offset[ti + 1] - args.cta_offset[ti] > 1) {
    *args.global_amax[ti] = 0.f;
  }
}

// One or more blocks per tensor: global amax = maximum of the (all-reduced) block amaxes.
__global__ void __launch_bounds__(kThreadsPerBlock) global_amax_kernel(const GlobalAmaxArgs args) {
  const int ti = find_tensor(args.cta_offset, args.num_tensors, blockIdx.x);
  const int64_t cta_idx = blockIdx.x - args.cta_offset[ti];
  const int64_t num_ctas = args.cta_offset[ti + 1] - args.cta_offset[ti];
  const float *block_amax = args.block_amax[ti];
  const int64_t n = args.num_blocks[ti];

  const int64_t chunk = (n + num_ctas - 1) / num_ctas;
  const int64_t start = cta_idx * chunk;
  const int64_t end = min(start + chunk, n);

  float a = 0.f;
  if (start < end) {
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(block_amax + start);
    const int64_t misalign = static_cast<int64_t>((16u - (base_addr & 15u)) & 15u) >> 2;
    const int64_t vec_start = min(start + misalign, end);
    for (int64_t idx = start + threadIdx.x; idx < vec_start; idx += blockDim.x) {
      a = fmaxf(a, __ldg(block_amax + idx));
    }
    const int64_t vec_count = (end - vec_start) >> 2;
    const float4 *vec_ptr = reinterpret_cast<const float4 *>(block_amax + vec_start);
    for (int64_t v = threadIdx.x; v < vec_count; v += blockDim.x) {
      const float4 val = __ldg(vec_ptr + v);
      a = fmaxf(a, fmaxf(fmaxf(val.x, val.y), fmaxf(val.z, val.w)));
    }
    const int64_t tail_start = vec_start + (vec_count << 2);
    for (int64_t idx = tail_start + threadIdx.x; idx < end; idx += blockDim.x) {
      a = fmaxf(a, __ldg(block_amax + idx));
    }
  }

  for (int d = 16; d > 0; d >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, d));
  __shared__ float smem[kThreadsPerBlock / 32];
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = a;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 0; i < kThreadsPerBlock / 32; ++i) a = fmaxf(a, smem[i]);
    if (num_ctas == 1) {
      *args.global_amax[ti] = a;
    } else if (a > 0.f) {
      // `a` is guaranteed non-negative and non-NaN (fmaxf with +0.f), so IEEE-754 uint order
      // matches float order.
      atomicMax(reinterpret_cast<unsigned int *>(args.global_amax[ti]), __float_as_uint(a));
    }
  }
}

// Same arithmetic as nvfp4_fused_scale_kernel; one thread per 16-row group and 4 columns (when
// 4-byte aligned and scale_stride % 4 == 0) or 1 column otherwise.
template <typename ScaleType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fused_scale_kernel(const ScaleArgs args, const int64_t total) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int ti = find_tensor(args.work_offset, args.num_tensors, t);
  const ScaleMeta &m = args.meta[ti];
  const int64_t local = t - args.work_offset[ti];

  const float g_amax = *m.global_amax;
  if (local == 0) *m.target_amax = g_amax;

  constexpr float fp4_max = transformer_engine::TypeInfo<fp4e2m1>::max_finite_value;
  constexpr float scale_max = transformer_engine::TypeInfo<ScaleType>::max_finite_value;
  constexpr float flt_max = 3.402823466e+38f;
  constexpr float tiny = 1.17549435e-38f;
  constexpr float fp4_max_inv = 1.0f / fp4_max;

  const float safe_global_amax = fmaxf(g_amax, tiny);
  const float global_scale =
      (g_amax > 0.0f) ? fminf((scale_max * fp4_max) / safe_global_amax, flt_max) : 1.0f;
  const float global_scale_multiplier = global_scale * fp4_max_inv;

  if (m.vec4) {
    const int64_t stride4 = m.scale_stride >> 2;
    const int64_t tile_row = local / stride4;
    const int64_t col4 = (local % stride4) << 2;
    uint32_t q4 = 0u;
    if (tile_row < m.tile_rows && col4 < m.tile_cols) {
      float amax4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const float *row_ptr = m.block_amax + tile_row * m.tile_cols + col4;
      if (col4 + 4 <= m.tile_cols && (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(row_ptr));
        amax4[0] = v.x;
        amax4[1] = v.y;
        amax4[2] = v.z;
        amax4[3] = v.w;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (col4 + j < m.tile_cols) amax4[j] = __ldg(row_ptr + j);
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float sv =
            (col4 + j < m.tile_cols) ? fminf(amax4[j] * global_scale_multiplier, flt_max) : 0.0f;
        const ScaleType q = static_cast<ScaleType>(sv);
        const uint8_t qb = reinterpret_cast<const uint8_t &>(q);
        q4 |= static_cast<uint32_t>(qb) << (8 * j);
      }
    } else {
      const ScaleType zero_q = static_cast<ScaleType>(0.0f);
      const uint32_t zb = static_cast<uint32_t>(reinterpret_cast<const uint8_t &>(zero_q));
      q4 = zb | (zb << 8) | (zb << 16) | (zb << 24);
    }
    const int64_t row_end = min((tile_row + 1) * kTileDim, m.rows_padded);
    uint32_t *out32 = reinterpret_cast<uint32_t *>(m.target_scale);
    for (int64_t r = tile_row * kTileDim; r < row_end; ++r) {
      out32[r * stride4 + (col4 >> 2)] = q4;
    }
    return;
  }

  const int64_t tile_row = local / m.scale_stride;
  const int64_t col = local % m.scale_stride;
  float scale_val = 0.0f;
  if (tile_row < m.tile_rows && col < m.tile_cols) {
    const float amax_val = __ldg(m.block_amax + tile_row * m.tile_cols + col);
    scale_val = fminf(amax_val * global_scale_multiplier, flt_max);
  }
  const ScaleType q = static_cast<ScaleType>(scale_val);
  const uint8_t q_bits = reinterpret_cast<const uint8_t &>(q);
  const int64_t row_end = min((tile_row + 1) * kTileDim, m.rows_padded);
  for (int64_t r = tile_row * kTileDim; r < row_end; ++r) {
    m.target_scale[r * m.scale_stride + col] = q_bits;
  }
}

__device__ __forceinline__ uint16_t cvt_4x(const float (&v)[4], const float s) {
  const auto packed = ptx::mul_cvt_fp32_to_fp4_4x<false>(
      make_float2(v[0], v[1]), make_float2(v[2], v[3]), make_float2(s, s), 0);
  return reinterpret_cast<const uint16_t &>(packed);
}

__device__ __forceinline__ void store_nibble(uint8_t *byte, const int64_t elem_idx,
                                             const uint8_t nibble) {
  *byte = ((elem_idx & 1) == 0) ? static_cast<uint8_t>((*byte & 0xF0u) | nibble)
                                : static_cast<uint8_t>((*byte & 0x0Fu) | (nibble << 4));
}

// Same arithmetic as nvfp4_2d_partial_cast_kernel; one thread per 16x16 tile.
template <typename IType, typename CType, typename ScaleType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    partial_cast_kernel(const ShardArgs args, const int64_t total_tiles) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= total_tiles) return;
  const int ti = find_tensor(args.tile_offset, args.num_tensors, t);
  const ShardMeta &m = args.meta[ti];
  int64_t r0, c0;
  tile_of(m, t - args.tile_offset[ti], &r0, &c0);
  const int64_t end = m.start + m.len;
  const IType *in = reinterpret_cast<const IType *>(m.input) - m.start;

  float global_encode_scale = *m.global_scale;
  if (global_encode_scale <= 0.f) {
    global_encode_scale = 1.f;
  }
  const float global_decode_scale = 1.0f / global_encode_scale;
  const float tile_decode_scale = static_cast<float>(
      reinterpret_cast<const ScaleType *>(m.decode_scale)[r0 * m.scale_stride + c0 / kTileDim]);
  constexpr float kFp32Max = 3.402823466e+38F;
  float s = (tile_decode_scale > 0.f) ? 1.0f / (tile_decode_scale * global_decode_scale) : kFp32Max;
  s = fminf(s, kFp32Max);

  if (m.vec_load && tile_in_shard(m, r0, c0)) {
#pragma unroll 2
    for (int r = 0; r < kTileDim; ++r) {
      const int64_t idx0 = (r0 + r) * m.w + c0;
      uint64_t bits = 0;
#pragma unroll
      for (int k = 0; k < kTileDim / 4; ++k) {
        float v[4];
        load4(in + idx0 + 4 * k, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = cast_value<IType, CType>(v[j]);
        bits |= static_cast<uint64_t>(cvt_4x(v, s)) << (16 * k);
      }
      uint8_t *out = m.output + ((idx0 - m.start) >> 1);
      if (m.vec_store) {
        *reinterpret_cast<uint2 *>(out) =
            make_uint2(static_cast<uint32_t>(bits), static_cast<uint32_t>(bits >> 32));
      } else {
#pragma unroll
        for (int b = 0; b < 8; ++b) out[b] = static_cast<uint8_t>(bits >> (8 * b));
      }
    }
    return;
  }

  // Tile cut by the shard or by the tensor edge: the nibble read-modify-write of
  // nvfp4_2d_partial_cast_kernel, four elements at a time.
  for (int r = 0; r < kTileDim && r0 + r < m.h; ++r) {
    for (int g = 0; g < kTileDim / 4; ++g) {
      float v[4];
      bool mask[4];
      int64_t elem_idx[4];
      bool any = false;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t col = c0 + 4 * g + j;
        const int64_t idx = (r0 + r) * m.w + col;
        elem_idx[j] = idx;
        mask[j] = col < m.w && idx >= m.start && idx < end;
        v[j] = mask[j] ? cast_value<IType, CType>(static_cast<float>(in[idx])) : 0.0f;
        any |= mask[j];
      }
      if (!any) continue;
      const uint16_t packed_bits = cvt_4x(v, s);
      for (int pair = 0; pair < 2; ++pair) {
        const int first = 2 * pair, second = first + 1;
        if (!mask[first] && !mask[second]) continue;
        const int64_t ref_idx = mask[first] ? elem_idx[first] : elem_idx[second];
        uint8_t byte = m.output[(ref_idx - m.start) >> 1];
        if (mask[first]) {
          store_nibble(&byte, elem_idx[first],
                       static_cast<uint8_t>((packed_bits >> (4 * first)) & 0xF));
        }
        if (mask[second]) {
          store_nibble(&byte, elem_idx[second],
                       static_cast<uint8_t>((packed_bits >> (4 * second)) & 0xF));
        }
        m.output[(ref_idx - m.start) >> 1] = byte;
      }
    }
  }
}

// Transpose an 8x8 block of packed FP4 nibbles in registers using SIMD bitwise ops and prmt.b32.
// Input w[r] packs row r, columns 0..7 (nibble c at bits [4*c+3 : 4*c]).
// Output out[c] packs column c, rows 0..7 (nibble r at bits [4*r+3 : 4*r]).
__device__ __forceinline__ void transpose_8x8_fp4(const uint32_t (&w)[8], uint32_t (&out)[8]) {
  uint32_t e[4], o[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t w0 = w[2 * p];
    const uint32_t w1 = w[2 * p + 1];
    e[p] = (w0 & 0x0F0F0F0Fu) | ((w1 & 0x0F0F0F0Fu) << 4);
    o[p] = ((w0 >> 4) & 0x0F0F0F0Fu) | (w1 & 0xF0F0F0F0u);
  }
  const uint32_t et0 = __byte_perm(e[0], e[1], 0x5140u);
  const uint32_t et1 = __byte_perm(e[2], e[3], 0x5140u);
  const uint32_t et2 = __byte_perm(e[0], e[1], 0x7362u);
  const uint32_t et3 = __byte_perm(e[2], e[3], 0x7362u);
  out[0] = __byte_perm(et0, et1, 0x5410u);
  out[2] = __byte_perm(et0, et1, 0x7632u);
  out[4] = __byte_perm(et2, et3, 0x5410u);
  out[6] = __byte_perm(et2, et3, 0x7632u);

  const uint32_t ot0 = __byte_perm(o[0], o[1], 0x5140u);
  const uint32_t ot1 = __byte_perm(o[2], o[3], 0x5140u);
  const uint32_t ot2 = __byte_perm(o[0], o[1], 0x7362u);
  const uint32_t ot3 = __byte_perm(o[2], o[3], 0x7362u);
  out[1] = __byte_perm(ot0, ot1, 0x5410u);
  out[3] = __byte_perm(ot0, ot1, 0x7632u);
  out[5] = __byte_perm(ot2, ot3, 0x5410u);
  out[7] = __byte_perm(ot2, ot3, 0x7632u);
}

// Conflict-free swizzle for 256x32 uint32_t shared memory across load, 8x8 transpose, and store.
__device__ __forceinline__ int transpose_smem_col(int r, int c) {
  return c ^ ((r >> 3) & 31) ^ (r & 7);
}

// Fused multi-tensor 2D NVFP4 transpose: each CTA transposes one 256x256 FP4 data tile (128 B/row,
// full L2 cache line on both load and store) and the corresponding 16x16 block of 16x16 tile scales
// (plus scalar amax copy on CTA 0 of each tensor).
__global__ void __launch_bounds__(kThreadsPerBlock)
    nvfp4_2d_multi_tensor_transpose_kernel(const TransposeArgs args) {
  const int ti = find_tensor(args.cta_offset, args.num_tensors, blockIdx.x);
  const TransposeMeta &m = args.meta[ti];
  const int64_t local_cta = blockIdx.x - args.cta_offset[ti];
  const int64_t tm = local_cta / m.grid_k;
  const int64_t tk = local_cta % m.grid_k;

  if (local_cta == 0 && threadIdx.x == 0 && m.amax_rowwise != nullptr &&
      m.amax_columnwise != nullptr) {
    *m.amax_columnwise = *m.amax_rowwise;
  }

  const int64_t m0 = tm * kTransposeTile;
  const int64_t k0 = tk * kTransposeTile;
  const int64_t m0_8 = tm * kTransposeTileU32;
  const int64_t k0_8 = tk * kTransposeTileU32;
  const int64_t M8 = static_cast<int64_t>(m.M) >> 3;
  const int64_t K8 = static_cast<int64_t>(m.K) >> 3;
  const bool has_data = (m0 < m.M) && (k0 < m.K);

  __shared__ uint32_t smem[kTransposeTile][kTransposeTileU32];
  __shared__ uint8_t s_scale[16][16];

  if (has_data) {
    if (m.vec_in && m0 + kTransposeTile <= m.M && k0_8 + kTransposeTileU32 <= K8) {
      const int tx = threadIdx.x & 7;
      const int ty = threadIdx.x >> 3;
      const uint4 *in128 = reinterpret_cast<const uint4 *>(m.rowwise_data);
      const int64_t K32 = K8 >> 2;
      const int64_t k0_32 = k0_8 >> 2;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int r = ty + s * 32;
        const uint4 v = __ldg(in128 + (m0 + r) * K32 + k0_32 + tx);
        smem[r][transpose_smem_col(r, 4 * tx + 0)] = v.x;
        smem[r][transpose_smem_col(r, 4 * tx + 1)] = v.y;
        smem[r][transpose_smem_col(r, 4 * tx + 2)] = v.z;
        smem[r][transpose_smem_col(r, 4 * tx + 3)] = v.w;
      }
    } else {
      const int tx = threadIdx.x & 31;
      const int ty = threadIdx.x >> 5;
#pragma unroll 4
      for (int s = 0; s < 32; ++s) {
        const int r = ty + s * 8;
        if (m0 + r < m.M && k0_8 + tx < K8) {
          smem[r][transpose_smem_col(r, tx)] = __ldg(m.rowwise_data + (m0 + r) * K8 + k0_8 + tx);
        }
      }
    }
  }

  // Load 16x16 tile scales (1 byte per thread).
  const int64_t m_tile_base = tm * 16;
  const int64_t k_tile_base = tk * 16;
  {
    const int mt = threadIdx.x >> 4;
    const int kt = threadIdx.x & 15;
    const int64_t m_tile = m_tile_base + mt;
    const int64_t k_tile = k_tile_base + kt;
    uint8_t val = 0;
    if (m_tile < m.M_tiles && k_tile < m.K_tiles) {
      val = __ldg(m.rowwise_scale_inv + (m_tile * kTileDim) * m.scale_in_stride + k_tile);
    }
    s_scale[kt][mt] = val;
  }
  __syncthreads();

  // Store transposed scales: 256 threads write 256 rows x 16 cols (1 row per thread).
  {
    const int row_local = threadIdx.x;
    const int64_t out_row = k0 + row_local;
    if (out_row < m.K_padded) {
      const int kt = row_local >> 4;
      const int64_t out_col0 = m_tile_base;
      if (m.scale_vec16 && out_col0 + 16 <= m.scale_out_stride) {
        uint32_t w[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          w[g] = static_cast<uint32_t>(s_scale[kt][4 * g + 0]) |
                 (static_cast<uint32_t>(s_scale[kt][4 * g + 1]) << 8) |
                 (static_cast<uint32_t>(s_scale[kt][4 * g + 2]) << 16) |
                 (static_cast<uint32_t>(s_scale[kt][4 * g + 3]) << 24);
        }
        *reinterpret_cast<uint4 *>(m.columnwise_scale_inv + out_row * m.scale_out_stride +
                                   out_col0) = make_uint4(w[0], w[1], w[2], w[3]);
      } else if (m.scale_vec4) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int64_t col = out_col0 + 4 * g;
          if (col + 4 <= m.scale_out_stride) {
            const uint32_t packed4 = static_cast<uint32_t>(s_scale[kt][4 * g + 0]) |
                                     (static_cast<uint32_t>(s_scale[kt][4 * g + 1]) << 8) |
                                     (static_cast<uint32_t>(s_scale[kt][4 * g + 2]) << 16) |
                                     (static_cast<uint32_t>(s_scale[kt][4 * g + 3]) << 24);
            *reinterpret_cast<uint32_t *>(m.columnwise_scale_inv + out_row * m.scale_out_stride +
                                          col) = packed4;
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int64_t out_col = out_col0 + j;
          if (out_col < m.scale_out_stride) {
            m.columnwise_scale_inv[out_row * m.scale_out_stride + out_col] =
                (out_col < m.M_tiles) ? s_scale[kt][j] : 0;
          }
        }
      }
    }
  }

  if (!has_data) return;

  // 256 threads transpose 32x32 grid of 8x8 FP4 blocks (4 blocks per thread).
  const int bk = threadIdx.x & 31;
  const int bm_base = (threadIdx.x >> 5) * 4;
  uint32_t out[4][8];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int bm = bm_base + p;
    if (m0_8 + bm < M8 && k0_8 + bk < K8) {
      uint32_t w[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = bm * 8 + j;
        w[j] = smem[r][transpose_smem_col(r, bk)];
      }
      transpose_8x8_fp4(w, out[p]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int bm = bm_base + p;
    if (m0_8 + bm < M8 && k0_8 + bk < K8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = bk * 8 + j;
        smem[r][transpose_smem_col(r, bm)] = out[p][j];
      }
    }
  }
  __syncthreads();

  if (m.vec_out && k0 + kTransposeTile <= m.K && m0_8 + kTransposeTileU32 <= M8) {
    const int tx = threadIdx.x & 7;
    const int ty = threadIdx.x >> 3;
    uint4 *out128 = reinterpret_cast<uint4 *>(m.columnwise_data);
    const int64_t M32 = M8 >> 2;
    const int64_t m0_32 = m0_8 >> 2;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int c = ty + s * 32;
      out128[(k0 + c) * M32 + m0_32 + tx] = make_uint4(
          smem[c][transpose_smem_col(c, 4 * tx + 0)], smem[c][transpose_smem_col(c, 4 * tx + 1)],
          smem[c][transpose_smem_col(c, 4 * tx + 2)], smem[c][transpose_smem_col(c, 4 * tx + 3)]);
    }
  } else {
    const int tx = threadIdx.x & 31;
    const int ty = threadIdx.x >> 5;
#pragma unroll 4
    for (int s = 0; s < 32; ++s) {
      const int c = ty + s * 8;
      if (k0 + c < m.K && m0_8 + tx < M8) {
        m.columnwise_data[(k0 + c) * M8 + m0_8 + tx] = smem[c][transpose_smem_col(c, tx)];
      }
    }
  }
}

// Checks that `t` is a float32 [ceil(h / 16), ceil(w / 16)] buffer of per-tile values.
void check_tile_buffer(const Tensor &t, size_t h, size_t w, const char *name) {
  NVTE_CHECK(t.dtype() == DType::kFloat32, name, " must be float32.");
  const size_t tile_rows = (h + kTileDim - 1) / kTileDim;
  const size_t tile_cols = (w + kTileDim - 1) / kTileDim;
  NVTE_CHECK(
      t.data.shape.size() == 2 && t.data.shape[0] == tile_rows && t.data.shape[1] == tile_cols,
      name, " must have shape [", tile_rows, ", ", tile_cols, "] for a ", h, "x", w, " tensor.");
}

void check_input_dtypes(const Tensor *const *inp, size_t num_tensors, DType cast_dtype) {
  const DType input_dtype = inp[0]->dtype();
  NVTE_CHECK(input_dtype == DType::kFloat32 || input_dtype == DType::kBFloat16 ||
                 input_dtype == DType::kFloat16,
             "NVFP4 2D shards must be FP32, BF16 or FP16.");
  NVTE_CHECK(cast_dtype == DType::kFloat32 || cast_dtype == DType::kBFloat16 ||
                 cast_dtype == DType::kFloat16,
             "cast_dtype must be FP32, BF16 or FP16.");
  for (size_t i = 0; i < num_tensors; ++i) {
    NVTE_CHECK(inp[i]->dtype() == input_dtype,
               "All NVFP4 2D shards of one call must have one dtype.");
  }
}

// Fills one launch's ShardArgs from tensors [begin, end); returns the number of tiles.
int64_t make_shard_args(ShardArgs *args, const Tensor *const *inp, const Tensor *const *out,
                        const Tensor *const *full, Tensor *const *amax, const size_t *h,
                        const size_t *w, const size_t *start_offset, size_t begin, size_t end,
                        size_t elem_size) {
  int64_t tiles = 0;
  args->num_tensors = static_cast<int>(end - begin);
  for (size_t i = begin; i < end; ++i) {
    ShardMeta &m = args->meta[i - begin];
    const Tensor &input = *inp[i];
    m.input = input.data.dptr;
    m.output = out != nullptr ? reinterpret_cast<uint8_t *>(out[i]->data.dptr) : nullptr;
    m.block_amax = amax != nullptr ? reinterpret_cast<float *>(amax[i]->data.dptr) : nullptr;
    m.decode_scale = full != nullptr ? full[i]->scale_inv.dptr : nullptr;
    m.scale_stride = full != nullptr ? static_cast<int64_t>(full[i]->scale_inv.shape[1]) : 0;
    m.global_scale =
        full != nullptr ? reinterpret_cast<const float *>(full[i]->scale.dptr) : nullptr;
    m.len = static_cast<int64_t>(input.numel());
    m.start = static_cast<int64_t>(start_offset[i]);
    m.h = static_cast<int64_t>(full != nullptr ? full[i]->data.shape[0] : h[i]);
    m.w = static_cast<int64_t>(full != nullptr ? full[i]->data.shape[1] : w[i]);
    NVTE_CHECK(m.h > 0 && m.w > 0, "NVFP4 2D tensors must not be empty.");
    NVTE_CHECK(m.start % 2 == 0, "NVFP4 2D shards must start at an even element offset, got ",
               m.start, ".");
    NVTE_CHECK(m.start + m.len <= m.h * m.w, "NVFP4 2D shard exceeds its tensor.");
    m.tile_cols = (m.w + kTileDim - 1) / kTileDim;
    args->tile_offset[i - begin] = tiles;
    if (m.len > 0) {
      const int64_t first = (m.start / m.w) / kTileDim;
      const int64_t last = ((m.start + m.len - 1) / m.w) / kTileDim;
      m.first_tile_row = first;
      tiles += (last - first + 1) * m.tile_cols;
    } else {
      m.first_tile_row = 0;
    }
    // Tile rows are addressed from where element 0 of the tensor would be (input - start and
    // output - start / 2), at element offsets that are multiples of 4 (loads) and 16 (stores)
    // for these widths, so the alignment of element 0 decides, not that of the shard start.
    const uintptr_t in_base = reinterpret_cast<uintptr_t>(m.input) - m.start * elem_size;
    m.vec_load = (m.w % 4 == 0) && (in_base % (4 * elem_size) == 0);
    const uintptr_t out_base = reinterpret_cast<uintptr_t>(m.output) - m.start / 2;
    m.vec_store = (m.w % kTileDim == 0) && (out_base % 8 == 0);
  }
  args->tile_offset[end - begin] = tiles;
  return tiles;
}

void partial_amax(const Tensor *const *inp, Tensor *const *amax, const size_t *h, const size_t *w,
                  const size_t *start_offset, size_t num_tensors, size_t block_len,
                  DType cast_dtype, cudaStream_t stream) {
  NVTE_CHECK(block_len == kTileDim, "NVFP4 2D supports 16x16 tiles only (block_len = 16).");
  if (num_tensors == 0) return;
  check_input_dtypes(inp, num_tensors, cast_dtype);
  const DType input_dtype = inp[0]->dtype();
  for (size_t i = 0; i < num_tensors; ++i) {
    check_tile_buffer(*amax[i], h[i], w[i], "Block amax");
  }
  for (size_t begin = 0; begin < num_tensors; begin += kMaxTensorsPerLaunch) {
    const size_t end = std::min(num_tensors, begin + kMaxTensorsPerLaunch);
    ShardArgs args;
    const int64_t tiles = make_shard_args(&args, inp, nullptr, nullptr, amax, h, w, start_offset,
                                          begin, end, typeToSize(input_dtype));
    if (tiles == 0) continue;
    const dim3 grid(static_cast<unsigned>((tiles + kThreadsPerBlock - 1) / kThreadsPerBlock));
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        input_dtype, IType,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            cast_dtype, CType,
            partial_amax_kernel<IType, CType>
            <<<grid, kThreadsPerBlock, 0, stream>>>(args, tiles);););
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

void global_amax_from_block_amax(const Tensor *const *block_amax, Tensor *const *global_amax,
                                 size_t num_tensors, cudaStream_t stream) {
  for (size_t begin = 0; begin < num_tensors; begin += kMaxGlobalAmaxTensors) {
    const size_t end = std::min(num_tensors, begin + kMaxGlobalAmaxTensors);
    GlobalAmaxArgs args;
    args.num_tensors = static_cast<int>(end - begin);
    int32_t total_ctas = 0;
    bool has_multi_cta = false;
    for (size_t i = begin; i < end; ++i) {
      NVTE_CHECK(block_amax[i]->dtype() == DType::kFloat32, "Block amax must be float32.");
      NVTE_CHECK(global_amax[i]->dtype() == DType::kFloat32, "Global amax must be float32.");
      NVTE_CHECK(global_amax[i]->numel() == 1, "Global amax must be a single element tensor.");
      const size_t slot = i - begin;
      const int64_t n = static_cast<int64_t>(block_amax[i]->numel());
      args.block_amax[slot] = reinterpret_cast<const float *>(block_amax[i]->data.dptr);
      args.global_amax[slot] = reinterpret_cast<float *>(global_amax[i]->data.dptr);
      args.num_blocks[slot] = n;
      args.cta_offset[slot] = total_ctas;
      int32_t ctas = 1;
      if (n > kGlobalAmaxMultiCtaThreshold) {
        ctas = static_cast<int32_t>(
            std::min<int64_t>(kGlobalAmaxMaxCtasPerTensor,
                              (n + kGlobalAmaxBlocksPerCta - 1) / kGlobalAmaxBlocksPerCta));
        has_multi_cta = true;
      }
      total_ctas += ctas;
    }
    args.cta_offset[args.num_tensors] = total_ctas;
    if (has_multi_cta) {
      zero_multi_cta_amaxes_kernel<<<1, static_cast<unsigned>(args.num_tensors), 0, stream>>>(args);
      NVTE_CHECK_CUDA(cudaGetLastError());
    }
    global_amax_kernel<<<static_cast<unsigned>(total_ctas), kThreadsPerBlock, 0, stream>>>(args);
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

void fused_scale(const Tensor *const *block_amax, const Tensor *const *global_amax,
                 Tensor *const *target_scale, Tensor *const *target_amax, size_t num_tensors,
                 size_t block_len, DType scale_dtype, cudaStream_t stream) {
  NVTE_CHECK(block_len == kTileDim, "NVFP4 2D supports 16x16 tiles only (block_len = 16).");
  for (size_t begin = 0; begin < num_tensors; begin += kMaxScaleTensors) {
    const size_t end = std::min(num_tensors, begin + kMaxScaleTensors);
    ScaleArgs args;
    args.num_tensors = static_cast<int>(end - begin);
    int64_t work = 0;
    for (size_t i = begin; i < end; ++i) {
      const Tensor &amax = *block_amax[i];
      const Tensor &scale = *target_scale[i];
      NVTE_CHECK(amax.dtype() == DType::kFloat32, "Block amax must be float32.");
      NVTE_CHECK(amax.data.shape.size() == 2, "Block amax must be [tile_rows, tile_cols].");
      NVTE_CHECK(global_amax[i]->dtype() == DType::kFloat32, "Global amax must be float32.");
      NVTE_CHECK(scale.dtype() == DType::kByte || scale.dtype() == scale_dtype,
                 "Target scale must be byte storage or have the selected NVFP4 scale dtype.");
      NVTE_CHECK(scale.data.shape.size() == 2, "Target scale must be [rows_padded, columns].");
      NVTE_CHECK(target_amax[i]->dtype() == DType::kFloat32, "Target amax must be float32.");
      NVTE_CHECK(global_amax[i]->numel() == 1 && target_amax[i]->numel() == 1,
                 "Global and target amax must be single element tensors.");
      ScaleMeta &m = args.meta[i - begin];
      m.block_amax = reinterpret_cast<const float *>(amax.data.dptr);
      m.global_amax = reinterpret_cast<const float *>(global_amax[i]->data.dptr);
      m.target_scale = reinterpret_cast<uint8_t *>(scale.data.dptr);
      m.target_amax = reinterpret_cast<float *>(target_amax[i]->data.dptr);
      m.tile_rows = static_cast<int64_t>(amax.data.shape[0]);
      m.tile_cols = static_cast<int64_t>(amax.data.shape[1]);
      // The scale-inverse of an NVFP4 tensor is padded to round_up(rows, 128) rows and
      // round_up(tile_cols, 4) columns.
      m.rows_padded = static_cast<int64_t>(scale.data.shape[0]);
      m.scale_stride = static_cast<int64_t>(scale.data.shape[1]);
      NVTE_CHECK(m.scale_stride >= m.tile_cols, "Target scale has ", m.scale_stride,
                 " columns, fewer than the ", m.tile_cols, " tile columns.");
      NVTE_CHECK((m.rows_padded + kTileDim - 1) / kTileDim >= m.tile_rows, "Target scale has ",
                 m.rows_padded, " rows, too few for ", m.tile_rows, " tile rows.");
      m.vec4 =
          (m.scale_stride % 4 == 0) && ((reinterpret_cast<uintptr_t>(m.target_scale) & 3u) == 0);
      args.work_offset[i - begin] = work;
      const int64_t row_groups = (m.rows_padded + kTileDim - 1) / kTileDim;
      work += row_groups * (m.vec4 ? (m.scale_stride >> 2) : m.scale_stride);
    }
    args.work_offset[end - begin] = work;
    if (work == 0) continue;
    const dim3 grid(static_cast<unsigned>((work + kThreadsPerBlock - 1) / kThreadsPerBlock));
    TRANSFORMER_ENGINE_NVFP4_SCALE_TYPE_SWITCH(
        scale_dtype, ScaleType,
        fused_scale_kernel<ScaleType><<<grid, kThreadsPerBlock, 0, stream>>>(args, work););
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

void partial_cast(const Tensor *const *inp, const Tensor *const *out, const Tensor *const *full,
                  const size_t *start_offset, size_t num_tensors, DType cast_dtype,
                  cudaStream_t stream) {
  if (num_tensors == 0) return;
  check_input_dtypes(inp, num_tensors, cast_dtype);
  const DType input_dtype = inp[0]->dtype();
  const DType scale_dtype = full[0]->scale_inv.dtype;
  for (size_t i = 0; i < num_tensors; ++i) {
    const auto &metadata = *full[i];
    const auto &scale = metadata.scale_inv;
    const auto &shape = metadata.data.shape;
    NVTE_CHECK(out[i]->data.dtype == DType::kFloat4E2M1 && !metadata.row_scaled_nvfp4,
               "Partial cast requires NVFP4 2D output");
    NVTE_CHECK(scale.dptr != nullptr && scale.shape.size() == 2 && scale.shape[0] >= shape[0] &&
                   scale.shape[1] >= (shape[1] + kTileDim - 1) / kTileDim,
               "Invalid NVFP4 inverse scale buffer");
    NVTE_CHECK(scale.dtype == scale_dtype, "NVFP4 scale dtypes must match within a launch");
    NVTE_CHECK(metadata.scale.dptr != nullptr && metadata.scale.dtype == DType::kFloat32 &&
                   metadata.scale.numel() == 1,
               "NVFP4 requires a scalar float32 global encoding scale");
  }
  for (size_t begin = 0; begin < num_tensors; begin += kMaxTensorsPerLaunch) {
    const size_t end = std::min(num_tensors, begin + kMaxTensorsPerLaunch);
    ShardArgs args;
    const int64_t tiles = make_shard_args(&args, inp, out, full, nullptr, nullptr, nullptr,
                                          start_offset, begin, end, typeToSize(input_dtype));
    if (tiles == 0) continue;
    const dim3 grid(static_cast<unsigned>((tiles + kThreadsPerBlock - 1) / kThreadsPerBlock));
    TRANSFORMER_ENGINE_NVFP4_SCALE_TYPE_SWITCH(
        scale_dtype, ScaleType,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            input_dtype, IType,
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
                cast_dtype, CType,
                partial_cast_kernel<IType, CType, ScaleType>
                <<<grid, kThreadsPerBlock, 0, stream>>>(args, tiles);)););
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

void multi_tensor_transpose(const NVTETensor *rowwise_data_nvte, NVTETensor *columnwise_data_nvte,
                            const NVTETensor *rowwise_scale_nvte, NVTETensor *columnwise_scale_nvte,
                            const NVTETensor *amax_rowwise_nvte, NVTETensor *amax_columnwise_nvte,
                            const size_t *M_arr, const size_t *K_arr, size_t num_tensors,
                            cudaStream_t stream) {
  if (num_tensors == 0) return;

  TransposeArgs args;
  args.num_tensors = 0;
  int64_t total_ctas = 0;

  auto flush = [&]() {
    if (args.num_tensors == 0) return;
    args.cta_offset[args.num_tensors] = total_ctas;
    if (total_ctas > 0) {
      nvfp4_2d_multi_tensor_transpose_kernel<<<static_cast<unsigned>(total_ctas), kThreadsPerBlock,
                                               0, stream>>>(args);
      NVTE_CHECK_CUDA(cudaGetLastError());
    }
    args.num_tensors = 0;
    total_ctas = 0;
  };

  for (size_t i = 0; i < num_tensors; ++i) {
    const Tensor &in_data = *convertNVTETensorCheck(rowwise_data_nvte[i]);
    Tensor &out_data = *convertNVTETensorCheck(columnwise_data_nvte[i]);
    const Tensor &in_scale = *convertNVTETensorCheck(rowwise_scale_nvte[i]);
    Tensor &out_scale = *convertNVTETensorCheck(columnwise_scale_nvte[i]);

    const size_t M = M_arr[i];
    const size_t K = K_arr[i];
    NVTE_CHECK(M % 2 == 0 && K % 2 == 0, "NVFP4 transpose requires even M and K, got (", M, ", ", K,
               ").");
    NVTE_CHECK(in_data.dtype() == DType::kByte && out_data.dtype() == DType::kByte,
               "NVFP4 transpose data tensors must be uint8.");
    NVTE_CHECK(in_data.data.shape.size() == 2 && out_data.data.shape.size() == 2,
               "NVFP4 transpose data tensors must be 2D.");
    NVTE_CHECK(in_data.data.shape[0] == M && in_data.data.shape[1] == K / 2,
               "Rowwise NVFP4 data shape mismatch.");
    NVTE_CHECK(out_data.data.shape[0] == K && out_data.data.shape[1] == M / 2,
               "Columnwise NVFP4 data shape mismatch.");
    NVTE_CHECK(in_scale.dtype() == DType::kByte && out_scale.dtype() == DType::kByte,
               "NVFP4 transpose scale tensors must be uint8.");
    NVTE_CHECK(in_scale.data.shape.size() == 2 && out_scale.data.shape.size() == 2,
               "NVFP4 transpose scale tensors must be 2D.");

    const Tensor *amax_in = (amax_rowwise_nvte != nullptr && amax_rowwise_nvte[i] != nullptr)
                                ? convertNVTETensorCheck(amax_rowwise_nvte[i])
                                : nullptr;
    Tensor *amax_out = (amax_columnwise_nvte != nullptr && amax_columnwise_nvte[i] != nullptr)
                           ? convertNVTETensorCheck(amax_columnwise_nvte[i])
                           : nullptr;
    NVTE_CHECK((amax_in == nullptr) == (amax_out == nullptr),
               "amax_rowwise and amax_columnwise must both be provided or both be NULL.");
    if (amax_in != nullptr) {
      NVTE_CHECK(amax_in->dtype() == DType::kFloat32 && amax_out->dtype() == DType::kFloat32,
                 "NVFP4 transpose amax tensors must be float32.");
      NVTE_CHECK(amax_in->numel() == 1 && amax_out->numel() == 1,
                 "NVFP4 transpose amax tensors must be single element tensors.");
    }

    const size_t M_tiles = (M + kTileDim - 1) / kTileDim;
    const size_t K_tiles = (K + kTileDim - 1) / kTileDim;
    const size_t scale_in_stride = in_scale.data.shape[1];
    const size_t K_padded = out_scale.data.shape[0];
    const size_t scale_out_stride = out_scale.data.shape[1];
    if (M > 0 && K > 0) {
      NVTE_CHECK(
          in_scale.data.shape[0] >= (M_tiles - 1) * kTileDim + 1 && scale_in_stride >= K_tiles,
          "Rowwise NVFP4 scale shape too small.");
      NVTE_CHECK(K_padded >= K && scale_out_stride >= M_tiles,
                 "Columnwise NVFP4 scale shape too small.");
    }

    if (M == 0 || K == 0) {
      if (amax_in != nullptr) {
        NVTE_CHECK_CUDA(cudaMemcpyAsync(amax_out->data.dptr, amax_in->data.dptr, sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
      }
      continue;
    }

    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_data.data.dptr);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_data.data.dptr);
    const bool fast_32b = (M % 8 == 0) && (K % 8 == 0) && ((in_addr & 3u) == 0) &&
                          ((out_addr & 3u) == 0) && (M <= static_cast<size_t>(INT_MAX)) &&
                          (K <= static_cast<size_t>(INT_MAX)) &&
                          (K_padded <= static_cast<size_t>(INT_MAX)) &&
                          (scale_in_stride <= static_cast<size_t>(INT_MAX)) &&
                          (scale_out_stride <= static_cast<size_t>(INT_MAX));

    if (!fast_32b) {
      nvte_nvfp4_data_transpose(rowwise_data_nvte[i], columnwise_data_nvte[i], stream);
      nvte_nvfp4_scale_transpose(rowwise_scale_nvte[i], columnwise_scale_nvte[i], M_tiles, K_tiles,
                                 stream);
      if (amax_in != nullptr) {
        NVTE_CHECK_CUDA(cudaMemcpyAsync(amax_out->data.dptr, amax_in->data.dptr, sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
      }
      continue;
    }

    const int64_t grid_m = static_cast<int64_t>((M + kTransposeTile - 1) / kTransposeTile);
    const int64_t grid_k =
        static_cast<int64_t>(std::max((K + kTransposeTile - 1) / kTransposeTile,
                                      (K_padded + kTransposeTile - 1) / kTransposeTile));
    const int64_t ctas = grid_m * grid_k;

    TransposeMeta &meta = args.meta[args.num_tensors];
    meta.rowwise_data = reinterpret_cast<const uint32_t *>(in_data.data.dptr);
    meta.columnwise_data = reinterpret_cast<uint32_t *>(out_data.data.dptr);
    meta.rowwise_scale_inv = reinterpret_cast<const uint8_t *>(in_scale.data.dptr);
    meta.columnwise_scale_inv = reinterpret_cast<uint8_t *>(out_scale.data.dptr);
    meta.amax_rowwise =
        amax_in != nullptr ? reinterpret_cast<const float *>(amax_in->data.dptr) : nullptr;
    meta.amax_columnwise =
        amax_out != nullptr ? reinterpret_cast<float *>(amax_out->data.dptr) : nullptr;
    meta.M = static_cast<int32_t>(M);
    meta.K = static_cast<int32_t>(K);
    meta.M_tiles = static_cast<int32_t>(M_tiles);
    meta.K_tiles = static_cast<int32_t>(K_tiles);
    meta.scale_in_stride = static_cast<int32_t>(scale_in_stride);
    meta.scale_out_stride = static_cast<int32_t>(scale_out_stride);
    meta.K_padded = static_cast<int32_t>(K_padded);
    meta.grid_m = static_cast<int32_t>(grid_m);
    meta.grid_k = static_cast<int32_t>(grid_k);
    meta.vec_in = (K % 32 == 0) && ((in_addr & 15u) == 0);
    meta.vec_out = (M % 32 == 0) && ((out_addr & 15u) == 0);
    const uintptr_t out_scale_addr = reinterpret_cast<uintptr_t>(out_scale.data.dptr);
    meta.scale_vec4 = (scale_out_stride % 4 == 0) && ((out_scale_addr & 3u) == 0);
    meta.scale_vec16 = (scale_out_stride % 16 == 0) && ((out_scale_addr & 15u) == 0);

    args.cta_offset[args.num_tensors] = total_ctas;
    total_ctas += ctas;
    args.num_tensors += 1;
    if (args.num_tensors == kMaxTransposeTensors) {
      flush();
    }
  }
  flush();
}

#else
void partial_cast(const Tensor *const *, const Tensor *const *, const Tensor *const *,
                  const size_t *, size_t, DType, cudaStream_t) {
  NVTE_ERROR("FP4 support requires CUDA 12.8+, but compile-time CUDA version is ", CUDA_VERSION);
}
#endif  // FP4_TYPE_SUPPORTED

}  // namespace multi_tensor
}  // namespace nvfp4_recipe
}  // namespace transformer_engine

namespace {

std::vector<transformer_engine::Tensor *> convert_list(const NVTETensor *tensors, size_t n) {
  std::vector<transformer_engine::Tensor *> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = transformer_engine::convertNVTETensorCheck(tensors[i]);
  return out;
}

}  // namespace

void nvte_nvfp4_2d_multi_tensor_partial_amax(const NVTETensor *inp, NVTETensor *amax,
                                             const size_t *h, const size_t *w,
                                             const size_t *start_offset, size_t num_tensors,
                                             size_t block_len, NVTEDType cast_dtype,
                                             cudaStream_t stream) {
#if FP4_TYPE_SUPPORTED
  NVTE_API_CALL(nvte_nvfp4_2d_multi_tensor_partial_amax);
  using namespace transformer_engine;
  const auto inp_t = convert_list(inp, num_tensors);
  const auto amax_t = convert_list(amax, num_tensors);
  nvfp4_recipe::multi_tensor::partial_amax(inp_t.data(), amax_t.data(), h, w, start_offset,
                                           num_tensors, block_len, static_cast<DType>(cast_dtype),
                                           stream);
#else
  NVTE_ERROR("FP4 support requires CUDA 12.8+, but compile-time CUDA version is ", CUDA_VERSION);
#endif  // FP4_TYPE_SUPPORTED
}

void nvte_nvfp4_2d_multi_tensor_global_amax(const NVTETensor *block_amax, NVTETensor *global_amax,
                                            size_t num_tensors, cudaStream_t stream) {
#if FP4_TYPE_SUPPORTED
  NVTE_API_CALL(nvte_nvfp4_2d_multi_tensor_global_amax);
  using namespace transformer_engine;
  const auto block_amax_t = convert_list(block_amax, num_tensors);
  const auto global_amax_t = convert_list(global_amax, num_tensors);
  nvfp4_recipe::multi_tensor::global_amax_from_block_amax(block_amax_t.data(), global_amax_t.data(),
                                                          num_tensors, stream);
#else
  NVTE_ERROR("FP4 support requires CUDA 12.8+, but compile-time CUDA version is ", CUDA_VERSION);
#endif  // FP4_TYPE_SUPPORTED
}

void nvte_nvfp4_2d_multi_tensor_fused_scale(const NVTETensor *block_amax,
                                            const NVTETensor *global_amax, NVTETensor *target_scale,
                                            NVTETensor *target_amax, size_t num_tensors,
                                            size_t block_len, NVTEDType scale_dtype,
                                            cudaStream_t stream) {
#if FP4_TYPE_SUPPORTED
  NVTE_API_CALL(nvte_nvfp4_2d_multi_tensor_fused_scale);
  using namespace transformer_engine;
  const auto block_amax_t = convert_list(block_amax, num_tensors);
  const auto global_amax_t = convert_list(global_amax, num_tensors);
  const auto target_scale_t = convert_list(target_scale, num_tensors);
  const auto target_amax_t = convert_list(target_amax, num_tensors);
  nvfp4_recipe::multi_tensor::fused_scale(block_amax_t.data(), global_amax_t.data(),
                                          target_scale_t.data(), target_amax_t.data(), num_tensors,
                                          block_len, static_cast<DType>(scale_dtype), stream);
#else
  NVTE_ERROR("FP4 support requires CUDA 12.8+, but compile-time CUDA version is ", CUDA_VERSION);
#endif  // FP4_TYPE_SUPPORTED
}

void nvte_nvfp4_2d_multi_tensor_transpose(
    const NVTETensor *rowwise_data, NVTETensor *columnwise_data,
    const NVTETensor *rowwise_scale_inv, NVTETensor *columnwise_scale_inv,
    const NVTETensor *amax_rowwise, NVTETensor *amax_columnwise, const size_t *M, const size_t *K,
    size_t num_tensors, cudaStream_t stream) {
#if FP4_TYPE_SUPPORTED
  NVTE_API_CALL(nvte_nvfp4_2d_multi_tensor_transpose);
  if (num_tensors == 0) return;
  transformer_engine::nvfp4_recipe::multi_tensor::multi_tensor_transpose(
      rowwise_data, columnwise_data, rowwise_scale_inv, columnwise_scale_inv, amax_rowwise,
      amax_columnwise, M, K, num_tensors, stream);
#else
  NVTE_ERROR("FP4 support requires CUDA 12.8+, but compile-time CUDA version is ", CUDA_VERSION);
#endif  // FP4_TYPE_SUPPORTED
}
