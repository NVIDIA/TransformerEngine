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
 * - One launch covers up to kMax*Tensors tensors. Per-tensor metadata is passed as a kernel
 *   parameter, so the calls are CUDA-graph capturable and need no device buffers.
 * - Two threads cooperate per 16x16 tile (each handling 8 contiguous elements per row via vector
 *   loads and 4-byte stores = 128-byte coalesced warp writes), and only the tile rows the shard
 *   touches are launched.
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
#include <atomic>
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
constexpr int kShardThreadsPerBlock = 128;
// Kernel parameters stay below 4 KB.
constexpr int kMaxAmaxTensors = 64;
constexpr int kMaxCastTensors = 48;
constexpr int kMaxGlobalAmaxTensors = 128;
constexpr int kMaxScaleTensors = 64;
constexpr int kMaxDataTransposeTensors = 64;
constexpr int kMaxScaleTransposeTensors = 64;
constexpr int kTransposeTile = 256;  // 256x256 logical FP4 elements (128 B/row, 16x16 scale tiles)
constexpr int kTransposeTileU32 = 32;                     // 256 / 8 uint32_t words per row
constexpr int kScaleTransposeTileM = 128;                 // 128 M_tiles = 128 B/row coalesced store
constexpr int kScaleTransposeTileK = 32;                  // 32 K_tiles = 32 B/row coalesced load
constexpr int64_t kGlobalAmaxMultiCtaThreshold = 65536;   // 256 KB of FP32 block amaxes
constexpr int64_t kGlobalAmaxAdaptiveBlocksPerSm = 4096;  // 16 KB/SM before adaptive splitting
constexpr int64_t kGlobalAmaxAdaptiveTensorMin = 32768;   // 128 KB min per split tensor
constexpr int64_t kGlobalAmaxBlocksPerCta = 32768;        // 128 KB per CTA when splitting
constexpr int kGlobalAmaxMaxCtasPerTensor = 64;

constexpr uint32_t kShardFlagVecLoad = 1u << 0;
constexpr uint32_t kShardFlagVecStore4 = 1u << 1;

constexpr uint32_t kScaleTrFlagInVec16 = 1u << 0;
constexpr uint32_t kScaleTrFlagOutVec4 = 1u << 1;
constexpr uint32_t kScaleTrFlagOutVec16 = 1u << 2;

struct AmaxShardMeta {
  const void *input;  // shard of the flattened [h, w] tensor, `len` elements
  float *block_amax;  // [tile_rows, tile_cols], contiguous
  int64_t len;
  int64_t start;
  int32_t h;
  int32_t w;
  int32_t tile_cols;
  int32_t first_tile_row;  // first tile row the shard touches
  uint32_t flags;          // kShardFlagVecLoad
};

struct AmaxShardArgs {
  AmaxShardMeta meta[kMaxAmaxTensors];
  uint32_t tile_offset[kMaxAmaxTensors + 1];  // prefix sum of the tiles each shard touches
  int num_tensors;
};
static_assert(sizeof(AmaxShardArgs) <= 4096, "AmaxShardArgs exceeds 4 KB kernel parameter limit");

struct CastShardMeta {
  const void *input;          // shard of the flattened [h, w] tensor, `len` elements
  uint8_t *output;            // packed FP4 bytes; element idx is in output[(idx - start) / 2]
  const void *decode_scale;   // encoded [rows_padded, scale_stride]
  const float *global_scale;  // [1]
  int64_t len;
  int64_t start;
  int32_t h;
  int32_t w;
  int32_t tile_cols;
  int32_t scale_stride;
  int32_t first_tile_row;  // first tile row the shard touches
  uint32_t flags;          // kShardFlagVecLoad | kShardFlagVecStore4
};

struct CastShardArgs {
  CastShardMeta meta[kMaxCastTensors];
  int64_t tile_offset[kMaxCastTensors + 1];  // prefix sum of the tiles each shard touches
  int num_tensors;
};
static_assert(sizeof(CastShardArgs) <= 4096, "CastShardArgs exceeds 4 KB kernel parameter limit");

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
  int32_t tile_rows;
  int32_t tile_cols;
  int32_t rows_padded;
  int32_t scale_stride;
  int32_t vec_mode;  // 0: scalar, 1: uint32_t (4 B), 2: uint4 (16 B)
};

struct ScaleArgs {
  ScaleMeta meta[kMaxScaleTensors];
  // Prefix sum of (row groups of 16 rows of target_scale) x (scale_stride / width).
  uint32_t work_offset[kMaxScaleTensors + 1];
  int num_tensors;
};
static_assert(sizeof(ScaleArgs) <= 4096, "ScaleArgs exceeds 4 KB kernel parameter limit");

struct DataTransposeMeta {
  const uint32_t *rowwise_data;  // [M, K / 8] packed FP4 (8 elements per uint32_t)
  uint32_t *columnwise_data;     // [K, M / 8] packed FP4
  const float *amax_rowwise;     // [1], optional (nullptr if absent)
  float *amax_columnwise;        // [1], optional (nullptr if absent)
  int32_t M;
  int32_t K;
  int32_t grid_m;
  int32_t grid_k;
};

struct DataTransposeArgs {
  DataTransposeMeta meta[kMaxDataTransposeTensors];
  int64_t cta_offset[kMaxDataTransposeTensors + 1];  // prefix sum of 256x256 CTAs per tensor
  int num_tensors;
};
static_assert(sizeof(DataTransposeArgs) <= 4096,
              "DataTransposeArgs exceeds 4 KB kernel parameter limit");

struct ScaleTransposeMeta {
  const uint8_t *rowwise_scale_inv;  // [M_padded, scale_in_stride]
  uint8_t *columnwise_scale_inv;     // [K_padded, scale_out_stride]
  int32_t M_tiles;
  int32_t K_tiles;
  int32_t scale_in_stride;
  int32_t scale_out_stride;
  int32_t K_padded;
  int32_t grid_m;
  int32_t grid_k;
  uint32_t flags;  // kScaleTrFlag*
};

struct ScaleTransposeArgs {
  ScaleTransposeMeta meta[kMaxScaleTransposeTensors];
  int64_t cta_offset[kMaxScaleTransposeTensors + 1];  // prefix sum of 128x32 scale CTAs per tensor
  int num_tensors;
};
static_assert(sizeof(ScaleTransposeArgs) <= 4096,
              "ScaleTransposeArgs exceeds 4 KB kernel parameter limit");

int get_device_sm_count() {
  static std::atomic<int> cached_sm_counts[64] = {};
  int dev = 0;
  NVTE_CHECK_CUDA(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 64) {
    int sm = cached_sm_counts[dev].load(std::memory_order_relaxed);
    if (sm > 0) return sm;
    NVTE_CHECK_CUDA(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev));
    cached_sm_counts[dev].store(sm, std::memory_order_relaxed);
    return sm;
  }
  int sm = 1;
  NVTE_CHECK_CUDA(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev));
  return sm;
}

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

template <typename MetaT>
__device__ __forceinline__ void tile_of(const MetaT &m, const int64_t local, int64_t *r0,
                                        int64_t *c0) {
  const int32_t local32 = static_cast<int32_t>(local);
  *r0 = static_cast<int64_t>(m.first_tile_row + local32 / m.tile_cols) * kTileDim;
  *c0 = static_cast<int64_t>(local32 % m.tile_cols) * kTileDim;
}

template <typename MetaT>
__device__ __forceinline__ bool tile_in_shard(const MetaT &m, const int64_t r0, const int64_t c0) {
  const int64_t w = m.w;
  return (r0 + kTileDim <= m.h) && (c0 + kTileDim <= w) && (r0 * w + c0 >= m.start) &&
         ((r0 + kTileDim - 1) * w + c0 + kTileDim - 1 < m.start + m.len);
}

// Two threads cooperate per 16x16 tile (each reads 8 contiguous elements per row via two load4s).
template <typename IType, typename CType>
__global__ void __launch_bounds__(kShardThreadsPerBlock)
    partial_amax_kernel(const AmaxShardArgs args, const int64_t total_tiles) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t t = tid >> 1;
  const int sub = static_cast<int>(tid & 1);
  if (t >= total_tiles) return;
  const unsigned active = __activemask();
  const int ti = find_tensor(args.tile_offset, args.num_tensors, t);
  const AmaxShardMeta &m = args.meta[ti];
  int64_t r0, c0;
  tile_of(m, t - args.tile_offset[ti], &r0, &c0);
  const int64_t w = m.w;
  const int64_t end = m.start + m.len;
  const IType *in = reinterpret_cast<const IType *>(m.input) - m.start;

  float amax = 0.f;
  bool any = false;
  if ((m.flags & kShardFlagVecLoad) && tile_in_shard(m, r0, c0)) {
    any = true;
    const int64_t c_off = c0 + sub * 8;
#pragma unroll 4
    for (int r = 0; r < kTileDim; ++r) {
      const IType *p = in + (r0 + r) * w + c_off;
      float v0[4], v1[4];
      load4(p, v0);
      load4(p + 4, v1);
      const float m0 = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
      const float m1 = fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3])));
      amax = fmaxf(amax, fmaxf(m0, m1));
    }
  } else {
    const int c_begin = sub * 8;
    const int c_end = c_begin + 8;
    for (int r = 0; r < kTileDim && r0 + r < m.h; ++r) {
      for (int c = c_begin; c < c_end && c0 + c < w; ++c) {
        const int64_t idx = (r0 + r) * w + c0 + c;
        if (idx >= m.start && idx < end) {
          amax = fmaxf(amax, fabsf(static_cast<float>(in[idx])));
          any = true;
        }
      }
    }
  }

  amax = fmaxf(amax, __shfl_xor_sync(active, amax, 1));
  const unsigned any_pair =
      static_cast<unsigned>(any) | __shfl_xor_sync(active, static_cast<unsigned>(any), 1);
  // Tiles of other ranks are not written; the caller zero-initializes the amax buffer.
  if (sub == 0 && any_pair) {
    m.block_amax[(r0 >> 4) * m.tile_cols + (c0 >> 4)] = cast_value<IType, CType>(amax);
  }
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

template <typename ScaleType>
__device__ __forceinline__ uint32_t pack_4_scales(float s0, float s1, float s2, float s3) {
  if constexpr (std::is_same_v<ScaleType, fp8e4m3>) {
    const uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(s0, s1), __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(s2, s3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  } else {
    const ScaleType q0 = static_cast<ScaleType>(s0);
    const ScaleType q1 = static_cast<ScaleType>(s1);
    const ScaleType q2 = static_cast<ScaleType>(s2);
    const ScaleType q3 = static_cast<ScaleType>(s3);
    return static_cast<uint32_t>(reinterpret_cast<const uint8_t &>(q0)) |
           (static_cast<uint32_t>(reinterpret_cast<const uint8_t &>(q1)) << 8) |
           (static_cast<uint32_t>(reinterpret_cast<const uint8_t &>(q2)) << 16) |
           (static_cast<uint32_t>(reinterpret_cast<const uint8_t &>(q3)) << 24);
  }
}

// Same arithmetic as nvfp4_fused_scale_kernel; one thread per 16-row group and 16 columns (when
// 16-byte aligned and scale_stride % 16 == 0), 4 columns (when 4-byte aligned), or 1 column.
template <typename ScaleType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fused_scale_kernel(const ScaleArgs args, const int64_t total) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int ti = find_tensor(args.work_offset, args.num_tensors, t);
  const ScaleMeta &m = args.meta[ti];
  const int32_t local = static_cast<int32_t>(t - args.work_offset[ti]);

  const float g_amax = __ldg(m.global_amax);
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

  const ScaleType zero_q = static_cast<ScaleType>(0.0f);
  const uint32_t zb = static_cast<uint32_t>(reinterpret_cast<const uint8_t &>(zero_q));
  const uint32_t zero4 = zb | (zb << 8) | (zb << 16) | (zb << 24);

  if (m.vec_mode == 2) {
    const int32_t stride16 = m.scale_stride >> 4;
    const int32_t tile_row = local / stride16;
    const int32_t c16_idx = local % stride16;
    const int32_t col16 = c16_idx << 4;
    uint32_t q[4] = {zero4, zero4, zero4, zero4};
    if (tile_row < m.tile_rows && col16 < m.tile_cols) {
      const float *row_ptr = m.block_amax + static_cast<int64_t>(tile_row) * m.tile_cols + col16;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int32_t c = col16 + 4 * g;
        if (c + 4 <= m.tile_cols && (reinterpret_cast<uintptr_t>(row_ptr + 4 * g) & 15u) == 0) {
          const float4 v = __ldg(reinterpret_cast<const float4 *>(row_ptr + 4 * g));
          q[g] = pack_4_scales<ScaleType>(fminf(v.x * global_scale_multiplier, flt_max),
                                          fminf(v.y * global_scale_multiplier, flt_max),
                                          fminf(v.z * global_scale_multiplier, flt_max),
                                          fminf(v.w * global_scale_multiplier, flt_max));
        } else if (c < m.tile_cols) {
          float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (c + j < m.tile_cols) {
              s[j] = fminf(__ldg(row_ptr + 4 * g + j) * global_scale_multiplier, flt_max);
            }
          }
          q[g] = pack_4_scales<ScaleType>(s[0], s[1], s[2], s[3]);
        }
      }
    }
    const uint4 q16 = make_uint4(q[0], q[1], q[2], q[3]);
    const int64_t row_end =
        min((static_cast<int64_t>(tile_row) + 1) * kTileDim, static_cast<int64_t>(m.rows_padded));
    uint4 *out16 = reinterpret_cast<uint4 *>(m.target_scale);
#pragma unroll 4
    for (int64_t r = static_cast<int64_t>(tile_row) * kTileDim; r < row_end; ++r) {
      out16[r * stride16 + c16_idx] = q16;
    }
    return;
  }

  if (m.vec_mode == 1) {
    const int32_t stride4 = m.scale_stride >> 2;
    const int32_t tile_row = local / stride4;
    const int32_t c4_idx = local % stride4;
    const int32_t col4 = c4_idx << 2;
    uint32_t q4 = zero4;
    if (tile_row < m.tile_rows && col4 < m.tile_cols) {
      const float *row_ptr = m.block_amax + static_cast<int64_t>(tile_row) * m.tile_cols + col4;
      if (col4 + 4 <= m.tile_cols && (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(row_ptr));
        q4 = pack_4_scales<ScaleType>(fminf(v.x * global_scale_multiplier, flt_max),
                                      fminf(v.y * global_scale_multiplier, flt_max),
                                      fminf(v.z * global_scale_multiplier, flt_max),
                                      fminf(v.w * global_scale_multiplier, flt_max));
      } else {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (col4 + j < m.tile_cols) {
            s[j] = fminf(__ldg(row_ptr + j) * global_scale_multiplier, flt_max);
          }
        }
        q4 = pack_4_scales<ScaleType>(s[0], s[1], s[2], s[3]);
      }
    }
    const int64_t row_end =
        min((static_cast<int64_t>(tile_row) + 1) * kTileDim, static_cast<int64_t>(m.rows_padded));
    uint32_t *out32 = reinterpret_cast<uint32_t *>(m.target_scale);
    for (int64_t r = static_cast<int64_t>(tile_row) * kTileDim; r < row_end; ++r) {
      out32[r * stride4 + c4_idx] = q4;
    }
    return;
  }

  const int32_t tile_row = local / m.scale_stride;
  const int32_t col = local % m.scale_stride;
  float scale_val = 0.0f;
  if (tile_row < m.tile_rows && col < m.tile_cols) {
    const float amax_val = __ldg(m.block_amax + static_cast<int64_t>(tile_row) * m.tile_cols + col);
    scale_val = fminf(amax_val * global_scale_multiplier, flt_max);
  }
  const ScaleType q = static_cast<ScaleType>(scale_val);
  const uint8_t q_bits = reinterpret_cast<const uint8_t &>(q);
  const int64_t row_end =
      min((static_cast<int64_t>(tile_row) + 1) * kTileDim, static_cast<int64_t>(m.rows_padded));
  for (int64_t r = static_cast<int64_t>(tile_row) * kTileDim; r < row_end; ++r) {
    m.target_scale[r * static_cast<int64_t>(m.scale_stride) + col] = q_bits;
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

// Same arithmetic as nvfp4_2d_partial_cast_kernel; two threads cooperate per 16x16 tile so each
// thread writes 4 packed bytes (uint32_t) -> 128 B full coalesced L2 cache line per warp.
template <typename IType, typename CType, typename ScaleType>
__global__ void __launch_bounds__(kShardThreadsPerBlock)
    partial_cast_kernel(const CastShardArgs args, const int64_t total_tiles) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t t = tid >> 1;
  const int sub = static_cast<int>(tid & 1);
  if (t >= total_tiles) return;
  const int ti = find_tensor(args.tile_offset, args.num_tensors, t);
  const CastShardMeta &m = args.meta[ti];
  int64_t r0, c0;
  tile_of(m, t - args.tile_offset[ti], &r0, &c0);
  const int64_t w = m.w;
  const int64_t end = m.start + m.len;
  const IType *in = reinterpret_cast<const IType *>(m.input) - m.start;

  float global_encode_scale = __ldg(m.global_scale);
  if (global_encode_scale <= 0.f) {
    global_encode_scale = 1.f;
  }
  const float global_decode_scale = 1.0f / global_encode_scale;
  const float tile_decode_scale = static_cast<float>(
      reinterpret_cast<const ScaleType *>(m.decode_scale)[r0 * m.scale_stride + (c0 >> 4)]);
  constexpr float kFp32Max = 3.402823466e+38F;
  float s = (tile_decode_scale > 0.f) ? 1.0f / (tile_decode_scale * global_decode_scale) : kFp32Max;
  s = fminf(s, kFp32Max);

  if ((m.flags & kShardFlagVecLoad) && tile_in_shard(m, r0, c0)) {
    const int64_t c_off = c0 + sub * 8;
#pragma unroll 4
    for (int r = 0; r < kTileDim; ++r) {
      const int64_t idx = (r0 + r) * w + c_off;
      float v0[4], v1[4];
      load4(in + idx, v0);
      load4(in + idx + 4, v1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v0[j] = cast_value<IType, CType>(v0[j]);
        v1[j] = cast_value<IType, CType>(v1[j]);
      }
      const uint32_t packed =
          static_cast<uint32_t>(cvt_4x(v0, s)) | (static_cast<uint32_t>(cvt_4x(v1, s)) << 16);
      uint8_t *out = m.output + ((idx - m.start) >> 1);
      if (m.flags & kShardFlagVecStore4) {
        *reinterpret_cast<uint32_t *>(out) = packed;
      } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) out[b] = static_cast<uint8_t>(packed >> (8 * b));
      }
    }
    return;
  }

  // Tile cut by the shard or by the tensor edge: the nibble read-modify-write of
  // nvfp4_2d_partial_cast_kernel, four elements at a time. When w is odd, adjacent halves of an
  // odd row share a packed output byte, so thread sub == 0 handles the whole tile.
  int g_begin = sub * 2;
  int g_end = g_begin + 2;
  if ((w & 1) != 0) {
    if (sub != 0) return;
    g_begin = 0;
    g_end = kTileDim / 4;
  }
  for (int r = 0; r < kTileDim && r0 + r < m.h; ++r) {
    for (int g = g_begin; g < g_end; ++g) {
      float v[4];
      bool mask[4];
      int64_t elem_idx[4];
      bool any = false;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t col = c0 + 4 * g + j;
        const int64_t idx = (r0 + r) * w + col;
        elem_idx[j] = idx;
        mask[j] = col < w && idx >= m.start && idx < end;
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
// Input w[r] packs 8 nibbles of row r (col c at bits [4c..4c+3]); output out[c] packs 8 nibbles
// of transposed row c (row r at bits [4r..4r+3]).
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

// Conflict-free SMEM column swizzle for [256][32] uint32_t:
// - Row access (fixed r, c = 0..31): c ^ const is a bijection over 32 banks.
// - Column-block access (r = bm*8 + j, varying bm = 0..31, fixed j, fixed c): bm ^ const is a
//   bijection over 32 banks.
__device__ __forceinline__ int transpose_smem_col(int r, int c) {
  return c ^ ((r >> 3) & 31) ^ (r & 7);
}

// 1-barrier direct-store multi-tensor FP4 data transpose for 256-aligned, 16-byte-aligned tensors:
// loads 256x256 FP4 via uint4 into swizzled SMEM, transposes 8x8 nibble blocks in registers, and
// streams coalesced 128 B/row uint2 stores directly to columnwise_data (zero SMEM write-back).
// Also copies optional amax_rowwise -> amax_columnwise in CTA 0 of each tensor.
__global__ void __launch_bounds__(kThreadsPerBlock, 4)
    nvfp4_2d_multi_tensor_data_transpose_aligned_kernel(const DataTransposeArgs args) {
  const int ti = find_tensor(args.cta_offset, args.num_tensors, blockIdx.x);
  const DataTransposeMeta &m = args.meta[ti];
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

  __shared__ uint32_t smem[kTransposeTile][kTransposeTileU32];

  {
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
  }
  __syncthreads();

  // 16 lanes cover bm_pair = 0..15 (16 x uint2 = 128 B full cache line per row); 16 row groups x
  // 2 iterations cover all 32 bk blocks.
  const int bm_pair = threadIdx.x & 15;
  const int bk_base = (threadIdx.x >> 4) * 2;
  const int bm0 = bm_pair * 2;
  uint2 *out64 = reinterpret_cast<uint2 *>(m.columnwise_data);
  const int64_t M16 = M8 >> 1;
  const int64_t m0_16 = m0_8 >> 1;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int bk = bk_base + p;
    uint32_t w0[8], w1[8], o0[8], o1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r0 = bm0 * 8 + j;
      const int r1 = (bm0 + 1) * 8 + j;
      w0[j] = smem[r0][transpose_smem_col(r0, bk)];
      w1[j] = smem[r1][transpose_smem_col(r1, bk)];
    }
    transpose_8x8_fp4(w0, o0);
    transpose_8x8_fp4(w1, o1);
    const int64_t row_base = k0 + bk * 8;
    const int64_t col16 = m0_16 + bm_pair;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      out64[(row_base + j) * M16 + col16] = make_uint2(o0[j], o1[j]);
    }
  }
}

// General 1-barrier direct-store multi-tensor FP4 data transpose for arbitrary 8-element-aligned,
// 4-byte-aligned tensors (handles boundary tiles where M or K is not a multiple of 256).
__global__ void __launch_bounds__(kThreadsPerBlock)
    nvfp4_2d_multi_tensor_data_transpose_general_kernel(const DataTransposeArgs args) {
  const int ti = find_tensor(args.cta_offset, args.num_tensors, blockIdx.x);
  const DataTransposeMeta &m = args.meta[ti];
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

  __shared__ uint32_t smem[kTransposeTile][kTransposeTileU32];

  const bool full_tile = (m0 + kTransposeTile <= m.M) && (k0 + kTransposeTile <= m.K);
  const bool vec_in =
      full_tile && ((K8 & 3) == 0) && ((reinterpret_cast<uintptr_t>(m.rowwise_data) & 15u) == 0);
  if (vec_in) {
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
  __syncthreads();

  const bool vec_out =
      full_tile && ((M8 & 1) == 0) && ((reinterpret_cast<uintptr_t>(m.columnwise_data) & 7u) == 0);
  if (vec_out) {
    const int bm_pair = threadIdx.x & 15;
    const int bk_base = (threadIdx.x >> 4) * 2;
    const int bm0 = bm_pair * 2;
    uint2 *out64 = reinterpret_cast<uint2 *>(m.columnwise_data);
    const int64_t M16 = M8 >> 1;
    const int64_t m0_16 = m0_8 >> 1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int bk = bk_base + p;
      uint32_t w0[8], w1[8], o0[8], o1[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r0 = bm0 * 8 + j;
        const int r1 = (bm0 + 1) * 8 + j;
        w0[j] = smem[r0][transpose_smem_col(r0, bk)];
        w1[j] = smem[r1][transpose_smem_col(r1, bk)];
      }
      transpose_8x8_fp4(w0, o0);
      transpose_8x8_fp4(w1, o1);
      const int64_t row_base = k0 + bk * 8;
      const int64_t col16 = m0_16 + bm_pair;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        out64[(row_base + j) * M16 + col16] = make_uint2(o0[j], o1[j]);
      }
    }
    return;
  }

  const int bm = threadIdx.x & 31;
  const int bk_base = (threadIdx.x >> 5) * 4;
  if (m0_8 + bm < M8) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int bk = bk_base + p;
      if (k0_8 + bk < K8) {
        uint32_t w[8], out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int r = bm * 8 + j;
          w[j] = smem[r][transpose_smem_col(r, bk)];
        }
        transpose_8x8_fp4(w, out);
        const int64_t row_base = k0 + bk * 8;
        const int64_t col = m0_8 + bm;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          m.columnwise_data[(row_base + j) * M8 + col] = out[j];
        }
      }
    }
  }
}

// Dedicated coalesced multi-tensor NVFP4 2D scale transpose: each CTA transposes a 128 M_tiles x
// 32 K_tiles block (32 B coalesced uint4 loads, 128 B full-cache-line uint4 stores per output row),
// avoiding partial-sector RMW stalls when fused inside 256x256 data-transpose CTAs.
__global__ void __launch_bounds__(kThreadsPerBlock)
    nvfp4_2d_multi_tensor_scale_transpose_kernel(const ScaleTransposeArgs args) {
  const int ti = find_tensor(args.cta_offset, args.num_tensors, blockIdx.x);
  const ScaleTransposeMeta &m = args.meta[ti];
  const int64_t local_cta = blockIdx.x - args.cta_offset[ti];
  const int64_t tm = local_cta % m.grid_m;
  const int64_t tk = local_cta / m.grid_m;

  const int64_t m_tile_base = tm * kScaleTransposeTileM;
  const int64_t k_tile_base = tk * kScaleTransposeTileK;

  __shared__ uint8_t s_scale[kScaleTransposeTileK][kScaleTransposeTileM];

  // Phase 1: 256 threads load 128 M_tiles x 32 K_tiles (2 threads per M_tile, 16 bytes each).
  {
    const int mt = threadIdx.x >> 1;   // 0..127
    const int half = threadIdx.x & 1;  // 0 or 1
    const int64_t m_tile = m_tile_base + mt;
    const int64_t k_tile0 = k_tile_base + half * 16;
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    if (m_tile < m.M_tiles && k_tile0 < m.K_tiles) {
      const uint8_t *src = m.rowwise_scale_inv +
                           (m_tile * kTileDim) * static_cast<int64_t>(m.scale_in_stride) + k_tile0;
      if ((m.flags & kScaleTrFlagInVec16) && k_tile0 + 16 <= m.K_tiles) {
        const uint4 v = __ldg(reinterpret_cast<const uint4 *>(src));
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
      } else {
        uint8_t *wb = reinterpret_cast<uint8_t *>(w);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          if (k_tile0 + j < m.K_tiles) wb[j] = __ldg(src + j);
        }
      }
    }
    const uint8_t *wb = reinterpret_cast<const uint8_t *>(w);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      s_scale[half * 16 + j][mt] = wb[j];
    }
  }
  __syncthreads();

  // Phase 2: 8 lanes per K_tile write 8 x 16 B = 128 B contiguous per row across 16 output rows.
  {
    const int tx = threadIdx.x & 7;   // 0..7
    const int kt = threadIdx.x >> 3;  // 0..31
    const int64_t out_row0 = (k_tile_base + kt) * kTileDim;
    const int64_t out_col = m_tile_base + tx * 16;
    if (out_row0 < m.K_padded && out_col < m.scale_out_stride) {
      const uint4 v = *reinterpret_cast<const uint4 *>(&s_scale[kt][tx * 16]);
      const int64_t row_end = min(out_row0 + kTileDim, static_cast<int64_t>(m.K_padded));
      if ((m.flags & kScaleTrFlagOutVec16) && out_col + 16 <= m.scale_out_stride) {
        const int64_t stride16 = m.scale_out_stride >> 4;
        const int64_t c16 = out_col >> 4;
        uint4 *out16 = reinterpret_cast<uint4 *>(m.columnwise_scale_inv);
#pragma unroll 4
        for (int64_t r = out_row0; r < row_end; ++r) {
          out16[r * stride16 + c16] = v;
        }
      } else if (m.flags & kScaleTrFlagOutVec4) {
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        const int64_t stride4 = m.scale_out_stride >> 2;
        uint32_t *out32 = reinterpret_cast<uint32_t *>(m.columnwise_scale_inv);
        for (int64_t r = out_row0; r < row_end; ++r) {
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int64_t col = out_col + 4 * g;
            if (col + 4 <= m.scale_out_stride) {
              out32[r * stride4 + (col >> 2)] = w[g];
            }
          }
        }
      } else {
        const uint8_t *vb = reinterpret_cast<const uint8_t *>(&v);
        for (int64_t r = out_row0; r < row_end; ++r) {
          for (int j = 0; j < 16 && out_col + j < m.scale_out_stride; ++j) {
            m.columnwise_scale_inv[r * static_cast<int64_t>(m.scale_out_stride) + out_col + j] =
                vb[j];
          }
        }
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

// Fills one launch's AmaxShardArgs from tensors [begin, end); returns the number of tiles.
int64_t make_amax_shard_args(AmaxShardArgs *args, const Tensor *const *inp, Tensor *const *amax,
                             const size_t *h, const size_t *w, const size_t *start_offset,
                             size_t begin, size_t end, size_t elem_size) {
  int64_t tiles = 0;
  args->num_tensors = static_cast<int>(end - begin);
  for (size_t i = begin; i < end; ++i) {
    AmaxShardMeta &m = args->meta[i - begin];
    const Tensor &input = *inp[i];
    const int64_t h64 = static_cast<int64_t>(h[i]);
    const int64_t w64 = static_cast<int64_t>(w[i]);
    NVTE_CHECK(h64 > 0 && w64 > 0, "NVFP4 2D tensors must not be empty.");
    NVTE_CHECK(h64 <= INT_MAX && w64 <= INT_MAX, "NVFP4 2D tensor dimensions exceed INT_MAX.");
    m.input = input.data.dptr;
    m.block_amax = reinterpret_cast<float *>(amax[i]->data.dptr);
    m.len = static_cast<int64_t>(input.numel());
    m.start = static_cast<int64_t>(start_offset[i]);
    m.h = static_cast<int32_t>(h64);
    m.w = static_cast<int32_t>(w64);
    NVTE_CHECK(m.start % 2 == 0, "NVFP4 2D shards must start at an even element offset, got ",
               m.start, ".");
    NVTE_CHECK(m.start + m.len <= h64 * w64, "NVFP4 2D shard exceeds its tensor.");
    m.tile_cols = static_cast<int32_t>((w64 + kTileDim - 1) / kTileDim);
    args->tile_offset[i - begin] = static_cast<uint32_t>(tiles);
    if (m.len > 0) {
      const int64_t first = (m.start / w64) / kTileDim;
      const int64_t last = ((m.start + m.len - 1) / w64) / kTileDim;
      m.first_tile_row = static_cast<int32_t>(first);
      tiles += (last - first + 1) * m.tile_cols;
    } else {
      m.first_tile_row = 0;
    }
    NVTE_CHECK(tiles <= static_cast<int64_t>(UINT32_MAX),
               "NVFP4 2D partial_amax tile count exceeds UINT32_MAX.");
    const uintptr_t in_base = reinterpret_cast<uintptr_t>(m.input) - m.start * elem_size;
    m.flags = ((w64 % 4 == 0) && (in_base % (4 * elem_size) == 0)) ? kShardFlagVecLoad : 0u;
  }
  args->tile_offset[end - begin] = static_cast<uint32_t>(tiles);
  return tiles;
}

// Fills one launch's CastShardArgs from tensors [begin, end); returns the number of tiles.
int64_t make_cast_shard_args(CastShardArgs *args, const Tensor *const *inp,
                             const Tensor *const *out, const Tensor *const *full,
                             const size_t *start_offset, size_t begin, size_t end,
                             size_t elem_size) {
  int64_t tiles = 0;
  args->num_tensors = static_cast<int>(end - begin);
  for (size_t i = begin; i < end; ++i) {
    CastShardMeta &m = args->meta[i - begin];
    const Tensor &input = *inp[i];
    const int64_t h64 = static_cast<int64_t>(full[i]->data.shape[0]);
    const int64_t w64 = static_cast<int64_t>(full[i]->data.shape[1]);
    const int64_t scale_stride64 = static_cast<int64_t>(full[i]->scale_inv.shape[1]);
    NVTE_CHECK(h64 > 0 && w64 > 0, "NVFP4 2D tensors must not be empty.");
    NVTE_CHECK(h64 <= INT_MAX && w64 <= INT_MAX && scale_stride64 <= INT_MAX,
               "NVFP4 2D tensor dimensions exceed INT_MAX.");
    m.input = input.data.dptr;
    m.output = reinterpret_cast<uint8_t *>(out[i]->data.dptr);
    m.decode_scale = full[i]->scale_inv.dptr;
    m.global_scale = reinterpret_cast<const float *>(full[i]->scale.dptr);
    m.len = static_cast<int64_t>(input.numel());
    m.start = static_cast<int64_t>(start_offset[i]);
    m.h = static_cast<int32_t>(h64);
    m.w = static_cast<int32_t>(w64);
    m.scale_stride = static_cast<int32_t>(scale_stride64);
    NVTE_CHECK(m.start % 2 == 0, "NVFP4 2D shards must start at an even element offset, got ",
               m.start, ".");
    NVTE_CHECK(m.start + m.len <= h64 * w64, "NVFP4 2D shard exceeds its tensor.");
    m.tile_cols = static_cast<int32_t>((w64 + kTileDim - 1) / kTileDim);
    args->tile_offset[i - begin] = tiles;
    if (m.len > 0) {
      const int64_t first = (m.start / w64) / kTileDim;
      const int64_t last = ((m.start + m.len - 1) / w64) / kTileDim;
      m.first_tile_row = static_cast<int32_t>(first);
      tiles += (last - first + 1) * m.tile_cols;
    } else {
      m.first_tile_row = 0;
    }
    // Tile rows are addressed from where element 0 of the tensor would be (input - start and
    // output - start / 2), at element offsets that are multiples of 4 (loads) and 8 (4-byte
    // stores) for these widths, so the alignment of element 0 decides, not that of the shard start.
    const uintptr_t in_base = reinterpret_cast<uintptr_t>(m.input) - m.start * elem_size;
    const bool vec_load = (w64 % 4 == 0) && (in_base % (4 * elem_size) == 0);
    const uintptr_t out_base = reinterpret_cast<uintptr_t>(m.output) - m.start / 2;
    const bool vec_store4 = (w64 % 8 == 0) && (out_base % 4 == 0);
    m.flags = (vec_load ? kShardFlagVecLoad : 0u) | (vec_store4 ? kShardFlagVecStore4 : 0u);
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
  for (size_t begin = 0; begin < num_tensors; begin += kMaxAmaxTensors) {
    const size_t end = std::min(num_tensors, begin + kMaxAmaxTensors);
    AmaxShardArgs args;
    const int64_t tiles = make_amax_shard_args(&args, inp, amax, h, w, start_offset, begin, end,
                                               typeToSize(input_dtype));
    if (tiles == 0) continue;
    const int64_t threads = tiles * 2;
    const dim3 grid(
        static_cast<unsigned>((threads + kShardThreadsPerBlock - 1) / kShardThreadsPerBlock));
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        input_dtype, IType,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            cast_dtype, CType,
            partial_amax_kernel<IType, CType>
            <<<grid, kShardThreadsPerBlock, 0, stream>>>(args, tiles);););
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

void global_amax_from_block_amax(const Tensor *const *block_amax, Tensor *const *global_amax,
                                 size_t num_tensors, cudaStream_t stream) {
  if (num_tensors == 0) return;
  const int sm_count = get_device_sm_count();
  for (size_t begin = 0; begin < num_tensors; begin += kMaxGlobalAmaxTensors) {
    const size_t end = std::min(num_tensors, begin + kMaxGlobalAmaxTensors);
    GlobalAmaxArgs args;
    args.num_tensors = static_cast<int>(end - begin);
    int64_t sum_n = 0;
    for (size_t i = begin; i < end; ++i) {
      NVTE_CHECK(block_amax[i]->dtype() == DType::kFloat32, "Block amax must be float32.");
      NVTE_CHECK(global_amax[i]->dtype() == DType::kFloat32, "Global amax must be float32.");
      NVTE_CHECK(global_amax[i]->numel() == 1, "Global amax must be a single element tensor.");
      const size_t slot = i - begin;
      const int64_t n = static_cast<int64_t>(block_amax[i]->numel());
      args.block_amax[slot] = reinterpret_cast<const float *>(block_amax[i]->data.dptr);
      args.global_amax[slot] = reinterpret_cast<float *>(global_amax[i]->data.dptr);
      args.num_blocks[slot] = n;
      sum_n += n;
    }

    const bool adaptive_split =
        (args.num_tensors < sm_count * 2) &&
        (sum_n >= static_cast<int64_t>(sm_count) * kGlobalAmaxAdaptiveBlocksPerSm);
    const int64_t target_ctas = static_cast<int64_t>(sm_count) * 6;
    int32_t total_ctas = 0;
    bool has_multi_cta = false;
    for (int slot = 0; slot < args.num_tensors; ++slot) {
      const int64_t n = args.num_blocks[slot];
      args.cta_offset[slot] = total_ctas;
      int32_t ctas = 1;
      if (adaptive_split && n >= kGlobalAmaxAdaptiveTensorMin) {
        const int64_t share = (target_ctas * n + sum_n - 1) / sum_n;
        const int64_t cap = std::min<int64_t>(kGlobalAmaxMaxCtasPerTensor, (n + 16383) / 16384);
        ctas = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(share, cap)));
      } else if (n > kGlobalAmaxMultiCtaThreshold) {
        ctas = static_cast<int32_t>(
            std::min<int64_t>(32, (n + kGlobalAmaxBlocksPerCta - 1) / kGlobalAmaxBlocksPerCta));
      }
      if (ctas > 1) has_multi_cta = true;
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
  if (num_tensors == 0) return;
  const int sm_count = get_device_sm_count();
  for (size_t begin = 0; begin < num_tensors; begin += kMaxScaleTensors) {
    const size_t end = std::min(num_tensors, begin + kMaxScaleTensors);
    ScaleArgs args;
    args.num_tensors = static_cast<int>(end - begin);
    int64_t work = 0;
    bool has_vec16 = false;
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
      const int64_t tile_rows64 = static_cast<int64_t>(amax.data.shape[0]);
      const int64_t tile_cols64 = static_cast<int64_t>(amax.data.shape[1]);
      // The scale-inverse of an NVFP4 tensor is padded to round_up(rows, 128) rows and
      // round_up(tile_cols, 4) columns.
      const int64_t rows_padded64 = static_cast<int64_t>(scale.data.shape[0]);
      const int64_t scale_stride64 = static_cast<int64_t>(scale.data.shape[1]);
      NVTE_CHECK(scale_stride64 >= tile_cols64, "Target scale has ", scale_stride64,
                 " columns, fewer than the ", tile_cols64, " tile columns.");
      NVTE_CHECK((rows_padded64 + kTileDim - 1) / kTileDim >= tile_rows64, "Target scale has ",
                 rows_padded64, " rows, too few for ", tile_rows64, " tile rows.");
      NVTE_CHECK(rows_padded64 <= INT_MAX && scale_stride64 <= INT_MAX,
                 "Target scale dimensions exceed INT_MAX.");
      ScaleMeta &m = args.meta[i - begin];
      m.block_amax = reinterpret_cast<const float *>(amax.data.dptr);
      m.global_amax = reinterpret_cast<const float *>(global_amax[i]->data.dptr);
      m.target_scale = reinterpret_cast<uint8_t *>(scale.data.dptr);
      m.target_amax = reinterpret_cast<float *>(target_amax[i]->data.dptr);
      m.tile_rows = static_cast<int32_t>(tile_rows64);
      m.tile_cols = static_cast<int32_t>(tile_cols64);
      m.rows_padded = static_cast<int32_t>(rows_padded64);
      m.scale_stride = static_cast<int32_t>(scale_stride64);
      const uintptr_t out_addr = reinterpret_cast<uintptr_t>(m.target_scale);
      if ((scale_stride64 % 16 == 0) && ((out_addr & 15u) == 0)) {
        m.vec_mode = 2;
        has_vec16 = true;
      } else if ((scale_stride64 % 4 == 0) && ((out_addr & 3u) == 0)) {
        m.vec_mode = 1;
      } else {
        m.vec_mode = 0;
      }
      args.work_offset[i - begin] = static_cast<uint32_t>(work);
      const int64_t row_groups = (rows_padded64 + kTileDim - 1) / kTileDim;
      const int64_t cols_work = (m.vec_mode == 2)   ? (scale_stride64 >> 4)
                                : (m.vec_mode == 1) ? (scale_stride64 >> 2)
                                                    : scale_stride64;
      work += row_groups * cols_work;
      NVTE_CHECK(work <= static_cast<int64_t>(UINT32_MAX),
                 "NVFP4 2D fused_scale work items exceed UINT32_MAX.");
    }
    // Keep enough CTAs to saturate all SMs on small-tensor batches by falling back from vec16 to
    // vec4 (4x more CTAs) when vec16 would under-fill the GPU.
    if (has_vec16 && ((work + kThreadsPerBlock - 1) / kThreadsPerBlock) < sm_count * 2) {
      work = 0;
      for (int slot = 0; slot < args.num_tensors; ++slot) {
        ScaleMeta &m = args.meta[slot];
        if (m.vec_mode == 2) m.vec_mode = 1;
        args.work_offset[slot] = static_cast<uint32_t>(work);
        const int64_t row_groups = (static_cast<int64_t>(m.rows_padded) + kTileDim - 1) / kTileDim;
        const int64_t cols_work =
            (m.vec_mode == 1) ? (m.scale_stride >> 2) : static_cast<int64_t>(m.scale_stride);
        work += row_groups * cols_work;
        NVTE_CHECK(work <= static_cast<int64_t>(UINT32_MAX),
                   "NVFP4 2D fused_scale work items exceed UINT32_MAX.");
      }
    }
    args.work_offset[end - begin] = static_cast<uint32_t>(work);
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
  for (size_t begin = 0; begin < num_tensors; begin += kMaxCastTensors) {
    const size_t end = std::min(num_tensors, begin + kMaxCastTensors);
    CastShardArgs args;
    const int64_t tiles = make_cast_shard_args(&args, inp, out, full, start_offset, begin, end,
                                               typeToSize(input_dtype));
    if (tiles == 0) continue;
    const int64_t threads = tiles * 2;
    const dim3 grid(
        static_cast<unsigned>((threads + kShardThreadsPerBlock - 1) / kShardThreadsPerBlock));
    TRANSFORMER_ENGINE_NVFP4_SCALE_TYPE_SWITCH(
        scale_dtype, ScaleType,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            input_dtype, IType,
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
                cast_dtype, CType,
                partial_cast_kernel<IType, CType, ScaleType>
                <<<grid, kShardThreadsPerBlock, 0, stream>>>(args, tiles);)););
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

void multi_tensor_transpose(const NVTETensor *rowwise_data_nvte, NVTETensor *columnwise_data_nvte,
                            const NVTETensor *rowwise_scale_nvte, NVTETensor *columnwise_scale_nvte,
                            const NVTETensor *amax_rowwise_nvte, NVTETensor *amax_columnwise_nvte,
                            const size_t *M_arr, const size_t *K_arr, size_t num_tensors,
                            cudaStream_t stream) {
  if (num_tensors == 0) return;

  DataTransposeArgs aligned_data_args;
  aligned_data_args.num_tensors = 0;
  int64_t aligned_data_ctas = 0;

  DataTransposeArgs general_data_args;
  general_data_args.num_tensors = 0;
  int64_t general_data_ctas = 0;

  ScaleTransposeArgs scale_args;
  scale_args.num_tensors = 0;
  int64_t scale_ctas = 0;

  auto flush_aligned_data = [&]() {
    if (aligned_data_args.num_tensors == 0) return;
    aligned_data_args.cta_offset[aligned_data_args.num_tensors] = aligned_data_ctas;
    if (aligned_data_ctas > 0) {
      nvfp4_2d_multi_tensor_data_transpose_aligned_kernel<<<
          static_cast<unsigned>(aligned_data_ctas), kThreadsPerBlock, 0, stream>>>(
          aligned_data_args);
      NVTE_CHECK_CUDA(cudaGetLastError());
    }
    aligned_data_args.num_tensors = 0;
    aligned_data_ctas = 0;
  };

  auto flush_general_data = [&]() {
    if (general_data_args.num_tensors == 0) return;
    general_data_args.cta_offset[general_data_args.num_tensors] = general_data_ctas;
    if (general_data_ctas > 0) {
      nvfp4_2d_multi_tensor_data_transpose_general_kernel<<<
          static_cast<unsigned>(general_data_ctas), kThreadsPerBlock, 0, stream>>>(
          general_data_args);
      NVTE_CHECK_CUDA(cudaGetLastError());
    }
    general_data_args.num_tensors = 0;
    general_data_ctas = 0;
  };

  auto flush_scale = [&]() {
    if (scale_args.num_tensors == 0) return;
    scale_args.cta_offset[scale_args.num_tensors] = scale_ctas;
    if (scale_ctas > 0) {
      nvfp4_2d_multi_tensor_scale_transpose_kernel<<<static_cast<unsigned>(scale_ctas),
                                                     kThreadsPerBlock, 0, stream>>>(scale_args);
      NVTE_CHECK_CUDA(cudaGetLastError());
    }
    scale_args.num_tensors = 0;
    scale_ctas = 0;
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

    const int64_t data_gm = static_cast<int64_t>((M + kTransposeTile - 1) / kTransposeTile);
    const int64_t data_gk = static_cast<int64_t>((K + kTransposeTile - 1) / kTransposeTile);
    const bool data_aligned_256 = (M % kTransposeTile == 0) && (K % kTransposeTile == 0) &&
                                  ((in_addr & 15u) == 0) && ((out_addr & 15u) == 0);

    DataTransposeMeta dm;
    dm.rowwise_data = reinterpret_cast<const uint32_t *>(in_data.data.dptr);
    dm.columnwise_data = reinterpret_cast<uint32_t *>(out_data.data.dptr);
    dm.amax_rowwise =
        amax_in != nullptr ? reinterpret_cast<const float *>(amax_in->data.dptr) : nullptr;
    dm.amax_columnwise =
        amax_out != nullptr ? reinterpret_cast<float *>(amax_out->data.dptr) : nullptr;
    dm.M = static_cast<int32_t>(M);
    dm.K = static_cast<int32_t>(K);
    dm.grid_m = static_cast<int32_t>(data_gm);
    dm.grid_k = static_cast<int32_t>(data_gk);

    if (data_aligned_256) {
      aligned_data_args.meta[aligned_data_args.num_tensors] = dm;
      aligned_data_args.cta_offset[aligned_data_args.num_tensors] = aligned_data_ctas;
      aligned_data_ctas += data_gm * data_gk;
      aligned_data_args.num_tensors += 1;
      if (aligned_data_args.num_tensors == kMaxDataTransposeTensors) {
        flush_aligned_data();
      }
    } else {
      general_data_args.meta[general_data_args.num_tensors] = dm;
      general_data_args.cta_offset[general_data_args.num_tensors] = general_data_ctas;
      general_data_ctas += data_gm * data_gk;
      general_data_args.num_tensors += 1;
      if (general_data_args.num_tensors == kMaxDataTransposeTensors) {
        flush_general_data();
      }
    }

    const int64_t scale_gm =
        static_cast<int64_t>((scale_out_stride + kScaleTransposeTileM - 1) / kScaleTransposeTileM);
    const int64_t k_padded_tiles = static_cast<int64_t>((K_padded + kTileDim - 1) / kTileDim);
    const int64_t scale_gk =
        static_cast<int64_t>((k_padded_tiles + kScaleTransposeTileK - 1) / kScaleTransposeTileK);
    const uintptr_t in_scale_addr = reinterpret_cast<uintptr_t>(in_scale.data.dptr);
    const uintptr_t out_scale_addr = reinterpret_cast<uintptr_t>(out_scale.data.dptr);

    ScaleTransposeMeta &sm = scale_args.meta[scale_args.num_tensors];
    sm.rowwise_scale_inv = reinterpret_cast<const uint8_t *>(in_scale.data.dptr);
    sm.columnwise_scale_inv = reinterpret_cast<uint8_t *>(out_scale.data.dptr);
    sm.M_tiles = static_cast<int32_t>(M_tiles);
    sm.K_tiles = static_cast<int32_t>(K_tiles);
    sm.scale_in_stride = static_cast<int32_t>(scale_in_stride);
    sm.scale_out_stride = static_cast<int32_t>(scale_out_stride);
    sm.K_padded = static_cast<int32_t>(K_padded);
    sm.grid_m = static_cast<int32_t>(scale_gm);
    sm.grid_k = static_cast<int32_t>(scale_gk);
    uint32_t sflags = 0u;
    if ((scale_in_stride % 16 == 0) && ((in_scale_addr & 15u) == 0)) {
      sflags |= kScaleTrFlagInVec16;
    }
    if ((scale_out_stride % 4 == 0) && ((out_scale_addr & 3u) == 0)) {
      sflags |= kScaleTrFlagOutVec4;
    }
    if ((scale_out_stride % 16 == 0) && ((out_scale_addr & 15u) == 0)) {
      sflags |= kScaleTrFlagOutVec16;
    }
    sm.flags = sflags;

    scale_args.cta_offset[scale_args.num_tensors] = scale_ctas;
    scale_ctas += scale_gm * scale_gk;
    scale_args.num_tensors += 1;
    if (scale_args.num_tensors == kMaxScaleTransposeTensors) {
      flush_scale();
    }
  }

  flush_aligned_data();
  flush_general_data();
  flush_scale();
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
