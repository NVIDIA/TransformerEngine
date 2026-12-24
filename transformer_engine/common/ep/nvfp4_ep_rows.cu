/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file nvfp4_ep_rows.cu
 *  \brief NVFP4 token rows for the EP dispatch and combine backward.
 *
 *  The sender packs each token into one NVFP4 row (E2M1 codes, E4M3 block scales and a
 *  power-of-two FP32 token scale); the rows travel as an unscaled payload. The receiver either
 *  decodes them to BF16 or, with the direct receive, builds the grouped GEMM's NVFP4 operands
 *  from them in one pass:
 *
 *  - Rowwise: the sender's E2M1 codes are reused unchanged. With power-of-two token scales each
 *    block scale is only re-expressed against the per-expert scale G = max token scale, an exact
 *    power-of-two shift while it stays in E4M3's normal range.
 *  - Columnwise: the 16-point RHT along tokens is decoded and quantized in the same pass. Its
 *    second-level scale is the bound 4 * G: |RHT(x)| <= 4 max|x| and max|x| <= 6 * 448 * G, so
 *    no amax pass over the data is needed. With round-to-nearest the RHT runs on tensor cores
 *    (direct_receive_mma_kernel); with stochastic rounding on CUDA cores (direct_receive_kernel).
 *
 *  The same receive serves the combine backward (FC2's grad_output): the sender packs with
 *  stochastic rounding and the receiver quantizes the columnwise operand with stochastic
 *  rounding too, as the NVFP4 recipe does for gradients.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <transformer_engine/ep.h>

#include <algorithm>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/curanddx.hpp"
#include "../util/logging.h"
#include "../util/ptx.cuh"
#include "../utils.cuh"

namespace transformer_engine {
namespace ep_nvfp4 {
namespace {

constexpr int kTileM = 128;  // tokens per receive tile (8 RHT blocks of 16)
constexpr int kTileK = 256;  // hidden columns per receive tile (16 scale blocks of 16)
constexpr int kThreads = 256;
constexpr int kMaxGroups = 128;
constexpr float kNvfp4Max = 6.0f * 448.0f;

using Philox = curanddx::detail::philox4x32_native_state<NVTE_BUILD_NUM_PHILOX_ROUNDS>;

size_t min_row_bytes(size_t hidden) { return hidden / 2 + hidden / 16 + 4; }

__device__ __forceinline__ float e4m3_to_float(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t float_to_e4m3_satfinite(float x) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

#if FP4_TYPE_SUPPORTED

// Low nibble = lo; RN, satfinite.
__device__ __forceinline__ uint8_t float2_to_e2m1x2(float lo, float hi) {
  return static_cast<uint8_t>(
      __nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest));
}

// Low nibble = v.x; RN, satfinite.
__device__ __forceinline__ uint8_t half2_to_e2m1x2(__half2 v) {
  return static_cast<uint8_t>(
      __nv_cvt_halfraw2_to_fp4x2(static_cast<__half2_raw>(v), __NV_E2M1, cudaRoundNearest));
}

// Stochastic rounding of 4 floats to E2M1 (satfinite); x0 lands in the low nibble.
__device__ __forceinline__ uint16_t float4_to_e2m1x4_sr(float x0, float x1, float x2, float x3,
                                                        uint32_t rbits) {
  uint16_t out = 0;
  constexpr bool has_rs = ARCH_HAS_STOCHASTIC_ROUNDING;
  if constexpr (has_rs) {
    asm volatile("cvt.rs.satfinite.e2m1x4.f32 %0, {%1, %2, %3, %4}, %5;\n"
                 : "=h"(out)
                 : "f"(x3), "f"(x2), "f"(x1), "f"(x0), "r"(rbits));
  } else {
    NVTE_DEVICE_ERROR("Stochastic rounding to E2M1 requires SM 10.0, 10.3 or 10.7.");
  }
  return out;
}

#endif  // FP4_TYPE_SUPPORTED

__device__ __forceinline__ Philox make_rng(const int64_t *rng_state, uint64_t subsequence) {
  Philox rng;
  rng.init(static_cast<size_t>(rng_state[0]), subsequence, static_cast<size_t>(rng_state[1]));
  return rng;
}

template <bool kFastMath>
__device__ __forceinline__ float reciprocal(float x) {
  float r;
  if constexpr (kFastMath) {
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  } else {
    r = 1.0f / x;
  }
  return fminf(r, 3.4028234663852886e38f);
}

// Offset of scale (row r, scale col c) in the GEMM-swizzled 128x4 tile layout.
__device__ __forceinline__ int64_t swizzled_scale_offset(int64_t r, int64_t c,
                                                         int64_t num_scale_cols) {
  return ((r / 128) * ((num_scale_cols + 3) / 4) + c / 4) * 512 + (r % 32) * 16 +
         ((r / 32) % 4) * 4 + (c % 4);
}

__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async4(void *smem, const void *gmem) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

struct Groups {
  int num;
  int64_t ends[kMaxGroups];  // inclusive prefix sums of the counts
};

__device__ __forceinline__ void load_groups(const int64_t *counts, int num_groups, Groups &s) {
  if (threadIdx.x == 0) {
    int64_t acc = 0;
    for (int g = 0; g < num_groups; ++g) {
      acc += counts[g];
      s.ends[g] = acc;
    }
    s.num = num_groups;
  }
  __syncthreads();
}

__device__ __forceinline__ int group_of_row(const Groups &s, int64_t r) {
  int g = 0;
  while (g < s.num - 1 && s.ends[g] <= r) ++g;
  return g;
}

__device__ __forceinline__ float group_scale(const int *gmax_bits, int g) {
  const float G = __int_as_float(gmax_bits[g]);
  return G > 0.0f ? G : 1.0f;
}

// Sender pack: one block per token row, one thread per 16-element scale block (blockDim = H/16).
template <bool kFastMath, bool kStochastic>
__global__ void pack_kernel(const __nv_bfloat16 *__restrict__ x, uint8_t *__restrict__ out, int H,
                            int64_t row_bytes, const int64_t *__restrict__ rng_state) {
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && FP4_TYPE_SUPPORTED
  __shared__ float s_warp_max[32];
  const int64_t row = blockIdx.x;
  const int b = threadIdx.x;
  const __nv_bfloat16 *xr = x + row * H + b * 16;
  uint8_t *orow = out + row * row_bytes;
  float v[16];
  {
    const uint4 a = *reinterpret_cast<const uint4 *>(xr);
    const uint4 c = *reinterpret_cast<const uint4 *>(xr + 8);
    const __nv_bfloat162 *pa = reinterpret_cast<const __nv_bfloat162 *>(&a);
    const __nv_bfloat162 *pc = reinterpret_cast<const __nv_bfloat162 *>(&c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fa = __bfloat1622float2(pa[i]);
      const float2 fc = __bfloat1622float2(pc[i]);
      v[2 * i] = fa.x;
      v[2 * i + 1] = fa.y;
      v[8 + 2 * i] = fc.x;
      v[8 + 2 * i + 1] = fc.y;
    }
  }
  float bmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
  float m = bmax;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) s_warp_max[warp] = m;
  __syncthreads();
  if (warp == 0) {
    const int nw = (blockDim.x + 31) >> 5;
    float mm = lane < nw ? s_warp_max[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, o));
    if (lane == 0) s_warp_max[0] = mm;
  }
  __syncthreads();
  const float row_amax = s_warp_max[0];
  // Power-of-two token scale: the smallest 2^e >= amax / (6 * 448).
  const uint32_t ratio_bits = __float_as_uint(__fdiv_rn(row_amax, kNvfp4Max));
  const uint32_t exp_bits = ratio_bits & 0x7F800000u;
  uint32_t dec_bits = (ratio_bits & 0x7FFFFFu) == 0 ? exp_bits : exp_bits + 0x800000u;
  dec_bits = max(dec_bits, 0x800000u);
  const float global_decode = row_amax == 0.0f ? 0.0f : __uint_as_float(dec_bits);
  const float global_encode = row_amax == 0.0f ? 1.0f : __fdiv_rn(1.0f, global_decode);
  // Same block-scale arithmetic as TE's NVFP4 cast (core_nvfp4.cuh).
  const float bs_f = fminf(bmax * (global_encode * (1.0f / 6.0f)), 448.0f);
  const uint8_t bs = float_to_e4m3_satfinite(bs_f);
  const float rcp = reciprocal<kFastMath>(e4m3_to_float(bs) * global_decode);
  uint32_t lo = 0, hi = 0;
  if constexpr (kStochastic) {
    Philox rng = make_rng(rng_state, static_cast<uint64_t>(row) * blockDim.x + b);
    const uint4 rb = rng.generate4();
    lo = static_cast<uint32_t>(
             float4_to_e2m1x4_sr(v[0] * rcp, v[1] * rcp, v[2] * rcp, v[3] * rcp, rb.x)) |
         (static_cast<uint32_t>(
              float4_to_e2m1x4_sr(v[4] * rcp, v[5] * rcp, v[6] * rcp, v[7] * rcp, rb.y))
          << 16);
    hi = static_cast<uint32_t>(
             float4_to_e2m1x4_sr(v[8] * rcp, v[9] * rcp, v[10] * rcp, v[11] * rcp, rb.z)) |
         (static_cast<uint32_t>(
              float4_to_e2m1x4_sr(v[12] * rcp, v[13] * rcp, v[14] * rcp, v[15] * rcp, rb.w))
          << 16);
  } else {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      lo |= static_cast<uint32_t>(float2_to_e2m1x2(v[2 * p] * rcp, v[2 * p + 1] * rcp)) << (8 * p);
      hi |= static_cast<uint32_t>(float2_to_e2m1x2(v[8 + 2 * p] * rcp, v[8 + 2 * p + 1] * rcp))
            << (8 * p);
    }
  }
  *reinterpret_cast<uint2 *>(orow + b * 8) = make_uint2(lo, hi);
  orow[H / 2 + b] = bs;
  const int64_t tail = H / 2 + H / 16;
  if (b == 0) *reinterpret_cast<float *>(orow + tail) = global_decode;
  for (int64_t i = tail + 4 + b; i < row_bytes; i += blockDim.x) orow[i] = 0;
#else
  NVTE_DEVICE_ERROR("NVFP4 EP pack requires SM 10.0+.");
#endif
}

// Decode: one thread per 16-element block of a row, grid-stride, bounded by sum(counts).
__global__ void __launch_bounds__(kThreads)
    unpack_kernel(const uint8_t *__restrict__ packed, const int64_t *__restrict__ counts,
                  int num_counts, int64_t num_rows, int H, int64_t row_bytes,
                  __nv_bfloat16 *__restrict__ out) {
  constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  __shared__ int64_t s_bound;
  if (threadIdx.x == 0) {
    int64_t bound = num_rows;
    if (counts != nullptr) {
      int64_t total = 0;
      for (int g = 0; g < num_counts; ++g) total += counts[g];
      bound = min(total, num_rows);
    }
    s_bound = bound;
  }
  __syncthreads();
  const int blocks_per_row = H / 16;
  const int64_t num_items = s_bound * blocks_per_row;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < num_items;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t r = i / blocks_per_row;
    const int b = static_cast<int>(i % blocks_per_row);
    const uint8_t *row = packed + r * row_bytes;
    const uint2 codes = *reinterpret_cast<const uint2 *>(row + b * 8);
    const float token_scale = *reinterpret_cast<const float *>(row + H / 2 + H / 16);
    const float scale = e4m3_to_float(row[H / 2 + b]) * token_scale;
    const uint32_t words[2] = {codes.x, codes.y};
    __nv_bfloat162 vals[8];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t byte = (words[w] >> (8 * p)) & 0xFFu;
        const uint32_t c0 = byte & 0xFu, c1 = byte >> 4;
        const float v0 = (c0 & 8u ? -kE2M1[c0 & 7u] : kE2M1[c0 & 7u]) * scale;
        const float v1 = (c1 & 8u ? -kE2M1[c1 & 7u] : kE2M1[c1 & 7u]) * scale;
        vals[w * 4 + p] = __floats2bfloat162_rn(v0, v1);
      }
    }
    uint4 *dst = reinterpret_cast<uint4 *>(out + r * H + b * 16);
    dst[0] = *reinterpret_cast<const uint4 *>(&vals[0]);
    dst[1] = *reinterpret_cast<const uint4 *>(&vals[4]);
  }
}

// Receive pass 1: per-group max of the (non-negative) token decode scales, as float bits.
__global__ void group_max_kernel(const uint8_t *__restrict__ packed, const int64_t *counts,
                                 int num_groups, int64_t capacity, int64_t row_bytes,
                                 int64_t scale_offset, int *__restrict__ gmax_bits) {
  __shared__ Groups s;
  __shared__ int local_max[kMaxGroups];
  load_groups(counts, num_groups, s);
  for (int g = threadIdx.x; g < num_groups; g += blockDim.x) local_max[g] = 0;
  __syncthreads();
  const int64_t total = min(s.ends[num_groups - 1], capacity);
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < total;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float ts = *reinterpret_cast<const float *>(packed + r * row_bytes + scale_offset);
    atomicMax(&local_max[group_of_row(s, r)], __float_as_int(fmaxf(ts, 0.0f)));
  }
  __syncthreads();
  for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
    if (local_max[g] != 0) atomicMax(&gmax_bits[g], local_max[g]);
  }
}

constexpr int kMmaCodePitch = 144;  // code tile row pitch (bytes): conflict-free column reads
constexpr int kMmaCodeBytes = kTileM * kMmaCodePitch;
constexpr int kMmaStageBytes = 8 * 4 * (kTileK / 2) * 4;
constexpr int kMmaSmemBytes = 2 * kMmaCodeBytes + 2 * kTileM * (kTileK / 16) + 2 * kTileM * 4 +
                              8 * (kTileK / 16) * 4 * 2 * 2 * 2 + kMmaStageBytes + kMaxGroups * 4;

// 32-bit swizzled scale offset (the host checks that every offset fits).
__device__ __forceinline__ uint32_t swizzled_scale_offset32(uint32_t r, uint32_t c, uint32_t ncw) {
  return (((r >> 7) * ncw + (c >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (c & 3);
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t *>(&h); }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2 *>(&u); }

#if FP4_TYPE_SUPPORTED

// E2M1 pair in byte J of a 32-bit word -> half2 (low half = low nibble).
template <int J>
__device__ __forceinline__ __half2 e2m1x2_byte_to_half2(uint32_t w) {
  constexpr bool is_blackwell = ARCH_BLACKWELL_FAMILY;
  if constexpr (is_blackwell) {
    uint32_t out;
    if constexpr (J == 0) {
      asm("{.reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %1;\n cvt.rn.f16x2.e2m1x2 %0, b0;}"
          : "=r"(out)
          : "r"(w));
    } else if constexpr (J == 1) {
      asm("{.reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %1;\n cvt.rn.f16x2.e2m1x2 %0, b1;}"
          : "=r"(out)
          : "r"(w));
    } else if constexpr (J == 2) {
      asm("{.reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %1;\n cvt.rn.f16x2.e2m1x2 %0, b2;}"
          : "=r"(out)
          : "r"(w));
    } else {
      asm("{.reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %1;\n cvt.rn.f16x2.e2m1x2 %0, b3;}"
          : "=r"(out)
          : "r"(w));
    }
    return u2h(out);
  } else {
    return __half2(__nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>((w >> (8 * J)) & 0xFFu), __NV_E2M1));
  }
}

// Same with a runtime byte index: PRMT moves byte c to byte 0, then byte 0 is converted.
__device__ __forceinline__ __half2 e2m1x2_byte_to_half2_rt(uint32_t w, int c) {
  constexpr bool is_blackwell = ARCH_BLACKWELL_FAMILY;
  if constexpr (is_blackwell) {
    const uint32_t sel = 0x4440u | static_cast<uint32_t>(c);
    uint32_t b, out;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(b) : "r"(w), "r"(sel));
    asm("{.reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %1;\n cvt.rn.f16x2.e2m1x2 %0, b0;}"
        : "=r"(out)
        : "r"(b));
    return u2h(out);
  } else {
    return __half2(__nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>((w >> (8 * c)) & 0xFFu), __NV_E2M1));
  }
}

// Four RN E2M1 pairs -> 32 bits (bytes a, b, c, d), satfinite. On Blackwell the four byte
// results go straight into one register, without shifts and ORs.
__device__ __forceinline__ uint32_t half2x4_to_e2m1x8(uint32_t a, uint32_t b, uint32_t c,
                                                      uint32_t d) {
  constexpr bool is_blackwell = ARCH_BLACKWELL_FAMILY;
  if constexpr (is_blackwell) {
    uint32_t out;
    asm("{.reg .b8 q0, q1, q2, q3;\n"
        " cvt.rn.satfinite.e2m1x2.f16x2 q0, %1;\n"
        " cvt.rn.satfinite.e2m1x2.f16x2 q1, %2;\n"
        " cvt.rn.satfinite.e2m1x2.f16x2 q2, %3;\n"
        " cvt.rn.satfinite.e2m1x2.f16x2 q3, %4;\n"
        " mov.b32 %0, {q0, q1, q2, q3};}\n"
        : "=r"(out)
        : "r"(a), "r"(b), "r"(c), "r"(d));
    return out;
  } else {
    return static_cast<uint32_t>(half2_to_e2m1x2(u2h(a))) |
           (static_cast<uint32_t>(half2_to_e2m1x2(u2h(b))) << 8) |
           (static_cast<uint32_t>(half2_to_e2m1x2(u2h(c))) << 16) |
           (static_cast<uint32_t>(half2_to_e2m1x2(u2h(d))) << 24);
  }
}

template <int J>
__device__ __forceinline__ void decode_j(uint32_t L01, uint32_t H01, uint32_t L89, uint32_t H89,
                                         __half2 &d0, __half2 &d1, __half2 &d2, __half2 &d3) {
  d0 = e2m1x2_byte_to_half2<J>(L01);
  d1 = e2m1x2_byte_to_half2<J>(H01);
  d2 = e2m1x2_byte_to_half2<J>(L89);
  d3 = e2m1x2_byte_to_half2<J>(H89);
}

#endif  // FP4_TYPE_SUPPORTED

// Receive pass 2: rowwise copy + scale re-expression, and columnwise RHT quantization, per
// 128x256 tile. Values are handled relative to the expert scale G (x / G): the codes times the
// re-expressed block scales. The columnwise math runs in half2 (two adjacent hidden columns share
// every E2M1 byte, block scale and token scale), with the RHT's 1/4 and random signs folded into
// the per-token scale. Relative values are <= 4 * 6 * 448, well inside FP16.
//
// Columnwise work: lane = (RHT block blk of 16 tokens, lane group); a thread handles 4 adjacent
// column pairs of one block, so each token row costs one 32-bit code load and one scale load.
// Shared memory is XOR-swizzled by the row's RHT block (16-byte code chunks and scale columns),
// so these column reads have no bank conflicts. IdxT is uint32_t when every offset fits in 31
// bits (the host checks), else uint64_t. Per (column pair, RHT block) the arithmetic and the
// stochastic-rounding random bits are the same as for one thread per column pair.

// Shared-memory swizzle of tile row rr: 16-byte code chunk c is stored at chunk c ^ blk and scale
// column sc at sc ^ (2 * blk), with blk = (rr / 16) % 8 the row's RHT block.
__device__ __forceinline__ int row_blk(int rr) { return (rr >> 4) & 7; }
__device__ __forceinline__ int code_off(int rr, int byte) {
  return ((((byte >> 4) ^ row_blk(rr)) << 4) | (byte & 15));
}
__device__ __forceinline__ int hscale_col(int rr, int sc) { return sc ^ (2 * row_blk(rr)); }

template <typename IdxT>
__device__ __forceinline__ IdxT swizzled_scale_offset_t(IdxT r, IdxT c, IdxT ncw) {
  return (((r >> 7) * ncw + (c >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (c & 3);
}

template <bool kFastMath, bool kStochastic, typename IdxT>
__global__ void __launch_bounds__(kThreads, 3)
    direct_receive_kernel(const uint8_t *__restrict__ packed, const int64_t *counts, int num_groups,
                          int64_t capacity, int H, int64_t row_bytes,
                          const int *__restrict__ gmax_bits, uint32_t sign_mask,
                          const int64_t *__restrict__ rng_state, uint8_t *__restrict__ row_data,
                          uint8_t *__restrict__ row_scale, uint8_t *__restrict__ col_data,
                          uint8_t *__restrict__ col_scale, float *__restrict__ row_amax,
                          float *__restrict__ col_amax) {
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && FP4_TYPE_SUPPORTED
  __shared__ Groups s;
  // Double-buffered tile inputs, filled with cp.async one tile ahead.
  __shared__ __align__(16) uint8_t s_codes_buf[2][kTileM][kTileK / 2];
  __shared__ __align__(16) uint8_t s_bscale_buf[2][kTileM][kTileK / 16];
  __shared__ __align__(16) float s_tscale_buf[2][kTileM];
  __shared__ __align__(16) __half2 s_hscale[kTileM][kTileK / 16];  // b * ts / G * sign / 4, x2
  load_groups(counts, num_groups, s);
  size_t rng_seed = 0, rng_offset = 0;
  if constexpr (kStochastic) {
    rng_seed = static_cast<size_t>(rng_state[0]);
    rng_offset = static_cast<size_t>(rng_state[1]);
  }
  if (blockIdx.x == 0) {
    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
      const float G = group_scale(gmax_bits, g);
      row_amax[g] = kNvfp4Max * G;
      col_amax[g] = 4.0f * kNvfp4Max * G;
    }
  }

  const IdxT total = static_cast<IdxT>(min(s.ends[num_groups - 1], capacity));
  const IdxT col_tiles = static_cast<IdxT>(H / kTileK);
  const IdxT num_tiles = (total / kTileM) * col_tiles;
  const IdxT ncw_row = static_cast<IdxT>((H / 16 + 3) / 4);
  const IdxT tscale_offset = static_cast<IdxT>(H / 2 + H / 16);
  const IdxT rb = static_cast<IdxT>(row_bytes);
  const IdxT half_h = static_cast<IdxT>(H / 2);

  auto issue_loads = [&](IdxT tile, int buf) {
    const IdxT lr0 = (tile / col_tiles) * kTileM;
    const IdxT lc0 = (tile % col_tiles) * kTileK;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = threadIdx.x + i * kThreads;  // 0..1023
      const int rr = idx >> 3;                     // 8 x 16 B per row
      const int cb = (idx & 7) * 16;
      cp_async16(&s_codes_buf[buf][rr][code_off(rr, cb)],
                 packed + ((lr0 + rr) * rb + lc0 / 2 + cb));
    }
    if (threadIdx.x < kTileM) {
      const int rr = threadIdx.x;
      cp_async16(&s_bscale_buf[buf][rr][0], packed + ((lr0 + rr) * rb + half_h + lc0 / 16));
    } else {
      const int rr = threadIdx.x - kTileM;
      cp_async4(&s_tscale_buf[buf][rr], packed + ((lr0 + rr) * rb + tscale_offset));
    }
    cp_async_commit();
  };

  int buf = 0;
  if (blockIdx.x < num_tiles) issue_loads(blockIdx.x, 0);
  for (IdxT t = blockIdx.x; t < num_tiles; t += gridDim.x, buf ^= 1) {
    if (t + gridDim.x < num_tiles) {
      issue_loads(t + gridDim.x, buf ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    auto &s_codes = s_codes_buf[buf];
    auto &s_bscale = s_bscale_buf[buf];
    auto &s_tscale = s_tscale_buf[buf];
    const IdxT r0 = (t / col_tiles) * kTileM;
    const IdxT c0 = (t % col_tiles) * kTileK;
    const int g = group_of_row(s, static_cast<int64_t>(r0));
    const IdxT g_end = static_cast<IdxT>(s.ends[g]);
    const IdxT g_rows = g == 0 ? g_end : g_end - static_cast<IdxT>(s.ends[g - 1]);
    const IdxT g_off = g_end - g_rows;
    const float inv_G = 1.0f / group_scale(gmax_bits, g);  // exact: G is a power of two

    // The rowwise data is the sender's codes, unchanged.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = threadIdx.x + i * kThreads;
      const int rr = idx >> 3;
      const int cb = (idx & 7) * 16;
      *reinterpret_cast<uint4 *>(row_data + ((r0 + rr) * half_h + c0 / 2 + cb)) =
          *reinterpret_cast<const uint4 *>(&s_codes[rr][code_off(rr, cb)]);
    }

    // Re-expressed block scales: rowwise E4M3 (swizzled, one 4-byte word per item) and the FP16
    // columnwise factors.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = threadIdx.x + i * kThreads;  // 0..511: 128 rows x 4 words
      const int rr = idx & (kTileM - 1);
      const int m = idx >> 7;
      const float ratio = s_tscale[rr] * inv_G;
      const float col_factor = (((sign_mask >> (rr & 15)) & 1) ? -0.25f : 0.25f);
      uint32_t word = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float b = e4m3_to_float(s_bscale[rr][m * 4 + j]) * ratio;
        word |= static_cast<uint32_t>(float_to_e4m3_satfinite(b)) << (8 * j);
        s_hscale[rr][hscale_col(rr, m * 4 + j)] = __float2half2_rn(b * col_factor);
      }
      const IdxT off = swizzled_scale_offset_t<IdxT>(r0 + rr, c0 / 16 + m * 4, ncw_row);
      *reinterpret_cast<uint32_t *>(row_scale + off) = word;
    }
    __syncthreads();

    // Columnwise.
    {
      const int lane = threadIdx.x & 31;
      const int blk = lane & 7;
      const int cpb = (threadIdx.x >> 5) * 16 + (lane >> 3) * 4;  // first of 4 column pairs
      const int sc = cpb >> 3;
      const int rbase = blk * 16;
      uint32_t cw[16];
      __half2 hs[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int rr = rbase + i;
        cw[i] = *reinterpret_cast<const uint32_t *>(&s_codes[rr][code_off(rr, cpb)]);
        hs[i] = s_hscale[rr][hscale_col(rr, sc)];
      }
      const IdxT local = r0 - g_off;
      const IdxT ncols = g_rows / 16;
      const IdxT cblk = local / 16 + blk;
      // Column k = c0 + 2 * (cpb + c) (+1) stays inside one 8-aligned group of 32 rows for c < 4,
      // so the swizzled scale offset is base + (k % 32) * 16 and the data rows step by g_rows / 2.
      const IdxT col_stride = g_rows / 2;
      const IdxT k0 = c0 + 2 * cpb;
      uint8_t *col_ptr = col_data + (g_off * half_h + local / 2 + blk * 8) + k0 * col_stride;
      uint8_t *scl_ptr = col_scale + g_off * static_cast<IdxT>(H / 16) +
                         swizzled_scale_offset_t<IdxT>(k0, cblk, (ncols + 3) / 4);
      // Round to nearest: rolled (fewer registers). Stochastic: unrolled.
      constexpr int kCUnroll = kStochastic ? 4 : 1;
#pragma unroll kCUnroll
      for (int c = 0; c < 4; ++c) {
        const int cp = cpb + c;
        __half2 v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          __half2 dec;
          if constexpr (kCUnroll == 4) {
            if (c == 0) {
              dec = e2m1x2_byte_to_half2<0>(cw[i]);
            } else if (c == 1) {
              dec = e2m1x2_byte_to_half2<1>(cw[i]);
            } else if (c == 2) {
              dec = e2m1x2_byte_to_half2<2>(cw[i]);
            } else {
              dec = e2m1x2_byte_to_half2<3>(cw[i]);
            }
          } else {
            dec = e2m1x2_byte_to_half2_rt(cw[i], c);
          }
          v[i] = __hmul2(dec, hs[i]);
        }
        // In-place 16-point Walsh-Hadamard butterfly.
#pragma unroll
        for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            if ((i & h) == 0) {
              const __half2 a = v[i], b = v[i + h];
              v[i] = __hadd2(a, b);
              v[i + h] = __hsub2(a, b);
            }
          }
        }
        __half2 m2 = __habs2(v[0]);
#pragma unroll
        for (int i = 1; i < 16; ++i) m2 = __hmax2(m2, __habs2(v[i]));
        const float2 bmax = __half22float2(m2);
        // Relative to G: block scale = bmax_rel / 24, value = y_rel / (4 * block scale).
        const uint8_t sbx = float_to_e4m3_satfinite(fminf(bmax.x * (1.0f / 24.0f), 448.0f));
        const uint8_t sby = float_to_e4m3_satfinite(fminf(bmax.y * (1.0f / 24.0f), 448.0f));
        const __half2 rx = __float2half2_rn(reciprocal<kFastMath>(4.0f * e4m3_to_float(sbx)));
        const __half2 ry = __float2half2_rn(reciprocal<kFastMath>(4.0f * e4m3_to_float(sby)));
        uint32_t ox[2], oy[2];
        if constexpr (kStochastic) {
          // Random bits: the Philox subsequence of (tile, column pair, block half) and offsets
          // 2 * (block % 4) + w, 4 words per 8 tokens of both columns.
          const __half2 r2 = __halves2half2(__low2half(rx), __low2half(ry));
          const uint64_t tid0 = static_cast<uint64_t>((blk >> 2) * 128 + cp);
          Philox rng;
          rng.init(rng_seed, static_cast<uint64_t>(t) * kThreads + tid0,
                   rng_offset + 2 * (blk & 3));
#pragma unroll
          for (int w = 0; w < 2; ++w) {
            const uint4 rbits = rng.generate4();
            float fx[8], fy[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float2 f = __half22float2(__hmul2(v[w * 8 + j], r2));
              fx[j] = f.x;
              fy[j] = f.y;
            }
            ox[w] =
                static_cast<uint32_t>(float4_to_e2m1x4_sr(fx[0], fx[1], fx[2], fx[3], rbits.x)) |
                (static_cast<uint32_t>(float4_to_e2m1x4_sr(fx[4], fx[5], fx[6], fx[7], rbits.y))
                 << 16);
            oy[w] =
                static_cast<uint32_t>(float4_to_e2m1x4_sr(fy[0], fy[1], fy[2], fy[3], rbits.z)) |
                (static_cast<uint32_t>(float4_to_e2m1x4_sr(fy[4], fy[5], fy[6], fy[7], rbits.w))
                 << 16);
          }
        } else {
#pragma unroll
          for (int w = 0; w < 2; ++w) {
            uint32_t wx = 0, wy = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const int i = w * 8 + p * 2;
              // Regroup (col c, col c+1) pairs into (token i, token i+1) pairs per column.
              const __half2 qx = __hmul2(__lows2half2(v[i], v[i + 1]), rx);
              const __half2 qy = __hmul2(__highs2half2(v[i], v[i + 1]), ry);
              wx |= static_cast<uint32_t>(half2_to_e2m1x2(qx)) << (8 * p);
              wy |= static_cast<uint32_t>(half2_to_e2m1x2(qy)) << (8 * p);
            }
            ox[w] = wx;
            oy[w] = wy;
          }
        }
        *reinterpret_cast<uint2 *>(col_ptr + (2 * c) * col_stride) = make_uint2(ox[0], ox[1]);
        *reinterpret_cast<uint2 *>(col_ptr + (2 * c + 1) * col_stride) = make_uint2(oy[0], oy[1]);
        scl_ptr[(2 * c) * 16] = sbx;
        scl_ptr[(2 * c + 1) * 16] = sby;
      }
    }
    __syncthreads();
  }
#else
  NVTE_DEVICE_ERROR("NVFP4 EP direct receive requires SM 10.0+.");
#endif
}

// Receive pass 2 with the columnwise RHT on tensor cores (round-to-nearest only). The rowwise
// output, the amaxes and the scale arithmetic are the same as in direct_receive_kernel. Only the
// 16-point RHT runs as mma.sync m16n8k16 with FP16 inputs and FP16 accumulation:
//   D (16 hidden columns x 16 RHT outputs) = X^T (16 columns x 16 tokens) * B (16 x 16),
// with B the +-1 Sylvester Hadamard (constant per lane) and the per-token factor (block scale *
// token scale / G * sign / 4) applied to X in FP16, as above. Only the FP16 summation order
// differs from the butterfly, so a few codes can differ by one step; the error against the exact
// RHT stays the same.
//
// Warp w owns RHT block w (16 tokens) of the 128x256 tile. Unit u (4 per tile) is 4 MMA M tiles.
// Lane (gq, q) holds the 8 columns 128 (u >> 1) + 16 gq + 8 (u & 1) + [0, 8) of tokens 2q, 2q + 1,
// 2q + 8 and 2q + 9 (one 64-bit shared-memory load serves units 2p and 2p + 1). A nibble
// interleave of two token words gives the (token 2q, token 2q + 1) FP16 pairs of the A fragment
// straight from the E2M1 decode. The B columns are permuted so that lane q holds RHT outputs
// 4q..4q+3 of its two columns. Per-column amax: quad reduce-scatter; one lane per column pair
// computes the E4M3 scale and the reciprocal, then a quad gather. The codes are staged in shared
// memory and written as 16-byte chunks after the next tile's first barrier (2 barriers per tile).
// D (2 x half2) = A (16x16 FP16) * B (16x8 FP16), FP16 accumulation from zero.
__device__ __forceinline__ void mma_rht(uint32_t &d0, uint32_t &d1, uint32_t a0, uint32_t a1,
                                        uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
      "{%8,%8};\n"
      : "=r"(d0), "=r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0u));
}

// Stage word (warp w, lane q, tile-local column pair cp): low 16 bits = even column, high = odd.
__device__ __forceinline__ int stage_word(int w, int q, int cp) {
  const int f = (q & 1) | ((q >> 1) << 2);
  return w * 512 + q * 128 + 4 * ((cp >> 2) ^ f ^ (2 * (w >> 1))) + (cp & 3);
}

template <bool kFastMath>
__global__ void __launch_bounds__(kThreads, 3)
    direct_receive_mma_kernel(const uint8_t *__restrict__ packed, const int64_t *counts,
                              int num_groups, int64_t capacity, int H, int64_t row_bytes,
                              const int *__restrict__ gmax_bits, uint32_t sign_mask,
                              uint8_t *__restrict__ row_data, uint8_t *__restrict__ row_scale,
                              uint8_t *__restrict__ col_data, uint8_t *__restrict__ col_scale,
                              float *__restrict__ row_amax, float *__restrict__ col_amax) {
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && FP4_TYPE_SUPPORTED
  __shared__ Groups s;
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t *s_codes_base = dsm;                                // [2][128 * kMmaCodePitch]
  uint8_t *s_bscale_base = s_codes_base + 2 * kMmaCodeBytes;  // [2][128][16]
  float *s_tscale_base = reinterpret_cast<float *>(s_bscale_base + 2 * kTileM * (kTileK / 16));
  // Per-token column factor (FP16), [RHT block][scale col][q][h][parity] = token 2q + 8h + parity.
  __half *s_hs = reinterpret_cast<__half *>(s_tscale_base + 2 * kTileM);
  uint32_t *s_stage = reinterpret_cast<uint32_t *>(s_hs + 8 * (kTileK / 16) * 4 * 2 * 2);
  float *s_invG = reinterpret_cast<float *>(s_stage + kMmaStageBytes / 4);
  load_groups(counts, num_groups, s);
  for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
    s_invG[g] = 1.0f / group_scale(gmax_bits, g);  // exact: G is a power of two
  }
  if (blockIdx.x == 0) {
    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
      const float G = group_scale(gmax_bits, g);
      row_amax[g] = kNvfp4Max * G;
      col_amax[g] = 4.0f * kNvfp4Max * G;
    }
  }
  __syncthreads();

  using idx_t = uint32_t;  // every row index and byte offset fits in 32 bits (host check)
  const idx_t total = static_cast<idx_t>(min(s.ends[num_groups - 1], capacity));
  const idx_t col_tiles = static_cast<idx_t>(H / kTileK);
  const idx_t num_tiles = (total / kTileM) * col_tiles;
  const idx_t ncw_row = static_cast<idx_t>((H / 16 + 3) / 4);
  const idx_t tscale_offset = static_cast<idx_t>(H / 2 + H / 16);
  const idx_t rb = static_cast<idx_t>(row_bytes);
  const idx_t half_h = static_cast<idx_t>(H / 2);

  const int lane = threadIdx.x & 31;
  const int wblk = threadIdx.x >> 5;  // RHT block (16 tokens) of this warp
  const int gq = lane >> 2;           // MMA group: A rows gq (even column), gq + 8 (odd column)
  const int q = lane & 3;             // MMA thread in the group
  // B fragments: B[k][n] = H16[pi_t(n)][k], pi_t(n) = n + (n & ~1) + 2t;
  // b_r holds k = 2q + 8r (+1).
  uint32_t bfrag[2][2];
#pragma unroll
  for (int t2 = 0; t2 < 2; ++t2) {
    const int out = gq + (gq & ~1) + 2 * t2;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int k0 = 2 * q + 8 * r;
      const uint32_t lo = (__popc(out & k0) & 1) ? 0xBC00u : 0x3C00u;
      const uint32_t hi = (__popc(out & (k0 + 1)) & 1) ? 0xBC00u : 0x3C00u;
      bfrag[t2][r] = lo | (hi << 16);
    }
  }
  const int bq = q & 1, cq = q >> 1;
  const int jown = 2 * bq + cq;  // M tile whose scale this lane computes
  const int quad0 = lane & ~3;
  // Code words: rows wblk * 16 + 2q + {0, 1, 8, 9}, bytes 64p + 8gq (+4 for the odd unit).
  const int x_off = (wblk * 16 + 2 * q) * kMmaCodePitch + 8 * gq;
  // Scale byte offset in a 32-row group: k = c0 + 2cp, 2cp = 128 (u >> 1) + y + 8 (u & 1).
  const int ysc = 16 * gq + 2 * jown;
  const int st0 = stage_word(wblk, q, 8 * gq), st1 = stage_word(wblk, q, 8 * gq + 4);
  // Write-back task: column pairs 2cpp, 2cpp + 1 (columns 4cpp..4cpp+3), 16-byte chunk ch (RHT
  // blocks 2ch and 2ch + 1, that is warps 2ch and 2ch + 1).
  const int rb_cpp = threadIdx.x >> 2, rb_ch = threadIdx.x & 3;
  int rb_word[4];
#pragma unroll
  for (int qq = 0; qq < 4; ++qq) rb_word[qq] = stage_word(2 * rb_ch, qq, 2 * rb_cpp);

  // Tile t -> (row tile, column tile) without a divide per tile.
  const idx_t step_r = gridDim.x / col_tiles, step_c = gridDim.x % col_tiles;
  idx_t cur_r = blockIdx.x / col_tiles, cur_c = blockIdx.x % col_tiles;
  idx_t nxt_r = cur_r + step_r, nxt_c = cur_c + step_c;
  if (nxt_c >= col_tiles) {
    nxt_c -= col_tiles;
    ++nxt_r;
  }
  int gcur = 0;  // group of the current row tile (row tiles only increase)

  auto issue_loads = [&](idx_t rt, idx_t ct, int buf) {
    const idx_t lr0 = rt * kTileM;
    const idx_t lc0 = ct * kTileK;
    uint8_t *sc = s_codes_base + buf * kMmaCodeBytes;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = threadIdx.x + i * kThreads;  // 0..1023
      const int rr = idx >> 3;                     // 8 x 16 B per row
      const int cb = (idx & 7) * 16;
      cp_async16(sc + rr * kMmaCodePitch + cb, packed + ((lr0 + rr) * rb + lc0 / 2 + cb));
    }
    if (threadIdx.x < kTileM) {
      const int rr = threadIdx.x;
      cp_async16(s_bscale_base + (buf * kTileM + rr) * (kTileK / 16),
                 packed + ((lr0 + rr) * rb + half_h + lc0 / 16));
    } else {
      const int rr = threadIdx.x - kTileM;
      cp_async4(s_tscale_base + buf * kTileM + rr, packed + ((lr0 + rr) * rb + tscale_offset));
    }
    cp_async_commit();
  };

  // The previous tile's columnwise codes, written after the next barrier.
  bool have_prev = false;
  uint8_t *prev_col = nullptr;
  idx_t prev_stride = 0;
  auto write_back = [&]() {
    uint32_t w[2][4][2];  // [region h][q][column pair 0/1]
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int qq = 0; qq < 4; ++qq) {
        const uint2 v = *reinterpret_cast<const uint2 *>(s_stage + rb_word[qq] + h * 512);
        w[h][qq][0] = v.x;
        w[h][qq][1] = v.y;
      }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {  // column 4cpp + c: pair c >> 1, half c & 1
      const int pr = c >> 1;
      const uint32_t sel = (c & 1) ? 0x7632u : 0x5410u;
      uint4 o;
      o.x = __byte_perm(w[0][0][pr], w[0][1][pr], sel);
      o.y = __byte_perm(w[0][2][pr], w[0][3][pr], sel);
      o.z = __byte_perm(w[1][0][pr], w[1][1][pr], sel);
      o.w = __byte_perm(w[1][2][pr], w[1][3][pr], sel);
      *reinterpret_cast<uint4 *>(prev_col + c * prev_stride) = o;
    }
  };

  int buf = 0;
  if (blockIdx.x < num_tiles) issue_loads(cur_r, cur_c, 0);
  for (idx_t t = blockIdx.x; t < num_tiles; t += gridDim.x, buf ^= 1) {
    // Only tile t is in flight. After the barrier every thread is done with tile t - gridDim.x
    // (buffer buf ^ 1), so tile t + gridDim.x can load there.
    cp_async_wait<0>();
    __syncthreads();
    if (t + gridDim.x < num_tiles) issue_loads(nxt_r, nxt_c, buf ^ 1);
    if (have_prev) write_back();
    const uint8_t *s_codes = s_codes_base + buf * kMmaCodeBytes;
    const uint8_t *s_bscale = s_bscale_base + buf * kTileM * (kTileK / 16);
    const float *s_tscale = s_tscale_base + buf * kTileM;
    const idx_t r0 = cur_r * kTileM;
    const idx_t c0 = cur_c * kTileK;
    while (gcur < s.num - 1 && s.ends[gcur] <= static_cast<int64_t>(r0)) ++gcur;
    const int g = gcur;
    const idx_t g_end = static_cast<idx_t>(s.ends[g]);
    const idx_t g_rows = g == 0 ? g_end : g_end - static_cast<idx_t>(s.ends[g - 1]);
    const idx_t g_off = g_end - g_rows;
    const float inv_G = s_invG[g];

    // The rowwise data is the sender's codes, unchanged.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = threadIdx.x + i * kThreads;
      const int rr = idx >> 3;
      const int cb = (idx & 7) * 16;
      *reinterpret_cast<uint4 *>(row_data + ((r0 + rr) * half_h + c0 / 2 + cb)) =
          *reinterpret_cast<const uint4 *>(s_codes + rr * kMmaCodePitch + cb);
    }
    // Re-expressed block scales: rowwise E4M3 (swizzled) and the FP16 columnwise factors.
    // Thread = (row pair p, 4 scale columns m).
    {
      const int p = threadIdx.x & 63;
      const int m = threadIdx.x >> 6;
      const int rr0 = 2 * p;
      const int ti = rr0 & 15;
      __half2 *hsp = reinterpret_cast<__half2 *>(s_hs) +
                     ((rr0 >> 4) * 16 * 4 + ((ti & 7) >> 1)) * 2 + (ti >> 3);
      uint32_t word[2] = {0, 0};
      __half hv[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int rr = rr0 + e;
        const float ratio = s_tscale[rr] * inv_G;
        const float col_factor = (((sign_mask >> (rr & 15)) & 1) ? -0.25f : 0.25f);
        const uint32_t bs4 =
            *reinterpret_cast<const uint32_t *>(s_bscale + rr * (kTileK / 16) + m * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float b = e4m3_to_float(static_cast<uint8_t>(bs4 >> (8 * j))) * ratio;
          word[e] |= static_cast<uint32_t>(float_to_e4m3_satfinite(b)) << (8 * j);
          hv[e][j] = __float2half_rn(b * col_factor);
        }
        const idx_t off = swizzled_scale_offset32(r0 + rr, c0 / 16 + m * 4, ncw_row);
        *reinterpret_cast<uint32_t *>(row_scale + off) = word[e];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) hsp[(m * 4 + j) * 8] = __halves2half2(hv[0][j], hv[1][j]);
    }
    __syncthreads();

    const idx_t local = r0 - g_off;
    {
      const idx_t ncols = g_rows / 16;
      const idx_t cblk = local / 16 + static_cast<idx_t>(wblk);
      const idx_t ncw_col = (ncols + 3) / 4;
      // swizzled_scale_offset32(c0 + 2cp, cblk, ncw) = base + (u >> 1) * ncw * 512 + (u & 1) * 128
      uint8_t *scl_ptr = col_scale + g_off * (H / 16) +
                         (((((c0 >> 7) * ncw_col) + (cblk >> 2)) << 9) + ((ysc & 31) << 4) +
                          (((ysc >> 5) & 3) << 2) + (cblk & 3));
      const idx_t scl_step = ncw_col << 9;
      // Unrolled by 2 only: a full unroll needs more registers than 3 CTAs per SM allow.
#pragma unroll 2
      for (int up = 0; up < 2; ++up) {
        uint2 Xw[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          Xw[r] = *reinterpret_cast<const uint2 *>(
              s_codes + x_off + ((r & 1) + 8 * (r >> 1)) * kMmaCodePitch + 64 * up);
        }
        const uint2 hsw = *reinterpret_cast<const uint2 *>(reinterpret_cast<const __half2 *>(s_hs) +
                                                           ((wblk * 16 + 8 * up + gq) * 4 + q) * 2);
        const __half2 hsA = u2h(hsw.x), hsB = u2h(hsw.y);
#pragma unroll
        for (int hu = 0; hu < 2; ++hu) {
          const uint32_t x0 = hu ? Xw[0].y : Xw[0].x, x1 = hu ? Xw[1].y : Xw[1].x;
          const uint32_t x8 = hu ? Xw[2].y : Xw[2].x, x9 = hu ? Xw[3].y : Xw[3].x;
          // Nibble interleave: byte j of L01 = (token 2q, token 2q + 1) of the even column 2j.
          const uint32_t L01 = (x0 & 0x0F0F0F0Fu) | ((x1 << 4) & 0xF0F0F0F0u);
          const uint32_t H01 = ((x0 >> 4) & 0x0F0F0F0Fu) | (x1 & 0xF0F0F0F0u);
          const uint32_t L89 = (x8 & 0x0F0F0F0Fu) | ((x9 << 4) & 0xF0F0F0F0u);
          const uint32_t H89 = ((x8 >> 4) & 0x0F0F0F0Fu) | (x9 & 0xF0F0F0F0u);
          uint32_t D[4][4];  // [M tile j][t * 2 + r]: r = 0 even column, 1 odd column
          uint32_t mpair[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            __half2 d0, d1, d2, d3;
            if (j == 0) {
              decode_j<0>(L01, H01, L89, H89, d0, d1, d2, d3);
            } else if (j == 1) {
              decode_j<1>(L01, H01, L89, H89, d0, d1, d2, d3);
            } else if (j == 2) {
              decode_j<2>(L01, H01, L89, H89, d0, d1, d2, d3);
            } else {
              decode_j<3>(L01, H01, L89, H89, d0, d1, d2, d3);
            }
            const uint32_t a0 = h2u(__hmul2(d0, hsA)), a1 = h2u(__hmul2(d1, hsA));
            const uint32_t a2 = h2u(__hmul2(d2, hsB)), a3 = h2u(__hmul2(d3, hsB));
            mma_rht(D[j][0], D[j][1], a0, a1, a2, a3, bfrag[0][0], bfrag[0][1]);
            mma_rht(D[j][2], D[j][3], a0, a1, a2, a3, bfrag[1][0], bfrag[1][1]);
            const __half2 mA = __hmax2(__habs2(u2h(D[j][0])), __habs2(u2h(D[j][2])));
            const __half2 mB = __hmax2(__habs2(u2h(D[j][1])), __habs2(u2h(D[j][3])));
            mpair[j] = h2u(__hmax2(__lows2half2(mA, mB), __highs2half2(mA, mB)));
          }
          // Quad reduce-scatter: lane q ends with the (even, odd) column maxima of M tile jown.
          const uint32_t s0 = bq ? mpair[0] : mpair[2], s1 = bq ? mpair[1] : mpair[3];
          const uint32_t k0 = bq ? mpair[2] : mpair[0], k1 = bq ? mpair[3] : mpair[1];
          const __half2 m0 = __hmax2(u2h(k0), u2h(__shfl_xor_sync(0xffffffffu, s0, 1)));
          const __half2 m1 = __hmax2(u2h(k1), u2h(__shfl_xor_sync(0xffffffffu, s1, 1)));
          const uint32_t s2 = cq ? h2u(m0) : h2u(m1);
          const __half2 mm = __hmax2(cq ? m1 : m0, u2h(__shfl_xor_sync(0xffffffffu, s2, 2)));
          // Same scale arithmetic as direct_receive_kernel.
          const float2 bmax = __half22float2(mm);
          const uint8_t sbx = float_to_e4m3_satfinite(fminf(bmax.x * (1.0f / 24.0f), 448.0f));
          const uint8_t sby = float_to_e4m3_satfinite(fminf(bmax.y * (1.0f / 24.0f), 448.0f));
          const __half2 rx = __float2half2_rn(reciprocal<kFastMath>(4.0f * e4m3_to_float(sbx)));
          const __half2 ry = __float2half2_rn(reciprocal<kFastMath>(4.0f * e4m3_to_float(sby)));
          const uint32_t r2 = h2u(__halves2half2(__low2half(rx), __low2half(ry)));
          {
            uint8_t *sp = scl_ptr + up * scl_step + hu * 128;
            sp[0] = sbx;   // column k
            sp[16] = sby;  // column k + 1
          }
          uint32_t R[4];
          R[0] = __shfl_sync(0xffffffffu, r2, quad0 | 0);
          R[1] = __shfl_sync(0xffffffffu, r2, quad0 | 2);
          R[2] = __shfl_sync(0xffffffffu, r2, quad0 | 1);
          R[3] = __shfl_sync(0xffffffffu, r2, quad0 | 3);
          uint32_t sw[4];  // per M tile j: (even column 16 bits, odd column 16 bits)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const __half2 rA = __low2half2(u2h(R[j])), rB = __high2half2(u2h(R[j]));
            sw[j] =
                half2x4_to_e2m1x8(h2u(__hmul2(u2h(D[j][0]), rA)), h2u(__hmul2(u2h(D[j][2]), rA)),
                                  h2u(__hmul2(u2h(D[j][1]), rB)), h2u(__hmul2(u2h(D[j][3]), rB)));
          }
          *reinterpret_cast<uint4 *>(s_stage + (hu ? st1 : st0) + 64 * up) =
              make_uint4(sw[0], sw[1], sw[2], sw[3]);
        }
      }
    }
    // The write-back of this tile happens after the next barrier (or after the loop).
    have_prev = true;
    prev_stride = g_rows / 2;
    prev_col =
        col_data + (g_off * half_h + local / 2) + (c0 + 4 * rb_cpp) * prev_stride + rb_ch * 16;
    cur_r = nxt_r;
    cur_c = nxt_c;
    nxt_r += step_r;
    nxt_c += step_c;
    if (nxt_c >= col_tiles) {
      nxt_c -= col_tiles;
      ++nxt_r;
    }
  }
  if (have_prev) {
    __syncthreads();
    write_back();
  }
#else
  NVTE_DEVICE_ERROR("NVFP4 EP direct receive requires SM 10.0+.");
#endif
}

const int64_t *optional_rng_state(const Tensor *rng_state) {
  if (rng_state == nullptr || rng_state->data.dptr == nullptr) return nullptr;
  NVTE_CHECK(rng_state->dtype() == DType::kInt64 && rng_state->numel() == 2,
             "rng_state must be int64 [2] (seed, offset).");
  const int arch = cuda::sm_arch();
  NVTE_CHECK(arch == 100 || arch == 103 || arch == 107,
             "Stochastic rounding to E2M1 requires SM 10.0, 10.3 or 10.7 (got SM ", arch, ").");
  return reinterpret_cast<const int64_t *>(rng_state->data.dptr);
}

void check_blackwell() {
  NVTE_CHECK(cuda::sm_arch() >= 100, "NVFP4 EP token rows require SM 10.0+.");
}

}  // namespace

void pack(const Tensor &input, Tensor &packed, const Tensor *rng_state, bool use_fast_math,
          cudaStream_t stream) {
  check_blackwell();
  NVTE_CHECK(input.dtype() == DType::kBFloat16, "NVFP4 EP pack input must be BF16.");
  NVTE_CHECK(packed.dtype() == DType::kByte, "NVFP4 EP packed rows must be kByte.");
  NVTE_CHECK(input.dim() == 2 && packed.dim() == 2, "NVFP4 EP pack expects 2D tensors.");
  const size_t T = input.flat_first_dim();
  const size_t H = input.flat_last_dim();
  NVTE_CHECK(H % 512 == 0 && H <= 16384, "NVFP4 EP pack requires hidden % 512 == 0 and ",
             "hidden <= 16384 (got ", H, ").");
  const size_t row_bytes = packed.flat_last_dim();
  NVTE_CHECK(packed.flat_first_dim() == T && row_bytes % 16 == 0 && row_bytes >= min_row_bytes(H),
             "NVFP4 EP packed rows must be [", T, ", >= ", min_row_bytes(H),
             " (multiple of 16)], got ", packed.shape(), ".");
  const int64_t *rng = optional_rng_state(rng_state);
  if (T == 0) return;
  const auto *x = reinterpret_cast<const __nv_bfloat16 *>(input.data.dptr);
  auto *out = reinterpret_cast<uint8_t *>(packed.data.dptr);
  auto launch = [&](auto kernel) {
    kernel<<<static_cast<unsigned>(T), static_cast<unsigned>(H / 16), 0, stream>>>(
        x, out, static_cast<int>(H), static_cast<int64_t>(row_bytes), rng);
  };
  if (use_fast_math) {
    rng != nullptr ? launch(pack_kernel<true, true>) : launch(pack_kernel<true, false>);
  } else {
    rng != nullptr ? launch(pack_kernel<false, true>) : launch(pack_kernel<false, false>);
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void unpack(const Tensor &packed, const Tensor *counts, Tensor &output, cudaStream_t stream) {
  NVTE_CHECK(packed.dtype() == DType::kByte, "NVFP4 EP packed rows must be kByte.");
  NVTE_CHECK(output.dtype() == DType::kBFloat16, "NVFP4 EP unpack output must be BF16.");
  const size_t R = packed.flat_first_dim();
  const size_t H = output.flat_last_dim();
  const size_t row_bytes = packed.flat_last_dim();
  NVTE_CHECK(H % 64 == 0, "NVFP4 EP unpack requires hidden % 64 == 0 (got ", H, ").");
  NVTE_CHECK(output.flat_first_dim() == R, "NVFP4 EP unpack output must have ", R, " rows.");
  NVTE_CHECK(row_bytes % 16 == 0 && row_bytes >= min_row_bytes(H),
             "NVFP4 EP packed rows are too short for hidden ", H, ".");
  const int64_t *counts_ptr = nullptr;
  int num_counts = 0;
  if (counts != nullptr && counts->data.dptr != nullptr) {
    NVTE_CHECK(counts->dtype() == DType::kInt64, "counts must be int64.");
    counts_ptr = reinterpret_cast<const int64_t *>(counts->data.dptr);
    num_counts = static_cast<int>(counts->numel());
  }
  if (R == 0) return;
  const size_t items = R * (H / 16);
  const size_t max_grid = 4 * static_cast<size_t>(cuda::sm_count());
  const int grid =
      static_cast<int>(std::min(DIVUP(items, static_cast<size_t>(kThreads)), max_grid));
  unpack_kernel<<<grid, kThreads, 0, stream>>>(reinterpret_cast<const uint8_t *>(packed.data.dptr),
                                               counts_ptr, num_counts, static_cast<int64_t>(R),
                                               static_cast<int>(H), static_cast<int64_t>(row_bytes),
                                               reinterpret_cast<__nv_bfloat16 *>(output.data.dptr));
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void direct_receive(const Tensor &packed, const Tensor &counts, Tensor &workspace,
                    uint32_t sign_mask, Tensor &row_data, Tensor &row_scale, Tensor &col_data,
                    Tensor &col_scale, Tensor &row_amax, Tensor &col_amax, const Tensor *rng_state,
                    size_t hidden, bool use_fast_math, cudaStream_t stream) {
  check_blackwell();
  NVTE_CHECK(packed.dtype() == DType::kByte && packed.dim() == 2,
             "NVFP4 EP packed rows must be 2D kByte.");
  NVTE_CHECK(counts.dtype() == DType::kInt64, "counts must be int64.");
  const int num_groups = static_cast<int>(counts.numel());
  NVTE_CHECK(num_groups >= 1 && num_groups <= kMaxGroups, "NVFP4 EP direct receive supports 1..",
             kMaxGroups, " groups (got ", num_groups, ").");
  NVTE_CHECK(workspace.dtype() == DType::kInt32 && workspace.numel() >= num_groups,
             "workspace must be int32 with at least ", num_groups, " elements.");
  NVTE_CHECK(hidden % kTileK == 0, "NVFP4 EP direct receive requires hidden % ", kTileK,
             " == 0 (got ", hidden, ").");
  const size_t capacity = packed.flat_first_dim();
  NVTE_CHECK(capacity % kTileM == 0, "NVFP4 EP direct receive requires the row capacity to be a ",
             "multiple of ", kTileM, " (got ", capacity, ").");
  const size_t row_bytes = packed.flat_last_dim();
  NVTE_CHECK(row_bytes % 16 == 0 && row_bytes >= min_row_bytes(hidden),
             "NVFP4 EP packed rows are too short for hidden ", hidden, ".");
  const size_t data_bytes = capacity * hidden / 2, scale_bytes = capacity * hidden / 16;
  for (const Tensor *t : {&row_data, &col_data}) {
    NVTE_CHECK(t->dtype() == DType::kByte && t->numel() >= data_bytes,
               "NVFP4 EP direct receive data outputs must be kByte with ", data_bytes, " bytes.");
  }
  for (const Tensor *t : {&row_scale, &col_scale}) {
    NVTE_CHECK(t->dtype() == DType::kByte && t->numel() >= scale_bytes,
               "NVFP4 EP direct receive scale outputs must be kByte with ", scale_bytes, " bytes.");
  }
  for (const Tensor *t : {&row_amax, &col_amax}) {
    NVTE_CHECK(t->dtype() == DType::kFloat32 && t->numel() >= num_groups,
               "NVFP4 EP direct receive amax outputs must be float32 [", num_groups, "].");
  }
  const int64_t *rng = optional_rng_state(rng_state);

  const auto *packed_ptr = reinterpret_cast<const uint8_t *>(packed.data.dptr);
  const auto *counts_ptr = reinterpret_cast<const int64_t *>(counts.data.dptr);
  auto *gmax = reinterpret_cast<int *>(workspace.data.dptr);
  NVTE_CHECK_CUDA(cudaMemsetAsync(gmax, 0, num_groups * sizeof(int), stream));
  const int num_sms = cuda::sm_count();
  group_max_kernel<<<2 * num_sms, kThreads, 0, stream>>>(
      packed_ptr, counts_ptr, num_groups, static_cast<int64_t>(capacity),
      static_cast<int64_t>(row_bytes), static_cast<int64_t>(hidden / 2 + hidden / 16), gmax);
  NVTE_CHECK_CUDA(cudaGetLastError());
  auto launch = [&](auto kernel) {
    int per_sm = 1;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, 0));
    const int grid = std::max(1, per_sm) * num_sms;
    kernel<<<grid, kThreads, 0, stream>>>(packed_ptr, counts_ptr, num_groups,
                                          static_cast<int64_t>(capacity), static_cast<int>(hidden),
                                          static_cast<int64_t>(row_bytes), gmax, sign_mask, rng,
                                          reinterpret_cast<uint8_t *>(row_data.data.dptr),
                                          reinterpret_cast<uint8_t *>(row_scale.data.dptr),
                                          reinterpret_cast<uint8_t *>(col_data.data.dptr),
                                          reinterpret_cast<uint8_t *>(col_scale.data.dptr),
                                          reinterpret_cast<float *>(row_amax.data.dptr),
                                          reinterpret_cast<float *>(col_amax.data.dptr));
  };
  // Round to nearest: columnwise RHT on tensor cores. Stochastic rounding: CUDA cores. Both use
  // 32-bit offsets when every offset fits; larger buffers use the CUDA-core kernel with 64-bit
  // offsets.
  constexpr size_t kMax32 = size_t{1} << 31;
  const bool fits32 = capacity * row_bytes < kMax32 && data_bytes < kMax32;
  const bool use_mma = rng == nullptr && fits32;
  auto launch_mma = [&](auto kernel) {
    NVTE_CHECK_CUDA(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMmaSmemBytes));
    int per_sm = 1;
    NVTE_CHECK_CUDA(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, kMmaSmemBytes));
    const int grid = std::max(1, per_sm) * num_sms;
    kernel<<<grid, kThreads, kMmaSmemBytes, stream>>>(
        packed_ptr, counts_ptr, num_groups, static_cast<int64_t>(capacity),
        static_cast<int>(hidden), static_cast<int64_t>(row_bytes), gmax, sign_mask,
        reinterpret_cast<uint8_t *>(row_data.data.dptr),
        reinterpret_cast<uint8_t *>(row_scale.data.dptr),
        reinterpret_cast<uint8_t *>(col_data.data.dptr),
        reinterpret_cast<uint8_t *>(col_scale.data.dptr),
        reinterpret_cast<float *>(row_amax.data.dptr),
        reinterpret_cast<float *>(col_amax.data.dptr));
  };
  if (use_mma) {
    use_fast_math ? launch_mma(direct_receive_mma_kernel<true>)
                  : launch_mma(direct_receive_mma_kernel<false>);
  } else if (fits32) {
    if (use_fast_math) {
      rng != nullptr ? launch(direct_receive_kernel<true, true, uint32_t>)
                     : launch(direct_receive_kernel<true, false, uint32_t>);
    } else {
      rng != nullptr ? launch(direct_receive_kernel<false, true, uint32_t>)
                     : launch(direct_receive_kernel<false, false, uint32_t>);
    }
  } else if (use_fast_math) {
    rng != nullptr ? launch(direct_receive_kernel<true, true, uint64_t>)
                   : launch(direct_receive_kernel<true, false, uint64_t>);
  } else {
    rng != nullptr ? launch(direct_receive_kernel<false, true, uint64_t>)
                   : launch(direct_receive_kernel<false, false, uint64_t>);
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace ep_nvfp4
}  // namespace transformer_engine

void nvte_ep_nvfp4_pack(const NVTETensor input, NVTETensor packed, const NVTETensor rng_state,
                        int use_fast_math, cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_nvfp4_pack);
  using namespace transformer_engine;
  ep_nvfp4::pack(*convertNVTETensorCheck(input), *convertNVTETensorCheck(packed),
                 convertNVTETensor(rng_state), use_fast_math != 0, stream);
}

void nvte_ep_nvfp4_unpack(const NVTETensor packed, const NVTETensor counts, NVTETensor output,
                          cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_nvfp4_unpack);
  using namespace transformer_engine;
  ep_nvfp4::unpack(*convertNVTETensorCheck(packed), convertNVTETensor(counts),
                   *convertNVTETensorCheck(output), stream);
}

void nvte_ep_nvfp4_direct_receive(const NVTETensor packed, const NVTETensor counts,
                                  NVTETensor workspace, uint32_t sign_mask, NVTETensor row_data,
                                  NVTETensor row_scale, NVTETensor col_data, NVTETensor col_scale,
                                  NVTETensor row_amax, NVTETensor col_amax,
                                  const NVTETensor rng_state, size_t hidden, int use_fast_math,
                                  cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_nvfp4_direct_receive);
  using namespace transformer_engine;
  ep_nvfp4::direct_receive(*convertNVTETensorCheck(packed), *convertNVTETensorCheck(counts),
                           *convertNVTETensorCheck(workspace), sign_mask,
                           *convertNVTETensorCheck(row_data), *convertNVTETensorCheck(row_scale),
                           *convertNVTETensorCheck(col_data), *convertNVTETensorCheck(col_scale),
                           *convertNVTETensorCheck(row_amax), *convertNVTETensorCheck(col_amax),
                           convertNVTETensor(rng_state), hidden, use_fast_math != 0, stream);
}
