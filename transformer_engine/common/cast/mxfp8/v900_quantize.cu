// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <type_traits>

#include "../../common.h"
#include "../../rtc/mega_moe.h"
#include "../../util/cuda_runtime.h"
#include "swizzle.cuh"

namespace transformer_engine::rtc {
#if defined(__HGGCCC__)
namespace {
using dispatch::mxfp8::swizzle::gemm_swizzled_scale_idx;
using Byte = unsigned char;

// One pointer per expert fits in the kernel arguments. No device-side
// pointer upload or temporary concatenation of the BF16 weights.
struct WeightList {
  const unsigned short* data[32];
};

// Absolute BF16 magnitudes are ordered as unsigned integers. Ignore NaNs
// like maxNum(x, 0). Adding 127 sets the high bit iff a lane exceeds
// 0x7f80 (infinity), without a carry into its neighbour.
__device__ __forceinline__ unsigned magnitude(unsigned v) {
  unsigned a = v & 0x7fff7fffu;
  unsigned nan = (a + 0x007f007fu) & 0x80008000u;
  return a & ~(nan - (nan >> 15));
}

__device__ __forceinline__ unsigned amax2(unsigned a, unsigned b) {
  unsigned c;
  asm("max.u16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
  return c;
}

__device__ __forceinline__ unsigned scale_pair(float a, float b) {
  unsigned short s;
  asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %2, %1;"
      : "=h"(s)
      : "f"(a * (1.f / 448.f)), "f"(b * (1.f / 448.f)));
  return s;
}

__device__ __forceinline__ float inv(Byte e) {
  return __uint_as_float(e == 255 ? 0x7fffffffu : e == 254 ? 0x400000u : (254u - e) << 23);
}

template <bool Weight>
__device__ __forceinline__ unsigned convert(unsigned v, float s0, float s1) {
  unsigned short out;
  if constexpr (Weight) {
    // The dense weight quantizer uses FP32 multiply (preserves negative zero).
    float x = __uint_as_float(v << 16) * s0;
    float y = __uint_as_float(v & 0xffff0000u) * s1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(x), "f"(y));
    return out;
  }
  unsigned f = (__float_as_uint(s0) >> 16) | (__float_as_uint(s1) & 0xffff0000u);
  asm("{ .reg.b16 a,b,s,t; .reg.f32 x,y; "
      "mov.b32 {a,b}, %1; mov.b32 {s,t}, %2; "
      "fma.rn.f32.bf16 x, a, s, 0f00000000; "
      "fma.rn.f32.bf16 y, b, t, 0f00000000; "
      "cvt.rn.satfinite.e4m3x2.f32 %0, y, x; }"
      : "=h"(out)
      : "r"(v), "r"(f));
  return out;
}

// Four source rows by eight columns per lane. One warp owns a complete
// 32x32 square, so neither scale reduction crosses a warp boundary.
template <typename Input>
__global__ void __launch_bounds__(128)
    v900_quantize_mxfp8(const __grid_constant__ Input src, Byte* __restrict__ row,
                        Byte* __restrict__ col, Byte* __restrict__ sr, Byte* __restrict__ sc,
                        int rows, int cols, const int64_t* splits, int groups, int group_stride,
                        int row_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int x0 = (blockIdx.x * 4 + warp) * 32, y0 = blockIdx.y * 32;
  const int x = x0 + lane % 4 * 8, y = y0 + lane / 4 * 4;
  // Uniform groups may be views of [tokens, groups, width]. Gather
  // directly while loading BF16, and return two group-major buffers.
  constexpr bool weights = std::is_same_v<Input, WeightList>;
  const unsigned short* input;
  if constexpr (weights) {
    input = src.data[blockIdx.z];
  } else {
    input = src + blockIdx.z * group_stride;
  }
  const int out = blockIdx.z * rows * cols;
  row += out;
  col += out;
  sr += out / 32;
  sc += out / 32;
  const int start = y * cols + x;
  uint4 in[4], mag[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    in[i] = *reinterpret_cast<const uint4*>(input + (y + i) * row_stride + x);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 v = in[i];
    mag[i] = make_uint4(magnitude(v.x), magnitude(v.y), magnitude(v.z), magnitude(v.w));
  }

  int height = rows, first = 0;
  if (splits) {
    // Each expert starts a fresh set of scale panels. Find this warp's
    // expert on device. Repeated boundaries are valid for empty experts.
    const int64_t count = lane < groups ? splits[lane] : 0;
    if (__any_sync(0xffffffff, count < 0 || count > rows || count % 128)) {
      asm volatile("trap;");
      return;
    }
    unsigned end = count;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      unsigned prev = __shfl_up_sync(0xffffffff, end, d);
      if (lane >= d) end += prev;
    }
    if (__shfl_sync(0xffffffff, end, 31) != rows) {
      asm volatile("trap;");
      return;
    }
    const int g = __ffs(__ballot_sync(0xffffffff, y0 < end)) - 1;
    height = __shfl_sync(0xffffffff, int(count), g);
    first = __shfl_sync(0xffffffff, end, g) - height;
  }
  const int base = first * cols, local_y = y0 - first;

#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint4 v = in[i];
    const uint4 m4 = mag[i];
    unsigned a = amax2(amax2(m4.x, m4.y), amax2(m4.z, m4.w));
    a = amax2(a, __shfl_xor_sync(0xffffffff, a, 1));
    a = amax2(a, __shfl_xor_sync(0xffffffff, a, 2));
    const float m = __uint_as_float(amax2(a, __byte_perm(a, a, 0x1032)) & 0x7fff0000u);
    const Byte e = scale_pair(m, 0);
    const float f = inv(e);
    if ((lane & 3) == 0) {
      const int idx = gemm_swizzled_scale_idx(y + i, x / 32, cols / 128);
      sr[idx] = e;
    }
    uint2 packed = make_uint2(convert<weights>(v.x, f, f) | (convert<weights>(v.y, f, f) << 16),
                              convert<weights>(v.z, f, f) | (convert<weights>(v.w, f, f) << 16));
    *reinterpret_cast<uint2*>(row + start + i * cols) = packed;
  }

  uint2 result[4] = {};
#pragma unroll
  for (int j = 0; j < 4; j++) {
    unsigned a = reinterpret_cast<unsigned*>(&mag[0])[j];
#pragma unroll
    for (int i = 1; i < 4; i++) a = amax2(a, reinterpret_cast<unsigned*>(&mag[i])[j]);
#pragma unroll
    for (int d = 4; d < 32; d *= 2) a = amax2(a, __shfl_xor_sync(0xffffffff, a, d));
    const unsigned e =
        scale_pair(__uint_as_float((a << 16) & 0x7fff0000u), __uint_as_float(a & 0x7fff0000u));
    if (lane < 4) {
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int c = x + 2 * j + k;
        const int idx = base / 32 + gemm_swizzled_scale_idx(c, local_y / 32, height / 128);
        sc[idx] = e >> (8 * k);
      }
    }
    const float s0 = inv(e), s1 = inv(e >> 8);
#pragma unroll
    for (int i = 0; i < 4; i++)
      reinterpret_cast<unsigned*>(&result[i])[j / 2] |=
          convert<weights>(reinterpret_cast<unsigned*>(&in[i])[j], s0, s1) << (16 * (j % 2));
  }

  // Transpose each 4x4 quadrant in registers. Padding the shared
  // pitch lets lanes exchange their packed words before coalesced stores.
  __shared__ unsigned tile[4][32][9];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    unsigned a = reinterpret_cast<unsigned*>(&result[0])[j];
    unsigned b = reinterpret_cast<unsigned*>(&result[1])[j];
    unsigned c = reinterpret_cast<unsigned*>(&result[2])[j];
    unsigned d = reinterpret_cast<unsigned*>(&result[3])[j];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      unsigned ab = __byte_perm(a, b, 0x5140 + k * 0x2222);
      unsigned cd = __byte_perm(c, d, 0x5140 + k * 0x2222);
      int r = (lane % 4) * 8 + 4 * j + 2 * k;
      tile[warp][r][lane / 4] = __byte_perm(ab, cd, 0x5410);
      tile[warp][r + 1][lane / 4] = __byte_perm(ab, cd, 0x7632);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = i * 4 + lane / 8;
    const int dst = base + (x0 + r) * height + local_y + lane % 8 * 4;
    *reinterpret_cast<unsigned*>(col + dst) = tile[warp][r][lane % 8];
  }
#endif
}
}  // namespace
#endif

void v900_mxfp8_quantize_transpose(const void* input, const int64_t* splits, int groups, int rows,
                                   int cols, int group_stride, int row_stride, void* row, void* col,
                                   void* sr, void* sc, cudaStream_t stream) {
#if defined(__HGGCCC__)
  NVTE_CHECK(cuda::sm_arch() == 90, "MXFP8 expert transpose requires V900");
  v900_quantize_mxfp8<<<dim3(cols / 128, rows / 32, splits ? 1 : groups), 128, 0, stream>>>(
      static_cast<const unsigned short*>(input), static_cast<Byte*>(row), static_cast<Byte*>(col),
      static_cast<Byte*>(sr), static_cast<Byte*>(sc), rows, cols, splits, groups, group_stride,
      row_stride);
  NVTE_CHECK_CUDA(cudaGetLastError());
#else
  NVTE_ERROR("MXFP8 expert transpose requires the PPU compiler");
#endif
}

void v900_mxfp8_multi_quantize(const void* const* inputs, int groups, int rows, int cols, void* row,
                               void* col, void* sr, void* sc, cudaStream_t stream) {
#if defined(__HGGCCC__)
  NVTE_CHECK(cuda::sm_arch() == 90 && groups > 0 && groups <= 32,
             "MXFP8 weight list requires V900 and 1..32 tensors");
  WeightList list{};
  for (int i = 0; i < groups; ++i) list.data[i] = static_cast<const unsigned short*>(inputs[i]);
  v900_quantize_mxfp8<<<dim3(cols / 128, rows / 32, groups), 128, 0, stream>>>(
      list, static_cast<Byte*>(row), static_cast<Byte*>(col), static_cast<Byte*>(sr),
      static_cast<Byte*>(sc), rows, cols, nullptr, groups, 0, cols);
  NVTE_CHECK_CUDA(cudaGetLastError());
#else
  NVTE_ERROR("MXFP8 weight list requires the PPU compiler");
#endif
}

}  // namespace transformer_engine::rtc
