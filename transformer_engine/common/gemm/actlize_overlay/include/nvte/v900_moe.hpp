// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.

// V900 MXFP8, 256-token panels per expert. Compile with NVRTC for the EP8 fast path.
#pragma once
#define NVTE_GG_ARCH 90
#define NVTE_GG_DTYPE 2
#define NVTE_GG_TMA 1
#define NVTE_GG_MX_TMA 1
#define NVTE_GG_TRANS_A 0
#define NVTE_GG_TRANS_B 1
#define NVTE_GG_COMMON_M 0
#define NVTE_GG_COMMON_N 0
#define NVTE_GG_COMMON_K 0
#define NVTE_GG_VECTOR_MODE 2
#define NVTE_GG_SHORT_WGRAD 0
#define NVTE_GG_GROUPED_TENSOR 0
#define NVTE_GG_PACK_B_SCALES 0
#define NVTE_GG_DUAL_M 0
#define NVTE_GG_STAGES 4
#include <cuda_fp8.h>

#include <nvte/v900.hpp>
using namespace transformer_engine::v900;
using B = __nv_bfloat16;
using U = uint64_t;
using PG = Gemm<false, true, 2, false, 256, 128, 4, false, true>;
struct alignas(64) Maps {
  char map[2][128];
};

// By-value launch ABI shared with _mega_moe_mx_rtc.py. All slots are 64-bit.
// Only dispatch/combine use peer addresses. In the second projection, out
// points to the per-row destination table consumed by the GEMM epilogue.
struct Args {
  U peers[8];
  U route, input, data, sa, sb, out;
  U rows, cap, ready, prefix, batch, k, rank;
  U tiles, offsets;
};
static_assert(sizeof(Args) == 23 * sizeof(U));

constexpr int H = 5120, I = 2304;
using Byte = unsigned char;
__device__ __forceinline__ void flush() {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) __ppu_threadfence_system_uncache();
}
__device__ __forceinline__ int scale_off(int row, int c, int k) {
  return ((row >> 7) * (k >> 7) + (c >> 7)) * 512 + ((row & 31) * 4 + ((row >> 5) & 3)) * 4 +
         ((c >> 5) & 3);
}
__device__ __forceinline__ Byte exponent(float mx) {
  uint16_t e;
  float f = mx * (1.f / 448.f);
  asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0, 0.0, %1;" : "=h"(e) : "f"(f));
  return static_cast<Byte>(e);
}
__device__ __forceinline__ U encode8(uint4 val, Byte& exp) {
  const B* x = reinterpret_cast<B*>(&val);
  float mx = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(static_cast<float>(x[j])));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
  exp = exponent(mx);
  const float scale = __uint_as_float((254u - (unsigned)exp) << 23);
  U data = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 v =
        make_float2(static_cast<float>(x[2 * j]) * scale, static_cast<float>(x[2 * j + 1]) * scale);
    (reinterpret_cast<uint16_t*>(&data))[j] =
        __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
  }
  return data;
}
// Stripe 256-row panels across eight parts of the owner routing table.
// Keep storage and Wgrad reduction order unchanged.
__device__ __forceinline__ int physical(int i, int rows) {
  const int chunk = i / 256, way = chunk % 8, tiles = rows / 256;
  return (way * (tiles / 8) + min(way, tiles % 8) + chunk / 8) * 256 + i % 256;
}
#define ENTRY(name)                                                 \
  extern "C" __global__ __launch_bounds__(288, 1) void name(Args a, \
                                                            const __grid_constant__ Maps maps)
// Stage dY directly into the peer-visible region; unpacked scale order
// lets the receiver fetch 160 E8M0 scales as one aligned 512-byte warp load.
// The value and padded scale regions fit inside the original BF16 source slot.
__device__ __forceinline__ void source_mx(const Args& a) {
  int cap = a.cap;
  auto* values = reinterpret_cast<const uint4*>(a.input);
  U* data = reinterpret_cast<U*>(a.data);
  Byte* scales = reinterpret_cast<Byte*>(data) + cap * H;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cap * (H / 8);
       i += gridDim.x * blockDim.x) {
    Byte exp;
    U q = encode8(values[i], exp);
    data[i] = q;
    if ((i & 3) == 0) scales[(i / (H / 8)) * 512 + (i % (H / 8)) / 4] = exp;
  }
  flush();
}

ENTRY(mx_source_x) { source_mx(a); }
ENTRY(mx_source_dy) { source_mx(a); }

// The arithmetic warps store into one logical N-wide output. Only the
// TMA producer addresses a row of the stacked expert weights and scales.
__device__ __forceinline__ int weight_column(const Args& a, int m, int n, int width) {
  if (threadIdx.x != 256 || !a.tiles) return n;
  return n + reinterpret_cast<const int*>(a.tiles)[m / 256] * width;
}

// Each dispatch warp reads one source token per owner row. The source
// uses the warp-striped TIRx layout for X, and rowwise MXFP8 plus a
// 512-byte scale panel for dY. Mask padded routes before publishing.
template <bool Back, bool Warp>
__device__ __forceinline__ void transfer_fast(const Args& a, int start, int n, int worker,
                                              int workers) {
  if constexpr (Back) {
    auto* route = reinterpret_cast<const int64_t*>(a.route);
    auto* dst = reinterpret_cast<uint4*>(a.data);
    auto* sf = reinterpret_cast<unsigned*>(a.sa);
    const int lane = threadIdx.x % 32;
    const int wid = Warp ? worker : (worker * blockDim.x + threadIdx.x) / 32;
    const int total = Warp ? workers : workers * static_cast<int>(blockDim.x / 32);
    const int panels = n / 256;
    for (int j = wid; j < n; j += total) {
      int row = physical(start + j % panels * 256 + j / panels, a.rows);
      int64_t key = route[row];
      int peer = key < 0 ? static_cast<int>(a.rank) : static_cast<int>(key >> 32);
      int token = key < 0 ? 0 : static_cast<int>(static_cast<unsigned>(key) / 6);
      const Byte* src = reinterpret_cast<const Byte*>(a.peers[peer]);
      auto* from = src + token * H;
      auto* from_sf = src + static_cast<int>(a.cap) * H + token * 512;
      uint4 q[10], sc;
      if (peer == static_cast<int>(a.rank)) {
        sc = __ppu_global_ldcg_bulk_b32x4(from_sf);
#pragma unroll
        for (int t = 0; t < 10; t++) q[t] = __ppu_global_ldcg_bulk_b32x4(from + t * 512);
      } else {
        sc = __ppu_remote_load_bulk_b32x4(from_sf);
#pragma unroll
        for (int t = 0; t < 10; t++) q[t] = __ppu_remote_load_bulk_b32x4(from + t * 512);
      }
#pragma unroll
      for (int t = 0; t < 10; t++) {
        auto val = key < 0 ? make_uint4(0, 0, 0, 0) : q[t];
        __ppu_global_store_bulk_volatile_b32x4(reinterpret_cast<Byte*>(dst) + row * H + t * 512,
                                               val);
      }
      sf[scale_off(row, lane * 128, H) / 4] = key < 0 ? 0 : sc.x;
      if (lane < 8) sf[scale_off(row, (lane + 32) * 128, H) / 4] = key < 0 ? 0 : sc.y;
    }
    return;
  }
  auto* route = reinterpret_cast<const int64_t*>(a.route);
  auto* x = reinterpret_cast<uint4*>(a.input);
  auto* data = reinterpret_cast<U*>(a.data);
  auto* sf = reinterpret_cast<Byte*>(a.sa);
  const int lane = threadIdx.x % 32;
  const int wid = Warp ? worker : (worker * blockDim.x + threadIdx.x) / 32;
  const int total = Warp ? workers : workers * static_cast<int>(blockDim.x / 32);
  const int panels = n / 256;
  for (int j = wid; j < n; j += total) {
    int row = physical(start + j % panels * 256 + j / panels, a.rows);
    int64_t key = route[row];
    int peer = key < 0 ? static_cast<int>(a.rank) : static_cast<int>(key >> 32);
    const uint4* src = reinterpret_cast<const uint4*>(a.peers[peer]) +
                       (key < 0 ? 0 : static_cast<int>(static_cast<unsigned>(key) / 6)) * (H / 8);
    constexpr int kUnroll = 10;
    for (int z = 0; z < 20; z += kUnroll) {
      uint4 v[kUnroll];
      if (peer == static_cast<int>(a.rank)) {
#pragma unroll
        for (int k = 0; k < kUnroll; k++) v[k] = __ppu_global_ldcg_bulk_b32x4(src + (z + k) * 32);
      } else {
#pragma unroll
        for (int k = 0; k < kUnroll; k++) v[k] = __ppu_remote_load_bulk_b32x4(src + (z + k) * 32);
      }
#pragma unroll
      for (int k = 0; k < kUnroll; k++) {
        int off = row * (H / 8) + (z + k) * 32 + lane;
        uint4 val = key < 0 ? make_uint4(0, 0, 0, 0) : v[k];
        x[off] = val;
        Byte e;
        data[off] = encode8(val, e);
        if (lane % 4 == 0) sf[scale_off(row, (z + k) * 256 + lane * 8, H)] = e;
      }
    }
  }
}

ENTRY(mx_pointer) {
  const int cap = a.cap;
  for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < a.rows;
       row += blockDim.x * gridDim.x) {
    const auto key = (reinterpret_cast<const int64_t*>(a.route))[row];
    if (key < 0) {
      (reinterpret_cast<int64_t*>(a.out))[row] = 0;
      continue;
    }
    const int peer = static_cast<int>(key >> 32);
    int64_t ptr =
        reinterpret_cast<int64_t>(reinterpret_cast<B*>(a.peers[peer]) +
                                  (cap + static_cast<int>(static_cast<unsigned>(key))) * H);
    (reinterpret_cast<int64_t*>(a.out))[row] = peer == static_cast<int>(a.rank) ? -ptr : ptr;
  }
}
template <int N, int K, int M = 0, bool Remote = false>
__device__ __forceinline__ void dense(const Args& a, const Maps& maps, char* smem) {
  PG::start_tma(smem);
  unsigned cursor = 0;
  NativeExpert e{};
  e.m = M ? M : static_cast<int>(a.rows);
  e.n = N;
  e.k = K ? K : static_cast<int>(a.k);
  e.alpha = 1;
  e.d = a.out;
  ScalePair sf{a.sa, a.sb};
  if (threadIdx.x <= 256) {
    const int total = e.m / 256 * (N / 128);
    for (int j = blockIdx.x; j < total; j += gridDim.x) {
      int m = j / (N / 128) * 256, n = j % (N / 128) * 128;
      if constexpr (Remote) {
        m = physical(m, e.m);
        n = weight_column(a, m, n, N);
      } else if constexpr (M == 2 * I && N == H) {
        // dW1 has 18 x 40 output tiles. Traverse two N columns at a
        // time so neighboring CTAs reuse the same long X panels.
        constexpr int kRowTiles = M / 256;
        m = (j / 2 % kRowTiles) * 256;
        n = (j / (2 * kRowTiles) * 2 + j % 2) * 128;
      }
      PG::tma_tile<false, Remote ? PG::PeerStore : 3, true>(e, m, n, smem, cursor, maps.map[0],
                                                            maps.map[1], 0, sf);
    }
  }
  if constexpr (Remote) {
    flush();
    __syncthreads();
  }
}
#define DENSE_ENTRY(name, ...)                     \
  ENTRY(name) {                                    \
    extern __shared__ __align__(1024) char smem[]; \
    dense<__VA_ARGS__>(a, maps, smem);             \
  }
DENSE_ENTRY(nvte_mega_moe_fwd_scatter, H, I, 0, true)
DENSE_ENTRY(nvte_mega_moe_dgrad_scatter, H, 2 * I, 0, true)
DENSE_ENTRY(mx_dw1, H, 0, 2 * I)
DENSE_ENTRY(mx_dw2, I, 0, H)

ENTRY(mx_prep_dy) { transfer_fast<true, false>(a, 0, a.prefix, blockIdx.x, gridDim.x); }
ENTRY(mx_prep_x) { transfer_fast<false, false>(a, 0, a.prefix, blockIdx.x, gridDim.x); }

// First nine warps run 2 compute warpgroups and 1 TMA producer. The remaining
// warps publish disjoint input slices, one monotone counter per 2048 rows.
// Only the TMA leader waits for the next slice. The existing full barriers
// communicate TMA completion to the math warps. No grid-wide barrier per tile.
template <bool Back, bool SourceMX = Back>
__device__ __forceinline__ void pipe(const Args& a, const Maps& maps, char* smem) {
  constexpr int N = Back ? I : 2 * I;
  const int rows = static_cast<int>(a.rows), pre = static_cast<int>(a.prefix),
            batch = static_cast<int>(a.batch);
  int* ready = reinterpret_cast<int*>(a.ready);
  PG::start_tma(smem);
  if (threadIdx.x >= 288) {
    const int pw = static_cast<int>(blockDim.x / 32) - 9;
    const int count = gridDim.x * pw;
    const int wid = blockIdx.x * pw + static_cast<int>(threadIdx.x / 32) - 9;
    for (int row = pre, g = 0; row < rows; row += batch, ++g) {
      transfer_fast<SourceMX, true>(a, row, min(batch, rows - row), wid, count);
      __threadfence_system();
      flush();
      __syncwarp();
      if (threadIdx.x % 32 == 0) atomicAdd(ready + g, 1);
    }
  } else if (threadIdx.x <= 256) {
    NativeExpert e{};
    e.m = rows;
    e.n = N;
    e.k = H;
    e.alpha = 1;
    e.d = a.out;
    ScalePair sf{a.sa, a.sb};
    unsigned cursor = 0;
    int prev = -1;
    for (int j = blockIdx.x; j < rows / 256 * (N / 128); j += gridDim.x) {
      const int start = j / (N / 128) * 256;
      const int m = physical(start, rows), n = j % (N / 128) * 128;
      if (threadIdx.x == 256 && start >= pre) {
        const int group = (start - pre) / batch;
        if (group != prev) {
          int seen;
          do {
            asm volatile("ppu.ld.acquire.sys.b32 %0, [%1];"
                         : "=r"(seen)
                         : "l"(ready + group)
                         : "memory");
          } while (seen < static_cast<int>(gridDim.x) * (static_cast<int>(blockDim.x / 32) - 9));
          prev = group;
        }
      }
      PG::tma_tile<false, 3, true>(e, m, weight_column(a, m, n, N), smem, cursor, maps.map[0],
                                   maps.map[1], 0, sf);
    }
  }
}
#define PIPE_ENTRY(name, ...)                                                                    \
  extern "C" __global__ __launch_bounds__(352, 1) void name(Args a,                              \
                                                            const __grid_constant__ Maps maps) { \
    extern __shared__ __align__(1024) char smem[];                                               \
    pipe<__VA_ARGS__>(a, maps, smem);                                                            \
  }
PIPE_ENTRY(nvte_mega_moe_fwd_pull, false)
PIPE_ENTRY(nvte_mega_moe_fwd_pull_mx, false, true)
PIPE_ENTRY(nvte_mega_moe_dgrad_pull, true)

// Convert [m,n] BF16 to K-major [n,m] MXFP8. Scale groups follow expert
// order (not source-token order), always including exactly 32 owner rows.
template <bool Decode = false>
__device__ __forceinline__ void column(const B* in, Byte* out, Byte* scales, int m, int n,
                                       const Byte* sf = nullptr, const int* tiles = nullptr,
                                       const int* offsets = nullptr) {
  const int lane = threadIdx.x & 31, w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int total = gridDim.x * (blockDim.x / 32);
  for (int i = w; i < (m / 32) * (n / 32); i += total) {
    const int row = (i / (n / 32)) * 32, col = i % (n / 32) * 32 + lane;
    B data[32];
    float maxval = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      if constexpr (Decode) {
        Byte exp = sf[scale_off(row + j, col, n)];
        float mul = __uint_as_float((static_cast<unsigned>(exp) + (exp == 0)) << 23);
        data[j] = B(
            static_cast<float>((reinterpret_cast<const __nv_fp8_e4m3*>(in))[(row + j) * n + col]) *
            mul);
      } else {
        data[j] = in[(row + j) * n + col];
      }
      maxval = fmaxf(maxval, fabsf(static_cast<float>(data[j])));
    }
    const Byte e = exponent(maxval);
    // Segments are 256-aligned. The K-major layout resets for each expert.
    const int expert = tiles ? tiles[row / 256] : 0;
    const int base = offsets ? offsets[expert] : 0;
    const int rows = offsets ? offsets[expert + 1] - base : m;
    scales[base * (n / 32) + scale_off(col, row - base, rows)] = e;
    const float s = __uint_as_float((254u - static_cast<unsigned>(e)) << 23);
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      uint4 packed{};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int t = part * 16 + j * 2;
        (reinterpret_cast<uint16_t*>(&packed))[j] = __nv_cvt_float2_to_fp8x2(
            make_float2(static_cast<float>(data[t]) * s, static_cast<float>(data[t + 1]) * s),
            __NV_SATFINITE, __NV_E4M3);
      }
      *reinterpret_cast<uint4*>(out + base * n + col * rows + row - base + 16 * part) = packed;
    }
  }
}

ENTRY(mx_pack_col) {
  column(reinterpret_cast<const B*>(a.input), reinterpret_cast<Byte*>(a.data),
         reinterpret_cast<Byte*>(a.sa), static_cast<int>(a.rows), static_cast<int>(a.k));
}

ENTRY(mx_pack_dy_col) {
  column<true>(reinterpret_cast<const B*>(a.input), reinterpret_cast<Byte*>(a.data),
               reinterpret_cast<Byte*>(a.sa), static_cast<int>(a.rows), static_cast<int>(a.k),
               reinterpret_cast<Byte*>(a.sb), reinterpret_cast<const int*>(a.tiles),
               reinterpret_cast<const int*>(a.offsets));
}
