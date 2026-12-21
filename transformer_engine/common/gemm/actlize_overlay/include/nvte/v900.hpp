// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <ppu/cute/arch/mma_acompute10700.hpp>
#include "nvte/grouped.hpp"
#if NVTE_GG_TMA
#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>
#endif

namespace transformer_engine::v900 {
using cutlass::gemm::kernel::NativeExpert;
using cutlass::gemm::kernel::ScalePair;
using cutlass::gemm::kernel::V900Params;
namespace gmma = cute::SM90::GMMA;

// SW128 panels. K-major panels have 64 BF16 (128 FP8) elements per row.
// An MN-major BF16 panel is 64 columns wide and contains all 64 K rows.
__device__ __forceinline__ uint64_t descriptor(const void* p, bool mn) {
  return (__cvta_generic_to_shared(p) >> 4) | (mn ? 512ull << 16 : 0) |
         (64ull << 32) | (1ull << 62);
}

template <typename T>
__device__ __forceinline__ T* swizzle(char* base, int byte) {
  return reinterpret_cast<T*>(base + (byte ^ ((byte >> 3) & 112)));
}

// A scale word holds four consecutive 32-element K blocks. The swizzled
// 128x4 scale tile is laid out as [row % 32, row / 32, k % 4].
__device__ __forceinline__ unsigned scale(uint64_t ptr, int row, int k, int block) {
  const int64_t panel = int64_t(row / 128) * ((k + 127) / 128) + block;
  return reinterpret_cast<const unsigned*>(ptr)[panel * 128 + (row % 32) * 4 + (row / 32) % 4];
}

template <bool TA, bool TB, int Type, bool FP32, int BM = 128, int BN = 128, int Stages = 2,
          bool OutHalf = Type == 1, bool DualM = false>
struct Gemm {
  // 0 BF16, 1 FP16. MX type minus two encodes E5M2 on A (bit 0) or B (bit 1).
  static constexpr bool MX = Type >= 2;
  static constexpr bool Hybrid = Type > 2;
#if NVTE_GG_SHORT_WGRAD
  static constexpr bool WideWgrad = Type == 0 && !DualM && BM == 128 && BN == 256;
  static constexpr int WideWgradK = WideWgrad ? NVTE_GG_COMMON_K : 0;
#else
  static constexpr bool WideWgrad = false;
  static constexpr int WideWgradK = 0;
#endif
#if NVTE_GG_COMMON_N && !NVTE_GG_COMMON_M
  static constexpr bool WideStore = BM == 128 && BN == 256 && !DualM &&
      ((Type == 0 && NVTE_GG_COMMON_K) || (Type == 2 && Stages == 4 && NVTE_GG_MX_TMA));
#else
  static constexpr bool WideStore = false;
#endif
  static constexpr int BK = MX ? 128 : 64;
  static constexpr int Threads = DualM ? 256 : 2 * BM;
  static constexpr bool AcrossN = NVTE_GG_VECTOR_MODE == 9;
  // Commit the 64-row results separately to transpose the first while
  // the second is still in flight. Short reductions retire whole panels.
#if defined(NVTE_GG_DIRECT_MX)
  static constexpr bool CompactGrid = (NVTE_GG_COMMON_M / BM) * (NVTE_GG_COMMON_N / BN) <= 200;
  static constexpr bool SplitCommit =
      NVTE_GG_VECTOR_MODE == 3 &&
      (NVTE_GG_COMMON_K > 1024 && (NVTE_GG_COMMON_K <= 2048 || CompactGrid));
#else
  static constexpr bool SplitCommit = false;
#endif
  static_assert(!AcrossN ||
                (BM == 128 && BN == 256 && DualM && MX && Stages == 4 && NVTE_GG_COMMON_K >= 1024 &&
                 NVTE_GG_COMMON_K % 256 == 0 && !NVTE_GG_GROUPED_TENSOR && !NVTE_GG_PACK_B_SCALES));
  static_assert(!DualM || ((AcrossN || (BM == 256 && BN == 128)) && !Hybrid && !OutHalf));
  static_assert(!DualM || !FP32 ||
                (MX && !AcrossN && Stages == 4 &&
                 (NVTE_GG_VECTOR_MODE == 3 || NVTE_GG_VECTOR_MODE == 12)));
  static constexpr int MaxThreadsPerBlock = Threads;
  static constexpr int StageBytes = (BM + BN) * 128;
  static constexpr int ScaleBytes = MX && !Hybrid ? (BM + BN) * 4 : 0;
  static constexpr int SharedStorageSize = (StageBytes + ScaleBytes) * Stages;
  static_assert(BM % 64 == 0 && BN % 128 == 0 && Stages >= 2);
  using Half = cuda::std::conditional_t<OutHalf, __half, __nv_bfloat16>;
  using Output = cuda::std::conditional_t<FP32, float, Half>;
  using Seq = cuda::std::make_index_sequence<64>;

  // Transposed MX inputs retain logical row-major storage in TE. Transpose
  // a 4x4 byte patch in registers so the block-scaled atom sees K-major data.
  template <int Rows>
  __device__ static void transpose_fp8(char* dst, const char* src, int row, int rows,
                                      int start, int k) {
#pragma unroll
    for (int i = threadIdx.x; i < Rows * BK / 16; i += Threads) {
      const int r = (i % (Rows / 4)) * 4, col = (i / (Rows / 4)) * 4;
      unsigned v[4]{};
      if (row + r < rows && start + col < k) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          v[j] = *reinterpret_cast<const unsigned*>(src + int64_t(start + col + j) * rows + row + r);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned lo = __byte_perm(v[0], v[1], 0x40 + 0x11 * j);
        const unsigned hi = __byte_perm(v[2], v[3], 0x40 + 0x11 * j);
        *swizzle<unsigned>(dst, (r + j) * 128 + col) = __byte_perm(lo, hi, 0x5410);
      }
    }
  }

  template <int Rows, bool MN>
  __device__ static void load(char* dst, uint64_t addr, int row, int rows, int start, int k) {
    auto src = reinterpret_cast<const char*>(addr);
    if constexpr (MX && MN) {
      transpose_fp8<Rows>(dst, src, row, rows, start, k);
    } else {
      constexpr int Vec = BK / 8;
#pragma unroll
      for (int i = threadIdx.x; i < Rows * 8; i += Threads) {
        const int r = i / 8, j = i % 8;
        const int x = MN ? row + r / 64 * 64 + j * Vec : start + j * Vec;
        const int y = MN ? start + r % 64 : row + r;
        const int ld = MN ? rows : k;
        const bool valid = y < (MN ? k : rows) && x < ld;
        const int64_t offset = (int64_t(y) * ld + x) * (MX ? 1 : 2);
        const auto* in = reinterpret_cast<const uint4*>(src + (valid ? offset : 0));
        cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint4>::copy(*in, *swizzle<uint4>(dst, i * 16), valid);
      }
    }
  }

  template <int Step, int Wave = 0, size_t... I>
  __device__ static void mma(uint64_t a, uint64_t b, unsigned sa, const unsigned* sb,
                             float* acc, bool add, cuda::std::index_sequence<I...>) {
    const auto op = add ? gmma::ScaleOut::One : gmma::ScaleOut::Zero;
    if constexpr (Hybrid) {
      using Atom = cuda::std::conditional_t<Type == 3, gmma::MMA_64x128x32_F32E5M2E4M3_SS_TN<>,
          cuda::std::conditional_t<Type == 4, gmma::MMA_64x128x32_F32E4M3E5M2_SS_TN<>,
                                   gmma::MMA_64x128x32_F32E5M2E5M2_SS_TN<>>>;
      Atom::fma(a, b, acc[I]..., op);
    } else if constexpr (MX) {
      using Atom = gmma::MMA_64x128x32_F32E4M3E4M3_SS_TN_SCALE<Wave, Step>;
      Atom::fma(a, sa, b, sb[0], sb[1], sb[2], sb[3], acc[I]..., op);
    } else {
      constexpr auto ma = TA ? gmma::Major::MN : gmma::Major::K;
      constexpr auto mb = TB ? gmma::Major::K : gmma::Major::MN;
      using Atom = cuda::std::conditional_t<Type == 1,
          gmma::MMA_64x128x16_F32F16F16_SS<ma, mb>,
          gmma::MMA_64x128x16_F32BF16BF16_SS<ma, mb>>;
      Atom::fma(a, b, acc[I]..., op);
    }
  }

  template <int Step>
  __device__ static float decode(unsigned packed) {
    const unsigned exp = (packed >> (8 * Step)) & 255;
    if (exp == 255) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(exp == 0 ? 0x00400000u : exp << 23);
  }

  template <int Step, int Wave = 0>
  __device__ static void step(uint64_t a, uint64_t b, unsigned sa, const unsigned* sb,
                             float* acc, bool add) {
    a += Step * (!MX && TA ? 128 : 2);
    b += Step * (!MX && !TB ? 128 : 2);
    if constexpr (Hybrid) {
      // CUTLASS 1.7 only exposes the block-scaled atom for E4M3 x E4M3.
      // Promote each 32-wide mixed-format dot product with its own E8M0 pair.
      float partial[64]{};
      cute::warpgroup_arrive();
      mma<Step>(a, b, 0, nullptr, partial, false, Seq{});
      cute::warpgroup_commit_batch();
      const int lane = threadIdx.x % 32;
      float rows[2];
#pragma unroll
      for (int r = 0; r < 2; ++r)
        rows[r] = decode<Step>(__shfl_sync(0xffffffff, sa, lane / 4 * 4 + r));
      cute::warpgroup_wait<0>();
#pragma unroll
      for (int j = 0; j < 16; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          int source = (lane % 4 * 2 + c) * 4 + j % 4;
          float col = decode<Step>(__shfl_sync(0xffffffff, sb[j / 4], source));
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            int i = j * 4 + r * 2 + c;
            acc[i] += (partial[i] * rows[r]) * col;
          }
        }
      }
    } else {
      mma<Step, Wave>(a, b, sa, sb, acc, add, Seq{});
    }
  }

  template <bool Paired = false, class Store>
  __device__ static void compute(NativeExpert e, int m, int n, char* smem, ScalePair sf,
                                 Store store) {
    const int wg = threadIdx.x / 128, lane = threadIdx.x % 32;
    const int row = wg * 64 + (threadIdx.x / 32 % 4) * 16 + lane / 4;
    float acc[BN / 128][64]{};
    const int blocks = (e.k + BK - 1) / BK;
    auto issue = [&](int block) {
      char* dst = smem + block % Stages * StageBytes;
      if (block < blocks) {
        load<BM, TA>(dst, e.a, m, e.m, block * BK, e.k);
        if constexpr (Paired) {
          // FC1: gate and up occupy separate I-by-H planes of the same weight.
          static_assert(TB && !MX && BN == 256);
          load<128, false>(dst + BM * 128, e.b, n, e.n, block * BK, e.k);
          load<128, false>(dst + (BM + 128) * 128, e.b, n + e.n, 2 * e.n, block * BK, e.k);
        } else {
          load<BN, !TB>(dst + BM * 128, e.b, n, e.n, block * BK, e.k);
        }
      }
      cute::cp_async_fence();
    };
#pragma unroll
    for (int i = 0; i < Stages - 1; ++i) issue(i);
#pragma unroll 1
    for (int block = 0; block < blocks; ++block) {
      issue(block + Stages - 1);
      char* stage = smem + block % Stages * StageBytes;
      unsigned sa = 0, sb[BN / 128][4]{};
      if constexpr (MX) {
        // MX scales are padded by 128 rows. A 256-row tile can straddle two panels.
        if (m + wg * 64 < e.m) sa = scale(sf.a, m + row + (lane % 2) * 8, e.k, block);
#pragma unroll
        for (int i = 0; i < BN / 128; ++i) {
          if (n + i * 128 < e.n) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
              sb[i][j] = scale(sf.b, n + i * 128 + (lane % 4) * 8 + lane / 4 + j * 32,
                               e.k, block);
          }
        }
      }
      cute::cp_async_wait<Stages - 1>();
      __syncthreads();
      if constexpr (!Hybrid) cute::warpgroup_arrive();
      const auto a = descriptor(stage + wg * 64 * 128, !MX && TA);
#pragma unroll
      for (int i = 0; i < BN / 128; ++i) {
        const auto b = descriptor(stage + (BM + i * 128) * 128, !MX && !TB);
        step<0>(a, b, sa, sb[i], acc[i], block != 0);
        step<1>(a, b, sa, sb[i], acc[i], true);
        step<2>(a, b, sa, sb[i], acc[i], true);
        step<3>(a, b, sa, sb[i], acc[i], true);
      }
      if constexpr (!Hybrid) {
        cute::warpgroup_commit_batch();
        cute::warpgroup_wait<0>();
      }
      __syncthreads();
    }
    cute::cp_async_wait<0>();
#pragma unroll
    for (int i = 0; i < (Paired ? 1 : BN / 128); ++i) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int x = m + row + 8 * r, y = n + i * 128 + j * 8 + lane % 4 * 2;
          if (x < e.m && y < e.n) {
            const int index = 4 * j + 2 * r;
            if constexpr (Paired)
              store(x, y, acc[0][index], acc[0][index + 1], acc[1][index], acc[1][index + 1]);
            else
              store(x, y, acc[i][index], acc[i][index + 1]);
          }
        }
      }
    }
    __syncthreads();
  }

  __device__ static void tile(NativeExpert e, int m, int n, char* smem, ScalePair sf = {}) {
    compute(e, m, n, smem, sf, [&](int x, int y, float u, float v) {
      const int64_t index = int64_t(x) * e.n + y;
      auto* d = reinterpret_cast<Output*>(e.d) + index;
      auto* c = reinterpret_cast<const Output*>(e.c);
      u *= e.alpha;
      v *= e.alpha;
      if (e.beta != 0) {
        u += e.beta * float(c[index]);
        if (y + 1 < e.n) v += e.beta * float(c[index + 1]);
      }
      d[0] = Output(u);
      if (y + 1 < e.n) d[1] = Output(v);
    });
  }

#if NVTE_GG_TMA
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  template <int Rows, bool MN>
  __device__ static void copy_panel(const char* map, Barrier* barrier, char* dst, int row, int k) {
#pragma unroll
    for (int i = 0; i < (MN ? Rows / BK : 1); ++i) {
      cute::SM90_TMA_LOAD_2D::copy(map, reinterpret_cast<uint64_t*>(barrier), 0,
                                   dst + i * BK * 128, MN ? row + i * BK : k, MN ? k : row);
    }
  }

  // Two alternating producer/consumer barrier phases span tile boundaries.
  // Release each stage only after the next WGMMA batch has entered the queue.
  __device__ static void start_tma(char* smem) {
    static_assert(!Hybrid && sizeof(Barrier) == 8);
    auto* full = reinterpret_cast<Barrier*>(smem + SharedStorageSize);
    auto* empty = full + Stages;
#if defined(NVTE_GG_DIRECT_MX)
    // The four loader warps each initialize one independent stage.
    static_assert(Stages == 4 && Threads == 256);
    const unsigned stage = threadIdx.x / 32 - Threads / 32;
    if (stage < Stages && threadIdx.x % 32 == 0) {
      full[stage].init(1);
      empty[stage].init(Threads / 128);
      cutlass::arch::fence_view_async_shared();
    }
#else
    if (threadIdx.x == Threads) {
#pragma unroll
      for (int s = 0; s < Stages; ++s) {
        full[s].init(1);
        empty[s].init(Threads / 128);
      }
      cutlass::arch::fence_view_async_shared();
    }
#endif
    __syncthreads();
  }

  // Only selected by the two-stage MegaMoE kernels. e.d points to one
  // signed destination address per padded row instead of a contiguous tile.
  static constexpr int PeerStore = 11;

  // Each warp owns sixteen rows. Transpose the accumulator fragments in
  // 32-column strips so adjacent lanes can store a full vector apiece.
  template <int Mode>
  __device__ static void store_vector(NativeExpert e, int m, int n, char* smem,
                                      const float (&acc)[AcrossN ? 1 : BN / 128][64]) {
    const int lane = threadIdx.x % 32;
    if constexpr (DualM) {
      static_assert(Mode >= 2 && (AcrossN || BN == 128));
      // A warp publishes eight complete 256-byte stripes at a time. Pad
      // each row by one vector so neighboring rows hit different banks.
      const int warp = threadIdx.x / 32;
      const int row = m + warp * 16;
      int64_t destinations = 0;
      if constexpr (Mode == PeerStore) {
        static_assert(MX && !AcrossN);
        destinations = reinterpret_cast<const int64_t*>(e.d)[row + lane % 16];
      }
      auto* tile = reinterpret_cast<unsigned*>(smem + SharedStorageSize + Stages * 16)
                   + warp * 8 * 68;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        // Regular MX projections can publish the 8-row transpose in bulk.
#if NVTE_GG_SHORT_WGRAD || NVTE_GG_PACK_B_SCALES || defined(NVTE_GG_DIRECT_MX) || \
    (NVTE_GG_MX_TMA && NVTE_GG_COMMON_K == 512)
        // Each group of eight lanes supplies the row addresses for one
        // 8x8 fragment. Publish four consecutive fragments per instruction.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          unsigned packed[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int off = j * 16 + i * 4 + r * 2;
            const auto pair = __floats2bfloat162_rn(acc[0][off], acc[0][off + 1]);
            packed[i] = *reinterpret_cast<const unsigned*>(&pair);
          }
          auto* dst = tile + (lane % 8) * 68 + j * 16 + (lane / 8) * 4;
          asm volatile("ppu.stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1, %2, %3, %4};"
                       :: "l"(__cvta_generic_to_shared(dst)), "r"(packed[0]), "r"(packed[1]),
                          "r"(packed[2]), "r"(packed[3]) : "memory");
        }
#else
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int off = j * 4 + r * 2;
          const auto pair = __floats2bfloat162_rn(acc[0][off], acc[0][off + 1]);
          tile[lane / 4 * 68 + j * 4 + lane % 4] = *reinterpret_cast<const unsigned*>(&pair);
        }
#endif
        __syncwarp();
        // Test a warp's complete 16-row strip once, including in ragged
        // MXFP8 batches. Only a partial strip needs per-row predicates.
        auto publish = [&](int i) {
          if constexpr (Mode == PeerStore) {
            // Broadcast a single row destination to all lanes of the bulk
            // store. Zero is padding, negative denotes a local address.
            const auto ptr = __shfl_sync(0xffffffff, destinations, 8 * r + i);
            const auto v = __ppu_shared_load_bulk_b32x2(tile + i * 68);
            if (ptr > 0) {
              __ppu_remote_store_bulk_volatile_b32x2(reinterpret_cast<Output*>(ptr) + n, v);
            } else if (ptr < 0) {
              __ppu_global_store_bulk_volatile_b32x2(reinterpret_cast<Output*>(-ptr) + n, v);
            }
            return;
          }
          auto* dst = reinterpret_cast<Output*>(e.d) + int64_t(row) * e.n +
                      int64_t(8 * r + i) * e.n + n;
#if NVTE_GG_SHORT_WGRAD || NVTE_GG_PACK_B_SCALES || defined(NVTE_GG_DIRECT_MX) || \
    (NVTE_GG_MX_TMA && NVTE_GG_COMMON_K && NVTE_GG_COMMON_K <= 1024)
          const auto v = __ppu_shared_load_bulk_b32x2(tile + i * 68);
#else
          const auto v = make_uint2(tile[i * 68 + lane], tile[i * 68 + lane + 32]);
#endif
#if defined(NVTE_GG_DIRECT_MX) || (NVTE_GG_SHORT_WGRAD && NVTE_GG_MX_TMA)
          // Every consumer owns disjoint output tiles. No peer reads the
          // completed rows until the kernel returns.
          __ppu_global_store_bulk_b32x2(dst, v);
#else
          __ppu_global_store_bulk_volatile_b32x2(dst, v);
#endif
        };
        if (Mode >= 3 || (MX && row + 16 <= e.m)) {
#pragma unroll
          for (int i = 0; i < 8; ++i) publish(i);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i)
            if (row + 8 * r + i < e.m) publish(i);
        }
        __syncwarp();
      }
      return;
    }
    if constexpr ((WideStore && Mode == 2) || (WideWgrad && Mode == 3)) {
      // Eight rows at a time. BF16 can stage the full 256 columns.
      // MXFP8 uses two 128-column strips so all four scale stages fit.
      constexpr int Strips = MX ? 1 : 2;
      constexpr int Pitch = Strips * 64 + 4;
      const int warp = threadIdx.x / 32;
      const int first = m + warp * 16;
      if (Mode < 3 && first >= e.m) return;
      auto* buf = reinterpret_cast<unsigned*>(smem + SharedStorageSize + Stages * 16)
                  + warp * 8 * Pitch;
#pragma unroll
      for (int part = 0; part < 4 / Strips; ++part) {
        const int col = part / 2 * Strips;
        const int row = part % 2 * 8;
#pragma unroll
        for (int strip = 0; strip < Strips; ++strip) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            unsigned packed[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int off = j * 16 + i * 4 + row / 8 * 2;
              const auto pair = __floats2bfloat162_rn(acc[col + strip][off],
                                                       acc[col + strip][off + 1]);
              packed[i] = *reinterpret_cast<const unsigned*>(&pair);
            }
            auto* dst = buf + lane % 8 * Pitch + strip * 64 + j * 16 + lane / 8 * 4;
            asm volatile("ppu.stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1, %2, %3, %4};"
                         :: "l"(__cvta_generic_to_shared(dst)), "r"(packed[0]), "r"(packed[1]),
                            "r"(packed[2]), "r"(packed[3]) : "memory");
          }
        }
        __syncwarp();
        auto publish = [&](int i) {
          auto* dst = reinterpret_cast<Output*>(e.d) + int64_t(first) * e.n +
                      int64_t(row + i) * e.n + n + col * 128;
          auto* src = buf + i * Pitch;
          if constexpr (MX) {
            __ppu_global_store_bulk_volatile_b32x2(dst, __ppu_shared_load_bulk_b32x2(src));
          } else if constexpr (WideWgradK && Mode == 3) {
            // A complete row is private to this warp. No other CTA reads
            // this output during the launch, so ordinary bulk stores suffice.
            __ppu_global_store_bulk_b32x4(dst, __ppu_shared_load_bulk_b32x4(src));
          } else {
            __ppu_global_store_bulk_volatile_b32x4(dst, __ppu_shared_load_bulk_b32x4(src));
          }
        };
        if (Mode == 3 || first <= e.m - 16) {
#pragma unroll
          for (int i = 0; i < 8; ++i) publish(i);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i)
            if (first + row + i < e.m) publish(i);
        }
        __syncwarp();
      }
      return;
    }
    auto* scratch = reinterpret_cast<unsigned*>(smem + SharedStorageSize + Stages * 16)
                    + threadIdx.x / 32 * 16 * 16;
    const int row = m + threadIdx.x / 32 * 16;
#pragma unroll
    for (int t = 0; t < BN; t += 32) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int off = (t % 128 / 8 + j) * 4 + r * 2;
          const auto vals = __floats2bfloat162_rn(acc[t / 128][off], acc[t / 128][off + 1]);
          const int x = lane / 4 + 8 * r;
          scratch[x * 16 + ((j * 4 + lane % 4) ^ (x % 4 * 4))] =
              *reinterpret_cast<const unsigned*>(&vals);
        }
      }
      __syncwarp();
#pragma unroll
      for (int r = 0; r < 16; r += 8) {
        const int x = r + lane / 4, y = lane % 4;
        const uint4 v = reinterpret_cast<uint4*>(scratch)[x * 4 + (y ^ (x % 4))];
        if ((Mode >= 3 || row + x < e.m) && (Mode >= 2 || n + t + y * 8 < e.n)) {
          auto* d = reinterpret_cast<Output*>(e.d) + int64_t(row + x) * e.n + n + t + y * 8;
          *reinterpret_cast<uint4*>(d) = v;
        }
      }
      __syncwarp();
    }
  }

  template <int VectorMode>
  __device__ static void store_tile(NativeExpert e, int m, int n, char* smem,
                                    const float (&acc)[AcrossN ? 1 : BN / 128][64]) {
    const int wg = threadIdx.x / 128, lane = threadIdx.x % 32;
    if constexpr (VectorMode && !FP32 && !OutHalf) {
      // A list with full panels is checked by the host before launch.
      // GroupedTensor alpha and beta can change on the device every call.
#if NVTE_GG_GROUPED_TENSOR
      // WideStore has a whole number of 256-column tiles and matrix_slice
      // already checked 16-byte alignment of every nonempty output.
      const bool vector_ok = e.alpha == 1.f && e.beta == 0.f &&
                             (WideStore || (e.n % 8 == 0 && e.d % 16 == 0));
#else
      const bool vector_ok = VectorMode > 1 || (e.beta == 0.f && e.n % 8 == 0 && e.d % 16 == 0);
#endif
      if (vector_ok) {
        store_vector<VectorMode>(e, m, n, smem, acc);
        return;
      }
    }
    const int row = m + wg * 64 + (threadIdx.x / 32 % 4) * 16 + lane / 4;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int x = row + 8 * r;
      if (VectorMode < 3 && x >= e.m) continue;
      const int64_t offset = int64_t(x) * e.n + n + lane % 4 * 2;
      auto* d = reinterpret_cast<Output*>(e.d) + offset;
#pragma unroll
      for (int j = 0; j < (AcrossN ? 128 : BN) / 8; ++j) {
        const int y = n + j * 8 + lane % 4 * 2;
        if (VectorMode >= 2 || y < e.n) {
          const int idx = 4 * (j % 16) + 2 * r;
          float u = acc[j / 16][idx], v = acc[j / 16][idx + 1];
#if NVTE_GG_GROUPED_TENSOR
          u *= e.alpha;
          v *= e.alpha;
          if (e.beta != 0) {
            auto* c = reinterpret_cast<const Output*>(e.c) + offset + j * 8;
            u += e.beta * float(c[0]);
            if (VectorMode >= 2 || y + 1 < e.n) v += e.beta * float(c[1]);
          }
          if (VectorMode < 2 && e.n % 2) {
            d[j * 8] = Output(u);
            if (y + 1 < e.n) d[j * 8 + 1] = Output(v);
            continue;
          }
#else
          if (e.beta != 0) {
            u += float(d[8 * j]);
            v += float(d[8 * j + 1]);
          }
#endif
          if constexpr (FP32) *reinterpret_cast<float2*>(d + 8 * j) = make_float2(u, v);
          else if constexpr (OutHalf)
            *reinterpret_cast<__half2*>(d + 8 * j) = __floats2half2_rn(u, v);
          else
            *reinterpret_cast<__nv_bfloat162*>(d + 8 * j) = __floats2bfloat162_rn(u, v);
        }
      }
    }
  }

  template <bool ClipK>
  __device__ static void zero_tail(NativeExpert e, char* stage, int k) {
    if constexpr (ClipK) {
      // MegaMoE uses two maps spanning every expert. Never include
      // neighboring rows or router padding in a partial reduction.
      static_assert(TA && !TB);
      if ((unsigned(e.k) & (BK - 1)) && unsigned(k) == unsigned(e.k) / BK) {
#pragma unroll
        for (int i = threadIdx.x; i < StageBytes / 16; i += Threads) {
          if ((i / 8) % BK >= e.k % BK)
            reinterpret_cast<uint4*>(stage)[i] = make_uint4(0, 0, 0, 0);
        }
        cutlass::arch::fence_view_async_shared();
        cutlass::arch::NamedBarrier::sync(Threads, 0);
      }
    }
  }


#if NVTE_GG_VECTOR_MODE == 12
  // The bundled cutlass3 K48 wrapper fixes the A scale selector to zero.
  // Keep both 64-row halves in one 128-row panel and select the right
  // lanes explicitly. Offset counts 16-byte units, not 32-element scales.
  template <int Wave, int Offset>
  __device__ static __forceinline__ void mx48(uint64_t a, uint64_t b, unsigned sa,
                                              const unsigned* sb, float* d, bool accumulate) {
    static_assert(Offset == 0 || Offset == 3);
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %80, 0;\n"
        "ppu.wgmma.mma_async.sync.aligned.m64n128k48.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e4m3.ue8m0 "
        "{%0, %1, %2, %3, %4, %5, %6, %7,"
        " %8, %9, %10, %11, %12, %13, %14, %15,"
        " %16, %17, %18, %19, %20, %21, %22, %23,"
        " %24, %25, %26, %27, %28, %29, %30, %31,"
        " %32, %33, %34, %35, %36, %37, %38, %39,"
        " %40, %41, %42, %43, %44, %45, %46, %47,"
        " %48, %49, %50, %51, %52, %53, %54, %55,"
        " %56, %57, %58, %59, %60, %61, %62, %63},"
        " %64, %65, {%66, %67}, {%68, %69},"
        " {%70, %71, %72, %73, %74, %75, %76, %77}, {%78, %79}, p, %81, %82;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
          "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
          "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
          "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
          "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
          "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]),
          "+f"(d[63])
        : "l"(a), "l"(b), "r"(sa), "r"(sa), "n"(Offset), "n"(Wave), "r"(sb[0]), "r"(sb[1]),
          "r"(sb[2]), "r"(sb[3]), "r"(sb[0]), "r"(sb[1]), "r"(sb[2]), "r"(sb[3]), "n"(Offset),
          "n"(0), "r"(int(accumulate)), "n"(1), "n"(1));
  }
#endif

  __device__ static __forceinline__ void dual_step(char* stage, int k, int wg, unsigned* sc,
                                                   int ia, int ib, float (&accum)[2][1][64]) {
    const auto b = descriptor(stage + (BM + (AcrossN ? wg * 128 : 0)) * 128, !MX && !TB);
    unsigned sa = 0;
    alignas(16) unsigned sb[4]{};
    if constexpr (MX) {
#if NVTE_GG_VECTOR_MODE == 12
      // Undo the SW128 byte permutation on the 4 x 32 word B tile.
      const unsigned offset = __cvta_generic_to_shared(sc + ib);
      ib ^= (offset >> 5) & 28;
#endif
      *reinterpret_cast<uint4*>(sb) = *reinterpret_cast<uint4*>(sc + ib);
      sa = sc[ia];
    }
    const auto a = descriptor(stage + (AcrossN ? 0 : wg * 128 * 128), !MX && TA);
#if NVTE_GG_VECTOR_MODE == 12
    // Two physical K48 operations and an exact K32 tail cover K128.
    // No read crosses the current stage, including the last partial panel.
    constexpr int next = 64 * 128 / 16;
    mx48<0, 0>(a, b, sa, sb, accum[0][0], k != 0);
    mx48<0, 3>(a + 3, b + 3, sa, sb, accum[0][0], true);
    step<3, 0>(a, b, sa, sb, accum[0][0], true);
    mx48<1, 0>(a + next, b, sa, sb, accum[1][0], k != 0);
    mx48<1, 3>(a + next + 3, b + 3, sa, sb, accum[1][0], true);
    step<3, 1>(a + next, b, sa, sb, accum[1][0], true);
#else
    step<0, 0>(a, b, sa, sb, accum[0][0], k != 0);
    step<1, 0>(a, b, sa, sb, accum[0][0], true);
    step<2, 0>(a, b, sa, sb, accum[0][0], true);
    step<3, 0>(a, b, sa, sb, accum[0][0], true);
    if constexpr (SplitCommit) cute::warpgroup_commit_batch();
    constexpr int next = 64 * 128 / 16;
    step<0, 1>(a + next, b, sa, sb, accum[1][0], k != 0);
    step<1, 1>(a + next, b, sa, sb, accum[1][0], true);
    step<2, 1>(a + next, b, sa, sb, accum[1][0], true);
    step<3, 1>(a + next, b, sa, sb, accum[1][0], true);
#endif
    cute::warpgroup_commit_batch();
  }

#if NVTE_GG_SHORT_WGRAD
  // For a wide BF16 output each warpgroup holds one 64x256 accumulator.
  // Expose its two 128-column halves to the same epilogue as small experts.
  template <size_t... I>
  __device__ static void wide_wgrad_mma(const char* stage, int wg, bool add,
                                        float (&acc)[2][64], cuda::std::index_sequence<I...>) {
    using Atom = gmma::MMA_64x256x16_F32BF16BF16_SS<gmma::Major::MN, gmma::Major::MN>;
    const auto a = descriptor(stage + wg * 64 * 128, true);
    const auto b = descriptor(stage + BM * 128, true);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto scale = (add || i) ? gmma::ScaleOut::One : gmma::ScaleOut::Zero;
      Atom::fma(a + i * 128, b + i * 128, acc[I / 64][I % 64]..., scale);
    }
    cute::warpgroup_commit_batch();
  }

  // Full Wgrad output panels with 0 < K <= 128. One slot holds a complete
  // reduction, including both 64-wide BF16 panels when the second is needed.
  // The work count fits in a signed int, leaving room for the grid stride.
  __device__ static void short_wgrad(V900Params p, char* smem) {
    static_assert((DualM || WideWgrad) && TA && !TB && Stages == 4 && (MX || Type == 0));
    constexpr unsigned columns = NVTE_GG_COMMON_N / BN;
    constexpr unsigned stride = (NVTE_GG_COMMON_M / BM) * columns;
    constexpr int panels = MX ? 1 : 2;
    constexpr unsigned depth = Stages / panels;
    const auto* maps = reinterpret_cast<const char*>(p.experts + p.groups);
    auto* full = reinterpret_cast<Barrier*>(smem + SharedStorageSize);
    auto* empty = full + Stages;
    const int lane = threadIdx.x % 32, wg = threadIdx.x / 128;
    const int r = (threadIdx.x / 32 % 4) * 16 + lane / 4 + lane % 2 * 8 + (lane % 4 / 2) * 64;
    const int ia = wg * 128 + (r % 32) * 4 + r / 32;
    const int ib = BM + (lane % 4 * 8 + lane / 4) * 4;
    unsigned cursor = 0;
    for (unsigned id = blockIdx.x; id < unsigned(p.groups) * stride; id += gridDim.x, ++cursor) {
      const unsigned group = id / stride, work = id % stride;
      // Traverse M first on the wide grid so adjacent CTAs reuse the B panel.
      constexpr unsigned rows = NVTE_GG_COMMON_M / BM;
      const unsigned row = WideWgrad ? work % rows : work / columns;
      const unsigned col = WideWgrad ? work / rows : work % columns;
      const int m = row * BM, n = (!WideWgrad && (row & 1) ? columns - 1 - col : col) * BN;
      const auto* map = maps + uint64_t(group) * 256;
      auto e = p.experts[group];
      e.m = NVTE_GG_COMMON_M;
      e.n = NVTE_GG_COMMON_N;
      // A known BF16 reduction fixes both the TMA transaction size and
      // the number of MMA batches. Ragged grids use each expert's actual K.
      const int count = MX || (WideWgradK ? WideWgradK : e.k) <= BK ? 1 : 2;
      const int s = cursor % depth;
      auto* stage = smem + s * panels * StageBytes;
      auto* sc = smem + Stages * StageBytes + s * ScaleBytes;
      if (threadIdx.x == Threads) {
        if (cursor >= depth) empty[s].wait(((cursor / depth) & 1) ^ 1);
        full[s].arrive_and_expect_tx(count * StageBytes + ScaleBytes);
        if constexpr (MX) {
          // Each 128-row panel has exactly one 512-byte scale tile. The
          // two A panels are contiguous even for a partial final K block.
          const auto sf = p.scales[group];
          auto* bar = reinterpret_cast<uint64_t*>(full + s);
          cute::SM90_BULK_COPY_G2S::copy(reinterpret_cast<const char*>(sf.a) + int64_t(m) * 4,
                                         bar, sc, 1024);
          cute::SM90_BULK_COPY_G2S::copy(reinterpret_cast<const char*>(sf.b) + int64_t(n) * 4,
                                         bar, sc + 1024, 512);
        }
#pragma unroll
        for (int k = 0; k < panels; ++k) {
          if (k >= count) continue;
          auto* dst = stage + k * StageBytes;
          copy_panel<BM, !MX && TA>(map, full + s, dst, m, k * BK);
          copy_panel<BN, !MX && !TB>(map + 128, full + s, dst + BM * 128, n, k * BK);
        }
      } else if constexpr (WideWgrad) {
        float accum[2][64]{};
        full[s].wait((cursor / depth) & 1);
        cute::warpgroup_arrive();
        using Indices = cuda::std::make_index_sequence<128>;
        wide_wgrad_mma(stage, wg, false, accum, Indices{});
        if (count == 2) wide_wgrad_mma(stage + StageBytes, wg, true, accum, Indices{});
        cute::warpgroup_wait<0>();
        if (threadIdx.x % 128 == 0) empty[s].arrive_and_expect_tx(0);
        store_vector<3>(e, m, n, smem, accum);
      } else {
        float accum[2][1][64]{};
        full[s].wait((cursor / depth) & 1);
        cute::warpgroup_arrive();
        dual_step(stage, 0, wg, reinterpret_cast<unsigned*>(sc), ia, ib, accum);
        if constexpr (!MX) {
          if (count == 2) dual_step(stage + StageBytes, 1, wg, nullptr, 0, 0, accum);
        }
        cute::warpgroup_wait<0>();
        if (threadIdx.x % 128 == 0) empty[s].arrive_and_expect_tx(0);
        store_vector<3>(e, m + wg * 64, n, smem, accum[0]);
        store_vector<3>(e, m + wg * 64 + 64, n, smem, accum[1]);
      }
    }
  }
#endif

#if NVTE_GG_GROUPED_TENSOR && NVTE_GG_COMMON_M && NVTE_GG_COMMON_N && !NVTE_GG_COMMON_K
  // For short MX wgrad reductions each pair of K panels shares one
  // producer/consumer barrier. Store scale panels as [A0,A1,B][K/128][512B]
  // so the producer can transfer two adjacent sets of factors at once.
  __device__ static void paired_wgrad(V900Params p, char* smem) {
    static_assert(MX && DualM && Stages == 4 && BK == 128);
    constexpr unsigned cols = NVTE_GG_COMMON_N / BN;
    constexpr unsigned stride = (NVTE_GG_COMMON_M / BM) * cols;
    const auto* maps = reinterpret_cast<const char*>(p.experts + p.groups);
    auto* full = reinterpret_cast<Barrier*>(smem + SharedStorageSize);
    auto* empty = full + Stages;
    const unsigned total = unsigned(p.control->work);
    unsigned cursor = 0;
    for (unsigned id = blockIdx.x; id < total; id += gridDim.x) {
      const unsigned group = id / stride, work = id % stride;
      const int m = (work / cols) * BM, n = (work % cols) * BN;
      const char* map = maps + uint64_t(group) * 256;
      const auto sf = p.scales[group];
      auto e = p.experts[group];
      e.m = NVTE_GG_COMMON_M;
      e.n = NVTE_GG_COMMON_N;
      const int blocks = e.k / BK;
      if (threadIdx.x == Threads) {
        auto load = [&](int pair, int count) {
          const int s = cursor % 2 * 2;
          if (cursor >= 2) empty[s].wait(((cursor / 2) & 1) ^ 1);
          auto* barrier = reinterpret_cast<uint64_t*>(full + s);
          full[s].arrive_and_expect_tx(2 * (StageBytes + ScaleBytes));
          auto* sc = smem + Stages * StageBytes + s * ScaleBytes;
          auto* sa = reinterpret_cast<const char*>(sf.a) +
                     (int64_t(m / 128) * count + pair * 2) * 512;
          auto* sb = reinterpret_cast<const char*>(sf.b) +
                     (int64_t(n / 128) * count + pair * 2) * 512;
          if (count == 2) {
            cute::SM90_BULK_COPY_G2S::copy(sa, barrier, sc, 2048);
          } else {
            cute::SM90_BULK_COPY_G2S::copy(sa, barrier, sc, 1024);
            cute::SM90_BULK_COPY_G2S::copy(sa + 4 * 512, barrier, sc + 1024, 1024);
          }
          cute::SM90_BULK_COPY_G2S::copy(sb, barrier, sc + 2048, 1024);
#pragma unroll
          for (int t = 0; t < 2; ++t) {
            auto* dst = smem + (s + t) * StageBytes;
            const int k = (pair * 2 + t) * BK;
            copy_panel<BM, false>(map, full + s, dst, m, k);
            copy_panel<BN, false>(map + 128, full + s, dst + BM * 128, n, k);
          }
          ++cursor;
        };
        if (blocks == 2) {
          load(0, 2);
        } else {
          load(0, 4);
          load(1, 4);
        }
      } else {
        const int wg = threadIdx.x / 128, lane = threadIdx.x % 32;
        const int r = (threadIdx.x / 32 % 4) * 16 + lane / 4 + lane % 2 * 8 + (lane % 4 / 2) * 64;
        const int ia = wg * 256 + (r % 32) * 4 + r / 32;
        const int ib = 2 * BM + (lane % 4 * 8 + lane / 4) * 4;
        float accum[2][1][64]{};
        auto consume = [&](int pair) {
          const int s = cursor % 2 * 2;
          full[s].wait((cursor / 2) & 1);
          cute::warpgroup_arrive();
#pragma unroll
          for (int t = 0; t < 2; ++t) {
            auto* stage = smem + (s + t) * StageBytes;
            auto* sc = reinterpret_cast<unsigned*>(smem + Stages * StageBytes + s * ScaleBytes);
            dual_step(stage, pair * 2 + t, wg, sc + t * 128, ia, ib, accum);
          }
          cute::warpgroup_wait<0>();
          if (threadIdx.x % 128 == 0) empty[s].arrive_and_expect_tx(0);
          ++cursor;
        };
        if (blocks == 2) {
          consume(0);
        } else {
          consume(0);
          consume(1);
        }
        store_vector<3>(e, m + wg * 64, n, smem, accum[0]);
        store_vector<3>(e, m + wg * 64 + 64, n, smem, accum[1]);
      }
    }
  }
#endif

#if NVTE_MOE_PAIRED_WGRAD
  // The two buffers each hold one or two 64-row reductions. Signal the
  // actual transfer size for a single trailing stage. Keep the cursor in
  // pairs across experts, including empty reductions that issue no copies.
  __device__ static __forceinline__ void paired_bf_wgrad(
      NativeExpert e, int m, int n, char* smem, unsigned& cursor, const char* map_a,
      const char* map_b, int first) {
    static_assert(!MX && DualM && Stages == 4 && BK == 64);
    const unsigned blocks = (unsigned(e.k) + BK - 1) / BK;
    auto* full = reinterpret_cast<Barrier*>(smem + SharedStorageSize);
    auto* empty = full + Stages;
    if (threadIdx.x == Threads) {
      auto load = [&](int k, int count) {
        const int s = (cursor & 1) * 2;
        if (cursor >= 2) empty[s].wait(((cursor / 2) & 1) ^ 1);
        full[s].arrive_and_expect_tx(count * StageBytes);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          if (t < count) {
            auto* dst = smem + (s + t) * StageBytes;
            copy_panel<BM, true>(map_a, full + s, dst, m, first + (k + t) * BK);
            copy_panel<BN, true>(map_b, full + s, dst + BM * 128, n, first + (k + t) * BK);
          }
        }
        ++cursor;
      };
      unsigned k = 0;
#pragma unroll 1
      for (; k + 1 < blocks; k += 2) load(k, 2);
      if (k < blocks) load(k, 1);
    } else {
      const int wg = threadIdx.x / 128;
      float accum[2][1][64]{};
      auto consume = [&](int k, int count) {
        const int s = (cursor & 1) * 2;
        full[s].wait((cursor / 2) & 1);
        auto* stage = smem + s * StageBytes;
        // Only the last stage of a pair can include the following expert.
        zero_tail<true>(e, stage + (count - 1) * StageBytes, k + count - 1);
        cute::warpgroup_arrive();
        dual_step(stage, k, wg, nullptr, 0, 0, accum);
        if (count == 2) dual_step(stage + StageBytes, k + 1, wg, nullptr, 0, 0, accum);
        cute::warpgroup_wait<0>();
        if (threadIdx.x % 128 == 0) empty[s].arrive_and_expect_tx(0);
        ++cursor;
      };
      unsigned k = 0;
#pragma unroll 1
      for (; k + 1 < blocks; k += 2) consume(k, 2);
      if (k < blocks) consume(k, 1);
      store_vector<3>(e, m + wg * 64, n, smem, accum[0]);
      store_vector<3>(e, m + wg * 64 + 64, n, smem, accum[1]);
    }
  }
#endif

  // Each warp owns 16 rows. Stage four complete 512-byte FP32 rows in
  // the existing 544-word warp scratch. AIU reduces directly into the
  // aligned, in-place main_grad slice. No accumulator reload or extra map.
  __device__ static void add_f32(NativeExpert e, int m, int n, char* smem,
                                 const float (&acc)[1][64]) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    auto* tile = reinterpret_cast<float*>(smem + SharedStorageSize + Stages * 16) + warp * 544;
    auto* dst = reinterpret_cast<float*>(e.d) + int64_t(m + 16 * warp) * e.n + n;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (lane / 16 == half) {
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const int idx = j * 4 + r * 2;
            auto* p = tile + (lane / 4 % 4) * 136 + j * 8 + lane % 4 * 2;
            *reinterpret_cast<float2*>(p) = make_float2(acc[0][idx], acc[0][idx + 1]);
          }
        }
        cute::tma_store_fence();
        __syncwarp();
        if (lane < 4) {
          auto* row = dst + int64_t(r * 8 + half * 4 + lane) * e.n;
          const auto src = static_cast<uint32_t>(__cvta_generic_to_shared(tile + lane * 136));
          asm volatile(
              "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f32 "
              "[%0], [%1], %2;"
              :
              : "l"(row), "r"(src), "r"(512)
              : "memory");
          cute::tma_store_arrive();
          // The next stripe reuses these rows. Only the shared reads
          // must have retired here. Global destinations are disjoint.
          cute::tma_store_wait<0>();
        }
        __syncwarp();
      }
    }
  }

  // A single warpgroup covers a 128-row scale panel. The two instructions
  // select disjoint lane pairs for A and reuse the four B scale words.
  template <int Mode, bool ClipK, bool PairScales>
  __device__ static void dual_consumer(NativeExpert e, int m, int n, char* smem, unsigned& cursor) {
    static_assert(DualM && Mode >= 2);
    auto* full = reinterpret_cast<Barrier*>(smem + SharedStorageSize);
    auto* empty = full + Stages;
    const int wg = threadIdx.x / 128, lane = threadIdx.x % 32;
    const int blocks = (e.k + BK - 1) / BK;
    const int r = (threadIdx.x / 32 % 4) * 16 + lane / 4 + lane % 2 * 8 + (lane % 4 / 2) * 64;
    constexpr int factor = PairScales ? 2 : 1;
    const int ia = (AcrossN ? 0 : wg) * (128 * factor) + (r % 32) * 4 + r / 32;
#if NVTE_GG_PACK_B_SCALES
    // The K-major conversion has put each 16-byte B vector at its consumer lane.
    static_assert(MX && !TB && DualM);
    const int ib = BM * factor + lane * 4;
#else
    const int ib = (BM + (AcrossN ? wg * 128 : 0)) * factor + (lane % 4 * 8 + lane / 4) * 4;
#endif
    float accum[2][1][64]{};
    auto issue = [&](int k) {
      const int s = cursor % Stages;
      char* stage = smem + s * StageBytes;
      full[s].wait((cursor / Stages) & 1);
      zero_tail<ClipK>(e, stage, k);
      cute::warpgroup_arrive();
      const int first = s / factor * factor;
      auto* sc = reinterpret_cast<unsigned*>(smem + Stages * StageBytes + first * ScaleBytes);
      dual_step(stage, k, wg, sc + (s % factor) * 128, ia, ib, accum);
#if defined(NVTE_GG_DIRECT_MX) && NVTE_GG_COMMON_K <= 1024
      // Keep paired issues. For four to eight panels retire this batch
      // before recycling its stage, avoiding a live group at the boundary.
      cute::warpgroup_wait<0>();
      if (threadIdx.x % 128 == 0) empty[s].arrive_and_expect_tx(0);
#else
      // At most one input panel may remain live. A split panel
      // contributes two batches but still has a single empty barrier.
      cute::warpgroup_wait<SplitCommit ? 2 : 1>();
      if (threadIdx.x % 128 == 0 && cursor)
        empty[(cursor - 1) % Stages].arrive_and_expect_tx(0);
#endif
      ++cursor;
    };
    int k = 0;
#pragma clang loop wgmma_pipeline(enable)
    for (; k + 1 < blocks;) {
      issue(k++);
      issue(k++);
    }
    if (k < blocks) issue(k);
    if constexpr (SplitCommit) {
      // The outstanding group can now only write accum[1]. Keep the
      // last stage live until the next iteration signals its barrier.
      cute::warpgroup_wait<1>();
      store_vector<3>(e, m + wg * 64, n, smem, accum[0]);
      cute::warpgroup_wait<0>();
      store_vector<3>(e, m + wg * 64 + 64, n, smem, accum[1]);
      return;
    }
    cute::warpgroup_wait<0>();
#if NVTE_GG_VECTOR_MODE == 4 || NVTE_GG_VECTOR_MODE == 8
    // Write a partial tile in accumulator order. The caller assigns
    // disjoint output slots even when a worker spans two adjacent tiles.
    if constexpr (Mode == 7) {
      auto* dst = reinterpret_cast<float4*>(e.c);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float* v = &accum[q][0][j * 4];
          dst[(q * 16 + j) * Threads + threadIdx.x] = make_float4(v[0], v[1], v[2], v[3]);
        }
      }
      return;
    }
#endif
    if constexpr (FP32) {
      if (e.alpha == 1.f && e.beta == 1.f && e.c == e.d && e.d % 16 == 0) {
        add_f32(e, m + wg * 64, n, smem, accum[0]);
        add_f32(e, m + wg * 64 + 64, n, smem, accum[1]);
      } else {
        store_tile<Mode>(e, m + wg * 64, n, smem, accum[0]);
        store_tile<Mode>(e, m + wg * 64 + 64, n, smem, accum[1]);
      }
      return;
    }
    if constexpr (AcrossN) {
      // store_vector already adds 64 rows per warpgroup. Both groups
      // own the same 128 rows here, each with its own 128-column strip.
      store_vector<3>(e, m - wg * 64, n + wg * 128, smem, accum[0]);
      store_vector<3>(e, m - wg * 64 + 64, n + wg * 128, smem, accum[1]);
      return;
    }
    // Both fragments share the same coefficients. Mode >= 2 guarantees
    // complete N panels and setup checks 16-byte alignment of every slice.
#if NVTE_GG_GROUPED_TENSOR
    if (e.alpha == 1.f && e.beta == 0.f) {
      store_vector<Mode>(e, m + wg * 64, n, smem, accum[0]);
      store_vector<Mode>(e, m + wg * 64 + 64, n, smem, accum[1]);
      return;
    }
#endif
    // store_tile adds wg * 64 to the base of each 64-row fragment.
    store_tile<Mode>(e, m + wg * 64, n, smem, accum[0]);
    store_tile<Mode>(e, m + wg * 64 + 64, n, smem, accum[1]);
  }

  // Each warpgroup writes a 64x128 strip of a shared A panel and its own B panel.
  template <bool PairScales>
  __device__ static void half_consumer(NativeExpert e, int m, int n, char* smem, unsigned& cursor,
                                       unsigned part) {
    static_assert(DualM && MX && AcrossN && Stages == 4);
    auto* full = reinterpret_cast<Barrier*>(smem + SharedStorageSize);
    auto* empty = full + Stages;
    const int wg = threadIdx.x / 128, lane = threadIdx.x % 32;
    const int strip = part * 64;
    const int r = strip + (threadIdx.x / 32 % 4) * 16 + lane / 4 + (lane % 2) * 8;
    constexpr int factor = PairScales ? 2 : 1;
    const int ia = (r / 128) * 128 * factor + (r % 32) * 4 + (r / 32) % 4;
    const int ib = (BM + (AcrossN ? wg * 128 : 0)) * factor + (lane % 4 * 8 + lane / 4) * 4;
    const int blocks = (e.k + BK - 1) / BK;
    float acc[1][64]{};
#pragma clang loop wgmma_pipeline(enable)
    for (int k = 0; k < blocks; ++k, ++cursor) {
      const int s = cursor % Stages;
      full[s].wait((cursor / Stages) & 1);
      auto* stage = smem + s * StageBytes;
      const int first = s / factor * factor;
      auto* sc = reinterpret_cast<unsigned*>(smem + Stages * StageBytes + first * ScaleBytes) +
                 (s % factor) * 128;
      cute::warpgroup_arrive();
      const auto a = descriptor(stage + strip * 128, false);
      const auto b = descriptor(stage + (BM + (AcrossN ? wg * 128 : 0)) * 128, false);
      alignas(16) unsigned sb[4];
      *reinterpret_cast<uint4*>(sb) = *reinterpret_cast<uint4*>(sc + ib);
      const unsigned sa = sc[ia];
      step<0>(a, b, sa, sb, acc[0], k != 0);
      step<1>(a, b, sa, sb, acc[0], true);
      step<2>(a, b, sa, sb, acc[0], true);
      step<3>(a, b, sa, sb, acc[0], true);
      cute::warpgroup_commit_batch();
      cute::warpgroup_wait<0>();
      if (threadIdx.x % 128 == 0 && cursor) empty[(cursor - 1) % Stages].arrive_and_expect_tx(0);
    }
    cute::warpgroup_wait<0>();
    const int column = n + (AcrossN ? wg * 128 : 0);
    store_vector<3>(e, m + strip - wg * 64, column, smem, acc);
  }

  struct ColumnTilePart {
    unsigned rank;
  };

  template <bool ClipK = false, int VectorMode = 0, bool PairScales = false, class Store = int>
  __device__ static void tma_tile(NativeExpert e, int m, int n, char* smem, unsigned& cursor,
                                  const char* map_a, const char* map_b, int k_base = 0,
                                  ScalePair sf = {}, Store store = {}) {
    auto* full = reinterpret_cast<Barrier*>(smem + SharedStorageSize);
    auto* empty = full + Stages;
    const int blocks = (e.k + BK - 1) / BK;
    if (threadIdx.x == Threads) {
#if defined(NVTE_GG_DIRECT_MX) || NVTE_MOE_GRAD_K ||                                               \
    (NVTE_GG_GROUPED_TENSOR && NVTE_GG_COMMON_M && NVTE_GG_COMMON_N && NVTE_GG_COMMON_N <= 1024 && \
     NVTE_GG_COMMON_K >= 4096 && NVTE_GG_MX_TMA)
#pragma unroll 2
#else
#pragma unroll 1
#endif
      for (int k = 0; k < blocks; ++k, ++cursor) {
        const int s = cursor % Stages;
        char* dst = smem + s * StageBytes;
        if (!DualM || cursor >= Stages) empty[s].wait(((cursor / Stages) & 1) ^ 1);
#if NVTE_GG_VECTOR_MODE == 12
        static_assert(FP32 && DualM && MX && BM == 256 && BN == 128 && !PairScales);
        // Start the smaller B transaction first. The barrier counts all
        // four requests, including the contiguous pair of A scale panels.
        auto* bar = reinterpret_cast<uint64_t*>(full + s);
        char* sc = smem + Stages * StageBytes + s * ScaleBytes;
        copy_panel<BN, false>(map_b, full + s, dst + BM * 128, n, k * BK);
        copy_panel<BM, false>(map_a, full + s, dst, m, k * BK);
        cute::SM90_TMA_LOAD_2D::copy(reinterpret_cast<const void*>(sf.a), bar, 0, sc, k * 128,
                                     m / 128);
        cute::SM90_TMA_LOAD_2D::copy(reinterpret_cast<const void*>(sf.b), bar, 0, sc + BM * 4, 0,
                                     4 * (n / 128 * blocks + k));
        full[s].arrive_and_expect_tx(StageBytes + ScaleBytes);
#else
        const int bytes = PairScales ? (k % 2 == 0 ? 2 * ScaleBytes : 0) : ScaleBytes;
        full[s].arrive_and_expect_tx(StageBytes + bytes);
        // Issue the larger panel first on the medium N-split grids.
        if constexpr (AcrossN && NVTE_GG_COMMON_M < 16384) {
          copy_panel<BN, !MX && !TB>(map_b, full + s, dst + BM * 128, n, k_base + k * BK);
          copy_panel<BM, !MX && TA>(map_a, full + s, dst, m, k_base + k * BK);
        } else {
          copy_panel<BM, !MX && TA>(map_a, full + s, dst, m, k_base + k * BK);
          copy_panel<BN, !MX && !TB>(map_b, full + s, dst + BM * 128, n, k_base + k * BK);
        }
        if constexpr (PairScales) {
          // Split-K workers shift the scale base to their first pair but
          // keep the row pitch of the original, unsplit scale matrix.
          static_assert(MX && DualM && Stages == 4 && !ClipK);
          if (k % 2 == 0) {
            auto* sc = smem + Stages * StageBytes + s * ScaleBytes;
            const int stride = VectorMode == 7 ? NVTE_GG_COMMON_K / 128 : blocks;
            auto* sa = reinterpret_cast<const char*>(sf.a) + (int64_t(m / 128) * stride + k) * 512;
            auto* sb = reinterpret_cast<const char*>(sf.b) + (int64_t(n / 128) * stride + k) * 512;
            auto* bar = reinterpret_cast<uint64_t*>(full + s);
            cute::SM90_BULK_COPY_G2S::copy(sa, bar, sc, 1024);
            if constexpr (AcrossN) {
              cute::SM90_BULK_COPY_G2S::copy(sb, bar, sc + 1024, 1024);
              cute::SM90_BULK_COPY_G2S::copy(sb + int64_t(stride) * 512, bar, sc + 2048, 1024);
            } else {
              cute::SM90_BULK_COPY_G2S::copy(sa + int64_t(stride) * 512, bar, sc + 1024, 1024);
              cute::SM90_BULK_COPY_G2S::copy(sb, bar, sc + 2048, 1024);
            }
          }
        } else if constexpr (MX) {
          char* sc = smem + Stages * StageBytes + s * ScaleBytes;
#pragma unroll
          for (int i = 0; i < (BM + BN) / 128; ++i) {
            const bool left = i < BM / 128;
            const int row = left ? m + i * 128 : n + i * 128 - BM;
            const int panel = row < (left ? e.m : e.n) ? row / 128 : 0;
            auto* src = reinterpret_cast<const char*>(left ? sf.a : sf.b) +
                        (int64_t(panel) * blocks + k) * 512;
            cute::SM90_BULK_COPY_G2S::copy(src, reinterpret_cast<uint64_t*>(full + s),
                                           sc + i * 512, 512);
          }
        }
#endif
      }
    } else if constexpr (DualM) {
      if constexpr (cuda::std::is_same_v<Store, ColumnTilePart>) {
        // All threads of a warpgroup own the same portion of the tile.
        static_assert(AcrossN && PairScales && !ClipK && BM == 128 && BN == 256);
        if (store.rank == 2 * (threadIdx.x / 128))
          dual_consumer<VectorMode, ClipK, PairScales>(e, m, n, smem, cursor);
        else
          half_consumer<PairScales>(e, m, n, smem, cursor, store.rank == 1);
      } else {
        static_assert(cuda::std::is_same_v<Store, int>);
        dual_consumer<VectorMode, ClipK, PairScales>(e, m, n, smem, cursor);
      }
    } else {
      const int wg = threadIdx.x / 128, lane = threadIdx.x % 32;
      float acc[BN / 128][64]{};
#pragma unroll 1
      for (int k = 0; k < blocks; ++k, ++cursor) {
        const int s = cursor % Stages;
        char* stage = smem + s * StageBytes;
        full[s].wait((cursor / Stages) & 1);
        zero_tail<ClipK>(e, stage, k);
        cute::warpgroup_arrive();
        const auto a = descriptor(stage + wg * 64 * 128, !MX && TA);
        auto* sc = reinterpret_cast<unsigned*>(smem + Stages * StageBytes + s * ScaleBytes);
        unsigned sa = 0;
        if constexpr (MX) {
          int r = threadIdx.x / 32 * 16 + lane / 4 + (lane % 2) * 8;
          sa = sc[(r / 128) * 128 + (r % 32) * 4 + r / 32 % 4];
        }
#pragma unroll
        for (int i = 0; i < BN / 128; ++i) {
          const auto b = descriptor(stage + (BM + i * 128) * 128, !MX && !TB);
          alignas(16) unsigned sb[4]{};
          if constexpr (MX) {
            const int idx = BM + i * 128 + (lane % 4 * 8 + lane / 4) * 4;
            *reinterpret_cast<uint4*>(sb) = *reinterpret_cast<uint4*>(sc + idx);
          }
          step<0>(a, b, sa, sb, acc[i], k != 0);
          step<1>(a, b, sa, sb, acc[i], true);
          step<2>(a, b, sa, sb, acc[i], true);
          step<3>(a, b, sa, sb, acc[i], true);
        }
        cute::warpgroup_commit_batch();
        cute::warpgroup_wait<1>();
        if (threadIdx.x % 128 == 0 && cursor)
          empty[(cursor - 1) % Stages].arrive_and_expect_tx(0);
      }
      cute::warpgroup_wait<0>();
      if constexpr (!cuda::std::is_same_v<Store, int>) {
        store(acc);
        return;
      }
      store_tile<VectorMode>(e, m, n, smem, acc);
    }
  }

  template <int Mode = 1>
  __device__ static void tma(V900Params p, char* smem) {
    start_tma(smem);
    if (threadIdx.x > Threads) return;
#if NVTE_GG_VECTOR_MODE == 8
    // For four output tiles, ranks 0/2/4/6 each compute one 5/8 slice.
    // The other three ranks each cover a tail and the next head (4/8 in
    // total), allowing for the second epilogue. Launch all groups of
    // a given rank together so nearby CTAs read the same K intervals.
    static_assert(MX && DualM && TA && !TB && Stages == 4 && Mode == 8);
    static_assert(NVTE_GG_COMMON_K >= 8192 && NVTE_GG_COMMON_K % 2048 == 0);
    constexpr int pairs = NVTE_GG_COMMON_K / 256;
    constexpr int nt = NVTE_GG_COMMON_N / BN;
    constexpr int unit = pairs / 8;
    constexpr unsigned tiles = (NVTE_GG_COMMON_M / BM) * nt;
    static_assert(tiles > 0 && tiles % 4 == 0);
    const auto* maps = reinterpret_cast<const char*>(p.experts + 1);
    const unsigned block = blockIdx.x;
    const unsigned group = block % (tiles / 4);
    const unsigned rank = block / (tiles / 4);
    const unsigned x = rank / 2;
    unsigned cursor = 0;
    // Logical fragment counts are [2,3,3,2]. Swap the first two tiles for
    // the existing merge's [3,2,3,2] layout and retain increasing K order.
    auto issue = [&](unsigned logical, unsigned part, unsigned from, unsigned len) {
      const unsigned physical = logical < 2 ? logical ^ 1 : logical;
      const unsigned tile = group * 4 + physical;
      const unsigned slot = (physical * 5 + 1) / 2 + part;
      NativeExpert e{};
      e.d = p.direct.out;
      e.c = p.direct.partial;
      e.m = NVTE_GG_COMMON_M;
      e.n = NVTE_GG_COMMON_N;
      e.k = len * 256;
      e.c += uint64_t(10 * group + slot) * BM * BN * sizeof(float);
      auto sf = p.direct.sf;
      sf.a += from * 1024;
      sf.b += from * 1024;
      tma_tile<false, 7, true>(e, tile / nt * BM, tile % nt * BN, smem, cursor, maps, maps + 128,
                               from * 256, sf);
    };
    if (!(rank & 1)) {
      issue(x, unsigned(x != 0), x * unit, pairs - 3 * unit);
    } else {
      issue(x, 1 + unsigned(x != 0), pairs - (3 - x) * unit, (3 - x) * unit);
      issue(x + 1, 0, 0, (x + 1) * unit);
    }
    return;
#endif
#if NVTE_GG_VECTOR_MODE == 4
    static_assert(MX && DualM && Stages == 4 && Mode == 4);
    static_assert(NVTE_GG_COMMON_K > 0 && NVTE_GG_COMMON_K % 256 == 0);
    constexpr unsigned nt = NVTE_GG_COMMON_N / BN;
    constexpr unsigned tiles = NVTE_GG_COMMON_M / BM * nt;
    // Fold the integer division for a full persistent wave only when
    // the actual launch width agrees. Keep the variable grid path intact.
    auto split = [&](unsigned count) {
      const unsigned b = blockIdx.x;
      const unsigned rest = tiles % count;
      const unsigned limit = tiles - rest;
      const char* maps = reinterpret_cast<const char*>(p.experts + 1);
      unsigned cursor = 0;
      NativeExpert e{};
      e.d = p.direct.out;
      e.c = p.direct.partial;
      e.m = NVTE_GG_COMMON_M;
      e.n = NVTE_GG_COMMON_N;
      e.k = NVTE_GG_COMMON_K;
      const unsigned pairs = (unsigned(e.k) + 255) / 256;
      const auto sf = p.direct.sf;
      auto issue_tail = [&](NativeExpert e) {
        // For fixed K, assign all first slices, then all second slices,
        // etc. Surplus workers go to the rows whose ceil-divided interval
        // has one extra slot. Recover the original slot for the merge.
        unsigned row = b * rest / count;
        unsigned slot = b;
        if (limit) {
          const unsigned extra = count % rest;
          const unsigned full = count - extra;
          row = b < full ? b % rest : (b - full) * rest / extra;
          slot = (row * count + rest - 1) / rest + b / rest;
        }
        const unsigned start = (row * count + rest - 1) / rest;
        const unsigned end = ((row + 1) * count + rest - 1) / rest;
        const unsigned from = (slot - start) * pairs / (end - start);
        const unsigned to = (slot - start + 1) * pairs / (end - start);
        const unsigned tile = limit + row;
        e.k = (to - from) * 256;
        e.c += uint64_t(slot) * BM * BN * sizeof(float);
        auto scales = sf;
        scales.a += from * 1024;
        scales.b += from * 1024;
        // Only complete tiles write D. The partials go to the FP32 merge buffer.
        constexpr int Tail = 7;
        tma_tile<false, Tail, true>(e, tile / nt * BM, tile % nt * BN, smem, cursor, maps,
                                    maps + 128, from * 256, scales);
      };
      // On compact grids, issue partials first to overlap their FP32 stores.
      // On longer grids, keep workers on the same full-tile K interval first.
      if (CompactGrid && rest) issue_tail(e);
      for (unsigned tile = b; tile < limit; tile += count) {
        tma_tile<false, 3, true>(e, tile / nt * BM, tile % nt * BN, smem, cursor, maps, maps + 128,
                                 0, sf);
      }
      if (!CompactGrid && rest) issue_tail(e);
    };
    if (gridDim.x == 141) {
      split(141);
    } else if (gridDim.x == 140) {
      split(140);
    } else if (gridDim.x == 134) {
      split(134);
    } else {
      split(gridDim.x);
    }
    return;
#endif
#if NVTE_GG_SHORT_WGRAD
#if NVTE_GG_GROUPED_TENSOR
    if (p.control->short_wgrad && p.control->unscaled_full_tiles &&
        (!WideWgradK || p.control->uniform_k == WideWgradK) &&
        p.control->uniform_m == NVTE_GG_COMMON_M && p.control->work <= 0x7fffffff)
#endif
    {
      short_wgrad(p, smem);
      return;
    }
#endif
#if NVTE_GG_GROUPED_TENSOR && NVTE_GG_COMMON_M && NVTE_GG_COMMON_N
    if constexpr (Mode >= 2) {
#if !NVTE_GG_COMMON_K
      // Setup also verifies every reduction length, including later chunks.
      // The fast loop uses 32-bit tile IDs and 64-bit addresses.
      if constexpr (MX && DualM && Stages == 4 && Mode == 3 && TA && !TB &&
                    NVTE_GG_COMMON_M >= 2048 && NVTE_GG_COMMON_N >= 2048 &&
                    uint64_t(NVTE_GG_COMMON_M / BM) * (NVTE_GG_COMMON_N / BN) <= 0x7fffffff) {
        if (p.control->paired_wgrad && p.control->unscaled_full_tiles &&
            p.control->uniform_m == NVTE_GG_COMMON_M && p.control->work <= 0x7fffffff) {
          paired_wgrad(p, smem);
          return;
        }
      }
#endif
      // A fixed shape still has device-side coefficients. Use a single
      // uniform branch per CTA and retain the scaled epilogue on replay.
      const bool same_k = !NVTE_GG_COMMON_K || p.control->uniform_k == NVTE_GG_COMMON_K;
      if (p.control->unscaled_full_tiles && p.control->uniform_m == NVTE_GG_COMMON_M && same_k)
        iterate<3, true, true>(p, smem);
      else
        iterate<Mode, Mode == 3, false>(p, smem);
      return;
    }
#elif NVTE_GG_GROUPED_TENSOR && NVTE_GG_COMMON_N && (NVTE_GG_COMMON_K || NVTE_GG_MX_TMA)
    if constexpr (WideStore && Mode == 2) {
      // Gate on the actual device metadata. An average M <= 128 may
      // include empty groups and groups that need more than one M tile.
      if (__builtin_expect(p.control->unscaled &&
                           p.control->per_group == NVTE_GG_COMMON_N / BN, 1)) {
        iterate<2, true, true>(p, smem);
        return;
      }
    }
    if constexpr (MX && DualM && Mode == 2) {
      // Expert sizes can differ even when every tile is complete.
      if (p.control->unscaled_full_tiles) {
        iterate<3, false, true>(p, smem);
        return;
      }
    }
#endif
#if NVTE_GG_VECTOR_MODE == 9 && NVTE_GG_TRANS_A && NVTE_GG_COMMON_K == 4096
    // Distribute the tail without splitting K. Reserve two adjacent
    // column tiles per row. The rest runs as two full waves, one job per CTA.
    // Require spare workers during the final wave to avoid a saturated tail.
    constexpr unsigned rows = NVTE_GG_COMMON_M / BM, cols = NVTE_GG_COMMON_N / BN;
    constexpr unsigned width = rows * (cols - 2) / 2;
    static_assert(AcrossN && width >= 136 && width <= 141 && width * 2 == rows * (cols - 2) &&
                  3 * rows < width);
    const unsigned bid = blockIdx.x;
    if (bid >= width) return;
    NativeExpert e{};
    e.d = p.direct.out;
    const auto sf = p.direct.sf;
    e.m = NVTE_GG_COMMON_M;
    e.n = NVTE_GG_COMMON_N;
    e.k = NVTE_GG_COMMON_K;
    const auto* map = reinterpret_cast<const char*>(p.experts + 1);
    unsigned cursor = 0;
    constexpr unsigned cluster = 8, span_n = cols - 2;
#pragma unroll 1
    for (unsigned id = bid; id < rows * span_n; id += width) {
      const unsigned base = id / (cluster * span_n) * cluster;
      const unsigned span = min(cluster, rows - base);
      const unsigned local = id - base * span_n;
      const unsigned m = base + local % span, n = 2 + local / span;
      tma_tile<false, Mode, true>(e, m * BM, n * BN, smem, cursor, map, map + 128, 0, sf);
    }
    if (bid < 3 * rows) {
      // A pair spans four 128-column panels. The outer workers own all
      // of panels 0 and 3 and the upper halves of panels 1 and 2.
      // The middle worker writes only the lower halves of 1 and 2.
      const unsigned row = bid / 3, part = bid % 3;
      tma_tile<false, Mode, true>(e, row * BM, part * 128, smem, cursor, map, map + 128, 0, sf,
                                  ColumnTilePart{part});
    }
    return;
#elif defined(NVTE_GG_DIRECT_MX) && (NVTE_GG_VECTOR_MODE == 3 || NVTE_GG_VECTOR_MODE == 9)
    // Fixed M/N and K, a single unscaled output and complete tiles.
    constexpr unsigned rows = NVTE_GG_COMMON_M / BM, cols = NVTE_GG_COMMON_N / BN;
    // Keep the direct address calculation cheap for complete clusters.
    constexpr unsigned cluster = AcrossN ? (NVTE_GG_COMMON_M >= 16384 ? 32 : 8)
                                         : (CompactGrid || NVTE_GG_COMMON_K <= 1280 ? 4 : 2);
    NativeExpert e{};
    e.d = p.direct.out;
    e.m = NVTE_GG_COMMON_M;
    e.n = NVTE_GG_COMMON_N;
    e.k = NVTE_GG_COMMON_K;
    const auto* map = reinterpret_cast<const char*>(p.experts + 1);
    unsigned cursor = 0;
    // 640 output tiles divide into five equal waves on this NN grid.
    constexpr bool balanced = !TA && !TB && NVTE_GG_COMMON_K == 1280 && rows * cols == 640;
    const unsigned workers = balanced ? min(gridDim.x, 128u) : gridDim.x;
    if (balanced && blockIdx.x >= workers) return;
    for (unsigned id = blockIdx.x; id < rows * cols; id += workers) {
      const unsigned base = id / (cols * cluster) * cluster;
      const unsigned span = (rows % cluster == 0) ? cluster : min(cluster, rows - base);
      const unsigned local = id - base * cols;
      const unsigned m = (base + local % span) * BM;
      // Spread column traffic across adjacent clusters of forward tiles.
      const unsigned shift = AcrossN && !TA ? (base / cluster) * 5 : 0;
      const unsigned n = (local / span + shift) % cols * BN;
      tma_tile<false, Mode, (NVTE_GG_COMMON_K >= 1024)>(e, m, n, smem, cursor, map, map + 128, 0,
                                                        p.direct.sf);
    }
#else
    iterate<Mode, true, false>(p, smem);
#endif
  }

  // Keep the generic replay path out of the short reduction's register allocation.
  template <int Mode, bool Fixed, bool Unit>
#if NVTE_GG_SHORT_WGRAD && NVTE_GG_GROUPED_TENSOR && \
    (NVTE_GG_MX_TMA || (NVTE_GG_TILE_N == 256 && NVTE_GG_COMMON_K))
  __noinline__
#endif
  __device__ static void iterate(V900Params p, char* smem) {
#if NVTE_GG_GROUPED_TENSOR
#if NVTE_GG_COMMON_N && !NVTE_GG_COMMON_M
    const uint64_t total = WideStore && Unit ? uint64_t(p.groups) * (NVTE_GG_COMMON_N / BN)
                                             : p.control->work;
#else
    const uint64_t total = p.control->work;
#endif
#else
    const uint64_t total = p.experts[p.groups - 1].end;
#endif
    const auto* maps = reinterpret_cast<const char*>(p.experts + p.groups);
    int group = 0;
    unsigned cursor = 0;
#if NVTE_GG_COMMON_N && !NVTE_GG_COMMON_M && (!NVTE_GG_COMMON_K || !NVTE_GG_DUAL_M)
    constexpr uint64_t columns = NVTE_GG_COMMON_N / BN;
    static_assert(columns > 0 && NVTE_GG_COMMON_N % BN == 0);
    const bool single = (WideStore && Unit) || !NVTE_GG_GROUPED_TENSOR ||
                        p.control->per_group == columns;
#endif
    for (uint64_t id = blockIdx.x; id < total; id += gridDim.x) {
#if NVTE_GG_COMMON_M && NVTE_GG_COMMON_N
      constexpr uint64_t stride = uint64_t(NVTE_GG_COMMON_M / BM) * (NVTE_GG_COMMON_N / BN);
      static_assert(stride > 0 && NVTE_GG_COMMON_M % BM == 0 && NVTE_GG_COMMON_N % BN == 0);
      uint64_t work;
      if constexpr (Fixed) {
        group = int(id / stride);
        work = id % stride;
      } else {
        while (p.experts[group].end <= id) ++group;
        work = id - (group ? p.experts[group - 1].end : 0);
      }
#else
      uint64_t work;
#if NVTE_GG_COMMON_N && (!NVTE_GG_COMMON_K || !NVTE_GG_DUAL_M)
      if (single) {
        group = int(id / columns);
        work = id % columns;
      } else
#endif
      {
        while (p.experts[group].end <= id) ++group;
        work = id - (group ? p.experts[group - 1].end : 0);
      }
#endif
      auto e = p.experts[group];
#if NVTE_GG_COMMON_M && NVTE_GG_COMMON_N
      if constexpr (Fixed) e.m = NVTE_GG_COMMON_M;
#endif
      if constexpr (Unit) {
        e.alpha = 1.f;
        e.beta = 0.f;
      }
#if NVTE_GG_COMMON_N
      e.n = NVTE_GG_COMMON_N;
#endif
#if NVTE_GG_COMMON_K
#if NVTE_GG_GROUPED_TENSOR && NVTE_GG_COMMON_M
      // A wgrad candidate can be the average of unequal reductions.
      if constexpr (Unit) e.k = NVTE_GG_COMMON_K;
#else
      e.k = NVTE_GG_COMMON_K;
#endif
#endif
      const int nt = (e.n + BN - 1) / BN;
      int m, n;
      if constexpr (FP32 && DualM) {
        // The persistent dW grid reuses a 256-row A panel across the
        // entire output row before moving to the next one.
        m = int(work / nt) * BM;
        n = int(work % nt) * BN;
      } else if constexpr (DualM || (BN == 256 && !WideStore)) {
        // Reuse B across adjacent row tiles without evicting the A panels.
#if NVTE_GG_COMMON_K == 512
        constexpr int cluster = DualM ? (MX ? 4 : 2) : 8;
#else
        constexpr int cluster = DualM ? 2 : 8;
#endif
        const int base = int(work / (uint64_t(cluster) * nt)) * cluster;
        const int span = min(cluster, (e.m + BM - 1) / BM - base);
        const unsigned local = unsigned(work - uint64_t(base) * nt);
        m = (base + local % span) * BM;
        n = (local / span) * BN;
      } else {
        const int mi = work / nt, ni = work % nt;
        m = mi * BM;
        // Offset the initial column across adjacent BF16 experts. Each
        // row still traverses every column exactly once.
        if constexpr (WideStore && !MX)
          n = ((unsigned(ni) + unsigned(group)) % unsigned(nt)) * BN;
        else
          n = ((mi & 1) ? nt - 1 - ni : ni) * BN;
      }
      const char* map = maps + group * 256;
      // Only the verified fixed grid has a complete pair at the end of K
      // and two valid A panels in each output tile, including on replay.
#if NVTE_GG_GROUPED_TENSOR && NVTE_GG_COMMON_M && NVTE_GG_COMMON_N && \
    NVTE_GG_COMMON_N <= 1024 && NVTE_GG_COMMON_K >= 4096 && NVTE_GG_COMMON_K % 256 == 0
      constexpr bool pairs = MX && DualM && Stages == 4 && Fixed && Unit;
#else
      constexpr bool pairs = false;
#endif
#if NVTE_GG_VECTOR_MODE == 12
      // Operand maps are interleaved. The two scale map arrays follow
      // them in A-then-B order and share the expert index.
      ScalePair scale_maps{reinterpret_cast<uint64_t>(maps + (2 * p.groups + group) * 128),
                           reinterpret_cast<uint64_t>(maps + (3 * p.groups + group) * 128)};
      tma_tile<false, Mode, false>(e, m, n, smem, cursor, map, map + 128, 0, scale_maps);
#else
      tma_tile<false, Mode, pairs>(e, m, n, smem, cursor, map, map + 128, 0,
                                   MX ? p.scales[group] : ScalePair{});
#endif
    }
  }
#endif

  __device__ static void grouped(V900Params p, char* smem) {
    const uint64_t total = p.experts[p.groups - 1].end;
    int group = 0;
    for (uint64_t id = blockIdx.x; id < total; id += gridDim.x) {
      while (p.experts[group].end <= id) ++group;
      auto e = p.experts[group];
      const int nt = (e.n + BN - 1) / BN;
      const uint64_t work = id - (group ? p.experts[group - 1].end : 0);
      const int mi = work / nt, ni = work % nt;
      tile(e, mi * BM, ((mi & 1) ? nt - 1 - ni : ni) * BN, smem,
           MX ? p.scales[group] : ScalePair{});
    }
  }
};
}  // namespace transformer_engine::v900
