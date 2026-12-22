// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <type_traits>

#include "../../common.h"
#include "../../rtc/mega_moe.h"
#include "../../util/cuda_runtime.h"
#include "../../util/system.h"
#include "v900_quantize.h"

namespace transformer_engine::rtc {
#if defined(__HGGCCC__)
namespace {
using Byte = unsigned char;

// One pointer per expert fits in the kernel arguments. No device-side
// pointer upload or temporary concatenation of the BF16 weights.
struct WeightList {
  const unsigned short* data[32];
};

// maxNum drops NaNs unless both arguments are NaN. Apply the floor
// after reduction to cover all-NaN groups too.
__device__ __forceinline__ unsigned magnitude(unsigned v) { return v & 0x7fff7fffu; }

__device__ __forceinline__ unsigned amax2(unsigned a, unsigned b) {
  unsigned c;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
  return c;
}

// Each two-lane exchange keeps the maximum for the index selected by
// that lane's bit, and sends the other input to its partner.
template <int D>
__device__ __forceinline__ unsigned reduce_pair(unsigned a, unsigned b, int lane) {
  const unsigned mine = (lane & D) ? b : a;
  const unsigned peer = (lane & D) ? a : b;
  return amax2(mine, __shfl_xor_sync(0xffffffff, peer, D));
}

// Work on two positive BF16 bit patterns at once. For finite amax with
// biased exponent E, ceil(log2(amax / 448)) + 127 is E - 8 plus one iff
// the 7-bit fraction exceeds 96 (448 = 1.75 * 2^8). Adding 31 performs
// that rounding. Clamp E to at least 8, also covering all-zero/all-NaN
// groups. e stores (scale_byte + 8) << 7, so 0x8300 - e gives the exact
// BF16 inverse scale with biased exponent 254 - scale_byte.
// Only infinity carries into bit 15 after adding 128. Map it to 0x82c0:
// inverse 0x0040 = 2^-127, scale byte 254 after rounding e by 64.
// None of these additions or subtractions crosses a half-word boundary.
__device__ __forceinline__ unsigned exponents(unsigned a, unsigned& inverse) {
  a = amax2(a, 0x04000400u);
  unsigned inf = ((a + 0x00800080u) & 0x80008000u) >> 15;
  unsigned e = ((a + 0x001f001fu) & 0x7f807f80u) + inf * 0x340u;
  inverse = 0x83008300u - e;
  return e;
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

enum class Output { kTranspose, kRow, kColumn, kBoth };

// GroupedTensor stores both data buffers in the input order. Only the column
// scale panels need the local expert's height and start when scales are swizzled.
struct GroupedInput {
  const unsigned short* data;
  const int64_t* offsets;
  const float* noop;
  bool swizzled;
};

// Look up a 128-row panel in the CSR element offsets. Search 32 boundaries
// per warp and handle repeated offsets (empty experts) without a host sync.
__device__ __forceinline__ void grouped_panel(const int64_t* offsets, const int64_t* splits,
                                              int groups, int y, int rows, int cols, int& first,
                                              int& height) {
  const int lane = threadIdx.x % 32;
  const int pos = y * cols;
  // Narrow large expert lists first. For up to 32 experts all lookups are parallel.
  int lo = 0, hi = groups;
  while (hi - lo > 32) {
    const int mid = lo + (hi - lo) / 2;
    if (offsets[mid] <= pos)
      lo = mid;
    else
      hi = mid;
  }
  const int g = lo + lane;
  const int64_t end = g < hi ? offsets[g + 1] : 0;
  const int64_t count = g < hi ? splits[g] : 0;
  const unsigned mask = __ballot_sync(0xffffffff, pos < end);
  if (!mask) asm volatile("trap;");
  const int index = __ffs(mask) - 1;
  const int64_t size = __shfl_sync(0xffffffff, count, index);
  const int64_t limit = __shfl_sync(0xffffffff, end, index);
  if (size <= 0 || size > rows || size % 128 || limit > rows * cols) asm volatile("trap;");
  height = size;
  first = int(limit) / cols - height;
  if (first < 0 || first % 128 || first > y) asm volatile("trap;");
}

// The two directions use the same 128x4 scale-panel layout with opposite axes.
template <int M, int N>
__device__ __forceinline__ void store_panel(Byte* dst, Byte* scales, int by, int bx) {
  if constexpr (M == 128 && N == 128) {
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(scales);
  } else if constexpr (N == 128) {
    *reinterpret_cast<uint2*>(dst + by % 2 * 8) = *reinterpret_cast<uint2*>(scales);
  } else {
    dst += (M == 64 ? by % 2 * 8 : 0) + bx % 2 * 2;
#pragma unroll
    for (int j = 0; j < M / 32; ++j) {
      *reinterpret_cast<unsigned short*>(dst + j * 4) =
          *reinterpret_cast<unsigned short*>(scales + j * 2);
    }
  }
}

// Four source rows by eight columns per lane. One warp owns a complete
// 32x32 square, so neither scale reduction crosses a warp boundary.
template <int TileRows, int TileCols, Output Mode, typename Input>
__global__ void __launch_bounds__(TileRows* TileCols / 32)
    v900_quantize_mxfp8(const __grid_constant__ Input src, Byte* __restrict__ row,
                        Byte* __restrict__ col, Byte* __restrict__ sr, Byte* __restrict__ sc,
                        int rows, int cols, const int64_t* splits, int groups, int group_stride,
                        int row_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  static_assert((TileCols == 128 && (TileRows == 64 || TileRows == 128)) ||
                (TileCols == 64 && TileRows == 64));
  constexpr int kWarpRows = TileRows / 32;
  constexpr int kWarpCols = TileCols / 32;
  constexpr int kWarps = kWarpCols * kWarpRows;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int x0 = blockIdx.x * TileCols + warp % kWarpCols * 32,
            y0 = blockIdx.y * TileRows + warp / kWarpCols * 32;
  const int x = x0 + lane % 4 * 8, y = y0 + lane / 4 * 4;
  // Uniform groups may be views of [tokens, groups, width]. Gather
  // directly while loading BF16, and return two group-major buffers.
  constexpr bool transpose = Mode == Output::kTranspose;
  constexpr bool write_row = Mode != Output::kColumn;
  constexpr bool write_col = Mode != Output::kRow;
  constexpr bool weights = std::is_same_v<Input, WeightList>;
  const unsigned short* input;
  bool swizzled = true;
  if constexpr (!transpose) {
    if (src.noop && *src.noop == 1.0f) return;
    // CUDA graphs may reserve more rows than the current routing needs.
    // The last CSR offset is the live element count, including the all-empty case.
    if (splits && blockIdx.y * TileRows * cols >= src.offsets[groups]) return;
    swizzled = src.swizzled;
    input = src.data + blockIdx.z * group_stride;
  } else if constexpr (weights) {
    input = src.data[blockIdx.z];
  } else {
    input = src + blockIdx.z * group_stride;
  }
  const int out = blockIdx.z * rows * cols;
  if constexpr (write_row) {
    row += out;
    sr += out / 32;
  }
  if constexpr (write_col) {
    col += out;
    sc += out / 32;
  }
  const int64_t count = (transpose && splits && lane < groups) ? splits[lane] : 0;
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
  if constexpr (!transpose) {
    // One warp per row tile still checks the grouped alignment contract for
    // row-only and plain-scale casts, which otherwise need no panel lookup.
    if (splits && ((write_col && swizzled) || (blockIdx.x == 0 && warp == 0))) {
      grouped_panel(src.offsets, splits, groups, y0, rows, cols, first, height);
    }
  } else if (splits && groups == 1) {
    if (__shfl_sync(0xffffffff, count, 0) != rows || rows % 128) asm volatile("trap;");
  } else if (splits) {
    // Each expert starts a fresh set of scale panels. Find this warp's
    // expert on device. Repeated boundaries are valid for empty experts.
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
  // Each expert begins on a 128-row boundary. A CTA covers a full
  // 128x4 GEMM scale panel, a half panel or a quarter panel.
  const int base = first * cols;
  const int panel_r =
      (blockIdx.y / (128 / TileRows) * (cols / 128) + blockIdx.x / (128 / TileCols)) * 512;
  const int panel_c = base / 32 + (blockIdx.x / (128 / TileCols) * (height / 128) +
                                   (blockIdx.y * TileRows - first) / 128) *
                                      512;

  unsigned er = 0, ec = 0, inv_row = 0, inv_col = 0;
  __shared__ __align__(16) uint2 rows_buf[4][TileRows / 4][kWarpCols][4];
  __shared__ __align__(16) uint2 cols_buf[4][TileRows / 4][kWarpCols][4];
  __shared__ __align__(16) Byte rs[32][kWarps], cs[32][kWarps];

  if constexpr (write_row) {
    unsigned ar[4];
    // Reduce-scatter four local row maxima over the four adjacent lanes.
    // Lane t owns row t. Each row needs just one exponent calculation.
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint4 m4 = mag[i];
      ar[i] = amax2(amax2(m4.x, m4.y), amax2(m4.z, m4.w));
    }
    er = reduce_pair<2>(reduce_pair<1>(ar[0], ar[1], lane), reduce_pair<1>(ar[2], ar[3], lane),
                        lane);
    er = amax2(er, __byte_perm(er, er, 0x1032));
    er = exponents(er, inv_row);
  }

  unsigned invs[4];
  if constexpr (write_col) {
    unsigned ac[4];
    // For columns, lane bits 3 and 4 select one pair, bit 2 selects the
    // scale byte to write. Both lanes need the pair for conversion.
#pragma unroll
    for (int j = 0; j < 4; j++) {
      unsigned a = reinterpret_cast<unsigned*>(&mag[0])[j];
#pragma unroll
      for (int i = 1; i < 4; i++) {
        a = amax2(a, reinterpret_cast<unsigned*>(&mag[i])[j]);
      }
      ac[j] = a;
    }
    ec = reduce_pair<16>(reduce_pair<8>(ac[0], ac[1], lane), reduce_pair<8>(ac[2], ac[3], lane),
                         lane);
    ec = amax2(ec, __shfl_xor_sync(0xffffffff, ec, 4));
    ec = exponents(ec, inv_col);

#pragma unroll
    for (int j = 0; j < 4; j++) invs[j] = __shfl_sync(0xffffffff, inv_col, (lane % 8) + j * 8);
  }

  // Convert each live BF16 pair once per requested direction.
  uint2 result[4] = {};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float f = 0;
    if constexpr (write_row) f = __uint_as_float(__shfl_sync(0xffffffff, inv_row, i, 4) << 16);
    uint2 packed = {};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const unsigned v = reinterpret_cast<unsigned*>(&in[i])[j];
      if constexpr (write_row) {
        reinterpret_cast<unsigned*>(&packed)[j / 2] |= convert<weights>(v, f, f) << (16 * (j % 2));
      }
      if constexpr (write_col) {
        const float s0 = __uint_as_float(invs[j] << 16);
        const float s1 = __uint_as_float(invs[j] & 0xffff0000u);
        reinterpret_cast<unsigned*>(&result[i])[j / 2] |= convert<weights>(v, s0, s1)
                                                          << (16 * (j % 2));
      }
    }
    const int stripe = (warp / kWarpCols) * 8 + lane / 4;
    const int slot = (warp % kWarpCols) ^ (TileCols == 64 ? 0 : lane / 4 % 4);
    if constexpr (write_row) rows_buf[i][stripe][slot][lane % 4] = packed;
    if constexpr (write_col && !transpose) cols_buf[i][stripe][slot][lane % 4] = result[i];
  }

  if constexpr (write_row) rs[lane][warp] = ((er + 64u) >> 7) - 8;
  if constexpr (write_col) {
    const int c = lane % 4 * 8 + lane / 4;
    const Byte scale = ((ec + 0x00400040u) >> (7 + (lane & 4) * 4)) - 8;
    if (swizzled) {
      cs[c][warp % kWarpCols * kWarpRows + warp / kWarpCols] = scale;
    } else {
      sc[y0 / 32 * cols + x0 + c] = scale;
    }
  }

  __shared__ __align__(16) unsigned tile[8][4 * kWarps][8];
  if constexpr (transpose) {
    // Transpose two 4x4 byte squares per thread. XOR permutes 32-byte
    // segments in shared memory. The reader below undoes the same XOR.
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
        const int r = 4 * j + 2 * k;
        const int sector = ((warp % kWarpCols) * 4 + lane % 4) ^
                           (warp / kWarpCols * (4 * kWarpCols + 1)) ^ (r * kWarpRows);
        tile[r][sector][lane / 4] = __byte_perm(ab, cd, 0x5410);
        tile[r + 1][sector ^ kWarpRows][lane / 4] = __byte_perm(ab, cd, 0x7632);
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    if constexpr (write_row) {
      if (swizzled) {
        store_panel<TileRows, TileCols>(sr + panel_r + lane * 16, rs[lane], blockIdx.y, blockIdx.x);
      } else {
        using Pack = std::conditional_t<TileCols == 128, unsigned, unsigned short>;
#pragma unroll
        for (int i = 0; i < kWarpRows; ++i) {
          const int r = blockIdx.y * TileRows + i * 32 + lane;
          *reinterpret_cast<Pack*>(sr + r * (cols / 32) + blockIdx.x * kWarpCols) =
              *reinterpret_cast<Pack*>(&rs[lane][i * kWarpCols]);
        }
      }
    }
    if constexpr (write_col) {
      if (swizzled) {
        store_panel<TileCols, TileRows>(sc + panel_c + lane * 16, cs[lane], blockIdx.x, blockIdx.y);
      }
    }
  }

  // Each lane writes two 16-byte vectors per orientation.
#pragma unroll
  for (int i = 0; i < 2; i++) {
    if constexpr (transpose) {
      constexpr int kLanes = TileRows / 16;
      const int r = warp * (64 / kLanes) + i * (32 / kLanes) + lane / kLanes;
      const int dst = base + (blockIdx.x * TileCols + r) * height +
                      (blockIdx.y * TileRows - first) + lane % kLanes * 16;
      const int sector =
          (lane / 2 % kWarpRows * (4 * kWarpCols + 1)) ^ (r / 8) ^ (r % 8 * kWarpRows);
      *reinterpret_cast<uint4*>(col + dst) =
          *reinterpret_cast<uint4*>(&tile[r % 8][sector][lane % 2 * 4]);
    }
    const int stripe = i * (TileRows / 8) + warp / 4 * (TileCols / 32) + lane / (TileCols / 16);
    const int m = blockIdx.y * TileRows + stripe * 4 + warp % 4;
    const int slot = lane / 2 % kWarpCols ^ (TileCols == 64 ? 0 : lane / 8);
    const int dst_r = m * cols + blockIdx.x * TileCols + lane % (TileCols / 16) * 16;
    if constexpr (write_row) {
      *reinterpret_cast<uint4*>(row + dst_r) =
          *reinterpret_cast<uint4*>(&rows_buf[warp % 4][stripe][slot][lane % 2 * 2]);
    }
    if constexpr (write_col && !transpose) {
      *reinterpret_cast<uint4*>(col + dst_r) =
          *reinterpret_cast<uint4*>(&cols_buf[warp % 4][stripe][slot][lane % 2 * 2]);
    }
  }
#endif
}

template <Output Mode = Output::kTranspose, typename Input>
void launch_mxfp8(Input src, const int64_t* splits, int groups, int rows, int cols,
                  int group_stride, int row_stride, void* row, void* col, void* sr, void* sc,
                  cudaStream_t stream) {
  const int batches = splits ? 1 : groups;
  auto launch = [&](auto row_tag, auto col_tag) {
    constexpr int tile_m = decltype(row_tag)::value;
    constexpr int tile_n = decltype(col_tag)::value;
    const dim3 grid(cols / tile_n, rows / tile_m, batches);
    v900_quantize_mxfp8<tile_m, tile_n, Mode><<<grid, tile_m * tile_n / 32, 0, stream>>>(
        src, static_cast<Byte*>(row), static_cast<Byte*>(col), static_cast<Byte*>(sr),
        static_cast<Byte*>(sc), rows, cols, splits, groups, group_stride, row_stride);
  };
  // On V900P the smaller CTA avoids a long last wave for small grids.
  using Small = std::integral_constant<int, 64>;
  using Large = std::integral_constant<int, 128>;
  const auto total = int64_t{rows} * cols * batches;
  if (total < 5 * 1024 * 1024)
    launch(Small{}, Small{});
  else if (total < 20 * 1024 * 1024)
    launch(Small{}, Large{});
  else
    launch(Large{}, Large{});
  NVTE_CHECK_CUDA(cudaGetLastError());
}
}  // namespace

bool try_v900_group_quantize(const GroupedTensor& input, GroupedTensor& output, const Tensor& noop,
                             cudaStream_t stream) {
  const size_t rows = input.logical_shape.data[0];
  const size_t cols = input.logical_shape.data[1];
  const size_t groups = output.num_tensors;
  const bool uniform = output.all_same_shape();
  const bool row = output.has_data(), col = output.has_columnwise_data();
  const auto aligned = [](const void* ptr) {
    return ptr && reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
  };
  // Only the cast-only BF16 -> E4M3 case has the same rounding as the V900
  // activation path. Keep the original kernel for padded widths and large indices.
  if (input.dtype() != DType::kBFloat16 || output.dtype() != DType::kFloat8E4M3 ||
      (col && output.columnwise_data.dtype != DType::kFloat8E4M3) || !aligned(input.data.dptr) ||
      (row && (!aligned(output.data.dptr) || !aligned(output.scale_inv.dptr))) ||
      (col &&
       (!aligned(output.columnwise_data.dptr) || !aligned(output.columnwise_scale_inv.dptr)))) {
    return false;
  }
  if (groups == 0 || groups > INT_MAX - 32 || rows == 0 || cols == 0 || cols % 128 ||
      rows > INT_MAX / cols) {
    return false;
  }
  const size_t m = uniform ? rows / groups : rows;
  if (m > 65535 * 64 || (uniform && (groups > 65535 || rows % groups || m % 128))) return false;
  if (!uniform && (!output.first_dims.dptr || output.first_dims.dtype != DType::kInt64 ||
                   output.first_dims.numel() < groups || !output.tensor_offsets.dptr ||
                   output.tensor_offsets.dtype != DType::kInt64 ||
                   output.tensor_offsets.numel() < groups + 1)) {
    return false;
  }
  if (cuda::sm_arch() != 90 || !getenv<int>("NVTE_V900_MX_GROUP_QUANTIZE", 1)) return false;

  const GroupedInput src{static_cast<const unsigned short*>(input.data.dptr),
                         static_cast<const int64_t*>(output.tensor_offsets.dptr),
                         static_cast<const float*>(noop.data.dptr),
                         output.with_gemm_swizzled_scales};
  const auto* splits = static_cast<const int64_t*>(output.first_dims.dptr);
  auto launch = [&](auto mode) {
    launch_mxfp8<decltype(mode)::value>(
        src, splits, groups, m, cols, m * cols, cols, output.data.dptr, output.columnwise_data.dptr,
        output.scale_inv.dptr, output.columnwise_scale_inv.dptr, stream);
  };
  if (row && col)
    launch(std::integral_constant<Output, Output::kBoth>{});
  else if (row)
    launch(std::integral_constant<Output, Output::kRow>{});
  else
    launch(std::integral_constant<Output, Output::kColumn>{});
  return true;
}
#endif

void v900_mxfp8_quantize_transpose(const void* input, const int64_t* splits, int groups, int rows,
                                   int cols, int group_stride, int row_stride, void* row, void* col,
                                   void* sr, void* sc, cudaStream_t stream) {
#if defined(__HGGCCC__)
  NVTE_CHECK(cuda::sm_arch() == 90, "MXFP8 expert transpose requires V900");
  launch_mxfp8(static_cast<const unsigned short*>(input), splits, groups, rows, cols, group_stride,
               row_stride, row, col, sr, sc, stream);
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
  launch_mxfp8(list, nullptr, groups, rows, cols, 0, cols, row, col, sr, sc, stream);
#else
  NVTE_ERROR("MXFP8 weight list requires the PPU compiler");
#endif
}

}  // namespace transformer_engine::rtc
