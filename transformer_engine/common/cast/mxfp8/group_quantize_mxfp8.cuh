/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file group_quantize_mxfp8.cuh
 *  \brief CUDA kernels to quantize grouped tensors to MXFP8.
 */

#ifndef TRANSFORMER_ENGINE_GROUP_QUANTIZE_MXFP8_CUH_
#define TRANSFORMER_ENGINE_GROUP_QUANTIZE_MXFP8_CUH_

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <transformer_engine/transformer_engine.h>

#include "../../common.h"
#include "../../util/cuda_runtime.h"
#include "../../util/math.h"
#include "../../util/ptx_arch_spec.cuh"
#include "../../utils.cuh"
#include "../core/common.cuh"
#include "swizzle.cuh"

namespace transformer_engine {
namespace dispatch {
namespace mxfp8 {
namespace group_quantize_kernel {

using namespace dispatch::common;

struct DefaultCastConfig {
  static constexpr uint TILE_DIM_Y = 128;
  static constexpr uint TILE_DIM_X = 128;
  static constexpr uint CHUNK_DIM_Y = 128;
  static constexpr uint CHUNK_DIM_X = 128;
  static constexpr uint THREADS_PER_CHUNK = 128;
  static constexpr uint PREFETCH_STAGES = 1;
  static constexpr uint STATIC_PERSISTENT_BLOCKS_PER_SM = 24;
};

template <ShapeRepresentation SHAPE_REP>
struct CastConfig;

// Override only the tuning knobs that differ from DefaultCastConfig. Keeping a specialization for
// every grouped layout lets each kernel configuration evolve independently without duplicating the
// common values.
template <>
struct CastConfig<ShapeRepresentation::SAME_BOTH_DIMS> : DefaultCastConfig {};

template <>
struct CastConfig<ShapeRepresentation::VARYING_FIRST_DIM> : DefaultCastConfig {};

// VARYING_LAST_DIM uses the tensor-local persistent mapper, like VARYING_BOTH_DIMS. It remains a
// separate specialization so it can also be tuned independently if that layout is optimized.
template <>
struct CastConfig<ShapeRepresentation::VARYING_LAST_DIM> : DefaultCastConfig {};

template <>
struct CastConfig<ShapeRepresentation::VARYING_BOTH_DIMS> : DefaultCastConfig {
  static constexpr uint CHUNK_DIM_X = 256;
};

template <ShapeRepresentation SHAPE_REP, typename Config>
struct CastTraitsImpl {
  static constexpr ShapeRepresentation SHAPE_REPRESENTATION = SHAPE_REP;

  // Read the final values through Config so members overridden by a specialization participate in
  // every derived expression below.
  static constexpr uint TILE_DIM_Y = Config::TILE_DIM_Y;
  static constexpr uint TILE_DIM_X = Config::TILE_DIM_X;
  static constexpr uint CHUNK_DIM_Y = Config::CHUNK_DIM_Y;
  static constexpr uint CHUNK_DIM_X = Config::CHUNK_DIM_X;
  static constexpr uint THREADS_PER_CHUNK = Config::THREADS_PER_CHUNK;
  static constexpr uint PREFETCH_STAGES = Config::PREFETCH_STAGES;
  static constexpr uint STATIC_PERSISTENT_BLOCKS_PER_SM = Config::STATIC_PERSISTENT_BLOCKS_PER_SM;

  static constexpr uint SCALE_DIM_Y = 32;
  static constexpr uint SCALE_DIM_X = 32;
  static constexpr uint BUFFS_NUM = PREFETCH_STAGES + 1;
  static constexpr uint PACK_SIZE = 4;
  static constexpr uint WAVES = SCALE_DIM_X / PACK_SIZE;

  static constexpr uint THREADS_X = TILE_DIM_X / SCALE_DIM_X;
  static constexpr uint THREADS_Y = THREADS_PER_CHUNK / THREADS_X;
  static constexpr uint BUFF_DIM_Y = THREADS_Y;
  static constexpr uint BUFF_DIM_X = TILE_DIM_X;
  static constexpr uint BUFF_DIM = BUFF_DIM_Y * BUFF_DIM_X;
  static constexpr uint STAGES_Y = CHUNK_DIM_Y / BUFF_DIM_Y;
  static constexpr uint STAGES_X = CHUNK_DIM_X / TILE_DIM_X;
  static constexpr uint STAGES = STAGES_Y * STAGES_X;

  static_assert(THREADS_X > 0);
  static_assert(THREADS_PER_CHUNK == TILE_DIM_X);
  static_assert(BUFF_DIM_Y == SCALE_DIM_Y);
  static_assert(PREFETCH_STAGES > 0);
  static_assert(STAGES >= PREFETCH_STAGES);
  static_assert(STAGES % BUFFS_NUM == 0,
                "Persistent jobs reset the shared-memory ring and require aligned stage counts");
  static_assert(CHUNK_DIM_Y % BUFF_DIM_Y == 0);
  static_assert(CHUNK_DIM_X % TILE_DIM_X == 0);
  static_assert(CHUNK_DIM_Y % TILE_DIM_Y == 0);
  static_assert(TILE_DIM_Y % BUFF_DIM_Y == 0);
  static_assert(CHUNK_DIM_Y % SCALE_DIM_Y == 0);
  static_assert(TILE_DIM_X % SCALE_DIM_X == 0);
  static_assert(STATIC_PERSISTENT_BLOCKS_PER_SM > 0);
};

template <ShapeRepresentation SHAPE_REP>
struct CastTraits : CastTraitsImpl<SHAPE_REP, CastConfig<SHAPE_REP>> {};

inline size_t get_tile_dim_y(const ShapeRepresentation shape_rep) {
  switch (shape_rep) {
    case ShapeRepresentation::SAME_BOTH_DIMS:
      return CastTraits<ShapeRepresentation::SAME_BOTH_DIMS>::TILE_DIM_Y;
    case ShapeRepresentation::VARYING_FIRST_DIM:
      return CastTraits<ShapeRepresentation::VARYING_FIRST_DIM>::TILE_DIM_Y;
    case ShapeRepresentation::VARYING_LAST_DIM:
      return CastTraits<ShapeRepresentation::VARYING_LAST_DIM>::TILE_DIM_Y;
    case ShapeRepresentation::VARYING_BOTH_DIMS:
      return CastTraits<ShapeRepresentation::VARYING_BOTH_DIMS>::TILE_DIM_Y;
    default:
      NVTE_ERROR("Unsupported grouped tensor shape representation.");
  }
}

struct LaunchConfig {
  size_t work_blocks_X = 0;
  size_t work_blocks_Y = 0;
  size_t same_both_rows = 0;
  dim3 grid;
};

struct alignas(8) DirectVaryingFirstMapperStorage {
  size_t active_elements;
  size_t tensor_id;
  size_t rows;
  size_t tensor_start_offset;
};

template <typename CastTraits>
LaunchConfig get_launch_config(const size_t first_logical_dim, const size_t last_logical_dim,
                               const size_t elts_total, const size_t num_tensors) {
  constexpr ShapeRepresentation shape_rep = CastTraits::SHAPE_REPRESENTATION;
  constexpr size_t TILE_DIM_X = CastTraits::TILE_DIM_X;
  constexpr size_t CHUNK_DIM_Y = CastTraits::CHUNK_DIM_Y;
  constexpr size_t CHUNK_DIM_X = CastTraits::CHUNK_DIM_X;

  LaunchConfig config;
  if constexpr (shape_rep == ShapeRepresentation::SAME_BOTH_DIMS) {
    NVTE_CHECK(first_logical_dim % num_tensors == 0,
               "SAME_BOTH_DIMS requires an equal integral row count per tensor.");
    config.same_both_rows = first_logical_dim / num_tensors;
    config.work_blocks_X = DIVUP(last_logical_dim, CHUNK_DIM_X);
    config.work_blocks_Y = DIVUP(config.same_both_rows, CHUNK_DIM_Y);
    NVTE_CHECK(config.work_blocks_X > 0 && config.work_blocks_Y > 0,
               "SAME_BOTH_DIMS requires non-empty tensors.");

    // Direct tensor-local mapper: one CTA owns one chunk. Linearize the virtual (X, Y, tensor)
    // work grid into the physical X dimension, whose extent is much larger than grid Y/Z.
    config.grid = dim3(config.work_blocks_X * config.work_blocks_Y * num_tensors);
  } else if constexpr (shape_rep == ShapeRepresentation::VARYING_FIRST_DIM) {
    config.work_blocks_X = DIVUP(last_logical_dim, CHUNK_DIM_X);
    config.work_blocks_Y = DIVUP(first_logical_dim, CHUNK_DIM_Y);
    NVTE_CHECK(config.work_blocks_X > 0 && config.work_blocks_Y > 0,
               "VARYING_FIRST_DIM requires a non-empty logical tensor.");

    // Tensor boundaries are TILE_DIM_Y-aligned, so each CTA directly owns one configured chunk
    // in the vertically stacked tensor. Use a linear grid to avoid the smaller grid Y limit.
    config.grid = dim3(config.work_blocks_X * config.work_blocks_Y);
  } else {
    config.work_blocks_Y = 1;
    // Per-tensor dimensions are device-resident. This is a conservative host-side estimate; the
    // kernel derives exact tensor-local work grids.
    config.work_blocks_X = DIVUP(elts_total, CHUNK_DIM_Y * TILE_DIM_X);

    const size_t sm_num = static_cast<size_t>(transformer_engine::cuda::sm_count());
    const size_t static_grid_size = sm_num * CastTraits::STATIC_PERSISTENT_BLOCKS_PER_SM;
    NVTE_CHECK(static_grid_size > 0, "Static persistent grid size must be greater than zero.");

    size_t estimated_work_blocks = DIVUP(config.work_blocks_X * config.work_blocks_Y,
                                         static_cast<size_t>(CastTraits::STAGES_X));
    const size_t requested_workers_per_tensor =
        std::max(static_cast<size_t>(1), static_grid_size / num_tensors);
    const size_t average_work_blocks_per_tensor =
        std::max(static_cast<size_t>(1), DIVUP(estimated_work_blocks, num_tensors));
    const size_t workers_per_tensor =
        std::min(requested_workers_per_tensor, average_work_blocks_per_tensor);
    config.grid = dim3(workers_per_tensor, num_tensors);
  }
  return config;
}

// Number of 1-byte elements that span 32 banks (4-byte each) of shared memory
constexpr uint TOTAL_BANKS_WIDTH = (32 * 4) / 1;  // 128

template <typename CastTraits, bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &), typename IType, typename OType, bool ROWWISE_SCALING,
          bool WITH_GEMM_SWIZZLED_SCALES, bool kIs2DBlockScaling>
__device__ __forceinline__ void process_colwise_stage(
    const size_t buff, const int stage, const size_t tid_X_colwise,
    const size_t scales_offset_Y_colwise, const size_t scales_offset_X_colwise,
    const size_t scale_stride_colwise, const size_t tensor_base_for_scales, const size_t rows,
    const size_t cols, IType *sIn_ptr, IType *sActIn_ptr, IType *sCachedAct_ptr,
    OType *sOutColwise_ptr, e8m0_t *scales_colwise, float &partial_dbias_colwise) {
  constexpr uint BUFFS_NUM = CastTraits::BUFFS_NUM;
  constexpr uint BUFF_DIM_Y = CastTraits::BUFF_DIM_Y;
  constexpr uint BUFF_DIM_X = CastTraits::BUFF_DIM_X;
  constexpr uint SCALE_DIM_Y = CastTraits::SCALE_DIM_Y;

  using IType2 = typename ptx::FPx2<IType>;
  using IType4 = typename ptx::FPx4<IType>;
  using OType4 = typename ptx::FPx4<OType>;
  using IType3D = IType[BUFFS_NUM][BUFF_DIM_Y][BUFF_DIM_X];
  using OType3D = OType[BUFFS_NUM][BUFF_DIM_Y][BUFF_DIM_X];

  const auto &sIn = *reinterpret_cast<const IType3D *>(sIn_ptr);
  const auto &sActIn = *reinterpret_cast<const IType3D *>(sActIn_ptr);
  auto &sCachedAct = *reinterpret_cast<IType3D *>(sCachedAct_ptr);
  auto &sOutColwise = *reinterpret_cast<OType3D *>(sOutColwise_ptr);

  constexpr uint32_t IN_SHMEM_STRIDE = static_cast<uint32_t>(BUFF_DIM_X * sizeof(IType));
  constexpr uint32_t OUT_SHMEM_STRIDE = static_cast<uint32_t>(BUFF_DIM_X * sizeof(OType));

  constexpr bool COMPUTE_ACTIVATIONS = IS_DACT || IS_ACT;
  constexpr bool NO_ACTIVATIONS = !COMPUTE_ACTIVATIONS;
  constexpr bool IS_CACHED_ACT_OP = COMPUTE_ACTIVATIONS && ROWWISE_SCALING;
  constexpr bool FP16_CAST_ONLY = NO_ACTIVATIONS && (!IS_DBIAS) && std::is_same_v<IType, fp16>;
  constexpr bool BF16_CAST_ONLY = NO_ACTIVATIONS && (!IS_DBIAS) && std::is_same_v<IType, bf16>;

  const size_t global_scales_offset_Y = scales_offset_Y_colwise + stage;
  const size_t global_scales_offset_X = scales_offset_X_colwise;

  const bool colwise_scale_is_within_bounds = global_scales_offset_X < cols;

  size_t scale_idx = 0;
  if constexpr (WITH_GEMM_SWIZZLED_SCALES) {
    const size_t tensor_base_row = tensor_base_for_scales / cols;
    const size_t tensor_scales_offset_Y_base = tensor_base_row / SCALE_DIM_Y;
    const size_t cols_padded =
        DIVUP_TO_MULTIPLE(cols, static_cast<size_t>(scale_tensor_alignment_X_colwise));
    const size_t tensor_scales_offset_colwise_base = tensor_base_row * cols_padded / SCALE_DIM_Y;
    const size_t local_scales_offset_Y = global_scales_offset_Y - tensor_scales_offset_Y_base;
    scale_idx = tensor_scales_offset_colwise_base +
                transformer_engine::dispatch::mxfp8::swizzle::gemm_swizzled_scale_idx(
                    global_scales_offset_X, local_scales_offset_Y,
                    DIVUP(rows, static_cast<size_t>(scale_tensor_alignment_Y_rowwise)));
  } else {
    scale_idx = global_scales_offset_Y * scale_stride_colwise + global_scales_offset_X;
  }

  const size_t j = tid_X_colwise;

  if constexpr (BF16_CAST_ONLY) {
    IType4 rIn4x[BUFF_DIM_Y / 4];
    IType2 thread_amax_2x = {static_cast<IType>(0.0f), static_cast<IType>(0.0f)};
#pragma unroll
    for (int i = 0; i < BUFF_DIM_Y; i += 4) {
      const uint32_t src_smem_ptr = __cvta_generic_to_shared(&sIn[buff][i][j]);

      // Load 4x elts S2R and find amax
      asm volatile(
          "{\n"
          ".reg.u32 base_offset, stride; \n\t"
          "mov.u32 base_offset, %2; \n\t"
          "mov.u32 stride, %3; \n\t"
          ".reg.u32 ptr0,ptr1,ptr2,ptr3; \n\t"
          "mad.lo.u32 ptr0, 0, stride, base_offset; \n\t"
          "mad.lo.u32 ptr1, 1, stride, base_offset; \n\t"
          "mad.lo.u32 ptr2, 2, stride, base_offset; \n\t"
          "mad.lo.u32 ptr3, 3, stride, base_offset; \n\t"
          ".reg.b16 x0,x1,x2,x3; \n\t"
          "ld.shared.b16 x0, [ptr0]; \n\t"
          "ld.shared.b16 x1, [ptr1]; \n\t"
          "ld.shared.b16 x2, [ptr2]; \n\t"
          "ld.shared.b16 x3, [ptr3]; \n\t"
          "mov.b64 %0, {x0,x1,x2,x3}; \n\t"
          ".reg.b32 x01,x23; \n\t"
          "mov.b32 x01, {x0,x1}; \n\t"
          "mov.b32 x23, {x2,x3}; \n\t"
          "max.xorsign.abs.bf16x2 x01, x01, x23; \n\t"
          "max.xorsign.abs.bf16x2 %1, %1, x01; \n"
          "}\n"
          : "=l"(reinterpret_cast<uint64_t &>(rIn4x[i / 4])),
            "+r"(reinterpret_cast<uint32_t &>(thread_amax_2x))
          : "r"(src_smem_ptr), "r"(IN_SHMEM_STRIDE));
    }
    float thread_amax =
        static_cast<float>(__hmax(__habs(thread_amax_2x.x), __habs(thread_amax_2x.y)));

    if constexpr (kIs2DBlockScaling) {
      thread_amax = warp_reduce_max_broadcast(thread_amax);
    }

    const e8m0_t biased_exponent =
        ptx::float_to_e8m0(thread_amax * Quantized_Limits<OType>::max_norm_rcp);
    // OOB padded region needs to be zeroed out.
    scales_colwise[scale_idx] =
        colwise_scale_is_within_bounds ? biased_exponent : static_cast<e8m0_t>(0);

    const bf16 block_scale_inverse = ptx::exp2f_rcp<bf16>(biased_exponent);
    const ptx::bf16x2 block_scale_inverse_bf16_x2 = {block_scale_inverse, block_scale_inverse};
#pragma unroll
    for (int i = 0; i < SCALE_DIM_Y; i += 4) {
      OType4 out;
      ptx::mul_cvt_4x(out, rIn4x[i / 4], block_scale_inverse_bf16_x2);

      const uint32_t dst_smem_ptr = __cvta_generic_to_shared(&sOutColwise[buff][i][j]);

      asm volatile(
          "{\n"
          ".reg.u32 base_offset, stride; \n\t"
          "mov.u32 base_offset, %0; \n\t"
          "mov.u32 stride, %1; \n\t"
          ".reg.u32 ptr0,ptr1,ptr2,ptr3; \n\t"
          "mad.lo.u32 ptr0, 0, stride, base_offset; \n\t"
          "mad.lo.u32 ptr1, 1, stride, base_offset; \n\t"
          "mad.lo.u32 ptr2, 2, stride, base_offset; \n\t"
          "mad.lo.u32 ptr3, 3, stride, base_offset; \n\t"
          ".reg.b8 x0,x1,x2,x3; \n\t"
          "mov.b32 {x0,x1,x2,x3}, %2; \n\t"
          "st.shared.b8 [ptr0], x0; \n\t"
          "st.shared.b8 [ptr1], x1; \n\t"
          "st.shared.b8 [ptr2], x2; \n\t"
          "st.shared.b8 [ptr3], x3; \n"
          "}\n" ::"r"(dst_smem_ptr),
          "r"(OUT_SHMEM_STRIDE), "r"(reinterpret_cast<const uint32_t &>(out)));
    }
  } else {
    float rInCompute[BUFF_DIM_Y];
    IType rIn[BUFF_DIM_Y];
    float thread_amax = 0.0f;

    if constexpr (FP16_CAST_ONLY) {
      IType thread_amax_f16 = static_cast<IType>(0.0f);
#pragma unroll
      for (int i = 0; i < BUFF_DIM_Y; ++i) {
        rIn[i] = sIn[buff][i][j];
        thread_amax_f16 = __hmax(thread_amax_f16, __habs(rIn[i]));
      }
      thread_amax = static_cast<float>(thread_amax_f16);
    } else {
#pragma unroll
      for (int i = 0; i < BUFF_DIM_Y; ++i) {
        float elt = static_cast<float>(sIn[buff][i][j]);
        if constexpr (IS_ACT) {
          elt = OP(elt, {});
        }
        if constexpr (IS_DACT) {
          float act_in_elt = static_cast<float>(sActIn[buff][i][j]);
          elt *= OP(act_in_elt, {});
        }
        if constexpr (IS_DBIAS) {
          partial_dbias_colwise += elt;
        }
        if constexpr (!std::is_same_v<IType, float>) {
          elt = static_cast<float>(static_cast<IType>(elt));
        }
        if constexpr (IS_CACHED_ACT_OP) {
          sCachedAct[buff][i][j] = static_cast<IType>(elt);
        }
        thread_amax = fmaxf(thread_amax, fabsf(elt));
        rInCompute[i] = elt;
      }
    }

    if constexpr (kIs2DBlockScaling) {
      thread_amax = warp_reduce_max_broadcast(thread_amax);
    }

    const e8m0_t biased_exponent =
        ptx::float_to_e8m0(thread_amax * Quantized_Limits<OType>::max_norm_rcp);
    // OOB padded region needs to be zeroed out.
    scales_colwise[scale_idx] =
        colwise_scale_is_within_bounds ? biased_exponent : static_cast<e8m0_t>(0);

    const float block_scale_inverse = ptx::exp2f_rcp<float>(biased_exponent);
#pragma unroll
    for (int i = 0; i < SCALE_DIM_Y; ++i) {
      float in;
      if constexpr (FP16_CAST_ONLY) {
        in = static_cast<float>(rIn[i]);
      } else {
        in = rInCompute[i];
      }
      const float scaled_out = in * block_scale_inverse;

      sOutColwise[buff][i][j] = static_cast<OType>(scaled_out);
    }
  }
}

template <typename CastTraits, bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &), typename IType, typename OType, bool COLWISE_SCALING,
          bool WITH_GEMM_SWIZZLED_SCALES, bool kIs2DBlockScaling>
__device__ __forceinline__ void process_rowwise_stage(
    const size_t buff, const size_t stage_offset_Y, const size_t thread_offset_Y_rowwise,
    const size_t thread_offset_X_rowwise, const int bank_group,
    const size_t scales_offset_Y_rowwise, const size_t scales_offset_X_rowwise,
    const size_t scale_stride_rowwise, const bool rowwise_scale_is_within_bounds, const size_t cols,
    IType *sIn_ptr, IType *sActIn_ptr, IType *sCachedAct_ptr, OType *sOutRowwise_ptr,
    e8m0_t *scales_rowwise, float *thread_dbias_rowwise) {
  constexpr uint BUFFS_NUM = CastTraits::BUFFS_NUM;
  constexpr uint BUFF_DIM_Y = CastTraits::BUFF_DIM_Y;
  constexpr uint BUFF_DIM_X = CastTraits::BUFF_DIM_X;
  constexpr uint SCALE_DIM_X = CastTraits::SCALE_DIM_X;
  constexpr uint PACK_SIZE = CastTraits::PACK_SIZE;
  constexpr uint WAVES = CastTraits::WAVES;
  constexpr uint THREADS_X = CastTraits::THREADS_X;
  constexpr uint THREADS_Y = CastTraits::THREADS_Y;

  using IType2 = typename ptx::FPx2<IType>;
  using IType4 = typename ptx::FPx4<IType>;
  using OType2 = typename ptx::FPx2<OType>;
  using OType4 = typename ptx::FPx4<OType>;
  constexpr bool COMPUTE_ACTIVATIONS = IS_DACT || IS_ACT;
  constexpr bool NO_ACTIVATIONS = !COMPUTE_ACTIVATIONS;
  constexpr bool IS_CACHED_ACT_OP = COMPUTE_ACTIVATIONS && COLWISE_SCALING;
  constexpr bool BF16_CAST_ONLY = NO_ACTIVATIONS && (!IS_DBIAS) && std::is_same_v<IType, bf16>;
  constexpr bool FP16_CAST_ONLY = NO_ACTIVATIONS && (!IS_DBIAS) && std::is_same_v<IType, fp16>;
  constexpr bool NON_FP32_CAST_ONLY = BF16_CAST_ONLY || FP16_CAST_ONLY;

  using IType3D = IType[BUFFS_NUM][BUFF_DIM_Y][BUFF_DIM_X];
  using OType3D = OType[BUFFS_NUM][BUFF_DIM_Y][BUFF_DIM_X];

  const auto &sIn = *reinterpret_cast<const IType3D *>(sIn_ptr);
  const auto &sActIn = *reinterpret_cast<const IType3D *>(sActIn_ptr);
  const auto &sCachedAct = *reinterpret_cast<const IType3D *>(sCachedAct_ptr);
  auto &sOutRowwise = *reinterpret_cast<OType3D *>(sOutRowwise_ptr);

  const size_t i = thread_offset_Y_rowwise;
  const size_t tid_Y_rowwise = thread_offset_Y_rowwise;
  const size_t tid_X_rowwise = thread_offset_X_rowwise / SCALE_DIM_X;

  float thread_amax = 0.0f;
  float rInCompute[SCALE_DIM_X];
  Vec<IType, PACK_SIZE> rInCached[WAVES];
  Vec<IType2, PACK_SIZE / 2> rIn[WAVES];
  IType4 rIn4x[WAVES];

  if constexpr (NON_FP32_CAST_ONLY) {
    IType2 thread_amax_2x = {static_cast<IType>(0.0f), static_cast<IType>(0.0f)};
#pragma unroll
    for (int w = 0; w < WAVES; ++w) {
      const size_t swizzled_group_idx = ((w + bank_group) * PACK_SIZE) % SCALE_DIM_X;
      const size_t j = thread_offset_X_rowwise + swizzled_group_idx;
      if constexpr (std::is_same_v<IType, bf16>) {
        const uint32_t src_smem_ptr = __cvta_generic_to_shared(&sIn[buff][i][j]);
        // Load 4x elts S2R and find amax
        asm volatile(
            "{\n"
            "ld.shared.b64 %0, [%2]; \n\t"
            ".reg.b32 x01,x23; \n\t"
            "mov.b64 {x01, x23}, %0; \n\t"
            "max.xorsign.abs.bf16x2 x01, x01, x23; \n\t"
            "max.xorsign.abs.bf16x2 %1, %1, x01; \n"
            "}\n"
            : "=l"(reinterpret_cast<uint64_t &>(rIn4x[w])),
              "+r"(reinterpret_cast<uint32_t &>(thread_amax_2x))
            : "r"(src_smem_ptr));
      } else {
        // rIn[w].load_from(&sIn_ptr[shmem_offset_rowwise]);
        rIn[w].load_from(&sIn[buff][i][j]);
#pragma unroll
        for (int e = 0; e < PACK_SIZE / 2; ++e) {
          ptx::abs_max_2x(thread_amax_2x, thread_amax_2x, rIn[w].data.elt[e]);
        }
      }
    }
    thread_amax = static_cast<float>(__hmax(__habs(thread_amax_2x.x), __habs(thread_amax_2x.y)));
  } else if constexpr (IS_CACHED_ACT_OP) {
    __syncthreads();
    IType2 thread_amax_2x = {static_cast<IType>(0.0f), static_cast<IType>(0.0f)};
#pragma unroll
    for (int w = 0; w < WAVES; ++w) {
      const size_t swizzled_group_idx = ((w + bank_group) * PACK_SIZE) % SCALE_DIM_X;
      const size_t j = thread_offset_X_rowwise + swizzled_group_idx;
      rInCached[w].load_from(&sCachedAct[buff][i][j]);
      if constexpr (std::is_same_v<IType, float>) {
#pragma unroll
        for (int e = 0; e < PACK_SIZE; ++e) {
          thread_amax = fmaxf(thread_amax, fabsf(rInCached[w].data.elt[e]));
        }
      } else {
#pragma unroll
        for (int e = 0; e < PACK_SIZE; e += 2) {
          const IType2 in_cached_2x = {rInCached[w].data.elt[e], rInCached[w].data.elt[e + 1]};
          ptx::abs_max_2x(thread_amax_2x, thread_amax_2x, in_cached_2x);
        }
      }
    }
    if constexpr (!std::is_same_v<IType, float>) {
      thread_amax = static_cast<float>(__hmax(__habs(thread_amax_2x.x), __habs(thread_amax_2x.y)));
    }
  } else {
#pragma unroll
    for (int w = 0; w < WAVES; ++w) {
      const size_t swizzled_group_idx = ((w + bank_group) * PACK_SIZE) % SCALE_DIM_X;
      const size_t j = thread_offset_X_rowwise + swizzled_group_idx;

      Vec<IType, PACK_SIZE> in;
      Vec<IType, PACK_SIZE> act_in;

      in.load_from(&sIn[buff][i][j]);
      if constexpr (IS_DACT) {
        act_in.load_from(&sActIn[buff][i][j]);
      }
#pragma unroll
      for (int e = 0; e < PACK_SIZE; ++e) {
        const int k = w * PACK_SIZE + e;
        float elt = static_cast<float>(in.data.elt[e]);
        if constexpr (IS_ACT) {
          elt = OP(elt, {});
        }
        if constexpr (IS_DACT) {
          float act_in_elt = static_cast<float>(act_in.data.elt[e]);
          elt *= OP(act_in_elt, {});
        }

        if constexpr (IS_DBIAS && (!COLWISE_SCALING)) {
          thread_dbias_rowwise[k] += elt;
        }
        if constexpr (!std::is_same_v<IType, float>) {
          elt = static_cast<float>(static_cast<IType>(elt));
        }
        thread_amax = fmaxf(thread_amax, fabsf(elt));
        rInCompute[k] = elt;
      }
    }
  }

  e8m0_t biased_exponent;
  if constexpr (kIs2DBlockScaling) {
    using AMax2DType = std::conditional_t<NON_FP32_CAST_ONLY, IType, float>;
    __shared__ e8m0_t block_scales_2d[THREADS_X];
    __shared__ AMax2DType block_amax_2d[THREADS_X * THREADS_Y];
    block_amax_2d[tid_X_rowwise * THREADS_Y + tid_Y_rowwise] = static_cast<AMax2DType>(thread_amax);
    __syncthreads();
    if (tid_Y_rowwise == 0) {
      AMax2DType amax_2d = static_cast<AMax2DType>(0.0f);
#pragma unroll
      for (int i = 0; i < THREADS_Y; ++i) {
        if constexpr (std::is_same_v<AMax2DType, float>) {
          amax_2d = fmaxf(amax_2d, block_amax_2d[tid_X_rowwise * THREADS_Y + i]);
        } else {
          amax_2d = __hmax(amax_2d, block_amax_2d[tid_X_rowwise * THREADS_Y + i]);
        }
      }
      block_scales_2d[tid_X_rowwise] =
          ptx::float_to_e8m0(static_cast<float>(amax_2d) * Quantized_Limits<OType>::max_norm_rcp);
    }
    __syncthreads();
    biased_exponent = block_scales_2d[tid_X_rowwise];
  } else {
    biased_exponent = ptx::float_to_e8m0(thread_amax * Quantized_Limits<OType>::max_norm_rcp);
  }
  const size_t stage_scales_offset_Y = scales_offset_Y_rowwise + stage_offset_Y;
  const size_t stage_scales_offset_X = scales_offset_X_rowwise;

  size_t scale_idx = 0;
  if constexpr (WITH_GEMM_SWIZZLED_SCALES) {
    scale_idx = transformer_engine::dispatch::mxfp8::swizzle::gemm_swizzled_scale_idx(
        stage_scales_offset_Y, stage_scales_offset_X,
        DIVUP(cols, static_cast<size_t>(scale_tensor_alignment_X_colwise)));
  } else {
    scale_idx = stage_scales_offset_Y * scale_stride_rowwise + stage_scales_offset_X;
  }
  // OOB padded region needs to be zeroed out.
  scales_rowwise[scale_idx] =
      rowwise_scale_is_within_bounds ? biased_exponent : static_cast<e8m0_t>(0);

  const bf16 block_scale_inverse_bf16 = ptx::exp2f_rcp<bf16>(biased_exponent);
  const ptx::bf16x2 block_scale_inverse_bf16_x2 = {block_scale_inverse_bf16,
                                                   block_scale_inverse_bf16};
  const float block_scale_inverse = ptx::exp2f_rcp<float>(biased_exponent);
  const ptx::floatx2 block_scale_inverse_2x = {block_scale_inverse, block_scale_inverse};

#pragma unroll
  for (int w = 0; w < WAVES; ++w) {
    const size_t swizzled_group_idx = ((w + bank_group) * PACK_SIZE) % SCALE_DIM_X;
    const size_t j = swizzled_group_idx + thread_offset_X_rowwise;

    if constexpr (BF16_CAST_ONLY) {
      uint32_t out_4x = 0;
      OType4 &out = *reinterpret_cast<OType4 *>(&out_4x);
      ptx::mul_cvt_4x(out, rIn4x[w], block_scale_inverse_bf16_x2);

      const uint32_t dst_smem_ptr = __cvta_generic_to_shared(&sOutRowwise[buff][i][j]);
      asm volatile("st.shared.b32 [%0], %1;" : : "r"(dst_smem_ptr), "r"(out_4x));
    } else {
      Vec<OType2, PACK_SIZE / 2> out;
#pragma unroll
      for (int e = 0; e < PACK_SIZE / 2; ++e) {
        IType2 in;
        OType2 &out_pair = reinterpret_cast<OType2 &>(out.data.elt[e]);
        if constexpr (FP16_CAST_ONLY) {
          in = rIn[w].data.elt[e];
        } else if constexpr (IS_CACHED_ACT_OP) {
          in.x = rInCached[w].data.elt[2 * e];
          in.y = rInCached[w].data.elt[2 * e + 1];
        } else {
          const int j = w * PACK_SIZE + 2 * e;
          in.x = rInCompute[j];
          in.y = rInCompute[j + 1];
        }
        ptx::mul_cvt_2x(out_pair, in, block_scale_inverse_2x);
      }
      out.store_to(&sOutRowwise[buff][i][j]);
    }
  }
}

// Row-gather counterpart of prefetch_input_stage. Loads one BUFF_DIM_Y x BUFF_DIM_X stage whose
// row r is row row_index[r] of the dense [*, cols] input (the indices of the chunk are staged in
// shared memory). Negative indices and columns past `cols` are zero-filled, exactly as the TMA
// load zero-fills out-of-bounds elements. Every thread issues 16-byte cp.async copies and
// commits them as one group; the consumer waits with cp.async.wait_group.
template <typename IType, size_t BUFF_DIM_Y, size_t BUFF_DIM_X, size_t THREADS>
__device__ __forceinline__ void gather_input_stage(IType *in_sh, const IType *const gather_input,
                                                   const int32_t *const s_row_index,
                                                   const size_t stage_offset_Y,
                                                   const size_t global_offset_X,
                                                   const size_t cols) {
  constexpr size_t COPY_BYTES = 16;
  constexpr size_t ELTS_PER_COPY = COPY_BYTES / sizeof(IType);
  constexpr size_t COPIES_PER_ROW = BUFF_DIM_X / ELTS_PER_COPY;
  constexpr size_t COPIES = BUFF_DIM_Y * COPIES_PER_ROW;
  static_assert(BUFF_DIM_X % ELTS_PER_COPY == 0);
  static_assert(COPIES % THREADS == 0);
#pragma unroll
  for (size_t c = threadIdx.x; c < COPIES; c += THREADS) {
    const size_t r = c / COPIES_PER_ROW;
    const size_t x = (c % COPIES_PER_ROW) * ELTS_PER_COPY;
    const int32_t src_row = s_row_index[stage_offset_Y + r];
    const size_t col = global_offset_X + x;
    // cols is a multiple of ELTS_PER_COPY, so a copy is either fully in or fully out of bounds.
    const bool valid = (src_row >= 0) && (col < cols);
    const IType *src =
        valid ? gather_input + static_cast<size_t>(src_row) * cols + col : gather_input;
    const uint32_t dst = __cvta_generic_to_shared(&in_sh[r * BUFF_DIM_X + x]);
    const uint32_t src_bytes = valid ? static_cast<uint32_t>(COPY_BYTES) : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "r"(src_bytes)
                 : "memory");
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <typename CastTraits, bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &), typename IType, typename OType,
          ScalingType SCALING_TYPE, bool WITH_GEMM_SWIZZLED_SCALES, bool kIs2DBlockScaling,
          bool WITH_ROW_GATHER = false>
__global__ void __launch_bounds__(CastTraits::THREADS_PER_CHUNK) group_quantize_mxfp8_kernel(
    const __grid_constant__ CUtensorMap tensor_map_input_static,
    const __grid_constant__ CUtensorMap tensor_map_act_input_static,
    const __grid_constant__ CUtensorMap tensor_map_output_rowwise_static,
    const __grid_constant__ CUtensorMap tensor_map_output_colwise_static, const size_t num_tensors,
    const size_t first_logical_dim, const size_t last_logical_dim, const size_t same_both_rows,
    const int64_t *const __restrict__ offsets_ptr, const int64_t *const __restrict__ first_dims_ptr,
    const int64_t *const __restrict__ last_dims_ptr, e8m0_t *const __restrict__ scales_rowwise_ptr,
    e8m0_t *const __restrict__ scales_colwise_ptr, const float *__restrict__ noop,
    float *const __restrict__ dbias_workspace, float *const __restrict__ amax_ptr,
    const size_t work_blocks_X, const size_t work_blocks_Y, const GroupedTmaStorageView storage,
    const IType *const __restrict__ gather_input_ptr,
    const int32_t *const __restrict__ row_index_ptr) {
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  constexpr uint SCALE_DIM_Y = CastTraits::SCALE_DIM_Y;
  constexpr uint SCALE_DIM_X = CastTraits::SCALE_DIM_X;
  constexpr uint PREFETCH_STAGES = CastTraits::PREFETCH_STAGES;
  constexpr uint BUFFS_NUM = CastTraits::BUFFS_NUM;
  constexpr uint PACK_SIZE = CastTraits::PACK_SIZE;
  constexpr uint WAVES = CastTraits::WAVES;
  constexpr uint CHUNK_DIM_Y = CastTraits::CHUNK_DIM_Y;
  constexpr uint CHUNK_DIM_X = CastTraits::CHUNK_DIM_X;
  constexpr uint TILE_DIM_Y = CastTraits::TILE_DIM_Y;
  constexpr uint TILE_DIM_X = CastTraits::TILE_DIM_X;
  constexpr uint THREADS_X = CastTraits::THREADS_X;
  constexpr uint THREADS_Y = CastTraits::THREADS_Y;
  constexpr uint BUFF_DIM_Y = CastTraits::BUFF_DIM_Y;
  constexpr uint BUFF_DIM_X = CastTraits::BUFF_DIM_X;
  constexpr uint BUFF_DIM = CastTraits::BUFF_DIM;
  constexpr uint STAGES_X = CastTraits::STAGES_X;
  constexpr uint THREADS_PER_BANK = TOTAL_BANKS_WIDTH / SCALE_DIM_X;

  constexpr bool COMPUTE_ACTIVATIONS = IS_DACT || IS_ACT;
  constexpr bool NO_ACTIVATIONS = !COMPUTE_ACTIVATIONS;

  if constexpr (NO_ACTIVATIONS && !IS_DBIAS) {
    if (noop != nullptr && noop[0] == 1.0f) {
      return;
    }
  }

  const size_t *const rows_map = storage.rows;
  const size_t *const cols_map = storage.cols;
  const size_t *const offsets_map = storage.offsets;
  const CUtensorMap *const input_maps = storage.input;
  const CUtensorMap *const act_input_maps = storage.act_input;
  const CUtensorMap *const rowwise_maps = storage.output_rowwise;
  const CUtensorMap *const colwise_maps = storage.output_colwise;

  constexpr bool ROWWISE_SCALING =
      (SCALING_TYPE == ScalingType::ROWWISE) || (SCALING_TYPE == ScalingType::BIDIMENSIONAL);
  constexpr bool COLWISE_SCALING =
      (SCALING_TYPE == ScalingType::COLWISE) || (SCALING_TYPE == ScalingType::BIDIMENSIONAL);

  constexpr ShapeRepresentation shape_rep = CastTraits::SHAPE_REPRESENTATION;
  constexpr bool use_direct_same_both_mapper = (shape_rep == SAME_BOTH_DIMS);
  constexpr bool use_direct_varying_first_mapper = (shape_rep == VARYING_FIRST_DIM);
  constexpr bool use_direct_mapper = use_direct_same_both_mapper || use_direct_varying_first_mapper;
  constexpr bool is_single_tensor = (shape_rep == SAME_BOTH_DIMS || shape_rep == VARYING_FIRST_DIM);
  static_assert(!WITH_ROW_GATHER || (use_direct_mapper && NO_ACTIVATIONS && !IS_DBIAS),
                "Row gather supports only cast-only quantization of single-tensor layouts.");

  const bool leading_thread = (threadIdx.x == 0);
  // Keep mapper metadata separate from dynamic shared memory. The latter is the destination of
  // asynchronous TMA loads and may be overwritten before every warp has consumed the metadata.
  __shared__ DirectVaryingFirstMapperStorage direct_mapper_storage;
  // Row gather: source row of every row of this CTA's chunk.
  __shared__ int32_t gather_row_index[WITH_ROW_GATHER ? CHUNK_DIM_Y : 1];

  if constexpr (use_direct_varying_first_mapper) {
    // Validate every tensor boundary, including groups larger than one CTA.
    if (blockIdx.x == 0) {
      for (size_t tensor_id = threadIdx.x; tensor_id < num_tensors; tensor_id += blockDim.x) {
        get_tensor_rows_num<ShapeRepresentation::VARYING_FIRST_DIM>(tensor_id, first_logical_dim,
                                                                    first_dims_ptr, num_tensors);
      }
    }
  }

  // Decode the linear direct-mapper grid once per CTA. Valid CUDA grid extents fit in uint, which
  // also keeps this one-time coordinate calculation in 32-bit arithmetic.
  [[maybe_unused]] uint direct_block_id_X = 0;
  [[maybe_unused]] uint direct_block_id_Y = 0;
  [[maybe_unused]] uint direct_tensor_id = 0;
  if constexpr (use_direct_mapper) {
    const uint direct_blocks_X = static_cast<uint>(work_blocks_X);
    const uint tensor_block_id = blockIdx.x / direct_blocks_X;
    direct_block_id_X = blockIdx.x - tensor_block_id * direct_blocks_X;
    if constexpr (use_direct_same_both_mapper) {
      const uint direct_blocks_Y = static_cast<uint>(work_blocks_Y);
      direct_tensor_id = tensor_block_id / direct_blocks_Y;
      direct_block_id_Y = tensor_block_id - direct_tensor_id * direct_blocks_Y;
    } else {
      direct_block_id_Y = tensor_block_id;
    }
  }

  const size_t tid_Y_rowwise = threadIdx.x / THREADS_X;
  const size_t tid_X_rowwise = threadIdx.x % THREADS_X;
  const size_t tid_Y_colwise = 0;
  const size_t tid_X_colwise = threadIdx.x;

  const size_t thread_offset_Y_rowwise = tid_Y_rowwise;
  const size_t thread_offset_X_rowwise = tid_X_rowwise * SCALE_DIM_X;

  // helps resolving bank conflicts in shmem
  const int thread_lane = threadIdx.x % THREADS_PER_WARP;
  const int bank_group = thread_lane / THREADS_PER_BANK;

  constexpr size_t buff_elems = BUFF_DIM_Y * BUFF_DIM_X;
  constexpr size_t buff_elems_total = BUFFS_NUM * buff_elems;
  constexpr size_t buff_size_aligned_in =
      DIVUP_TO_MULTIPLE(buff_elems_total * sizeof(IType), TMA_SHMEM_ALIGNMENT);
  constexpr size_t buff_size_aligned_out =
      DIVUP_TO_MULTIPLE(buff_elems_total * sizeof(OType), TMA_SHMEM_ALIGNMENT);

  constexpr size_t elt_input_mem = buff_size_aligned_in;
  constexpr size_t act_input_mem = (IS_DACT ? buff_size_aligned_in : 0);
  constexpr size_t in_mem = elt_input_mem + act_input_mem;

  constexpr size_t out_mem_rowwise = (ROWWISE_SCALING ? buff_size_aligned_out : 0);

  // The destination shared memory buffer of a bulk tensor operation should be 16-byte aligned
  extern __shared__ char dynamic_shmem[];
  char *dshmem = align_up(dynamic_shmem, TMA_SHMEM_ALIGNMENT);

  // The destination shared memory buffer of a bulk tensor operation should be 16-byte aligned
  IType *sIn_ptr = reinterpret_cast<IType *>(dshmem);
  IType *sActIn_ptr = reinterpret_cast<IType *>(dshmem + elt_input_mem);

  OType *sOutRowwise_ptr = reinterpret_cast<OType *>(dshmem + in_mem);
  OType *sOutColwise_ptr = reinterpret_cast<OType *>(dshmem + in_mem + out_mem_rowwise);
  IType *sCachedAct_ptr = sIn_ptr;  // sIn_ptr is used as a cache buffer

  constexpr size_t shmem_buff_size = (IS_DACT ? 2 : 1) * buff_size_aligned_in / BUFFS_NUM;

  if constexpr (use_direct_varying_first_mapper) {
    // logical_shape may describe graph-safe capacity beyond the active tensors. Resolve the
    // active tail once per CTA and reject it before initializing TMA barriers. Cache the
    // exceptional colwise-swizzled tensor metadata in dedicated static shared memory.
    const size_t block_offset_Y = direct_block_id_Y * CHUNK_DIM_Y;
    const size_t tensor_offset = block_offset_Y * last_logical_dim;
    if (leading_thread) {
      const size_t active_elements = static_cast<size_t>(offsets_ptr[num_tensors]);
      direct_mapper_storage.active_elements = active_elements;
      if constexpr (WITH_GEMM_SWIZZLED_SCALES && COLWISE_SCALING) {
        if (tensor_offset < active_elements) {
          const size_t mapped_tensor_id =
              find_tensor_from_offsets(offsets_ptr, num_tensors, tensor_offset);
          direct_mapper_storage.tensor_id = mapped_tensor_id;
          direct_mapper_storage.rows = static_cast<size_t>(first_dims_ptr[mapped_tensor_id]);
          direct_mapper_storage.tensor_start_offset =
              static_cast<size_t>(offsets_ptr[mapped_tensor_id]);
        }
      }
    }
    __syncthreads();
    if (tensor_offset >= direct_mapper_storage.active_elements) {
      return;
    }
  }

  size_t total_work_blocks = 1;
  size_t launch_block_id = 0;
  size_t static_grid_size = 1;

  size_t fixed_tensor_id = 0;
  size_t fixed_rows = 0;
  size_t fixed_cols = 0;
  size_t fixed_tensor_base = 0;
  size_t fixed_blocks_X = 0;
  if constexpr (!use_direct_mapper) {
    total_work_blocks = work_blocks_X * work_blocks_Y;
    launch_block_id = blockIdx.y * gridDim.x + blockIdx.x;
    static_grid_size = gridDim.x * gridDim.y;

    if constexpr (!is_single_tensor) {
      fixed_tensor_id = blockIdx.y;
      if (fixed_tensor_id >= num_tensors) {
        return;
      }
      fixed_rows = rows_map[fixed_tensor_id];
      fixed_cols = cols_map[fixed_tensor_id];
      fixed_tensor_base = offsets_map[fixed_tensor_id];
      if (fixed_rows == 0 || fixed_cols == 0) {
        return;
      }
      fixed_blocks_X = DIVUP(fixed_cols, static_cast<size_t>(CHUNK_DIM_X));
      const size_t fixed_blocks_Y = DIVUP(fixed_rows, static_cast<size_t>(CHUNK_DIM_Y));
      total_work_blocks = fixed_blocks_X * fixed_blocks_Y;
      launch_block_id = blockIdx.x;
      static_grid_size = gridDim.x;
    }
  }

  size_t current_block_id = 0;

  if constexpr (!use_direct_mapper) {
    current_block_id = launch_block_id;

    // In persistent mode, physical CTAs iterate over chunks via grid-stride.
    if (current_block_id >= total_work_blocks) {
      return;
    }
  }

  int IN_buff_readable_parity[BUFFS_NUM] = {0};

  bool job_finished = false;
  size_t last_acquired_tensor_id = num_tensors;

  __shared__ uint64_t IN_buff_readable_mbar[BUFFS_NUM];
  // Initialize barriers shared by the entire CTA:
  // - IN_buff_readable_mbar tracks per-buffer TMA global->shared completion.
  initialize_barriers<BUFFS_NUM, 1>(IN_buff_readable_mbar, leading_thread);

  // Process one direct SAME_BOTH_DIMS/VARYING_FIRST_DIM chunk, or iterate persistent jobs for
  // layouts that need tensor-local TMA descriptors.
  while (!job_finished) {
    size_t tensor_id = fixed_tensor_id;
    size_t rows = fixed_rows;
    size_t cols = fixed_cols;
    size_t tensor_base = fixed_tensor_base;
    size_t block_id_Y = 0;
    size_t block_id_X = 0;
    size_t block_offset_Y = 0;
    size_t block_offset_X = 0;
    size_t tensor_offset_Y = 0;
    size_t tensor_start_offset = fixed_tensor_base;

    if constexpr (use_direct_same_both_mapper) {
      // SAME_BOTH_DIMS is represented by one vertically stacked TMA tensor. The launch grid is
      // linearized in the same order as the virtual CUDA grid: X, then Y, then tensor.
      tensor_id = direct_tensor_id;
      rows = same_both_rows;
      cols = last_logical_dim;
      block_id_Y = direct_block_id_Y;
      block_id_X = direct_block_id_X;
      tensor_offset_Y = block_id_Y * CHUNK_DIM_Y;
      tensor_start_offset = tensor_id * rows * cols;
      block_offset_Y = tensor_id * rows + tensor_offset_Y;
      block_offset_X = block_id_X * CHUNK_DIM_X;
    } else if constexpr (use_direct_varying_first_mapper) {
      // Tensor boundaries are aligned to TILE_DIM_Y and the common K makes data and compact
      // scales contiguous. Therefore the hot path can address the vertically stacked group
      // directly, without decode_job/decode_block or follower CTAs.
      rows = first_logical_dim;
      cols = last_logical_dim;
      block_id_Y = direct_block_id_Y;
      block_id_X = direct_block_id_X;
      block_offset_Y = block_id_Y * CHUNK_DIM_Y;
      block_offset_X = block_id_X * CHUNK_DIM_X;
      tensor_offset_Y = block_offset_Y;
      tensor_start_offset = 0;

      if constexpr (WITH_GEMM_SWIZZLED_SCALES && COLWISE_SCALING) {
        // Colwise GEMM-swizzled scale indices restart at each tensor and depend on M_i.
        // The leading thread decoded this exceptional metadata before barrier initialization.
        tensor_id = direct_mapper_storage.tensor_id;
        rows = direct_mapper_storage.rows;
        tensor_start_offset = direct_mapper_storage.tensor_start_offset;
        tensor_offset_Y = block_offset_Y - tensor_start_offset / cols;
      }
    } else {
      block_id_Y = current_block_id / fixed_blocks_X;
      block_id_X = current_block_id - block_id_Y * fixed_blocks_X;
      block_offset_Y = block_id_Y * CHUNK_DIM_Y;
      block_offset_X = block_id_X * CHUNK_DIM_X;
      tensor_offset_Y = block_offset_Y;
    }

    const size_t scale_alignment_X_rowwise = static_cast<size_t>(scale_tensor_alignment_X_rowwise);
    const size_t scale_alignment_X_colwise = static_cast<size_t>(scale_tensor_alignment_X_colwise);

    const size_t scale_stride_rowwise =
        DIVUP_TO_MULTIPLE(DIVUP(cols, static_cast<size_t>(SCALE_DIM_X)), scale_alignment_X_rowwise);
    const size_t scale_stride_colwise = DIVUP_TO_MULTIPLE(cols, scale_alignment_X_colwise);

    // When is single tensor:
    // - tensor_base_for_scales: offset of this tensor in the whole grouped tensor
    // - scales_rowwise & scales_colwise: points to the scale of the whole grouped tensor
    // When not single tensor:
    // - tensor_base_for_scales: 0
    // - scales_rowwise & scales_colwise: points to the scale of this tensor
    const size_t tensor_base_for_scales = is_single_tensor ? tensor_start_offset : 0;
    e8m0_t *const scales_rowwise =
        scales_rowwise_ptr + (is_single_tensor ? 0 : tensor_base / SCALE_DIM_X);
    e8m0_t *const scales_colwise =
        scales_colwise_ptr + (is_single_tensor ? 0 : tensor_base / SCALE_DIM_Y);

    const size_t scales_block_offset_Y_rowwise = block_offset_Y;
    const size_t scales_block_offset_X_rowwise = block_id_X * CHUNK_DIM_X / SCALE_DIM_X;
    const size_t scales_block_offset_Y_colwise = block_offset_Y / SCALE_DIM_Y;
    const size_t scales_block_offset_X_colwise = block_id_X * CHUNK_DIM_X;

    const size_t scales_offset_Y_rowwise = scales_block_offset_Y_rowwise + tid_Y_rowwise;
    const size_t scales_offset_X_rowwise = scales_block_offset_X_rowwise + tid_X_rowwise;
    const size_t scales_offset_Y_colwise = scales_block_offset_Y_colwise + tid_Y_colwise;
    const size_t scales_offset_X_colwise = scales_block_offset_X_colwise + tid_X_colwise;

    const size_t dbias_offset_Y = block_offset_Y / TILE_DIM_Y;

    const CUtensorMap &tensor_map_input =
        is_single_tensor ? tensor_map_input_static : input_maps[tensor_id];
    const CUtensorMap &tensor_map_act_input =
        is_single_tensor ? tensor_map_act_input_static : act_input_maps[tensor_id];
    const CUtensorMap &tensor_map_output_rowwise =
        is_single_tensor ? tensor_map_output_rowwise_static : rowwise_maps[tensor_id];
    const CUtensorMap &tensor_map_output_colwise =
        is_single_tensor ? tensor_map_output_colwise_static : colwise_maps[tensor_id];

    if (leading_thread && (!is_single_tensor) && (last_acquired_tensor_id != tensor_id)) {
      fence_acquire_tensormap(&tensor_map_input);
      if constexpr (COMPUTE_ACTIVATIONS) {
        fence_acquire_tensormap(&tensor_map_act_input);
      }
      if constexpr (ROWWISE_SCALING) {
        fence_acquire_tensormap(&tensor_map_output_rowwise);
      }
      if constexpr (COLWISE_SCALING) {
        fence_acquire_tensormap(&tensor_map_output_colwise);
      }
      last_acquired_tensor_id = tensor_id;
    }
    if constexpr (WITH_ROW_GATHER) {
      // Rows past the logical first dimension read as zeros, like the TMA load's OOB fill.
      for (size_t r = threadIdx.x; r < CHUNK_DIM_Y; r += CastTraits::THREADS_PER_CHUNK) {
        const size_t global_row = block_offset_Y + r;
        gather_row_index[r] = global_row < first_logical_dim ? row_index_ptr[global_row] : -1;
      }
    }
    __syncthreads();

    int buff_in = 0;
    size_t chunk_rows = CHUNK_DIM_Y;
    // SAME_BOTH_DIMS tensors may end mid-chunk, so stop there instead of running into the next
    // tensor or past the end of the group.
    if constexpr (use_direct_same_both_mapper || (CHUNK_DIM_Y > TILE_DIM_Y)) {
      chunk_rows = min(static_cast<size_t>(CHUNK_DIM_Y), rows - tensor_offset_Y);
    }
    const size_t chunk_cols = min(static_cast<size_t>(CHUNK_DIM_X), cols - block_offset_X);
    const int stages_Y = static_cast<int>(DIVUP(chunk_rows, static_cast<size_t>(BUFF_DIM_Y)));
    const int stages_X = static_cast<int>(DIVUP(chunk_cols, static_cast<size_t>(TILE_DIM_X)));
    const int stages = stages_X * stages_Y;

    // Prime the pipeline with the first PREFETCH_STAGES slices of the current block.
#pragma unroll
    for (int stage = 0; stage < PREFETCH_STAGES; ++stage) {
      const size_t buff = stage;
      const size_t stage_Y = stage % stages_Y;
      const size_t stage_X = stage / stages_Y;
      const size_t stage_offset_Y = stage_Y * BUFF_DIM_Y;
      const size_t stage_offset_X = stage_X * TILE_DIM_X;
      const size_t global_offset_Y = block_offset_Y + stage_offset_Y;
      const size_t global_offset_X = block_offset_X + stage_offset_X;
      const size_t buff_offset = buff * BUFF_DIM;
      uint64_t *barrier = &IN_buff_readable_mbar[buff];
      if constexpr (WITH_ROW_GATHER) {
        gather_input_stage<IType, BUFF_DIM_Y, BUFF_DIM_X, CastTraits::THREADS_PER_CHUNK>(
            &sIn_ptr[buff_offset], gather_input_ptr, gather_row_index, stage_offset_Y,
            global_offset_X, cols);
      } else {
        prefetch_input_stage<IType, IS_DACT>(sIn_ptr, sActIn_ptr, tensor_map_input,
                                             tensor_map_act_input, global_offset_X, global_offset_Y,
                                             buff_offset, shmem_buff_size, barrier, leading_thread);
      }
    }

    float partial_dbias_colwise[STAGES_X] = {0.0f};
    float thread_dbias_rowwise[STAGES_X][SCALE_DIM_X];
    if constexpr (IS_DBIAS) {
#pragma unroll
      for (int stage_X = 0; stage_X < STAGES_X; ++stage_X) {
#pragma unroll
        for (int j = 0; j < SCALE_DIM_X; ++j) {
          thread_dbias_rowwise[stage_X][j] = 0.0f;
        }
      }
    }

    // Process the tensor-local part of the configured chunk. Each horizontal tile is
    // traversed vertically in 32x128 stages before moving in the X dimension.
#pragma unroll
    for (int stage = 0; stage < stages; ++stage) {
      const size_t stage_Y = stage % stages_Y;
      const size_t stage_X = stage / stages_Y;
      const size_t stage_offset_Y = stage_Y * BUFF_DIM_Y;
      const size_t stage_offset_X = stage_X * TILE_DIM_X;
      if (stage < stages - PREFETCH_STAGES) {
        const size_t next_prefetch_buff = (buff_in + PREFETCH_STAGES) % BUFFS_NUM;
        const size_t next_prefetch_stage = stage + PREFETCH_STAGES;
        const size_t next_prefetch_stage_Y = next_prefetch_stage % stages_Y;
        const size_t next_prefetch_stage_X = next_prefetch_stage / stages_Y;
        const size_t next_prefetch_stage_offset_Y = next_prefetch_stage_Y * BUFF_DIM_Y;
        const size_t next_prefetch_stage_offset_X = next_prefetch_stage_X * TILE_DIM_X;

        const size_t global_offset_Y = block_offset_Y + next_prefetch_stage_offset_Y;
        const size_t global_offset_X = block_offset_X + next_prefetch_stage_offset_X;
        const size_t next_prefetch_buff_offset = next_prefetch_buff * BUFF_DIM;

        uint64_t *barrier = &IN_buff_readable_mbar[next_prefetch_buff];
        if constexpr (WITH_ROW_GATHER) {
          gather_input_stage<IType, BUFF_DIM_Y, BUFF_DIM_X, CastTraits::THREADS_PER_CHUNK>(
              &sIn_ptr[next_prefetch_buff_offset], gather_input_ptr, gather_row_index,
              next_prefetch_stage_offset_Y, global_offset_X, cols);
        } else {
          prefetch_input_stage<IType, IS_DACT>(
              sIn_ptr, sActIn_ptr, tensor_map_input, tensor_map_act_input, global_offset_X,
              global_offset_Y, next_prefetch_buff_offset, shmem_buff_size, barrier, leading_thread);
        }
      }

      if constexpr (WITH_ROW_GATHER) {
        // Wait for this stage's copies; the next stage's group may stay in flight. The
        // __syncthreads() below publishes every thread's copies to the whole CTA.
        if (stage < stages - PREFETCH_STAGES) {
          asm volatile("cp.async.wait_group %0;\n" ::"n"(PREFETCH_STAGES) : "memory");
        } else {
          asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
      } else {
        ptx::mbarrier_wait_parity_acquire_cta_shared_cta(&IN_buff_readable_mbar[buff_in],
                                                         IN_buff_readable_parity[buff_in]);
        IN_buff_readable_parity[buff_in] ^= 1;
      }

      // Bulk async-groups are per-thread. Only the leading thread issues and commits the TMA
      // stores, so it is also the only thread whose wait observes their completion. Hand that
      // completion off to every cooperative writer before the output ring buffer is reused.
      if (leading_thread) {
        ptx::cp_async_bulk_wait_group_read<PREFETCH_STAGES>();
      }
      __syncthreads();

      const size_t buff = buff_in;
      const size_t stage_scales_offset_X_rowwise =
          scales_offset_X_rowwise + stage_X * TILE_DIM_X / SCALE_DIM_X;
      const size_t stage_scales_offset_X_colwise = scales_offset_X_colwise + stage_X * TILE_DIM_X;
      const bool rowwise_scale_is_within_bounds =
          stage_scales_offset_X_rowwise * SCALE_DIM_X < cols;
      if constexpr (COLWISE_SCALING) {
        process_colwise_stage<CastTraits, IS_DBIAS, IS_DACT, IS_ACT, ParamOP, OP, IType, OType,
                              ROWWISE_SCALING, WITH_GEMM_SWIZZLED_SCALES, kIs2DBlockScaling>(
            buff, stage_Y, tid_X_colwise, scales_offset_Y_colwise, stage_scales_offset_X_colwise,
            scale_stride_colwise, tensor_base_for_scales, rows, cols, sIn_ptr, sActIn_ptr,
            sCachedAct_ptr, sOutColwise_ptr, scales_colwise, partial_dbias_colwise[stage_X]);
      }

      if constexpr (ROWWISE_SCALING) {
        process_rowwise_stage<CastTraits, IS_DBIAS, IS_DACT, IS_ACT, ParamOP, OP, IType, OType,
                              COLWISE_SCALING, WITH_GEMM_SWIZZLED_SCALES, kIs2DBlockScaling>(
            buff, stage_offset_Y, thread_offset_Y_rowwise, thread_offset_X_rowwise, bank_group,
            scales_offset_Y_rowwise, stage_scales_offset_X_rowwise, scale_stride_rowwise,
            rowwise_scale_is_within_bounds, cols, sIn_ptr, sActIn_ptr, sCachedAct_ptr,
            sOutRowwise_ptr, scales_rowwise, thread_dbias_rowwise[stage_X]);
      }

      ptx::fence_proxy_async_shared_cta();
      __syncthreads();

      // Publish the stage from shared memory into global outputs via TMA.
      const size_t global_offset_Y = block_offset_Y + stage_offset_Y;
      const size_t global_offset_X = block_offset_X + stage_offset_X;
      const size_t buff_offset = buff * BUFF_DIM;
      store_output_stage<OType, ROWWISE_SCALING, COLWISE_SCALING>(
          sOutRowwise_ptr, sOutColwise_ptr, tensor_map_output_rowwise, tensor_map_output_colwise,
          global_offset_X, global_offset_Y, buff_offset, leading_thread);

      buff_in = (buff_in + 1) % BUFFS_NUM;
    }

    if constexpr (IS_DBIAS) {
      if (is_single_tensor) {
        if constexpr (!COLWISE_SCALING) {
          ptx::cp_async_bulk_wait_group_read<0>();
          __syncthreads();
        }

        float *partial_dbias_rowwise = reinterpret_cast<float *>(dshmem);
        for (int stage_X = 0; stage_X < stages_X; ++stage_X) {
          float thread_partial_dbias = 0.0f;
          if constexpr (COLWISE_SCALING) {
            thread_partial_dbias = partial_dbias_colwise[stage_X];
          } else {
            constexpr size_t DBIAS_BUFF_WIDTH = THREADS_X * (SCALE_DIM_X + 1);

            const size_t shmem_thread_offset =
                tid_Y_rowwise * DBIAS_BUFF_WIDTH + tid_X_rowwise * (SCALE_DIM_X + 1);
#pragma unroll
            for (int w = 0; w < WAVES; ++w) {
              const size_t swizzled_group_idx = ((w + bank_group) * PACK_SIZE) % SCALE_DIM_X;
              const size_t swizzled_group_offset = shmem_thread_offset + swizzled_group_idx;
#pragma unroll
              for (int e = 0; e < PACK_SIZE; ++e) {
                const size_t j = w * PACK_SIZE + e;
                const size_t shmem_elt_idx = swizzled_group_offset + e;
                partial_dbias_rowwise[shmem_elt_idx] = thread_dbias_rowwise[stage_X][j];
              }
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < THREADS_Y; ++i) {
              const int scaling_block = threadIdx.x / SCALE_DIM_X;
              thread_partial_dbias +=
                  partial_dbias_rowwise[i * DBIAS_BUFF_WIDTH + threadIdx.x + scaling_block];
            }
            __syncthreads();
          }
          const size_t dbias_offset_X = block_offset_X + stage_X * TILE_DIM_X + threadIdx.x;
          const size_t dbias_idx = dbias_offset_Y * cols + dbias_offset_X;
          if (dbias_offset_X < cols) {
            dbias_workspace[dbias_idx] = thread_partial_dbias;
            if constexpr (use_direct_same_both_mapper && (CHUNK_DIM_Y > TILE_DIM_Y)) {
              // The reduction workspace is still laid out at TILE_DIM_Y granularity. This CTA
              // accumulates the whole taller chunk into its first row, so clear the rows that
              // previously belonged to follower CTAs.
              const int dbias_rows_in_chunk =
                  static_cast<int>(DIVUP(chunk_rows, static_cast<size_t>(TILE_DIM_Y)));
#pragma unroll
              for (int dbias_row = 1; dbias_row < dbias_rows_in_chunk; ++dbias_row) {
                dbias_workspace[(dbias_offset_Y + dbias_row) * cols + dbias_offset_X] = 0.0f;
              }
            }
          }
        }
      }
    }

    if constexpr (use_direct_mapper) {
      job_finished = true;
    } else {
      current_block_id += static_grid_size;
      job_finished = current_block_id >= total_work_blocks;
    }
  }

  // Drain every TMA store before the CTA releases its shared-memory source buffers.
  if (leading_thread) {
    ptx::cp_async_bulk_wait_group();
  }
  __syncthreads();

  destroy_barriers<BUFFS_NUM>(IN_buff_readable_mbar, leading_thread);
#endif  // #if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
}
}  // namespace group_quantize_kernel

template <bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &)>
void group_quantize(const GroupedTensor *input, const GroupedTensor *activations,
                    const Tensor *noop, GroupedTensor *output, GroupedTensor *dbias,
                    Tensor *workspace, const QuantizationConfig *quant_config,
                    cudaStream_t stream) {
  using namespace group_quantize_kernel;

  checkCuDriverContext(stream);
  CheckNoopTensor(*noop, "cast_noop");

  const bool use_rowwise_scaling = output->has_data();
  const bool use_colwise_scaling = output->has_columnwise_data();
  NVTE_CHECK(use_rowwise_scaling || use_colwise_scaling,
             "Either rowwise or columnwise output data need to be allocated.");

  ScalingType scaling_type = ScalingType::BIDIMENSIONAL;
  if (!use_colwise_scaling) {
    scaling_type = ScalingType::ROWWISE;
  } else if (!use_rowwise_scaling) {
    scaling_type = ScalingType::COLWISE;
  }

  ShapeRepresentation shape_rep = ShapeRepresentation::SAME_BOTH_DIMS;
  if (output->all_same_shape()) {
    shape_rep = ShapeRepresentation::SAME_BOTH_DIMS;
  } else if (output->all_same_first_dim()) {
    shape_rep = ShapeRepresentation::VARYING_LAST_DIM;
  } else if (output->all_same_last_dim()) {
    shape_rep = ShapeRepresentation::VARYING_FIRST_DIM;
  } else if (output->varying_both_dims()) {
    shape_rep = ShapeRepresentation::VARYING_BOTH_DIMS;
  }

  // Treat a grouped tensor with const last dims as a single tensor
  const bool is_single_tensor = (shape_rep == SAME_BOTH_DIMS || shape_rep == VARYING_FIRST_DIM);

  NVTE_CHECK(input->num_tensors == output->num_tensors,
             "Number of input and output tensors must be same.");
  NVTE_CHECK(input->has_data(), "Cannot quantize tensor without rowwise data.");
  NVTE_CHECK(is_fp8_dtype(output->dtype()), "Output must have FP8 type.");

  if (IS_DACT) {
    NVTE_CHECK(activations->has_data(), "Activations tensor must have data.");
    NVTE_CHECK(input->num_tensors == activations->num_tensors,
               "Number of grad and activations tensors must be same.");
    NVTE_CHECK(input->dtype() == activations->dtype(),
               "Grad and activations tensors must have the same type.");
  }

  const size_t first_logical_dim = input->logical_shape.data[0];
  const size_t last_logical_dim = input->logical_shape.data[1];
  const size_t elts_total = first_logical_dim * last_logical_dim;

  const size_t num_tensors = input->num_tensors;
  NVTE_CHECK(num_tensors > 0, "A group must contain at least one tensor.");
  NVTE_CHECK(is_single_tensor || workspace != nullptr,
             "Grouped MXFP8 with varying last dimensions requires workspace.");

  const bool with_gemm_swizzled_scales = output->with_gemm_swizzled_scales;
  const bool use_2d_quantization = quant_config != nullptr && quant_config->mxfp8_2d_quantization;
  const size_t tile_dim_y = get_tile_dim_y(shape_rep);

  // Logical shape of a tensor with varying all dims is [1, M*K]
  if (shape_rep != ShapeRepresentation::VARYING_BOTH_DIMS) {
    NVTE_CHECK(first_logical_dim % tile_dim_y == 0,
               "First logical dimension of a grouped tensor must be divisible by ", tile_dim_y,
               ".");
  }
  // SAME_BOTH_DIMS processes each tensor separately, so a tensor boundary must fall on an MXFP8
  // scaling block. The dbias reduction and GEMM-swizzled scales also work on whole tiles of each
  // tensor.
  if (shape_rep == ShapeRepresentation::SAME_BOTH_DIMS) {
    const size_t rows_alignment =
        (IS_DBIAS || with_gemm_swizzled_scales)
            ? tile_dim_y
            : CastTraits<ShapeRepresentation::SAME_BOTH_DIMS>::SCALE_DIM_Y;
    NVTE_CHECK(first_logical_dim % num_tensors == 0 &&
                   (first_logical_dim / num_tensors) % rows_alignment == 0,
               "First dimension of each tensor in a group must be divisible by ", rows_alignment,
               ", got ", first_logical_dim, " rows split across ", num_tensors, " tensors.");
  }

  const int64_t *const offsets_ptr = reinterpret_cast<const int64_t *>(output->tensor_offsets.dptr);
  const int64_t *const first_dims_ptr = reinterpret_cast<const int64_t *>(output->first_dims.dptr);
  const int64_t *const last_dims_ptr = reinterpret_cast<const int64_t *>(output->last_dims.dptr);

  float *const workspace_ptr = IS_DBIAS ? reinterpret_cast<float *>(workspace->data.dptr) : nullptr;
  float *const amax_ptr = reinterpret_cast<float *>(output->amax.dptr);
  const float *noop_ptr = reinterpret_cast<const float *>(noop->data.dptr);

  e8m0_t *const scales_rowwise_ptr = reinterpret_cast<e8m0_t *>(output->scale_inv.dptr);
  e8m0_t *const scales_colwise_ptr = reinterpret_cast<e8m0_t *>(output->columnwise_scale_inv.dptr);

  if (use_rowwise_scaling) {
    NVTE_CHECK(scales_rowwise_ptr != nullptr, "Scaling tensor must be allocated");
  }
  if (use_colwise_scaling) {
    NVTE_CHECK(scales_colwise_ptr != nullptr, "Columnwise scaling tensor must be allocated");
  }

  if constexpr (IS_DBIAS) {
    NVTE_CHECK(is_single_tensor,
               "DBias is only supported for tensors with the const last dimension.");
    NVTE_CHECK(dbias->data.dtype == input->dtype(),
               "DBias must have the same type as input_tensor.");

    Shape expected_shape_dbias_tensor = {num_tensors, last_logical_dim};
    NVTE_CHECK(dbias->data.shape == expected_shape_dbias_tensor, "Wrong shape of DBias.");

    NVTE_CHECK(workspace != nullptr, "Workspace must be a tensor.");
  }

  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      input->dtype(), IType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          output->dtype(), OType,
          TRANSFORMER_ENGINE_SCALING_TYPE_SWITCH(
              scaling_type, SCALING_TYPE,
              TRANSFORMER_ENGINE_SWITCH_CONDITION(
                  with_gemm_swizzled_scales, WITH_GEMM_SWIZZLED_SCALES,
                  TRANSFORMER_ENGINE_GROUP_TENSOR_SHAPE_REPRESENTATION_SWITCH(
                      shape_rep, SHAPE_REP,
                      {
                        using ActiveCastTraits = CastTraits<SHAPE_REP>;
                        constexpr size_t TILE_DIM_Y = ActiveCastTraits::TILE_DIM_Y;
                        constexpr size_t BUFF_DIM_Y = ActiveCastTraits::BUFF_DIM_Y;
                        constexpr size_t BUFF_DIM_X = ActiveCastTraits::BUFF_DIM_X;
                        constexpr size_t BUFFS_NUM = ActiveCastTraits::BUFFS_NUM;
                        const LaunchConfig launch_config = get_launch_config<ActiveCastTraits>(
                            first_logical_dim, last_logical_dim, elts_total, num_tensors);
                        constexpr size_t block_size = ActiveCastTraits::THREADS_PER_CHUNK;

                        alignas(64) CUtensorMap tensor_map_input{};
                        alignas(64) CUtensorMap tensor_map_act_input{};
                        alignas(64) CUtensorMap tensor_map_output_rowwise{};
                        alignas(64) CUtensorMap tensor_map_output_colwise{};

                        constexpr size_t input_type_bit_size = TypeInfo<IType>::size;
                        constexpr size_t output_type_bit_size = TypeInfo<OType>::size;

                        create_2D_tensor_map(tensor_map_input, input->data, first_logical_dim,
                                             last_logical_dim, BUFF_DIM_Y, BUFF_DIM_X,
                                             last_logical_dim, 0, input_type_bit_size);

                        if constexpr (IS_DACT) {
                          create_2D_tensor_map(tensor_map_act_input, activations->data,
                                               first_logical_dim, last_logical_dim, BUFF_DIM_Y,
                                               BUFF_DIM_X, last_logical_dim, 0,
                                               input_type_bit_size);
                        }

                        if (use_rowwise_scaling) {
                          create_2D_tensor_map(tensor_map_output_rowwise, output->data,
                                               first_logical_dim, last_logical_dim, BUFF_DIM_Y,
                                               BUFF_DIM_X, last_logical_dim, 0,
                                               output_type_bit_size);
                        }

                        if (use_colwise_scaling) {
                          create_2D_tensor_map(tensor_map_output_colwise, output->columnwise_data,
                                               first_logical_dim, last_logical_dim, BUFF_DIM_Y,
                                               BUFF_DIM_X, last_logical_dim, 0,
                                               output_type_bit_size);
                        }

                        // Queries validate the same types and tensor maps as execution, but
                        // return before descriptor updates or any other GPU work.
                        GroupedTmaStorageView storage;
                        if constexpr (IS_DBIAS) {
                          if (workspace->data.dptr == nullptr) {
                            workspace->data.shape = {DIVUP(first_logical_dim, tile_dim_y),
                                                     last_logical_dim};
                            workspace->data.dtype = DType::kFloat32;
                            return;
                          }
                        } else if (workspace != nullptr) {
                          const size_t descriptor_count = is_single_tensor ? 0 : num_tensors;
                          if (workspace->data.dptr == nullptr) {
                            workspace->data.shape = {std::max(
                                size_t{1}, get_grouped_tma_workspace_size(descriptor_count))};
                            workspace->data.dtype = DType::kByte;
                            return;
                          }
                          storage = get_grouped_tma_storage(workspace, descriptor_count);
                        }

                        constexpr size_t buff_elems = BUFF_DIM_Y * BUFF_DIM_X;
                        constexpr size_t buff_elems_total = BUFFS_NUM * buff_elems;
                        constexpr size_t input_buff_size =
                            (buff_elems_total * input_type_bit_size) / 8;
                        constexpr size_t output_buff_size =
                            (buff_elems_total * output_type_bit_size) / 8;
                        constexpr size_t buff_size_aligned_in =
                            DIVUP_TO_MULTIPLE(input_buff_size, TMA_SHMEM_ALIGNMENT);
                        constexpr size_t buff_size_aligned_out =
                            DIVUP_TO_MULTIPLE(output_buff_size, TMA_SHMEM_ALIGNMENT);

                        constexpr size_t elt_input_mem = buff_size_aligned_in;
                        constexpr size_t act_input_mem = (IS_DACT ? buff_size_aligned_in : 0);
                        constexpr size_t in_mem = elt_input_mem + act_input_mem;

                        const size_t out_rowwise_mem =
                            (use_rowwise_scaling ? buff_size_aligned_out : 0);
                        const size_t out_colwise_mem =
                            (use_colwise_scaling ? buff_size_aligned_out : 0);
                        const size_t out_mem = out_rowwise_mem + out_colwise_mem;
                        const size_t dshmem_size = in_mem + out_mem + TMA_SHMEM_ALIGNMENT;

                        // Update tensor descriptors before launching the kernel
                        if (!is_single_tensor) {
                          const IType *const input_dptr =
                              reinterpret_cast<const IType *>(input->data.dptr);
                          const IType *const act_input_dptr =
                              IS_DACT ? reinterpret_cast<const IType *>(activations->data.dptr)
                                      : nullptr;
                          OType *const output_rowwise_dptr =
                              use_rowwise_scaling ? reinterpret_cast<OType *>(output->data.dptr)
                                                  : nullptr;
                          OType *const output_colwise_dptr =
                              use_colwise_scaling
                                  ? reinterpret_cast<OType *>(output->columnwise_data.dptr)
                                  : nullptr;
                          update_tma_descriptors<IType, OType>
                              <<<num_tensors, THREADS_PER_WARP, 0, stream>>>(
                                  tensor_map_input, tensor_map_act_input, tensor_map_output_rowwise,
                                  tensor_map_output_colwise, input_dptr, act_input_dptr,
                                  output_rowwise_dptr, output_colwise_dptr, shape_rep, num_tensors,
                                  first_logical_dim, last_logical_dim, offsets_ptr, first_dims_ptr,
                                  last_dims_ptr, use_rowwise_scaling, use_colwise_scaling, IS_DACT,
                                  storage);
                        }

                        TRANSFORMER_ENGINE_SWITCH_CONDITION(
                            use_2d_quantization, kIs2DBlockScaling, {
                              auto kernel = group_quantize_mxfp8_kernel<
                                  ActiveCastTraits, IS_DBIAS, IS_DACT, IS_ACT, ParamOP, OP, IType,
                                  OType, SCALING_TYPE, WITH_GEMM_SWIZZLED_SCALES,
                                  kIs2DBlockScaling>;

                              NVTE_CHECK_CUDA(cudaFuncSetAttribute(
                                  kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  dshmem_size));

                              kernel<<<launch_config.grid, block_size, dshmem_size, stream>>>(
                                  tensor_map_input, tensor_map_act_input, tensor_map_output_rowwise,
                                  tensor_map_output_colwise, num_tensors, first_logical_dim,
                                  last_logical_dim, launch_config.same_both_rows, offsets_ptr,
                                  first_dims_ptr, last_dims_ptr, scales_rowwise_ptr,
                                  scales_colwise_ptr, noop_ptr, workspace_ptr, amax_ptr,
                                  launch_config.work_blocks_X, launch_config.work_blocks_Y, storage,
                                  /*gather_input_ptr=*/nullptr,
                                  /*row_index_ptr=*/nullptr);
                            });

                        if constexpr (IS_DBIAS) {
                          common::grouped_reduce_dbias<IType>(
                              shape_rep, num_tensors, first_logical_dim, last_logical_dim,
                              offsets_ptr, first_dims_ptr, last_dims_ptr, dbias, workspace_ptr,
                              TILE_DIM_Y, stream);
                        }

                        NVTE_CHECK_CUDA(cudaGetLastError());
                      });  // NOLINT(*)
              );           // NOLINT(*)
          );               // NOLINT(*)
      );                   // NOLINT(*)
  );                       // NOLINT(*)
}

// Quantizes gathered rows of a dense 2D input into a grouped MXFP8 tensor. Row p of the logical
// [M, K] input is input[row_index[p]], or zeros when row_index[p] < 0. The result is bitwise equal
// to materializing that [M, K] tensor and quantizing it with group_quantize.
inline void group_quantize_gather(const Tensor *input, const Tensor *row_index, const Tensor *noop,
                                  GroupedTensor *output, const QuantizationConfig *quant_config,
                                  cudaStream_t stream) {
  using namespace group_quantize_kernel;

  checkCuDriverContext(stream);
  CheckNoopTensor(*noop, "cast_noop");

  const bool use_rowwise_scaling = output->has_data();
  const bool use_colwise_scaling = output->has_columnwise_data();
  NVTE_CHECK(use_rowwise_scaling || use_colwise_scaling,
             "Either rowwise or columnwise output data need to be allocated.");

  ScalingType scaling_type = ScalingType::BIDIMENSIONAL;
  if (!use_colwise_scaling) {
    scaling_type = ScalingType::ROWWISE;
  } else if (!use_rowwise_scaling) {
    scaling_type = ScalingType::COLWISE;
  }

  ShapeRepresentation shape_rep = ShapeRepresentation::VARYING_BOTH_DIMS;
  if (output->all_same_shape()) {
    shape_rep = ShapeRepresentation::SAME_BOTH_DIMS;
  } else if (output->all_same_last_dim() && !output->all_same_first_dim()) {
    shape_rep = ShapeRepresentation::VARYING_FIRST_DIM;
  }
  NVTE_CHECK(shape_rep == ShapeRepresentation::SAME_BOTH_DIMS ||
                 shape_rep == ShapeRepresentation::VARYING_FIRST_DIM,
             "Row-gather group quantization requires a grouped output with a common last "
             "dimension.");

  NVTE_CHECK(input->has_data(), "Cannot quantize tensor without rowwise data.");
  NVTE_CHECK(!is_fp8_dtype(input->dtype()), "Input must be in higher precision.");
  NVTE_CHECK(is_fp8_dtype(output->dtype()), "Output must have FP8 type.");
  NVTE_CHECK(input->data.shape.size() == 2, "Row-gather input must be a 2D tensor.");
  NVTE_CHECK(row_index->data.dtype == DType::kInt32, "row_index must be an int32 tensor.");
  NVTE_CHECK(row_index->data.dptr != nullptr, "row_index must be allocated.");

  const size_t first_logical_dim = output->logical_shape.data[0];
  const size_t last_logical_dim = output->logical_shape.data[1];
  const size_t elts_total = first_logical_dim * last_logical_dim;
  NVTE_CHECK(row_index->data.numel() == first_logical_dim,
             "row_index must have one entry per output row (got ", row_index->data.numel(),
             " entries for ", first_logical_dim, " rows).");
  NVTE_CHECK(input->data.shape[1] == last_logical_dim,
             "Row-gather input and output must have the same last dimension (got ",
             input->data.shape[1], " and ", last_logical_dim, ").");
  // Each 16-byte cp.async copy must be fully in or fully out of bounds and 16-byte aligned.
  NVTE_CHECK((last_logical_dim * typeToNumBits(input->dtype())) % (16 * 8) == 0,
             "Row-gather input rows must be a multiple of 16 bytes.");
  NVTE_CHECK(reinterpret_cast<uintptr_t>(input->data.dptr) % 16 == 0,
             "Row-gather input must be 16-byte aligned.");

  const size_t num_tensors = output->num_tensors;
  NVTE_CHECK(num_tensors > 0, "A group must contain at least one tensor.");

  const bool with_gemm_swizzled_scales = output->with_gemm_swizzled_scales;
  NVTE_CHECK(quant_config == nullptr || !quant_config->mxfp8_2d_quantization,
             "Row-gather group quantization does not support 2D MXFP8 quantization.");
  const size_t tile_dim_y = get_tile_dim_y(shape_rep);
  NVTE_CHECK(first_logical_dim % tile_dim_y == 0,
             "First logical dimension of a grouped tensor must be divisible by ", tile_dim_y, ".");
  if (shape_rep == ShapeRepresentation::SAME_BOTH_DIMS) {
    // Same rule as group_quantize: a tensor boundary must fall on an MXFP8 scaling block, and
    // GEMM-swizzled scales work on whole tiles of each tensor.
    const size_t rows_alignment =
        with_gemm_swizzled_scales ? tile_dim_y
                                  : CastTraits<ShapeRepresentation::SAME_BOTH_DIMS>::SCALE_DIM_Y;
    NVTE_CHECK(first_logical_dim % num_tensors == 0 &&
                   (first_logical_dim / num_tensors) % rows_alignment == 0,
               "First dimension of each tensor in a group must be divisible by ", rows_alignment,
               ", got ", first_logical_dim, " rows split across ", num_tensors, " tensors.");
  }

  const int64_t *const offsets_ptr = reinterpret_cast<const int64_t *>(output->tensor_offsets.dptr);
  const int64_t *const first_dims_ptr = reinterpret_cast<const int64_t *>(output->first_dims.dptr);
  const int64_t *const last_dims_ptr = reinterpret_cast<const int64_t *>(output->last_dims.dptr);
  float *const amax_ptr = reinterpret_cast<float *>(output->amax.dptr);
  const float *noop_ptr = reinterpret_cast<const float *>(noop->data.dptr);
  const int32_t *const row_index_ptr = reinterpret_cast<const int32_t *>(row_index->data.dptr);

  e8m0_t *const scales_rowwise_ptr = reinterpret_cast<e8m0_t *>(output->scale_inv.dptr);
  e8m0_t *const scales_colwise_ptr = reinterpret_cast<e8m0_t *>(output->columnwise_scale_inv.dptr);
  if (use_rowwise_scaling) {
    NVTE_CHECK(scales_rowwise_ptr != nullptr, "Scaling tensor must be allocated");
  }
  if (use_colwise_scaling) {
    NVTE_CHECK(scales_colwise_ptr != nullptr, "Columnwise scaling tensor must be allocated");
  }

  auto launch = [&](auto shape_rep_tag) {
    constexpr ShapeRepresentation SHAPE_REP = decltype(shape_rep_tag)::value;
    using ActiveCastTraits = CastTraits<SHAPE_REP>;
    constexpr size_t BUFF_DIM_Y = ActiveCastTraits::BUFF_DIM_Y;
    constexpr size_t BUFF_DIM_X = ActiveCastTraits::BUFF_DIM_X;
    constexpr size_t BUFFS_NUM = ActiveCastTraits::BUFFS_NUM;
    constexpr size_t block_size = ActiveCastTraits::THREADS_PER_CHUNK;
    const LaunchConfig launch_config = get_launch_config<ActiveCastTraits>(
        first_logical_dim, last_logical_dim, elts_total, num_tensors);

    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        input->dtype(), IType,
        TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
            output->dtype(), OType,
            TRANSFORMER_ENGINE_SCALING_TYPE_SWITCH(
                scaling_type, SCALING_TYPE,
                TRANSFORMER_ENGINE_SWITCH_CONDITION(
                    with_gemm_swizzled_scales, WITH_GEMM_SWIZZLED_SCALES,
                    {
                      // The input is gathered with cp.async; only the outputs use TMA.
                      alignas(64) CUtensorMap tensor_map_input{};
                      alignas(64) CUtensorMap tensor_map_act_input{};
                      alignas(64) CUtensorMap tensor_map_output_rowwise{};
                      alignas(64) CUtensorMap tensor_map_output_colwise{};
                      constexpr size_t input_type_bit_size = TypeInfo<IType>::size;
                      constexpr size_t output_type_bit_size = TypeInfo<OType>::size;
                      if (use_rowwise_scaling) {
                        create_2D_tensor_map(tensor_map_output_rowwise, output->data,
                                             first_logical_dim, last_logical_dim, BUFF_DIM_Y,
                                             BUFF_DIM_X, last_logical_dim, 0, output_type_bit_size);
                      }
                      if (use_colwise_scaling) {
                        create_2D_tensor_map(tensor_map_output_colwise, output->columnwise_data,
                                             first_logical_dim, last_logical_dim, BUFF_DIM_Y,
                                             BUFF_DIM_X, last_logical_dim, 0, output_type_bit_size);
                      }

                      constexpr size_t buff_elems_total = BUFFS_NUM * BUFF_DIM_Y * BUFF_DIM_X;
                      constexpr size_t buff_size_aligned_in = DIVUP_TO_MULTIPLE(
                          (buff_elems_total * input_type_bit_size) / 8, TMA_SHMEM_ALIGNMENT);
                      constexpr size_t buff_size_aligned_out = DIVUP_TO_MULTIPLE(
                          (buff_elems_total * output_type_bit_size) / 8, TMA_SHMEM_ALIGNMENT);
                      const size_t out_mem = (use_rowwise_scaling ? buff_size_aligned_out : 0) +
                                             (use_colwise_scaling ? buff_size_aligned_out : 0);
                      const size_t dshmem_size =
                          buff_size_aligned_in + out_mem + TMA_SHMEM_ALIGNMENT;

                      auto kernel = group_quantize_mxfp8_kernel<
                          ActiveCastTraits, /*IS_DBIAS=*/false, /*IS_DACT=*/false,
                          /*IS_ACT=*/false, Empty, nullptr, IType, OType, SCALING_TYPE,
                          WITH_GEMM_SWIZZLED_SCALES, /*kIs2DBlockScaling=*/false,
                          /*WITH_ROW_GATHER=*/true>;
                      NVTE_CHECK_CUDA(cudaFuncSetAttribute(
                          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dshmem_size));
                      kernel<<<launch_config.grid, block_size, dshmem_size, stream>>>(
                          tensor_map_input, tensor_map_act_input, tensor_map_output_rowwise,
                          tensor_map_output_colwise, num_tensors, first_logical_dim,
                          last_logical_dim, launch_config.same_both_rows, offsets_ptr,
                          first_dims_ptr, last_dims_ptr, scales_rowwise_ptr, scales_colwise_ptr,
                          noop_ptr, /*dbias_workspace=*/nullptr, amax_ptr,
                          launch_config.work_blocks_X, launch_config.work_blocks_Y,
                          GroupedTmaStorageView{},
                          reinterpret_cast<const IType *>(input->data.dptr), row_index_ptr);
                      NVTE_CHECK_CUDA(cudaGetLastError());
                    });  // NOLINT(*)
            );           // NOLINT(*)
        );               // NOLINT(*)
    );                   // NOLINT(*)
  };

  if (shape_rep == ShapeRepresentation::SAME_BOTH_DIMS) {
    launch(std::integral_constant<ShapeRepresentation, ShapeRepresentation::SAME_BOTH_DIMS>{});
  } else {
    launch(std::integral_constant<ShapeRepresentation, ShapeRepresentation::VARYING_FIRST_DIM>{});
  }
}

}  // namespace mxfp8
}  // namespace dispatch
}  // namespace transformer_engine
#endif  // TRANSFORMER_ENGINE_GROUP_QUANTIZE_MXFP8_CUH_
