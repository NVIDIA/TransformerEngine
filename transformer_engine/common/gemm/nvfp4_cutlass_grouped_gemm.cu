/***************************************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

#include <transformer_engine/transformer_engine.h>

#include <cstdint>
#include <type_traits>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/logging.h"
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_compute_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_load_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/functional.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/util/packed_stride.hpp"
#include "nvfp4_cutlass_grouped_gemm.cuh"

namespace transformer_engine {
namespace nvfp4_cutlass {

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

namespace cute_ = cute;
namespace fusion = cutlass::epilogue::fusion;

template <typename ElementOutT, typename ElementBias, bool kAccumulate>
struct RowScaledCfg {
  using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using LayoutATag = cutlass::layout::RowMajor;
  static constexpr int AlignmentA = 32;
  using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using LayoutBTag = cutlass::layout::ColumnMajor;
  static constexpr int AlignmentB = 32;
  using ElementC = ElementOutT;
  using ElementD = ElementOutT;
  using LayoutCTag = cutlass::layout::RowMajor;
  using LayoutDTag = cutlass::layout::RowMajor;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ArchTag = cutlass::arch::Sm100;
  using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using MmaTileShape = cute_::Shape<cute_::_128, cute_::_128, cute_::_256>;
  using ClusterShape = cute_::Shape<cute_::_1, cute_::_1, cute_::_1>;
  using MainloopSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmNvf4Sm100;
  using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm;
  using ProblemShape = cutlass::gemm::GroupProblemShape<cute_::Shape<int, int, int>>;
  static constexpr cutlass::FloatRoundStyle kRoundStyle =
      cutlass::FloatRoundStyle::round_to_nearest;

  using RowScaleStride = cute_::Stride<cute_::_1, cute_::_0, int64_t>;
  using ColScaleStride = cute_::Stride<cute_::_0, cute_::_1, int64_t>;
  using RowScale =
      fusion::Sm90ColBroadcast<0, MmaTileShape, float *, ElementCompute, RowScaleStride, 4>;
  using ColScale =
      fusion::Sm90RowBroadcast<0, MmaTileShape, float *, ElementCompute, ColScaleStride, 4>;
  using Alpha = fusion::Sm90ScalarBroadcastPtrArray<ElementCompute,
                                                    cute_::Stride<cute_::_0, cute_::_0, int64_t>>;
  using AlphaAcc = fusion::Sm90EVT<
      fusion::Sm90Compute<cutlass::multiplies, ElementCompute, ElementCompute, kRoundStyle>, Alpha,
      fusion::Sm90AccFetch>;
  using ColScaledAcc = fusion::Sm90EVT<
      fusion::Sm90Compute<cutlass::multiplies, ElementCompute, ElementCompute, kRoundStyle>,
      ColScale, AlphaAcc>;
  using ScaledAcc = fusion::Sm90EVT<
      fusion::Sm90Compute<cutlass::multiplies, ElementCompute, ElementCompute, kRoundStyle>,
      RowScale, ColScaledAcc>;
  using Bias =
      fusion::Sm90RowBroadcast<0, MmaTileShape, ElementBias *, ElementCompute, ColScaleStride,
                               128 / cutlass::sizeof_bits<ElementBias>::value>;
  using OverwriteOp =
      fusion::Sm90EVT<fusion::Sm90Compute<cutlass::plus, ElementD, ElementCompute, kRoundStyle>,
                      ScaledAcc, Bias>;
  using BiasedAcc = fusion::Sm90EVT<
      fusion::Sm90Compute<cutlass::plus, ElementCompute, ElementCompute, kRoundStyle>, ScaledAcc,
      Bias>;
  using AccumulateOp = fusion::Sm90EVT<
      fusion::Sm90Compute<cutlass::homogeneous_multiply_add, ElementD, ElementCompute, kRoundStyle>,
      Alpha, fusion::Sm90SrcFetch<ElementC>, BiasedAcc>;
  using FusionOp = std::conditional_t<kAccumulate, AccumulateOp, OverwriteOp>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OperatorClass, MmaTileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute, ElementC,
      LayoutCTag *, AlignmentC, ElementD, LayoutDTag *, AlignmentD, EpilogueSchedule,
      FusionOp>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, OperatorClass, ElementA, LayoutATag *, AlignmentA, ElementB, LayoutBTag *,
      AlignmentB, ElementAccumulator, MmaTileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      MainloopSchedule>::CollectiveOp;
  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using StrideA = typename Gemm::GemmKernel::InternalStrideA;
  using StrideB = typename Gemm::GemmKernel::InternalStrideB;
  using StrideC = typename Gemm::GemmKernel::InternalStrideC;
  using StrideD = typename Gemm::GemmKernel::InternalStrideD;
  using LayoutSFA = typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA;
  using LayoutSFB = typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB;
  using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using ElementADataT = typename ElementA::DataType;
  using ElementBDataT = typename ElementB::DataType;
  using ElementSFT = typename ElementA::ScaleFactorType;
};

static inline size_t align256(size_t b) { return (b + 255) / 256 * 256; }

template <typename Cfg>
__global__ void build_grouped_metadata_kernel(
    int G, const int *M_arr, const int *N_arr, const int *a_rows, const int *a_cols, bool a_trans,
    typename Cfg::ProblemShape::UnderlyingProblemShape *problems, typename Cfg::StrideA *stride_A,
    typename Cfg::StrideB *stride_B, typename Cfg::StrideC *stride_C,
    typename Cfg::StrideD *stride_D, typename Cfg::LayoutSFA *layout_SFA,
    typename Cfg::LayoutSFB *layout_SFB) {
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= G) return;
  const int M = M_arr[g];                         // cuBLAS d_cols == CUTLASS M (tokens)
  const int N = N_arr[g];                         // cuBLAS d_rows == CUTLASS N (out_features)
  const int K = a_trans ? a_rows[g] : a_cols[g];  // contraction (hidden)
  problems[g] = cute_::make_shape(M, N, K);
  stride_A[g] =
      cutlass::make_cute_packed_stride(typename Cfg::StrideA{}, cute_::make_shape(M, K, 1));
  stride_B[g] =
      cutlass::make_cute_packed_stride(typename Cfg::StrideB{}, cute_::make_shape(N, K, 1));
  stride_C[g] =
      cutlass::make_cute_packed_stride(typename Cfg::StrideC{}, cute_::make_shape(M, N, 1));
  stride_D[g] =
      cutlass::make_cute_packed_stride(typename Cfg::StrideD{}, cute_::make_shape(M, N, 1));
  layout_SFA[g] = Cfg::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(cute_::make_shape(M, N, K, 1));
  layout_SFB[g] = Cfg::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(cute_::make_shape(M, N, K, 1));
}

template <typename ElementOutT, typename ElementBias, bool kAccumulate>
static void run_impl(const RowScaledGroupedGemmArgs &args, cudaStream_t stream) {
  using Cfg = RowScaledCfg<ElementOutT, ElementBias, kAccumulate>;
  using Gemm = typename Cfg::Gemm;
  using UnderlyingProblemShape = typename Cfg::ProblemShape::UnderlyingProblemShape;
  const int G = args.num_groups;
  const size_t need =
      align256(G * sizeof(UnderlyingProblemShape)) + align256(G * sizeof(typename Cfg::StrideA)) +
      align256(G * sizeof(typename Cfg::StrideB)) + align256(G * sizeof(typename Cfg::StrideC)) +
      align256(G * sizeof(typename Cfg::StrideD)) + align256(G * sizeof(typename Cfg::LayoutSFA)) +
      align256(G * sizeof(typename Cfg::LayoutSFB));
  NVTE_CHECK(need <= args.workspace_bytes, "Row-scaled NVFP4 GEMM workspace too small (need ", need,
             " bytes, have ", args.workspace_bytes, ").");
  uint8_t *scr = static_cast<uint8_t *>(args.workspace);
  size_t off = 0;
  auto carve = [&](size_t bytes) {
    uint8_t *p = scr + off;
    off += align256(bytes);
    return p;
  };
  auto *problems =
      reinterpret_cast<UnderlyingProblemShape *>(carve(G * sizeof(UnderlyingProblemShape)));
  auto *stride_A =
      reinterpret_cast<typename Cfg::StrideA *>(carve(G * sizeof(typename Cfg::StrideA)));
  auto *stride_B =
      reinterpret_cast<typename Cfg::StrideB *>(carve(G * sizeof(typename Cfg::StrideB)));
  auto *stride_C =
      reinterpret_cast<typename Cfg::StrideC *>(carve(G * sizeof(typename Cfg::StrideC)));
  auto *stride_D =
      reinterpret_cast<typename Cfg::StrideD *>(carve(G * sizeof(typename Cfg::StrideD)));
  auto *layout_SFA =
      reinterpret_cast<typename Cfg::LayoutSFA *>(carve(G * sizeof(typename Cfg::LayoutSFA)));
  auto *layout_SFB =
      reinterpret_cast<typename Cfg::LayoutSFB *>(carve(G * sizeof(typename Cfg::LayoutSFB)));
  {
    constexpr int kThreads = 128;
    build_grouped_metadata_kernel<Cfg><<<(G + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        G, args.d_cols, args.d_rows, args.a_rows, args.a_cols, args.a_trans, problems, stride_A,
        stride_B, stride_C, stride_D, layout_SFA, layout_SFB);
    NVTE_CHECK_CUDA(cudaGetLastError());
  }

  typename Cfg::Alpha::Arguments alpha_args;
  alpha_args.scalar_ptr_arrays[0] = const_cast<const float *const *>(args.alpha_ptrs);
  alpha_args.dScalar[0] = {cute_::_0{}, cute_::_0{}, 1};
  typename Cfg::AlphaAcc::Arguments alpha_acc_args{alpha_args, {}, {}};
  typename Cfg::RowScale::Arguments row_scale_args{
      const_cast<const float *const *>(args.row_scale_ptrs), 1.0f, {}};
  typename Cfg::ColScale::Arguments col_scale_args{
      const_cast<const float *const *>(args.col_scale_ptrs), 1.0f, {}};
  typename Cfg::ColScaledAcc::Arguments col_scaled_acc_args{col_scale_args, alpha_acc_args, {}};
  typename Cfg::ScaledAcc::Arguments scaled_acc_args{row_scale_args, col_scaled_acc_args, {}};
  typename Cfg::Bias::Arguments bias_args{
      reinterpret_cast<const ElementBias *const *>(args.bias_ptrs), ElementBias(0), {}};
  typename Gemm::Arguments arguments;
  decltype(arguments.epilogue.thread) fusion_args;
  if constexpr (kAccumulate) {
    typename Cfg::Alpha::Arguments beta_args;
    beta_args.scalar_ptr_arrays[0] = const_cast<const float *const *>(args.beta_ptrs);
    beta_args.dScalar[0] = {cute_::_0{}, cute_::_0{}, 1};
    fusion_args = {beta_args, {}, {scaled_acc_args, bias_args, {}}, {}};
  } else {
    fusion_args = {scaled_acc_args, bias_args, {}};
  }

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = transformer_engine::cuda::current_device();
  hw_info.sm_count = transformer_engine::cuda::sm_count(hw_info.device_id);
  using ElementC = typename Cfg::ElementC;
  using ElementD = typename Cfg::ElementD;
  arguments = typename Gemm::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {G, problems, nullptr},
      {(const typename Cfg::ElementADataT **)args.B_ptrs, stride_A,            // NOLINT
       (const typename Cfg::ElementBDataT **)args.A_ptrs, stride_B,            // NOLINT
       (const typename Cfg::ElementSFT **)args.b_scale_inv_ptrs, layout_SFA,   // NOLINT
       (const typename Cfg::ElementSFT **)args.a_scale_inv_ptrs, layout_SFB},  // NOLINT
      {fusion_args, kAccumulate ? (const ElementC **)args.C_ptrs : nullptr,    // NOLINT
       stride_C, reinterpret_cast<ElementD **>(args.D_ptrs), stride_D},
      hw_info};

  const size_t gemm_workspace = Gemm::get_workspace_size(arguments);
  off = align256(off);
  NVTE_CHECK(off + gemm_workspace <= args.workspace_bytes,
             "Row-scaled NVFP4 GEMM workspace too small (need ", off + gemm_workspace,
             " bytes, have ", args.workspace_bytes, ").");
  Gemm gemm;
  cutlass::Status status = gemm.can_implement(arguments);
  NVTE_CHECK(status == cutlass::Status::kSuccess,
             "Row-scaled NVFP4 GEMM cannot implement: ", cutlassGetStatusString(status));
  status = gemm.initialize(arguments, gemm_workspace > 0 ? scr + off : nullptr, stream);
  NVTE_CHECK(status == cutlass::Status::kSuccess,
             "Row-scaled NVFP4 GEMM initialize failed: ", cutlassGetStatusString(status));
  status = gemm.run(stream);
  NVTE_CHECK(status == cutlass::Status::kSuccess,
             "Row-scaled NVFP4 GEMM run failed: ", cutlassGetStatusString(status));
}

template <typename ElementOutT>
static void dispatch_bias_and_accumulate(const RowScaledGroupedGemmArgs &args,
                                         cudaStream_t stream) {
  const DType bias_dtype = args.bias_ptrs == nullptr ? args.d_dtype : args.bias_dtype;
  switch (bias_dtype) {
    case DType::kFloat32:
      args.accumulate ? run_impl<ElementOutT, float, true>(args, stream)
                      : run_impl<ElementOutT, float, false>(args, stream);
      break;
    case DType::kBFloat16:
      args.accumulate ? run_impl<ElementOutT, cutlass::bfloat16_t, true>(args, stream)
                      : run_impl<ElementOutT, cutlass::bfloat16_t, false>(args, stream);
      break;
    default:
      NVTE_ERROR("Row-scaled NVFP4 GEMM supports FP32 and BF16 bias, got ", to_string(bias_dtype),
                 ".");
  }
}

void run_row_scaled_grouped_gemm(const RowScaledGroupedGemmArgs &args, cudaStream_t stream) {
  switch (args.d_dtype) {
    case DType::kFloat32:
      dispatch_bias_and_accumulate<float>(args, stream);
      break;
    case DType::kBFloat16:
      dispatch_bias_and_accumulate<cutlass::bfloat16_t>(args, stream);
      break;
    default:
      NVTE_ERROR("Row-scaled NVFP4 GEMM supports FP32 and BF16 outputs, got ",
                 to_string(args.d_dtype), ".");
  }
}

#else  // !CUTLASS_ARCH_MMA_SM100_SUPPORTED

void run_row_scaled_grouped_gemm(const RowScaledGroupedGemmArgs &, cudaStream_t) {
  NVTE_ERROR("Row-scaled NVFP4 GEMM requires SM100 (Blackwell).");
}

#endif  // CUTLASS_ARCH_MMA_SM100_SUPPORTED

}  // namespace nvfp4_cutlass
}  // namespace transformer_engine
