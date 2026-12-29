/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_JAX_CSRC_FP8_MODULES_H_
#define TRANSFORMER_ENGINE_JAX_CSRC_FP8_MODULES_H_

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <transformer_engine/comm_gemm_overlap.h>
#include <transformer_engine/normalization.h>
#include <transformer_engine/transformer_engine.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "common/common.h"
#include "common/util/logging.h"
#include "extensions/ffi.h"
#include "extensions/misc.h"
#include "extensions/utils.h"
#include "transformer_engine/activation.h"
#include "transformer_engine/multi_stream.h"

namespace transformer_engine {
namespace jax {

enum class NVTE_Activation_Type {
  GELU,
  GEGLU,
  GLU,
  SILU,
  SWIGLU,
  RELU,
  REGLU,
  QGELU,
  QGEGLU,
  SRELU,
  SREGLU,
  CLAMPED_SWIGLU
};

struct ClampedSwigluConfig {
  float limit;
  float alpha;
  float glu_linear_offset;
};

struct ActivationConfig {
  ClampedSwigluConfig clamped_swiglu;
};

struct GemmConfig {
  JAXX_Scaling_Mode scaling_mode;
  JAXX_Collective_Op collective_op;
  int64_t lhs_axis_boundary;
  int64_t rhs_axis_boundary;
  bool lhs_transposed;
  bool rhs_transposed;
};

struct GroupedGemmV2Config {
  bool lhs_is_trans;
  bool rhs_is_trans;
  JAXX_Scaling_Mode scaling_mode;
  int64_t lhs_axis_boundary;
  int64_t rhs_axis_boundary;
  int64_t lhs_left_size;
  int64_t lhs_right_size;
  int64_t rhs_left_size;
  int64_t rhs_right_size;
};

struct GroupedGemmConfig {
  bool lhs_is_trans;
  bool rhs_is_trans;
  JAXX_Scaling_Mode scaling_mode;
  bool has_bias;
  bool use_async_d2h_group_sizes;
  int64_t lhs_axis_boundary;
  int64_t rhs_axis_boundary;
  int64_t lhs_left_size;
  int64_t lhs_right_size;
  int64_t rhs_left_size;
  int64_t rhs_right_size;
};

inline bool use_fp8(DType type) { return type == DType::kFloat8E4M3 || type == DType::kFloat8E5M2; }

// Activation

XLA_FFI_DECLARE_HANDLER_SYMBOL(ActLuHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ActLuInitializeHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(DActLuDBiasQuantizeHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(DActLuDBiasQuantizeInitializeHandler);

pybind11::tuple GetDActDBiasQuantizeWorkspaceSizes(size_t batch_size, size_t hidden_size,
                                                   DType in_dtype, DType out_dtype,
                                                   JAXX_Scaling_Mode scaling_mode,
                                                   JAXX_Quantize_Layout quantize_layout);

// Normalization
XLA_FFI_DECLARE_HANDLER_SYMBOL(NormForwardInitializeHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(NormForwardHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(NormBackwardInitializeHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(NormBackwardHandler);

pybind11::tuple GetNormForwardWorkspaceSizes(size_t batch_size, size_t hidden_size, DType in_dtype,
                                             DType w_dtype, DType out_dtype,
                                             NVTE_Norm_Type norm_type,
                                             JAXX_Scaling_Mode scaling_mode,
                                             bool zero_centered_gamma, float epsilon, int sm_margin,
                                             bool is_training);

pybind11::tuple GetNormBackwardWorkspaceSizes(size_t batch_size, size_t hidden_size, DType in_dtype,
                                              DType w_dtype, NVTE_Norm_Type norm_type,
                                              bool zero_centered_gamma, int sm_margin);

// Quantization
XLA_FFI_DECLARE_HANDLER_SYMBOL(DBiasQuantizeHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(GroupedQuantizeHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(GroupedQuantizeV2Handler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(GroupedRequantizeHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(DequantizeHandler);

pybind11::tuple GetDBiasQuantizeWorkspaceSizes(size_t batch_size, size_t hidden_size,
                                               DType in_dtype, DType out_dtype, DType scale_dtype,
                                               JAXX_Scaling_Mode scaling_mode,
                                               JAXX_Quantize_Layout quantize_layout);

// Softmax
XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledSoftmaxForwardHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledSoftmaxForwardInitializeHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledSoftmaxBackwardHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledSoftmaxBackwardInitializeHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledMaskedSoftmaxForwardHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledMaskedSoftmaxForwardInitializeHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledMaskedSoftmaxBackwardHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledMaskedSoftmaxBackwardInitializeHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledUpperTriangMaskedSoftmaxForwardHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledUpperTriangMaskedSoftmaxForwardInitializeHandler);

XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledUpperTriangMaskedSoftmaxBackwardHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ScaledUpperTriangMaskedSoftmaxBackwardInitializeHandler);

// Attention
std::string RebuildCudnnAttentionPlan(std::string_view description);
void RegisterCudnnGraph(int64_t hash0, int64_t hash1, std::string serialized_graph);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CudnnGraphHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CudnnGraphInitializeHandler);

// GEMM
XLA_FFI_DECLARE_HANDLER_SYMBOL(GemmHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(GemmV2Handler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(CollectiveGemmInitHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(GemmInitV2Handler);

// Grouped GEMM
XLA_FFI_DECLARE_HANDLER_SYMBOL(GroupedGemmD2HGroupSizesHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(GroupedGemmHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(GroupedGemmV2Handler);

// Amax
XLA_FFI_DECLARE_HANDLER_SYMBOL(RHTAmaxCalculationInitializeHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(RHTAmaxCalculationHandler);

// Inspect
XLA_FFI_DECLARE_HANDLER_SYMBOL(InspectHandler);

// Cudnn helpers
XLA_FFI_DECLARE_HANDLER_SYMBOL(CudnnHandleInitHandler);

// CuBLAS helpers
XLA_FFI_DECLARE_HANDLER_SYMBOL(CublasHandleInitHandler);

// Router
XLA_FFI_DECLARE_HANDLER_SYMBOL(FusedTopkWithScoreFunctionForwardHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(FusedTopkWithScoreFunctionBackwardHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(FusedMoEAuxLossForwardHandler);
pybind11::tuple GetFusedMoEAuxLossWorkspaceSizes();
XLA_FFI_DECLARE_HANDLER_SYMBOL(FusedMoEAuxLossBackwardHandler);

// Bootstrap EP (eager NCCL comm init); anchor released by ReleaseEpResources.
// max_token_dtype is the NVTEDType enum value (int) for the widest token dtype
// the group will dispatch.
void SetEpBootstrapParams(pybind11::bytes unique_id_bytes, int ep_size, int rank_within_group,
                          int num_experts, int max_tokens_per_rank, int max_recv_tokens_per_rank,
                          int hidden_dim, int max_token_dtype, bool drop_on_overflow,
                          bool borrowed_comm, bool deterministic, int num_topk,
                          int dispatch_fwd_num_sms, int combine_fwd_num_sms,
                          int dispatch_bwd_num_sms, int combine_bwd_num_sms, int shuffle_num_sms,
                          int preprocess_num_sms, bool overlap);
void ReleaseEpResources();
// Atexit-safe variant of ReleaseEpResources; never shuts down a borrowed
// backend (see definition).
void ReleaseEpResourcesAtExit();
// Return the handle_mem byte size for a layer config.
size_t EpHandleMemSize(int top_k, size_t dispatch_output_per_expert_alignment);
// Workspace bytes for the EP/GEMM overlap calls (nvte_ep_overlap_workspace_size).
size_t EpOverlapPrepare(size_t hidden_dim, size_t ffn_dim, size_t num_local_experts,
                        size_t recv_capacity, bool with_weight_grad, bool mxfp8, int top_k,
                        size_t dispatch_output_per_expert_alignment, int topk_idx_dtype);

// EpInstanceState type_id / type_info capsules for jax.ffi.register_ffi_type.
pybind11::capsule GetEpInstanceStateTypeIdCapsule();
pybind11::capsule GetEpInstanceStateTypeInfoCapsule();

// EP FFI handlers
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpInstantiateHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpPrepareHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpDispatchHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpPrepareAndDispatchHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpCombineHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpDispatchBwdHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpCombineBwdHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpDispatchGemmFwdHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpCombineGemmFwdHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpCombineGemmBwdHandler);
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpDispatchGemmBwdHandler);

// EP-specific execute stage of the borrowed-comm bootstrap op (see
// tex.ep.use_nccl_comm_from_xla). The prepare stage is the generic
// FfiRequestCliqueHandler in extensions/ffi_collectives.h.
XLA_FFI_DECLARE_HANDLER_SYMBOL(EpBootstrapBorrowedCommHandler);

// TopK
XLA_FFI_DECLARE_HANDLER_SYMBOL(TopkHandler);
pybind11::tuple GetTopkWorkspaceSizes(int batch_size, int seq_len, int k);

}  // namespace jax
}  // namespace transformer_engine

XLA_FFI_REGISTER_STRUCT_ATTR_DECODING(transformer_engine::jax::ClampedSwigluConfig,
                                      ::xla::ffi::StructMember<float>("limit"),
                                      ::xla::ffi::StructMember<float>("alpha"),
                                      ::xla::ffi::StructMember<float>("glu_linear_offset"));

XLA_FFI_REGISTER_STRUCT_ATTR_DECODING(
    transformer_engine::jax::ActivationConfig,
    ::xla::ffi::StructMember<transformer_engine::jax::ClampedSwigluConfig>("clamped_swiglu"));

XLA_FFI_REGISTER_STRUCT_ATTR_DECODING(
    transformer_engine::jax::GemmConfig,
    ::xla::ffi::StructMember<transformer_engine::jax::JAXX_Scaling_Mode>("scaling_mode"),
    ::xla::ffi::StructMember<transformer_engine::jax::JAXX_Collective_Op>("collective_op"),
    ::xla::ffi::StructMember<int64_t>("lhs_axis_boundary"),
    ::xla::ffi::StructMember<int64_t>("rhs_axis_boundary"),
    ::xla::ffi::StructMember<bool>("lhs_transposed"),
    ::xla::ffi::StructMember<bool>("rhs_transposed"));

XLA_FFI_REGISTER_STRUCT_ATTR_DECODING(
    transformer_engine::jax::GroupedGemmV2Config, ::xla::ffi::StructMember<bool>("lhs_is_trans"),
    ::xla::ffi::StructMember<bool>("rhs_is_trans"),
    ::xla::ffi::StructMember<transformer_engine::jax::JAXX_Scaling_Mode>("scaling_mode"),
    ::xla::ffi::StructMember<int64_t>("lhs_axis_boundary"),
    ::xla::ffi::StructMember<int64_t>("rhs_axis_boundary"),
    ::xla::ffi::StructMember<int64_t>("lhs_left_size"),
    ::xla::ffi::StructMember<int64_t>("lhs_right_size"),
    ::xla::ffi::StructMember<int64_t>("rhs_left_size"),
    ::xla::ffi::StructMember<int64_t>("rhs_right_size"));

XLA_FFI_REGISTER_STRUCT_ATTR_DECODING(
    transformer_engine::jax::GroupedGemmConfig, ::xla::ffi::StructMember<bool>("lhs_is_trans"),
    ::xla::ffi::StructMember<bool>("rhs_is_trans"),
    ::xla::ffi::StructMember<transformer_engine::jax::JAXX_Scaling_Mode>("scaling_mode"),
    ::xla::ffi::StructMember<bool>("has_bias"),
    ::xla::ffi::StructMember<bool>("use_async_d2h_group_sizes"),
    ::xla::ffi::StructMember<int64_t>("lhs_axis_boundary"),
    ::xla::ffi::StructMember<int64_t>("rhs_axis_boundary"),
    ::xla::ffi::StructMember<int64_t>("lhs_left_size"),
    ::xla::ffi::StructMember<int64_t>("lhs_right_size"),
    ::xla::ffi::StructMember<int64_t>("rhs_left_size"),
    ::xla::ffi::StructMember<int64_t>("rhs_right_size"));

// ENUM_ATTR and DICT_ATTR recoding need to be registered in the global namespace
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(transformer_engine::jax::JAXX_Scaling_Mode);
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(transformer_engine::jax::JAXX_Score_Function);
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(transformer_engine::jax::JAXX_Routing_Map_Format);
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(transformer_engine::jax::JAXX_Collective_Op);
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(transformer_engine::jax::JAXX_Quantize_Layout);

#endif  // TRANSFORMER_ENGINE_JAX_CSRC_FP8_MODULES_H_
