/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_RTC_MEGA_MOE_H_
#define TRANSFORMER_ENGINE_COMMON_RTC_MEGA_MOE_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace transformer_engine::rtc {

// Contiguous expert-major routes. offsets contains experts+1 row boundaries.
// The device pointer table holds all FC1 pointers then all FC2 pointers. For
// backward the two corresponding gradient pointer arrays follow them.
struct MegaMoEProblem {
  const void *x;
  const float *probs;
  const int *offsets;
  const void *weights;
  int rows;
  int hidden;
  int intermediate;
  int experts;
  bool fp16;
};

// Expert-major symmetric row buffers addressed by the source token's route positions.
struct MegaMoEBulkTransport {
  const int *ids, *positions;
  void *peer0, *peer1;
  int64_t tokens, capacity, row_stride, col_stride, id_row_stride, id_slot_stride;
  int hidden, topk, experts, rank;
};

// V900 training only. splits contains 1..32 expert heights, all multiples
// of 128. For uniform groups, pass null splits and the two BF16 strides.
// The rowwise E4M3 outputs are [M_i, cols] and [cols, M_i] per group,
// each with independent GEMM-swizzled scales.
void v900_mxfp8_quantize_transpose(const void *input, const int64_t *splits, int groups, int rows,
                                   int cols, int group_stride, int row_stride, void *row, void *col,
                                   void *sr, void *sc, cudaStream_t stream);

// Same output layout for a host list of equal-sized, discrete expert weights.
void v900_mxfp8_multi_quantize(const void *const *inputs, int groups, int rows, int cols, void *row,
                               void *col, void *sr, void *sc, cudaStream_t stream);

struct MegaMoEGradArgs;
enum class MegaMoEGradGemm { kRecompute, kDgrad, kWgrad };
void mega_moe_grad_gemm(MegaMoEGradGemm op, const MegaMoEGradArgs &p, bool fp16, bool fp32_out,
                        cudaStream_t stream);
void mega_moe_activation_backward(const MegaMoEProblem &p, const void *projection,
                                  const void *dactivation, void *activation, void *dprojection,
                                  float *dp, cudaStream_t stream);

struct MegaMoEFusedArgs;
struct MegaMoETrainArgs;
void mega_moe_train_linear(const MegaMoETrainArgs &p, bool pull, bool transpose,
                           cudaStream_t stream);
void mega_moe_fused_pre_dispatch(const MegaMoEFusedArgs &p, cudaStream_t stream);
void mega_moe_fused_layers(const MegaMoEFusedArgs &p, cudaStream_t stream);

void mega_moe_bulk_transport(const MegaMoEBulkTransport &p, void *local, bool pull,
                             cudaStream_t stream);

void mega_moe_combine(const void *slots, void *output, int64_t tokens, int topk, int hidden,
                      bool fp16, cudaStream_t stream);
bool mega_moe_grouped_forward_supported();
void mega_moe_forward(const MegaMoEProblem &p, void *activation, void *out, cudaStream_t stream);
void mega_moe_peer_forward(const MegaMoEProblem &p, const void *peers, const void *routes,
                           void *activation, int world, int max_tokens, int max_slots,
                           cudaStream_t stream);
void mega_moe_backward(const MegaMoEProblem &p, const void *dy, void *projection, void *activation,
                       void *dactivation, void *dprojection, void *dx, float *dp,
                       cudaStream_t stream);

}  // namespace transformer_engine::rtc

#endif  // TRANSFORMER_ENGINE_COMMON_RTC_MEGA_MOE_H_
