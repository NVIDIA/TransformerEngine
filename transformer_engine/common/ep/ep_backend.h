/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file ep_backend.h
 *  \brief Internal NCCL EP backend; not part of the public API. See ep.h.
 */

#ifndef TRANSFORMER_ENGINE_COMMON_EP_EP_BACKEND_H_
#define TRANSFORMER_ENGINE_COMMON_EP_EP_BACKEND_H_

#include <cuda_runtime_api.h>
#include <nccl.h>
#include <nccl_ep.h>
#include <transformer_engine/ep.h>
#include <transformer_engine/ep_gemm.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace transformer_engine {
namespace ep {

/*! \brief Readiness flags of an overlapped op: 1D int32, one flag per `granularity` rows (dispatch)
 *         or hidden columns (combine). Reset to -1; slot s is set to s once its unit is ready. */
struct EpSignal {
  NVTETensor ready;
  size_t granularity;
};

/*! \brief EP backend per CUDA device; owns the NCCL EP group, borrows the comm. */
class EPBackend {
 public:
  /*! \brief Access the current device's backend. Aborts if not initialized. */
  static EPBackend& get();

  /*! \brief Bootstrap on the current CUDA device. ep_comm is borrowed, must span config.ep_size
   *  ranks and must outlive shutdown(). */
  static void initialize(ncclComm_t ep_comm, NVTEEpGroupConfig config);

  /*! \brief Tear down all local backends. Idempotent. Does not destroy ep_comm_. */
  static void shutdown();

  // Host-only: handle_mem byte size for layer_cfg, the maximum across initialized local devices.
  static size_t handle_mem_size(NVTEEpLayerConfig layer_cfg);

  // Updates handle_mem with this step's routing and writes the recv counts.
  void prepare(NVTETensor handle_mem, const NVTETensor topk_idx, NVTETensor recv_tokens_per_expert,
               NVTETensor total_recv_tokens_per_rank, NVTETensor expert_offsets,
               NVTEEpLayerConfig layer_cfg, cudaStream_t stream);

  // Per-step ops below require a prior prepare(). A non-null dispatch_signal publishes one flag
  // per signal granularity rows of recv_tokens.
  void dispatch(NVTETensor handle_mem, const NVTETensor topk_idx, const NVTETensor tokens,
                const NVTECommWindow& tokens_win, const NVTETensor topk_weights,
                const NVTECommWindow& topk_weights_win, NVTETensor recv_tokens,
                const NVTECommWindow& recv_tokens_win, NVTETensor recv_topk_weights,
                const NVTECommWindow& recv_topk_weights_win, const EpSignal* dispatch_signal,
                const NVTEEpLayerConfig& layer_cfg, cudaStream_t stream);

  // Prepare and dispatch in one call. Writes the per-expert recv counts to recv_tokens_per_expert
  // and the pre-drop per-rank total to total_recv_tokens_per_rank (nullable). expert_token_offsets
  // (nullable) gets the padded offsets; the counts, total and offsets share one integer type.
  void prepare_and_dispatch(NVTETensor handle_mem, const NVTETensor topk_idx,
                            const NVTETensor tokens, const NVTECommWindow& tokens_win,
                            const NVTETensor topk_weights, const NVTECommWindow& topk_weights_win,
                            NVTETensor recv_tokens, const NVTECommWindow& recv_tokens_win,
                            NVTETensor recv_topk_weights,
                            const NVTECommWindow& recv_topk_weights_win,
                            NVTETensor recv_tokens_per_expert,
                            NVTETensor total_recv_tokens_per_rank, NVTETensor expert_token_offsets,
                            const EpSignal* dispatch_signal, NVTEEpLayerConfig layer_cfg,
                            cudaStream_t stream);

  // A non-null combine_signal starts the combine on column chunks as expert_out's producer
  // publishes them.
  void combine(NVTETensor handle_mem, const NVTETensor expert_out,
               const NVTECommWindow& expert_out_win, NVTETensor result,
               const EpSignal* combine_signal, const NVTEEpLayerConfig& layer_cfg,
               cudaStream_t stream);

  // g_recv_topk_weights: 1D [recv_capacity] f32; grad_topk_weights: 2D [T, top_k] f32.
  void dispatch_bwd(NVTETensor handle_mem, const NVTETensor grad, const NVTECommWindow& grad_win,
                    const NVTETensor g_recv_topk_weights,
                    const NVTECommWindow& g_recv_topk_weights_win, NVTETensor grad_tokens,
                    NVTETensor grad_topk_weights, const EpSignal* combine_signal,
                    const NVTEEpLayerConfig& layer_cfg, cudaStream_t stream);

  // dispatch_bwd in two calls on one stream: the return pushes grad and g_recv_topk_weights to the
  // source ranks; the reduce sums them into grad_tokens and grad_topk_weights. NCCL EP rejects any
  // other dispatch, combine or handle update on the group between them, and handle_mem stays intact.
  void dispatch_bwd_return(NVTETensor handle_mem, const NVTETensor grad,
                           const NVTECommWindow& grad_win, const NVTETensor g_recv_topk_weights,
                           const NVTECommWindow& g_recv_topk_weights_win, int num_tokens,
                           const EpSignal* combine_signal, const NVTEEpLayerConfig& layer_cfg,
                           cudaStream_t stream);
  void dispatch_bwd_reduce(NVTETensor handle_mem, NVTETensor grad_tokens,
                           NVTETensor grad_topk_weights, const NVTEEpLayerConfig& layer_cfg,
                           cudaStream_t stream);

  // dispatch_signal covers the rows of grad_expert_out.
  void combine_bwd(NVTETensor handle_mem, const NVTETensor grad, const NVTECommWindow& grad_win,
                   NVTETensor grad_expert_out, const NVTECommWindow& grad_expert_out_win,
                   const EpSignal* dispatch_signal, const NVTEEpLayerConfig& layer_cfg,
                   cudaStream_t stream);

  const NVTEEpGroupConfig& group_config() const { return group_config_; }

  // The first of NCCL_EP_COMM_SMS, NCCL_EP_DISPATCH_SMS, NCCL_EP_COMBINE_SMS,
  // NCCL_EP_DISPATCH_BWD_SMS and NCCL_EP_COMBINE_BWD_SMS set at bootstrap, or null. The group
  // applies it over the SM counts of group_config().
  const char* sm_count_env() const { return sm_count_env_; }

  // Whether the group uses the scan metadata exchange: a deterministic group with overlap, or
  // NCCL_EP_HT_AG_SCAN_MODE on at bootstrap. The dispatch then does not count the routing or write
  // the expert layout itself.
  bool scan_metadata() const { return scan_metadata_; }

  // The cap on concurrent fused-EP SMs: device SMs minus reserved_sms (device with no reserve).
  // Every set of EP kernels that runs at once fits in it, leaving reserved_sms free for other
  // streams.
  int ep_sm_count() const { return ep_sm_count_; }

  // SMs the combine reduce occupies beside the GEMM within ep_sm_count(): 0 with no reserve, else
  // the shuffle SMs plus the reduce's one wait-block CTA. The combine-side GEMM subtracts it.
  int combine_reserve_sms() const { return combine_reserve_sms_; }
  ~EPBackend();

 private:
  EPBackend() = default;
  EPBackend(const EPBackend&) = delete;
  EPBackend& operator=(const EPBackend&) = delete;

  void init(ncclComm_t ep_comm, NVTEEpGroupConfig config);

  // Caller must hold mutex_.
  void shutdown_locked();

  static EPBackend& instance(int device);
  static void validate_config(const NVTEEpGroupConfig& config);

  // A layer's top_k must not exceed the group's num_topk, when the group sets one.
  void check_top_k(int top_k) const;

  // Open a fresh ncclEpHandle over handle_mem; num_topk=-1 when no per-token weights are carried.
  ncclEpHandle_t open_handle(void* handle_mem, size_t handle_mem_size, int num_topk,
                             size_t dispatch_output_per_expert_alignment);

  ncclEpGroup_t ep_group_{nullptr};
  ncclComm_t ep_comm_{nullptr};
  NVTEEpGroupConfig group_config_{};
  const char* sm_count_env_{nullptr};
  bool scan_metadata_{false};
  // Cap on concurrent fused-EP SMs and the combine reduce's reservation beside the GEMM.
  int ep_sm_count_{0};
  int combine_reserve_sms_{0};
  // PDL state: the last forward dispatch was signaled, and NCCL EP runs unfused sync.
  bool last_forward_signaled_{false};
  bool unfused_sync_{false};
  ncclEpPdl_t dispatch_pdl(bool signaled, bool forward);
  ncclEpPdl_t combine_pdl(bool signaled, bool backward) const;
  std::atomic<bool> initialized_{false};
  std::mutex mutex_;

  // Bind a new handle to handle_mem's prepared contents; the caller owns it. Holds mutex_.
  ncclEpHandle_t import_handle_locked(void* handle_mem, size_t handle_mem_size, int num_tokens,
                                      NVTEEpLayerConfig layer_cfg);

  // Issue ncclEpDispatch on handle; recv_tokens_per_expert and expert_token_offsets, when given,
  // receive the counts and offsets. Caller must hold mutex_.
  void issue_dispatch_locked(ncclEpHandle_t handle, const NVTETensor topk_idx,
                             const NVTETensor tokens, const NVTECommWindow& tokens_win,
                             const NVTETensor topk_weights, const NVTECommWindow& topk_weights_win,
                             NVTETensor recv_tokens, const NVTECommWindow& recv_tokens_win,
                             NVTETensor recv_topk_weights,
                             const NVTECommWindow& recv_topk_weights_win,
                             NVTETensor recv_tokens_per_expert,
                             NVTETensor total_recv_tokens_per_rank, NVTETensor expert_token_offsets,
                             const EpSignal* dispatch_signal, cudaStream_t stream);

  // devices_mutex_ protects the map; each backend's mutex_ protects its state.
  static std::mutex devices_mutex_;
  static std::unordered_map<int, std::unique_ptr<EPBackend>> devices_;
};

// A caller's versioned layer config copied into the current layout.
NVTEEpLayerConfig normalize_layer_config(const NVTEEpLayerConfig* cfg);

// A caller's versioned overlap config copied into the current layout; null takes the defaults.
NVTEEpOverlapConfig normalize_overlap_config(const NVTEEpOverlapConfig* cfg);

}  // namespace ep
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_EP_EP_BACKEND_H_
