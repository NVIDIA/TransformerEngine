/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/* Calls every function in the Transformer Engine C API from a C translation
 * unit. Compiling this file checks that the public headers are valid C, and
 * linking it checks that each function is exported with C linkage. The calls
 * use placeholder arguments and must never be executed.
 *
 * When adding a function to the C API, add a call to it here.
 */

#include <stddef.h>
#include <transformer_engine/activation.h>
#include <transformer_engine/cast.h>
#include <transformer_engine/cast_transpose_noop.h>
#include <transformer_engine/comm_gemm.h>
#include <transformer_engine/cudnn.h>
#include <transformer_engine/dropout.h>
#include <transformer_engine/ep.h>
#include <transformer_engine/fused_attn.h>
#include <transformer_engine/fused_rope.h>
#include <transformer_engine/fused_router.h>
#include <transformer_engine/gemm.h>
#include <transformer_engine/hadamard_transform.h>
#include <transformer_engine/linear_attention.h>
#include <transformer_engine/multi_stream.h>
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/newton_schulz.h>
#include <transformer_engine/normalization.h>
#include <transformer_engine/padding.h>
#include <transformer_engine/permutation.h>
#include <transformer_engine/recipe.h>
#include <transformer_engine/softmax.h>
#include <transformer_engine/swizzle.h>
#include <transformer_engine/topk.h>
#include <transformer_engine/transformer_engine.h>
#include <transformer_engine/transpose.h>
#include <transformer_engine/utils.h>

void call_every_c_api_function(void);

void call_every_c_api_function(void) {
  NVTEShape shape = {{0}, 0};
  NVTECommWindow window = {NULL, 0, NULL, 0};

  /* activation.h */
  nvte_gelu(NULL, NULL, NULL);
  nvte_group_gelu(NULL, NULL, NULL);
  nvte_silu(NULL, NULL, NULL);
  nvte_group_silu(NULL, NULL, NULL);
  nvte_group_scaled_swiglu(NULL, NULL, NULL, NULL);
  nvte_group_scaled_clamped_swiglu(NULL, NULL, NULL, 0, 0, 0, NULL);
  nvte_relu(NULL, NULL, NULL);
  nvte_group_relu(NULL, NULL, NULL);
  nvte_qgelu(NULL, NULL, NULL);
  nvte_group_qgelu(NULL, NULL, NULL);
  nvte_srelu(NULL, NULL, NULL);
  nvte_group_srelu(NULL, NULL, NULL);
  nvte_dgelu(NULL, NULL, NULL, NULL);
  nvte_group_dgelu(NULL, NULL, NULL, NULL);
  nvte_dsilu(NULL, NULL, NULL, NULL);
  nvte_group_dsilu(NULL, NULL, NULL, NULL);
  nvte_drelu(NULL, NULL, NULL, NULL);
  nvte_group_drelu(NULL, NULL, NULL, NULL);
  nvte_dqgelu(NULL, NULL, NULL, NULL);
  nvte_group_dqgelu(NULL, NULL, NULL, NULL);
  nvte_dsrelu(NULL, NULL, NULL, NULL);
  nvte_group_dsrelu(NULL, NULL, NULL, NULL);
  nvte_glu(NULL, NULL, NULL);
  nvte_dglu(NULL, NULL, NULL, NULL);
  nvte_geglu(NULL, NULL, NULL);
  nvte_swiglu(NULL, NULL, NULL);
  nvte_situglu(NULL, NULL, 0, 0, NULL);
  nvte_clamped_swiglu(NULL, NULL, 0, 0, NULL);
  nvte_clamped_swiglu_v2(NULL, NULL, 0, 0, 0, NULL);
  nvte_scaled_swiglu(NULL, NULL, NULL, 0, NULL);
  nvte_scaled_situglu(NULL, NULL, NULL, 0, 0, 0, NULL);
  nvte_scaled_clamped_swiglu(NULL, NULL, NULL, 0, 0, 0, 0, NULL);
  nvte_reglu(NULL, NULL, NULL);
  nvte_qgeglu(NULL, NULL, NULL);
  nvte_sreglu(NULL, NULL, NULL);
  nvte_dgeglu(NULL, NULL, NULL, NULL);
  nvte_dswiglu(NULL, NULL, NULL, NULL);
  nvte_dsituglu(NULL, NULL, NULL, 0, 0, NULL);
  nvte_clamped_dswiglu(NULL, NULL, NULL, 0, 0, NULL);
  nvte_clamped_dswiglu_v2(NULL, NULL, NULL, 0, 0, 0, NULL);
  nvte_scaled_dswiglu(NULL, NULL, NULL, NULL, NULL, 0, NULL);
  nvte_scaled_dsituglu(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, NULL);
  nvte_scaled_clamped_dswiglu(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, NULL);
  nvte_dreglu(NULL, NULL, NULL, NULL);
  nvte_dqgeglu(NULL, NULL, NULL, NULL);
  nvte_dsreglu(NULL, NULL, NULL, NULL);
  nvte_scaled_srelu(NULL, NULL, NULL, NULL);
  nvte_scaled_dsrelu(NULL, NULL, NULL, NULL, NULL, NULL);

  /* cast.h */
  nvte_quantize(NULL, NULL, NULL);
  nvte_group_quantize(NULL, NULL, NULL, NULL);
  nvte_quantize_noop(NULL, NULL, NULL, NULL);
  nvte_quantize_v2(NULL, NULL, NULL, NULL);
  nvte_quantize_dbias(NULL, NULL, NULL, NULL, NULL);
  nvte_group_quantize_dbias(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_quantize_dbias_dgelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_group_quantize_dbias_dgelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_quantize_dbias_dsilu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_group_quantize_dbias_dsilu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_quantize_dbias_drelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_group_quantize_dbias_drelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_quantize_dbias_dqgelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_group_quantize_dbias_dqgelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_quantize_dbias_dsrelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_group_quantize_dbias_dsrelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_dequantize(NULL, NULL, NULL);
  nvte_group_dequantize(NULL, NULL, NULL);
  nvte_group_requantize(NULL, NULL, NULL, NULL, NULL);
  nvte_multi_tensor_quantize(NULL, NULL, NULL, 0, NULL);
  nvte_group_nvfp4_quantize_with_amax(NULL, NULL, NULL, 0, NULL, NULL);
  nvte_group_nvfp4_compute_amax(NULL, NULL, NULL, 0, NULL);

  /* cast_transpose_noop.h */
  nvte_transpose_with_noop(NULL, NULL, NULL, NULL);
  nvte_cast_transpose_with_noop(NULL, NULL, NULL, NULL);

  /* comm_gemm.h */
  nvte_comm_gemm_ctx_create(NULL, 0, 0);
  nvte_comm_gemm_ctx_destroy(NULL);
  nvte_all_gather_gemm(NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, NULL, 0);
  nvte_gemm_reduce_scatter(NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, NULL, 0);
  nvte_gemm_all_reduce(NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, NULL, 0);
  nvte_comm_gemm_numroc(NULL, 0);
  nvte_comm_gemm_workspace(NULL, NULL);
  nvte_cublasmp_version();
  nvte_built_with_cublasmp();

  /* cudnn.h */
  nvte_cudnn_handle_init();

  /* dropout.h */
  nvte_dropout_fwd(NULL, NULL, NULL, NULL, 0, NULL);
  nvte_dropout_bwd(NULL, NULL, NULL, 0, NULL);

  /* ep.h */
  nvte_ep_initialize(NULL, NULL);
  nvte_ep_shutdown();
  nvte_ep_handle_mem_size(NULL);
  nvte_ep_prepare(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_ep_dispatch(NULL, NULL, NULL, window, NULL, window, NULL, window, NULL, window, NULL);
  nvte_ep_dispatch_v2(NULL, NULL, NULL, window, NULL, window, NULL, window, NULL, window, NULL,
                      NULL);
  nvte_ep_prepare_and_dispatch(NULL, NULL, NULL, window, NULL, window, NULL, window, NULL, window,
                               NULL, NULL, NULL, NULL);
  nvte_ep_combine(NULL, NULL, window, NULL, NULL);
  nvte_ep_combine_v2(NULL, NULL, window, NULL, NULL, NULL);
  nvte_ep_dispatch_bwd(NULL, NULL, window, NULL, window, NULL, NULL, NULL);
  nvte_ep_dispatch_bwd_v2(NULL, NULL, window, NULL, window, NULL, NULL, NULL, NULL);
  nvte_ep_combine_bwd(NULL, NULL, window, NULL, window, NULL);
  nvte_ep_combine_bwd_v2(NULL, NULL, window, NULL, window, NULL, NULL);

  /* fused_attn.h */
  nvte_get_qkv_layout_group(0);
  nvte_get_qkv_format(0);
  nvte_get_q_format(0);
  nvte_get_kv_format(0);
  nvte_create_fused_attn_config();
  nvte_destroy_fused_attn_config(NULL);
  nvte_get_fused_attn_config_attribute(NULL, 0, NULL, 0, NULL);
  nvte_set_fused_attn_config_attribute(NULL, 0, NULL, 0);
  nvte_create_fused_attn_fwd_params();
  nvte_destroy_fused_attn_fwd_params(NULL);
  nvte_get_fused_attn_fwd_params_attribute(NULL, 0, NULL, 0, NULL);
  nvte_set_fused_attn_fwd_params_attribute(NULL, 0, NULL, 0);
  nvte_create_fused_attn_bwd_params();
  nvte_destroy_fused_attn_bwd_params(NULL);
  nvte_get_fused_attn_bwd_params_attribute(NULL, 0, NULL, 0, NULL);
  nvte_set_fused_attn_bwd_params_attribute(NULL, 0, NULL, 0);
  nvte_get_fused_attn_backend_v2(NULL, NULL);
  nvte_get_fused_attn_backend(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  nvte_fused_attn_fwd_v2(NULL);
  nvte_fused_attn_fwd(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                      NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL, NULL);
  nvte_fused_attn_bwd_v2(NULL);
  nvte_fused_attn_bwd(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                      NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                      NULL, NULL);
  nvte_populate_rng_state_async(NULL, NULL, 0, 0, 0, NULL);
  nvte_get_runtime_num_segments(NULL, NULL, 0, NULL);
  nvte_cu_seqlens_to_actual_seqlens(NULL, NULL, NULL, NULL, NULL);
  nvte_extract_seed_and_offset(NULL, 0, NULL, 0, NULL, 0, 0, NULL);
  nvte_copy_to_kv_cache(NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, NULL);
  nvte_cp_thd_read_half_tensor(NULL, NULL, NULL, 0, NULL);
  nvte_cp_thd_second_half_lse_correction(NULL, NULL, NULL, 0, NULL);
  nvte_cp_thd_read_second_half_lse(NULL, NULL, NULL, 0, 0, NULL);
  nvte_cp_thd_out_correction(NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, NULL);
  nvte_cp_thd_grad_correction(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_cp_thd_get_partitioned_indices(NULL, NULL, 0, 0, 0, NULL);
  nvte_thd_sequence_order_to_cp_rank_order(NULL, NULL, NULL, 0, 0, NULL);
  nvte_thd_cp_rank_order_to_sequence_order(NULL, NULL, NULL, 0, 0, NULL);
  nvte_thd_copy_valid_tokens_from_per_split_to_rank_local(NULL, NULL, NULL, NULL, 0, NULL);
  nvte_convert_thd_to_bshd(NULL, NULL, NULL, 0, 0, NULL);
  nvte_convert_bshd_to_thd(NULL, NULL, NULL, 0, NULL);
  nvte_prepare_flash_attn_fwd(NULL, NULL, NULL);
  nvte_prepare_flash_attn_bwd(NULL, NULL, NULL, NULL, NULL);
  nvte_multi_tensor_transpose_to_bhsd(NULL, NULL, 0, 0, NULL);
  nvte_multi_tensor_pad_last_dim(NULL, NULL, 0, NULL);

  /* fused_rope.h */
  nvte_fused_rope_forward(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                          NULL);
  nvte_fused_rope_backward(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           NULL);
  nvte_fused_qkv_rope_forward(NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                              0, 0, 0, NULL);
  nvte_fused_qkv_rope_backward(NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                               0, NULL);
  nvte_fused_mla_kv_rope_mxfp8(NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL);

  /* fused_router.h */
  nvte_fused_topk_with_score_function_forward(NULL, 0, 0, 0, 0, 0, 0, 0, 0, NULL, NULL, NULL, NULL,
                                              NULL);
  nvte_fused_topk_with_score_function_forward_v2(NULL, 0, 0, 0, 0, 0, 0, 0, 0, NULL, NULL, NULL, 0,
                                                 NULL, NULL);
  nvte_fused_topk_with_score_function_forward_with_indices(NULL, 0, 0, 0, 0, 0, 0, 0, 0, NULL, NULL,
                                                           NULL, NULL, NULL);
  nvte_fused_topk_with_score_function_forward_qb_v2(NULL, 0, 0, 0, 0, NULL, NULL, NULL, 0, NULL,
                                                    NULL, NULL, NULL, 0, NULL);
  nvte_fused_topk_with_score_function_forward_qb_v2_unchecked(NULL, 0, 0, 0, 0, NULL, NULL, NULL, 0,
                                                              NULL, NULL, NULL, NULL, 0, NULL);
  nvte_fused_topk_with_score_function_forward_qb_with_indices(NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                                                              NULL, NULL, NULL, NULL, 0, NULL);
  nvte_fused_topk_with_score_function_forward_qb_with_indices_unchecked(NULL, 0, 0, 0, 0, NULL,
                                                                        NULL, NULL, NULL, NULL,
                                                                        NULL, NULL, 0, NULL);
  nvte_qb_histogram_accumulate(NULL, NULL, NULL, NULL, NULL);
  nvte_qb_histogram_accumulate_unchecked(NULL, NULL, NULL, NULL, NULL);
  nvte_fused_topk_with_score_function_backward(NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, NULL, NULL);
  nvte_fused_topk_with_score_function_backward_v2(NULL, 0, NULL, NULL, 0, 0, 0, 0, 0, 0, NULL,
                                                  NULL);
  nvte_fused_topk_with_score_function_backward_with_indices(NULL, NULL, NULL, 0, 0, 0, 0, 0, 0,
                                                            NULL, NULL);
  nvte_fused_topk_with_aux_loss_scores_is_supported(0, 0, 0, 0, 0);
  nvte_fused_topk_with_aux_loss_scores_forward(NULL, 0, 0, 0, 0, 0, 0, 0, NULL, NULL, NULL, NULL,
                                               NULL, NULL, NULL);
  nvte_fused_topk_with_aux_loss_scores_backward(NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, NULL, NULL);
  nvte_fused_score_for_moe_aux_loss_forward(NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL);
  nvte_fused_score_for_moe_aux_loss_forward_v2(NULL, 0, 0, 0, 0, NULL, NULL, 0, NULL, NULL);
  nvte_fused_score_for_moe_aux_loss_backward(NULL, NULL, 0, 0, 0, 0, NULL, NULL);
  nvte_fused_moe_aux_loss_forward(NULL, NULL, 0, 0, 0, 0, 0, 0, NULL, NULL, NULL);
  nvte_fused_moe_aux_loss_forward_graph_safe(NULL, NULL, NULL, 0, 0, 0, 0, 0, NULL, NULL, NULL);
  nvte_fused_moe_aux_loss_forward_v2(NULL, NULL, 0, 0, 0, 0, 0, 0, NULL, NULL, NULL, NULL);
  nvte_fused_moe_aux_loss_forward_graph_safe_v2(NULL, NULL, NULL, 0, 0, 0, 0, 0, NULL, NULL, NULL,
                                                NULL);
  nvte_fused_moe_aux_loss_backward(NULL, NULL, 0, 0, NULL, NULL, NULL);

  /* gemm.h */
  nvte_get_cublaslt_build_version();
  nvte_create_matmul_config();
  nvte_get_matmul_config_attribute(NULL, 0, NULL, 0, NULL);
  nvte_set_matmul_config_attribute(NULL, 0, NULL, 0);
  nvte_destroy_matmul_config(NULL);
  nvte_create_grouped_matmul_config();
  nvte_get_grouped_matmul_config_attribute(NULL, 0, NULL, 0, NULL);
  nvte_set_grouped_matmul_config_attribute(NULL, 0, NULL, 0);
  nvte_destroy_grouped_matmul_config(NULL);
  nvte_cublas_gemm(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL);
  nvte_cublas_gemm_v2(0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_cublas_gemm_strided_batched(0, 0, NULL, NULL, 0, NULL, 0, NULL, NULL, NULL, 0, NULL, NULL,
                                   NULL);
  nvte_cublas_gemm_strided_batched_mxfp8(0, 0, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, NULL, NULL,
                                         0, NULL, NULL, NULL);
  nvte_cublas_gemm_scaled(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, NULL, 0, 0, 0, 0, NULL);
  nvte_cublas_atomic_gemm(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, NULL, 0, 0, 0, 0, 0, 0, NULL,
                          NULL);
  nvte_multi_tensor_gemm(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, NULL, 0, 0, 0, NULL);
  nvte_get_grouped_gemm_setup_workspace_size(0);
  nvte_convert_int32_to_int64(NULL, NULL, 0, NULL);
  nvte_convert_int32_to_int64_with_multiplier(NULL, NULL, 0, 0, NULL);
  nvte_compute_grouped_tensor_offsets(NULL, NULL, 0, 0, NULL);
  nvte_grouped_gemm(NULL, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_grouped_gemm_with_discrete_inputA(NULL, 0, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                                         NULL, NULL);
  nvte_grouped_gemm_with_discrete_out(NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, NULL, NULL, NULL,
                                      NULL, NULL);
  nvte_grouped_bias_add(NULL, NULL, NULL);
  nvte_grouped_scaled_bias_add(NULL, NULL, NULL, NULL);
  nvte_cublas_handle_init();

  /* hadamard_transform.h */
  nvte_hadamard_transform(NULL, NULL, 0, 0, NULL);
  nvte_hadamard_transform_amax(NULL, NULL, 0, 0, NULL);
  nvte_hadamard_transform_cast_fusion_columnwise(NULL, NULL, NULL, NULL, NULL);
  nvte_quantize_with_hadamard_transform(NULL, NULL, NULL, NULL, NULL);
  nvte_group_hadamard_transform_amax(NULL, NULL, NULL, 0, 0, 0, NULL);
  nvte_group_hadamard_transform_amax_graph_safe(NULL, NULL, 0, 0, NULL);
  nvte_group_hadamard_transform_cast_fusion_columnwise(NULL, NULL, NULL, NULL, 0, NULL, NULL);
  nvte_group_hadamard_transform_cast_fusion(NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL);
  nvte_group_hadamard_transform_cast_fusion_graph_safe(NULL, NULL, NULL, NULL, NULL, NULL);

  /* linear_attention.h */
  nvte_linear_attention_affine_prefix(NULL, NULL, NULL, NULL, NULL, NULL);

  /* multi_stream.h */
  nvte_get_num_compute_streams();
  nvte_get_compute_stream(0);
  nvte_get_compute_stream_event(0);

  /* multi_tensor.h */
  nvte_multi_tensor_l2norm_cuda(0, NULL, NULL, 0, 0, NULL, NULL, NULL, NULL, 0, 0, NULL);
  nvte_multi_tensor_unscale_l2norm_cuda(0, NULL, NULL, 0, 0, NULL, NULL, NULL, NULL, NULL, 0, 0,
                                        NULL);
  nvte_multi_tensor_adam_cuda(0, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL);
  nvte_multi_tensor_adam_param_remainder_cuda(0, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL);
  nvte_multi_tensor_adam_fp8_cuda(0, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL);
  nvte_multi_tensor_adam_capturable_cuda(0, NULL, NULL, 0, 0, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL,
                                         NULL);
  nvte_multi_tensor_adam_capturable_master_cuda(0, NULL, NULL, 0, 0, NULL, 0, 0, 0, NULL, 0, 0, 0,
                                                NULL, NULL);
  nvte_multi_tensor_sgd_cuda(0, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL);
  nvte_multi_tensor_scale_cuda(0, NULL, NULL, 0, 0, 0, NULL);
  nvte_multi_tensor_scale_tensor_cuda(0, NULL, NULL, 0, 0, NULL, NULL);
  nvte_multi_tensor_compute_scale_and_scale_inv_cuda(0, NULL, NULL, 0, 0, 0, 0, 0, NULL);
  nvte_multi_tensor_compute_scale_inv_e8m0_cuda(0, NULL, 0, 0, NULL);
  nvte_group_amax(NULL, NULL, NULL, 0, NULL);
  nvte_group_amax_graph_safe(NULL, NULL, NULL);

  /* newton_schulz.h */
  nvte_cusolvermp_ctx_create(NULL, 0, 0);
  nvte_cusolvermp_ctx_destroy(NULL);
  nvte_newton_schulz(NULL, 0, 0, NULL, 0, NULL, 0, NULL);

  /* normalization.h */
  nvte_layernorm_fwd(NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, 0, NULL);
  nvte_layernorm_bwd(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, NULL);
  nvte_rmsnorm_fwd(NULL, NULL, 0, NULL, NULL, NULL, 0, 0, NULL);
  nvte_rmsnorm_bwd(NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, NULL);
  nvte_rmsnorm_bwd_add(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, NULL);
  nvte_enable_cudnn_norm_fwd(0);
  nvte_enable_cudnn_norm_bwd(0);
  nvte_enable_zero_centered_gamma_in_weight_dtype(0);

  /* padding.h */
  nvte_multi_padding(0, NULL, NULL, NULL, NULL);
  nvte_multi_unpadding(0, NULL, NULL, NULL, NULL);

  /* permutation.h */
  nvte_permute(NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, NULL);
  nvte_unpermute(NULL, NULL, NULL, NULL, 0, 0, 0, NULL);
  nvte_device_radix_sort_pairs(NULL, NULL, NULL, NULL, NULL, NULL, 0);

  /* recipe.h */
  nvte_delayed_scaling_recipe_amax_and_scale_update(NULL, NULL, NULL, NULL, NULL, 0, 0, NULL);
  nvte_delayed_scaling_recipe_amax_and_scale_update_after_reduction(NULL, NULL, NULL, 0, NULL, 0, 0,
                                                                    NULL);
  nvte_compute_amax(NULL, NULL, NULL);
  nvte_compute_amax_with_config(NULL, NULL, NULL, NULL);
  nvte_group_compute_amax_with_config(NULL, NULL, NULL, NULL);
  nvte_compute_scale_from_amax(NULL, NULL, NULL);
  nvte_group_compute_scale_from_amax(NULL, NULL, NULL);
  nvte_fp8_block_scaling_compute_partial_amax(NULL, NULL, 0, 0, 0, 0, 0, 0, NULL);
  nvte_fp8_block_scaling_partial_cast(NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, NULL);
  nvte_mxfp8_scaling_compute_partial_amax(NULL, NULL, NULL, 0, 0, 0, NULL);
  nvte_mxfp8_scaling_partial_cast(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, NULL);
  nvte_nvfp4_compute_per_tensor_scale(NULL, 0, NULL, 0, 0, NULL, NULL);
  nvte_nvfp4_2d_compute_partial_amax(NULL, NULL, 0, 0, 0, 0, 0, 0, NULL);
  nvte_nvfp4_2d_partial_cast(NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, NULL);
  nvte_nvfp4_2d_partial_cast_v2(NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, NULL);
  nvte_nvfp4_expand_scale_to_fp8(NULL, NULL, 0, 0, 0, 0, NULL);
  nvte_nvfp4_expand_scale_to_fp8_v2(NULL, NULL, 0, 0, 0, 0, 0, NULL);
  nvte_nvfp4_compute_per_block_scale(NULL, NULL, NULL, NULL);
  nvte_nvfp4_compute_per_block_scale_v2(NULL, NULL, NULL, 0, NULL);
  nvte_nvfp4_fused_scale(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, NULL);
  nvte_nvfp4_fused_scale_v2(NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, NULL);
  nvte_nvfp4_compute_global_scale(NULL, NULL, NULL);
  nvte_nvfp4_compute_global_scale_v2(NULL, NULL, 0, NULL);

  /* softmax.h */
  nvte_scaled_softmax_forward(NULL, NULL, 0, NULL);
  nvte_scaled_softmax_backward(NULL, NULL, NULL, 0, NULL);
  nvte_scaled_masked_softmax_forward(NULL, NULL, NULL, 0, NULL);
  nvte_scaled_masked_softmax_backward(NULL, NULL, NULL, 0, NULL);
  nvte_scaled_upper_triang_masked_softmax_forward(NULL, NULL, 0, NULL);
  nvte_scaled_upper_triang_masked_softmax_backward(NULL, NULL, NULL, 0, NULL);
  nvte_scaled_aligned_causal_masked_softmax_forward(NULL, NULL, 0, NULL);
  nvte_scaled_aligned_causal_masked_softmax_backward(NULL, NULL, NULL, 0, NULL);

  /* swizzle.h */
  nvte_swizzle_scaling_factors(NULL, NULL, NULL);
  nvte_pack_mxfp8_scales_for_batched_gemm(NULL, NULL, 0, 0, NULL);
  nvte_pack_mxfp8_columnwise_scales_for_batched_gemm(NULL, NULL, 0, NULL);
  nvte_multi_tensor_swizzle_scaling_factors(NULL, NULL, 0, NULL);
  nvte_multi_tensor_swizzle_scaling_factors_unchecked(NULL, NULL, 0, NULL);
  nvte_unswizzle_scaling_factors(NULL, NULL, NULL);
  nvte_multi_tensor_unswizzle_scaling_factors(NULL, NULL, 0, NULL);
  nvte_swizzle_block_scaling_to_mxfp8_scaling_factors(NULL, NULL, NULL);
  nvte_multi_tensor_swizzle_block_scaling_to_mxfp8_scaling_factors(NULL, NULL, 0, NULL);
  nvte_swizzle_grouped_block_scaling_to_mxfp8_scaling_factors(NULL, NULL, NULL);
  nvte_get_grouped_block_scaling_to_mxfp8_scale_inv_size(NULL);
  nvte_swizzle_grouped_scaling_factors(NULL, NULL, NULL);
  nvte_unswizzle_grouped_scaling_factors(NULL, NULL, NULL);

  /* topk.h */
  nvte_topk(NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0);

  /* transformer_engine.h */
  nvte_create_tensor(0);
  nvte_create_tensors(0, NULL, 0);
  nvte_destroy_tensor(NULL);
  nvte_destroy_tensors(NULL, 0);
  nvte_tensor_data(NULL);
  nvte_tensor_columnwise_data(NULL);
  nvte_make_shape(NULL, 0);
  nvte_tensor_shape(NULL);
  nvte_tensor_columnwise_shape(NULL);
  nvte_tensor_ndims(NULL);
  nvte_tensor_size(NULL, 0);
  nvte_tensor_size_bytes(NULL);
  nvte_tensor_numel(NULL);
  nvte_tensor_element_size(NULL);
  nvte_tensor_element_size_bits(NULL);
  nvte_tensor_type(NULL);
  nvte_tensor_amax(NULL);
  nvte_tensor_scale(NULL);
  nvte_tensor_scale_inv(NULL);
  nvte_tensor_scale_inv_shape(NULL);
  nvte_zero_tensor(NULL, NULL);
  nvte_set_tensor_param(NULL, 0, NULL);
  nvte_get_tensor_param(NULL, 0);
  nvte_set_tensor_param_v2(NULL, 0, NULL, 0);
  nvte_get_tensor_param_v2(NULL, 0, NULL, 0, NULL);
  nvte_tensor_scaling_mode(NULL);
  nvte_tensor_pack_create(NULL);
  nvte_tensor_pack_destroy(NULL);
  nvte_create_quantization_config();
  nvte_get_quantization_config_attribute(NULL, 0, NULL, 0, NULL);
  nvte_set_quantization_config_attribute(NULL, 0, NULL, 0);
  nvte_destroy_quantization_config(NULL);
  nvte_is_non_tn_fp8_gemm_supported();
  nvte_memset(NULL, 0, 0, NULL);
  nvte_splits_to_offsets(NULL, NULL, 0, 0, NULL);
  nvte_splits_to_offsets_2d(NULL, NULL, NULL, NULL);
  nvte_splits_to_offsets_multi(NULL, NULL, NULL, NULL, 0, NULL);
  nvte_splits_to_offsets_multi_v2(NULL, 0, NULL, NULL, NULL, 0, NULL);
  nvte_create_grouped_tensor(0, 0, shape);
  nvte_destroy_grouped_tensor(NULL);
  nvte_set_grouped_tensor_param(NULL, 0, NULL, 0);
  nvte_get_grouped_tensor_param(NULL, 0, NULL, 0, NULL);
  nvte_grouped_tensor_num_tensors(NULL);
  nvte_grouped_tensor_type(NULL);
  nvte_grouped_tensor_scaling_mode(NULL);
  nvte_get_grouped_tensor_logical_shape(NULL);

  /* transpose.h */
  nvte_cast_transpose(NULL, NULL, NULL);
  nvte_transpose(NULL, NULL, NULL);
  nvte_cast_transpose_dbias(NULL, NULL, NULL, NULL, NULL);
  nvte_fp8_transpose_dbias(NULL, NULL, NULL, NULL, NULL);
  nvte_multi_cast_transpose(0, NULL, NULL, NULL);
  nvte_cast_transpose_dbias_dgelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_cast_transpose_dbias_dsilu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_cast_transpose_dbias_drelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_cast_transpose_dbias_dqgelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_cast_transpose_dbias_dsrelu(NULL, NULL, NULL, NULL, NULL, NULL);
  nvte_dgeglu_cast_transpose(NULL, NULL, NULL, NULL);
  nvte_dswiglu_cast_transpose(NULL, NULL, NULL, NULL);
  nvte_dreglu_cast_transpose(NULL, NULL, NULL, NULL);
  nvte_dqgeglu_cast_transpose(NULL, NULL, NULL, NULL);
  nvte_dsreglu_cast_transpose(NULL, NULL, NULL, NULL);
  nvte_swap_first_dims(NULL, NULL, NULL);
  nvte_nvfp4_data_transpose(NULL, NULL, NULL);
  nvte_nvfp4_scale_transpose(NULL, NULL, 0, 0, NULL);

  /* utils.h */
  nvte_copy_host_to_device_via_kernel(NULL, NULL, 0, NULL);
  nvte_convert_pointers_to_tensor(NULL, NULL, 0, NULL);

}
