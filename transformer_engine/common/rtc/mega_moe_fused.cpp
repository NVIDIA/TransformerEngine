/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <set>

#include "../gemm/cutlass_grouped_gemm_rtc_kernel.h"
#include "../util/rtc.h"
#include "mega_moe.h"
#include "mega_moe_fused_args.h"
#include "string_code_mega_moe_fused_args_h.h"
#include "string_code_mega_moe_fused_l1_cuh.h"
#include "string_code_mega_moe_fused_l2_cuh.h"
#include "string_code_mega_moe_fused_protocol_cuh.h"
#include "string_code_mega_moe_fused_route_cuh.h"
#include "string_code_mega_moe_train_cuh.h"

namespace transformer_engine::rtc {
namespace {
int partition_sms(const char *name, int fallback, int minimum, int maximum) {
  const char *raw = std::getenv(name);
  if (raw == nullptr) return fallback < maximum ? fallback : maximum;
  char *end = nullptr;
  const auto value = std::strtol(raw, &end, 10);
  NVTE_CHECK(end != raw && *end == '\0' && value >= minimum && value <= maximum, name,
             " must be an integer between ", minimum, " and ", maximum);
  return static_cast<int>(value);
}

std::vector<Header> headers() {
  return {{string_code_mega_moe_fused_args_h, "mega_moe_fused_args.h"},
          {string_code_mega_moe_fused_protocol_cuh, "mega_moe_fused_protocol.cuh"}};
}

// On V900, launching a 512-thread cooperative CTA for every reported CU can
// leave the final CTAs queued behind a grid-wide wait. Use a bounded wave for
// kernels with in-grid synchronization. All work loops stride by gridDim.x.
int cooperative_blocks(bool v900) {
  return v900 ? std::min(128, cuda::sm_count()) : cuda::sm_count();
}

void layer(const MegaMoEFusedArgs &p, bool first, cudaStream_t stream) {
  auto &manager = KernelManager::instance();
  const char *name = first ? "nvte_mega_moe_fused_l1" : "nvte_mega_moe_fused_l2";
  const bool v900 = cuda::sm_arch() == 90 && is_ppu_device();
  const int blocks = cooperative_blocks(v900);
  const int copy_sms = partition_sms("NVTE_MOE_FUSED_COPY_SMS", 8, 1, blocks - 1);
  const int combine_sms = partition_sms("NVTE_MOE_FUSED_COMBINE_SMS", 15, 0, blocks - 1);
  const int route_batch = partition_sms("NVTE_MOE_FUSED_ROUTE_BATCH", 1, 1, 4);
  const auto partition = first ? concat_strings("_copy", copy_sms)
                               : concat_strings("_combine", combine_sms, "_rb", route_batch);
  const auto label = concat_strings(name, "_h", p.hidden, "_i", p.intermediate, "_ep", p.world,
                                    "_topk", p.topk, partition);
  constexpr int threads = 512;
  const int smem = (v900 ? 131072 : 196608) + (first ? 32768 : 0);
  // The driver attribute belongs to a device function, even when identical
  // architectures share a compiled RTC image in KernelManager.
  static std::mutex mutex;
  static std::set<std::pair<int, std::string>> configured;
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(cuda::current_device(), label);
    if (!configured.count(key)) {
      auto opts = v900 ? grouped_gemm_rtc::v900_compiler_options()
                       : grouped_gemm_rtc::actlize_compiler_options();
      opts.insert(opts.end(),
                  {v900 ? "-DNVTE_GG_ARCH=90" : "-DNVTE_GG_ARCH=89",
                   "-DNVTE_GG_TRANS_A=0", "-DNVTE_GG_TRANS_B=1",
                   first ? "-DNVTE_GG_COMMON_K=0" : "-DNVTE_GG_COMMON_K=1", "-DNVTE_GG_N_EXPAND=1",
                   concat_strings("-DNVTE_MOE_FUSED_HIDDEN=", p.hidden),
                   concat_strings("-DNVTE_MOE_FUSED_INTERMEDIATE=", p.intermediate),
                   concat_strings("-DNVTE_MOE_FUSED_WORLD=", p.world),
                   concat_strings("-DNVTE_MOE_FUSED_TOPK=", p.topk),
                   concat_strings("-DNVTE_MOE_FUSED_COPY_SMS=", copy_sms),
                   concat_strings("-DNVTE_MOE_FUSED_COMBINE_SMS=", combine_sms),
                   concat_strings("-DNVTE_MOE_FUSED_ROUTE_BATCH=", route_batch)});
      manager.compile(label, name,
                      first ? string_code_mega_moe_fused_l1_cuh : string_code_mega_moe_fused_l2_cuh,
                      first ? "mega_moe_fused_l1.cu" : "mega_moe_fused_l2.cu", opts, headers());
      manager.set_function_attribute(label, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem);
      configured.insert(key);
    }
  }
  // Producers, consumers and the final peer rendezvous must all be runnable.
  // The cooperative launch guarantees residency of this single wave of CTAs.
  manager.launch_cooperative(label, blocks, threads, smem, stream, p);
}
}  // namespace

void mega_moe_fused_pre_dispatch(const MegaMoEFusedArgs &p, cudaStream_t stream) {
  auto &manager = KernelManager::instance();
  constexpr auto name = "nvte_mega_moe_fused_pre_dispatch";
  if (!manager.is_compiled(name)) {
    manager.compile(name, name, string_code_mega_moe_fused_route_cuh, "mega_moe_fused_route.cu", {},
                    headers());
  }
  manager.launch(name, p.eligible == p.kReady ? 8 * cuda::sm_count() : 1, 256, 0, stream, p);
}

void mega_moe_fused_layers(const MegaMoEFusedArgs &p, cudaStream_t stream) {
  layer(p, true, stream);
  layer(p, false, stream);
}

void mega_moe_train_linear(const MegaMoETrainArgs &p, bool pull, bool transpose,
                           cudaStream_t stream) {
  if (!p.tiles) return;
  auto &manager = KernelManager::instance();
  const auto name =
      concat_strings("nvte_mega_moe_", transpose ? "fwd_" : "dgrad_", pull ? "pull" : "scatter");
  const bool scatter_only = !pull && p.d == nullptr;
  const bool v900 = cuda::sm_arch() == 90 && is_ppu_device();
  // At narrow projection widths, specialize warp groups for fetching rows
  // while the TMA producer feeds the math warps from the preceding batch.
  const bool pipeline = v900 && pull && p.links && p.topk == 8 && !p.peer[8] &&
                        p.tiles >= 2 * MegaMoETrainArgs::kPullBatch &&
                        (transpose ? p.n == 1024 && p.k >= 4096 : p.n == 512 && p.k >= 2048);
  // For the short second projection, double the write width on EP8 and
  // split each owner tile in two to keep the number of tasks unchanged.
  const bool wide_scatter = v900 && scatter_only && transpose && !p.peer[8] && p.topk == 8 &&
                            p.k == 512 && p.tiles >= 32 && p.n >= 2048;
  const int tile_m = wide_scatter || (pipeline && !transpose) ? 128 : 256;
  const int tile_n = wide_scatter ? 256 : 128;
  const int scratch = pull ? 0 : (tile_m / 16) * 4 * (tile_n / 2 + 4) * 4;
  const int smem = v900 ? 4 * ((tile_m + tile_n) * 128 + 16) + scratch : 196608;
  const auto label = concat_strings(name, "_k", p.k, "_n", p.n, "_topk", p.topk,
                                    scatter_only ? "_direct" : "", p.links ? "_fanout" : "",
                                    pipeline ? "_pipeline" : "", wide_scatter ? "_wide_scatter" : "");
  static std::mutex mutex;
  static std::set<std::pair<int, std::string>> configured;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!configured.count({cuda::current_device(), label})) {
      auto opts = v900 ? grouped_gemm_rtc::v900_compiler_options()
                       : grouped_gemm_rtc::actlize_compiler_options();
      opts.insert(
          opts.end(),
          {v900 ? "-DNVTE_GG_ARCH=90" : "-DNVTE_GG_ARCH=89", "-DNVTE_GG_TRANS_A=0",
           concat_strings("-DNVTE_GG_TRANS_B=", static_cast<int>(transpose)),
           "-DNVTE_GG_COMMON_K=1", "-DNVTE_GG_N_EXPAND=1", concat_strings("-DTRAIN_KERNEL=", name),
           concat_strings("-DTRAIN_PULL=", static_cast<int>(pull)),
           concat_strings("-DTRAIN_PIPELINE=", static_cast<int>(pipeline)),
           concat_strings("-DTRAIN_WIDE_SCATTER=", static_cast<int>(wide_scatter)),
           concat_strings("-DTRAIN_FANOUT=", static_cast<int>(p.links != nullptr)),
           concat_strings("-DTRAIN_SCATTER_ONLY=", static_cast<int>(scatter_only)),
           concat_strings("-DTRAIN_TOPK=", p.topk), concat_strings("-DTRAIN_K=", p.k),
           concat_strings("-DTRAIN_N=", p.n)});
      manager.compile(label, name, string_code_mega_moe_train_cuh, "mega_moe_train.cu", opts,
                      headers());
      manager.set_function_attribute(label, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                     smem);
      configured.insert({cuda::current_device(), label});
    }
  }
  const int sms = cuda::sm_count();
  if (v900) {
    // Pass the complete table by value, including discontiguous experts. No
    // device allocation or CPU synchronization is needed for the maps.
    struct alignas(64) Maps {
      CUtensorMap input, weights[MegaMoETrainArgs::kMaxExperts];
    } maps{};
    auto encode = [](CUtensorMap& map, const void* ptr, int rows, int cols, int height) {
      SimpleTensor tensor(const_cast<void*>(ptr), {size_t(rows), size_t(cols)}, DType::kBFloat16);
      create_2D_tensor_map(map, tensor, rows, cols, height, 64, cols, 0, 16,
                           CU_TENSOR_MAP_SWIZZLE_128B);
    };
    encode(maps.input, p.a, p.tiles * 256, p.k, tile_m);
    for (int i = 0; i < MegaMoETrainArgs::kMaxExperts && p.weight[i]; ++i)
      encode(maps.weights[i], p.weight[i], transpose ? p.n : p.k, transpose ? p.k : p.n,
             transpose ? tile_n : 64);
    if (pull) {
      const int threads = pipeline && transpose ? 768 : 640;
      manager.launch_cooperative(label, cooperative_blocks(true), threads, smem, stream, p, maps);
    } else if (wide_scatter) {
      const int blocks = p.n % 2048 == 0 ? sms * 12 : std::min(sms * 8, 1024);
      manager.launch(label, blocks, 384, smem, stream, p, maps);
    } else {
      manager.launch(label, sms * 5, 640, smem, stream, p, maps);
    }
    return;
  }
  // The peer array is zero-initialized and contains either eight or sixteen nonempty buffers.
  // Direct scatter has no grid barrier. With at least three waves of row tiles, its eight
  // column tiles per row provide enough work for four waves of independently scheduled CTAs.
  if (scatter_only && p.peer[8] == nullptr && p.topk == 8 && p.n == 2048 &&
      p.k == (transpose ? 512 : 1024) && p.capacity == 4096 && p.tiles >= 3 * sms) {
    manager.launch(label, 4 * sms, 512, smem, stream, p);
  } else {
    manager.launch_cooperative(label, cooperative_blocks(v900), 512, smem, stream, p);
  }
}
}  // namespace transformer_engine::rtc
