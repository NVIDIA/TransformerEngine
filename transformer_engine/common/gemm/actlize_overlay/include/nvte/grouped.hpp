// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.
#pragma once

// Plain descriptors shared by the host, the setup kernel and both RTC backends.
// Do not include CuTe here: the V900 and SM89 include trees have different ABIs.
namespace cutlass::gemm::kernel {
struct NativeExpert {
  uint64_t a, b, c, d, end;
  int m, n, k, columns;
  float alpha, beta;
};
struct NativeControl {
  uint64_t work, per_group;
  int uniform_m, uniform_k;  // Zero if no common positive extent was proven.
  int unscaled_full_tiles;   // All M panels are complete and alpha=1, beta=0.
  int paired_wgrad;          // Every reduction is 256 or 512, predominantly 256.
  int unscaled;              // All alpha=1, beta=0. M panels may be partial.
  int short_wgrad;           // Every K is positive and at most 128.
};
struct ScalePair {
  uint64_t a, b;
};
// Appended only to specialized, single-entry list launches. GroupedTensor
// metadata must still be read on the device, including during graph replay.
struct DirectMX {
  uint64_t out, partial;
  ScalePair sf;
};
struct V900Params {
  const NativeExpert* experts;
  const ScalePair* scales;
  int groups;
  const NativeControl* control;  // Device-validated tile counts for GroupedTensor.
#if defined(NVTE_GG_DIRECT_MX)
  DirectMX direct;
#endif
};
}  // namespace cutlass::gemm::kernel
