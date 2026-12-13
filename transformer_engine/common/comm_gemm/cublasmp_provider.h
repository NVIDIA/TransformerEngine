/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_COMM_GEMM_CUBLASMP_PROVIDER_H_
#define TRANSFORMER_ENGINE_COMMON_COMM_GEMM_CUBLASMP_PROVIDER_H_

#include <cublasmp.h>

#include "../util/logging.h"
#include "../util/shared_lib_wrapper.h"

namespace transformer_engine {

// Resolve the complete API before creating any resources. In particular, a
// missing destructor must be reported before a handle needs it during teardown.
class CublasMpApi {
  Library library_{"libcublasmp.so.0", RTLD_NOW | RTLD_LOCAL};

 public:
#define NVTE_CUBLASMP_FUNCTION(member, symbol) \
  decltype(&symbol) member = reinterpret_cast<decltype(&symbol)>(library_.get_symbol(#symbol))

  NVTE_CUBLASMP_FUNCTION(get_version, cublasMpGetVersion);
  NVTE_CUBLASMP_FUNCTION(get_status_string, cublasMpGetStatusString);
  NVTE_CUBLASMP_FUNCTION(create, cublasMpCreate);
  NVTE_CUBLASMP_FUNCTION(destroy, cublasMpDestroy);
  NVTE_CUBLASMP_FUNCTION(set_stream, cublasMpSetStream);
  NVTE_CUBLASMP_FUNCTION(grid_create, cublasMpGridCreate);
  NVTE_CUBLASMP_FUNCTION(grid_destroy, cublasMpGridDestroy);
  NVTE_CUBLASMP_FUNCTION(matrix_desc_create, cublasMpMatrixDescriptorCreate);
  NVTE_CUBLASMP_FUNCTION(matrix_desc_destroy, cublasMpMatrixDescriptorDestroy);
  NVTE_CUBLASMP_FUNCTION(matrix_desc_init, cublasMpMatrixDescriptorInit);
  NVTE_CUBLASMP_FUNCTION(matmul_desc_create, cublasMpMatmulDescriptorCreate);
  NVTE_CUBLASMP_FUNCTION(matmul_desc_destroy, cublasMpMatmulDescriptorDestroy);
  NVTE_CUBLASMP_FUNCTION(matmul_desc_init, cublasMpMatmulDescriptorInit);
  NVTE_CUBLASMP_FUNCTION(set_attribute, cublasMpMatmulDescriptorSetAttribute);
  NVTE_CUBLASMP_FUNCTION(get_attribute, cublasMpMatmulDescriptorGetAttribute);
  NVTE_CUBLASMP_FUNCTION(matmul_buffer_size, cublasMpMatmul_bufferSize);
  NVTE_CUBLASMP_FUNCTION(matmul, cublasMpMatmul);
  NVTE_CUBLASMP_FUNCTION(numroc, cublasMpNumroc);
  NVTE_CUBLASMP_FUNCTION(malloc, cublasMpMalloc);
  NVTE_CUBLASMP_FUNCTION(free, cublasMpFree);
  NVTE_CUBLASMP_FUNCTION(buffer_register, cublasMpBufferRegister);
  NVTE_CUBLASMP_FUNCTION(buffer_deregister, cublasMpBufferDeregister);

#undef NVTE_CUBLASMP_FUNCTION

  int version = 0;

  CublasMpApi() {
    const auto status = get_version(&version);
    NVTE_CHECK(status == CUBLASMP_STATUS_SUCCESS, "cuBLASMp Error: ", get_status_string(status));
    NVTE_CHECK(version >= 801, "cuBLASMp 0.8.1 or newer is required, found version ", version);
  }
};

inline const CublasMpApi& cublasmp_api() {
  // Keep the library loaded while static objects can still call its deleters.
  static const auto* api = new CublasMpApi;
  return *api;
}

}  // namespace transformer_engine

#define NVTE_CHECK_CUBLASMP(expr)                                                 \
  do {                                                                            \
    const cublasMpStatus_t status = (expr);                                       \
    if (status != CUBLASMP_STATUS_SUCCESS) {                                      \
      NVTE_ERROR("cuBLASMp Error: ",                                              \
                 ::transformer_engine::cublasmp_api().get_status_string(status)); \
    }                                                                             \
  } while (false)

#endif  // TRANSFORMER_ENGINE_COMMON_COMM_GEMM_CUBLASMP_PROVIDER_H_
