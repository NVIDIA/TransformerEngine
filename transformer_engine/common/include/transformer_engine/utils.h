/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file utils.h
 *  \brief Utility functions (e.g. host-to-device value stores).
 */

#ifndef TRANSFORMER_ENGINE_UTILS_H_
#define TRANSFORMER_ENGINE_UTILS_H_

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <transformer_engine/transformer_engine.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Copy a small host buffer into device memory via kernel arguments.
 *
 *  The host buffer may be modified or freed after this call returns.
 *  This is compatible with CUDA Graphs.
 *
 *  \param[in]     host_ptr     Source in host memory.
 *  \param[out]    device_ptr   Destination in device memory.
 *  \param[in]     num_bytes    Size of the value in bytes.
 *  \param[in]     stream       CUDA stream for the operation.
 */
void nvte_copy_host_to_device_via_kernel(const void *host_ptr, void *device_ptr, size_t num_bytes,
                                         cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRANSFORMER_ENGINE_UTILS_H_
