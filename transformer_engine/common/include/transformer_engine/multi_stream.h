/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file multi_stream.h
 *  \brief Functions for multi streams executions.
 */

#ifndef TRANSFORMER_ENGINE_MULTI_STREAM_H
#define TRANSFORMER_ENGINE_MULTI_STREAM_H

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Number of CUDA streams to use in multi-stream operations */
int nvte_get_num_compute_streams(void);

/*! \brief Get a CUDA stream for compute operations on the current device.
 *
 *  \param[in] idx Index of the stream to retrieve.
 *  \return A cudaStream_t bound to the current CUDA device.
 *
 *  This function returns a CUDA stream for the current device that can be used
 *  for compute operations.
 *  The index should be in the range [0, nvte_get_num_compute_streams() - 1].
 */
cudaStream_t nvte_get_compute_stream(const int idx);

/*! \brief Get a CUDA event for compute operations on the current device.
 *
 *  \param[in] idx Index of the event to retrieve.
 *  \return A cudaEvent_t bound to the current CUDA device.
 *
 *  This function returns a CUDA event for the current device that can be used
 *  to synchronize compute operations.
 *  The index should be in the range [0, nvte_get_num_compute_streams() - 1].
 */
cudaEvent_t nvte_get_compute_stream_event(const int idx);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRANSFORMER_ENGINE_MULTI_STREAM_H
