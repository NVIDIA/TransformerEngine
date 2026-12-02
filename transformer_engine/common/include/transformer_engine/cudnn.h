/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file cudnn.h
 *  \brief Helper for cuDNN initialization
 */

#ifndef TRANSFORMER_ENGINE_CUDNN_H_
#define TRANSFORMER_ENGINE_CUDNN_H_

#include "transformer_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief TE/JAX cudaGraph requires the cuDNN initialization to happen outside of the capturing
 * region. This function is a helper to call cudnnCreate() which allocate memory for the handle.
 * The function will be called in the initialize() phase of the related XLA custom calls.
 */

void nvte_cudnn_handle_init(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRANSFORMER_ENGINE_CUDNN_H_
