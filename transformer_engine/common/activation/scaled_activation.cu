/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/* Vectorization model (gated):
 *
 * With no GLU interleave, the row is laid out as:
 *   [ act[0:H] | gate[0:H] ]
 * With GLU interleave (e.g. 32):
 *   [ act[0:32] | gate[0:32] | act[32:64] | gate[32:64] | ... ]
 *
 * Backward uses fused SiLU / ClampedSiLU specializations (one sigmoid) matching
 * gated_fp8.cuh; other ActOP/DActOP pairs call the ops directly.
 */

#include <algorithm>
#include <type_traits>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/math.h"
#include "./scaled_activation.h"

namespace transformer_engine {
namespace {

using namespace detail::scaled_activation;

using WarpReducer = Reducer<float, 1, 1, 1>;

// blockDim.x must be a multiple of warp size and <= kReductionThreads.
__device__ __forceinline__ float block_reduce_sum(float value, float *smem) {
  const int lane = threadIdx.x % THREADS_PER_WARP;
  const int warp = threadIdx.x / THREADS_PER_WARP;
  const int num_warps = blockDim.x / THREADS_PER_WARP;
  Empty params = {};
  WarpReducer reducer(params, /*bidm=*/0, /*bidn=*/0, /*warp_m=*/0, /*warp_n=*/0, lane,
                      /*smem=*/nullptr);
  Sum<float> sum;

  value = reducer.reduce(value, sum);
  if (lane == 0) {
    smem[warp] = value;
  }
  __syncthreads();

  value = threadIdx.x < num_warps ? smem[lane] : 0.0f;
  return warp == 0 ? reducer.reduce(value, sum) : value;
}

// ---------------------------------------------------------------------------
// Device helpers: fused Act / DAct (IEEE sigmoid / expf)
// ---------------------------------------------------------------------------

template <typename ParamOP, float (*ActOP)(float, const ParamOP &)>
__device__ __forceinline__ float gated_forward_value(const float act_in, const float gate_in,
                                                     const ParamOP &param) {
  const float act_elt = ActOP(act_in, param);
  float gate_elt = gate_in;
  if constexpr (std::is_same<ParamOP, ClampedSwiGLUParam>::value) {
    gate_elt = fminf(fmaxf(-param.limit, gate_in), param.limit) + param.glu_linear_offset;
  } else if constexpr (std::is_same<ParamOP, SiTUGLUParam>::value) {
    gate_elt = situ_up<float, float>(gate_in, param);
  }
  return act_elt * gate_elt;
}

template <typename ParamOP, float (*ActOP)(float, const ParamOP &),
          float (*DActOP)(float, const ParamOP &)>
__device__ __forceinline__ void gated_backward_values(const float act_in, const float gate_in,
                                                      const ParamOP &param, float *dact,
                                                      float *dgate, float *unscaled) {
  Empty empty = {};
  float act_elt = 0.0f;
  float gate_elt = gate_in;
  float dact_elt = 0.0f;
  float dgate_elt = 1.0f;

  if constexpr (std::is_same<ParamOP, ClampedSwiGLUParam>::value) {
    if (gate_in > param.limit || gate_in < -param.limit) {
      dgate_elt = 0.f;
    }
    gate_elt = fminf(fmaxf(-param.limit, gate_in), param.limit) + param.glu_linear_offset;
  } else if constexpr (std::is_same<ParamOP, SiTUGLUParam>::value) {
    dgate_elt = dsitu_up<float, float>(gate_in, param);
    gate_elt = situ_up<float, float>(gate_in, param);
  }

  if constexpr (std::is_same<ParamOP, ClampedSwiGLUParam>::value) {
    const bool dact_mask = act_in <= param.limit;
    const float clamped_act_in = fminf(act_in, param.limit);
    const float s = sigmoid<float, float>(param.alpha * clamped_act_in, empty);
    act_elt = clamped_act_in * s;
    dact_elt = dact_mask ? s + param.alpha * clamped_act_in * s * (1.0f - s) : 0.0f;
  } else if constexpr (std::is_same<ParamOP, Empty>::value) {
    if constexpr ((ActOP == &silu<fp32, fp32>) && (DActOP == &dsilu<fp32, fp32>)) {
      const float s = sigmoid<float, float>(act_in, empty);
      act_elt = act_in * s;
      dact_elt = s + act_in * s * (1.0f - s);
    } else {
      act_elt = ActOP(act_in, param);
      dact_elt = DActOP(act_in, param);
    }
  } else {
    act_elt = ActOP(act_in, param);
    dact_elt = DActOP(act_in, param);
  }

  *unscaled = act_elt * gate_elt;
  *dact = dact_elt * gate_elt;
  *dgate = act_elt * dgate_elt;
}

// Rows a launch covers. With a grouped tensor whose allocation extends past its last group,
// active_elements points at the element offset of the end of the last group (tensor_offsets[G]),
// so the rows past it are neither read nor written. A null pointer covers every row.
struct ActiveRows {
  const int64_t *active_elements = nullptr;
  size_t row_size = 1;

  // The number of rows covered, out of `rows`.
  __device__ __forceinline__ size_t bound(const size_t rows) const {
    if (active_elements == nullptr) {
      return rows;
    }
    return min(rows, static_cast<size_t>(__ldg(active_elements)) / row_size);
  }

  // Whether `row` is covered. Unlike bound, this takes no 64-bit division, which a CTA that
  // handles a single row would otherwise pay before it touches any data.
  __device__ __forceinline__ bool contains(const size_t row) const {
    return active_elements == nullptr ||
           (row + 1) * row_size <= static_cast<size_t>(__ldg(active_elements));
  }
};

// ---------------------------------------------------------------------------
// Gated kernels
// ---------------------------------------------------------------------------

// With kBoundedRows, a kernel covers only the rows of active_rows. Dense launches instantiate
// kBoundedRows = false and never read the bound.
template <int nvec, bool kBoundedRows, typename InputT, typename ScaleT, typename OutputT,
          typename ParamOP, float (*ActOP)(float, const ParamOP &)>
__global__ void __launch_bounds__(kThreads, 4)
    scaled_gated_forward_kernel(const InputT *__restrict__ input,
                                const ScaleT *__restrict__ act_scales, OutputT *__restrict__ output,
                                const size_t rows, const ActiveRows active_rows,
                                const size_t hidden, const size_t segment_size,
                                const size_t num_segments, const size_t num_vectors_per_segment,
                                const ParamOP param) {
  const size_t total_vectors =
      (kBoundedRows ? active_rows.bound(rows) : rows) * num_segments * num_vectors_per_segment;
  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total_vectors;
       tid += gridDim.x * blockDim.x) {
    const size_t vector_idx = tid % num_vectors_per_segment;
    const size_t segment = (tid / num_vectors_per_segment) % num_segments;
    const size_t row = tid / (num_vectors_per_segment * num_segments);
    const size_t input_segment_offset = row * hidden * 2 + segment * segment_size * 2;
    const size_t output_segment_offset = row * hidden + segment * segment_size;

    VectorizedLoader<InputT, nvec, true> act_loader(input + input_segment_offset, segment_size);
    VectorizedLoader<InputT, nvec, true> gate_loader(input + input_segment_offset + segment_size,
                                                     segment_size);
    VectorizedStorer<OutputT, nvec, true> output_storer(output + output_segment_offset,
                                                        segment_size);
    act_loader.load(vector_idx, segment_size);
    gate_loader.load(vector_idx, segment_size);
    const float scale = static_cast<float>(act_scales[row]);
#pragma unroll
    for (int lane = 0; lane < nvec; ++lane) {
      const float unscaled = gated_forward_value<ParamOP, ActOP>(
          static_cast<float>(act_loader.separate()[lane]),
          static_cast<float>(gate_loader.separate()[lane]), param);
      output_storer.separate()[lane] = static_cast<OutputT>(unscaled * scale);
    }
    output_storer.store(vector_idx, segment_size);
  }
}

template <int nvec, bool ComputeScaleGrad, bool kBoundedRows, typename GradT, typename InputT,
          typename ScaleT, typename OutputT, typename GradScaleT, typename ParamOP,
          float (*ActOP)(float, const ParamOP &), float (*DActOP)(float, const ParamOP &)>
__global__ void __launch_bounds__(kReductionThreads, 4)
    scaled_gated_backward_kernel(const GradT *__restrict__ grad_output,
                                 const InputT *__restrict__ input,
                                 const ScaleT *__restrict__ act_scales,
                                 OutputT *__restrict__ grad_input,
                                 GradScaleT *__restrict__ grad_act_scales, const size_t rows,
                                 const ActiveRows active_rows, const size_t hidden,
                                 const size_t segment_size, const size_t num_segments,
                                 const size_t num_vectors_per_segment, const ParamOP param) {
  __shared__ float smem[kReductionWarps];
  const size_t row = blockIdx.x;
  (void)rows;
  if constexpr (kBoundedRows) {
    if (!active_rows.contains(row)) {
      return;
    }
  }
  float scale_grad = 0.0f;
  const float scale = static_cast<float>(act_scales[row]);

  const size_t row_vectors = num_segments * num_vectors_per_segment;
  for (size_t row_vector_idx = threadIdx.x; row_vector_idx < row_vectors;
       row_vector_idx += blockDim.x) {
    const size_t segment = row_vector_idx / num_vectors_per_segment;
    const size_t vector_idx = row_vector_idx % num_vectors_per_segment;
    const size_t input_segment_offset = row * hidden * 2 + segment * segment_size * 2;
    const size_t output_segment_offset = row * hidden + segment * segment_size;
    VectorizedLoader<GradT, nvec, true> grad_loader(grad_output + output_segment_offset,
                                                    segment_size);
    VectorizedLoader<InputT, nvec, true> act_loader(input + input_segment_offset, segment_size);
    VectorizedLoader<InputT, nvec, true> gate_loader(input + input_segment_offset + segment_size,
                                                     segment_size);
    VectorizedStorer<OutputT, nvec, true> act_storer(grad_input + input_segment_offset,
                                                     segment_size);
    VectorizedStorer<OutputT, nvec, true> gate_storer(
        grad_input + input_segment_offset + segment_size, segment_size);

    grad_loader.load(vector_idx, segment_size);
    act_loader.load(vector_idx, segment_size);
    gate_loader.load(vector_idx, segment_size);
#pragma unroll
    for (int lane = 0; lane < nvec; ++lane) {
      float dact = 0.0f;
      float dgate = 0.0f;
      float unscaled = 0.0f;
      gated_backward_values<ParamOP, ActOP, DActOP>(
          static_cast<float>(act_loader.separate()[lane]),
          static_cast<float>(gate_loader.separate()[lane]), param, &dact, &dgate, &unscaled);
      const float grad = static_cast<float>(grad_loader.separate()[lane]);
      if constexpr (ComputeScaleGrad) {
        scale_grad += grad * unscaled;
      }

      const float scaled_grad = grad * scale;
      act_storer.separate()[lane] = static_cast<OutputT>(scaled_grad * dact);
      gate_storer.separate()[lane] = static_cast<OutputT>(scaled_grad * dgate);
    }
    act_storer.store(vector_idx, segment_size);
    gate_storer.store(vector_idx, segment_size);
  }

  if constexpr (ComputeScaleGrad) {
    scale_grad = block_reduce_sum(scale_grad, smem);
    if (threadIdx.x == 0) {
      grad_act_scales[row] = static_cast<GradScaleT>(scale_grad);
    }
  }
}

// ---------------------------------------------------------------------------
// Unary kernels
// ---------------------------------------------------------------------------

template <int nvec, typename InputT, typename ScaleT, typename OutputT, typename ParamOP,
          float (*ActOP)(float, const ParamOP &)>
__global__ void __launch_bounds__(kThreads, 4)
    scaled_unary_forward_kernel(const InputT *__restrict__ input,
                                const ScaleT *__restrict__ act_scales, OutputT *__restrict__ output,
                                const size_t rows, const size_t hidden,
                                const size_t num_vectors_per_row, const ParamOP param) {
  const size_t total_vectors = rows * num_vectors_per_row;
  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total_vectors;
       tid += gridDim.x * blockDim.x) {
    const size_t vector_idx = tid % num_vectors_per_row;
    const size_t row = tid / num_vectors_per_row;
    VectorizedLoader<InputT, nvec, true> input_loader(input + row * hidden, hidden);
    VectorizedStorer<OutputT, nvec, true> output_storer(output + row * hidden, hidden);
    input_loader.load(vector_idx, hidden);
    const float scale = static_cast<float>(act_scales[row]);
#pragma unroll
    for (int lane = 0; lane < nvec; ++lane) {
      const float unscaled = ActOP(static_cast<float>(input_loader.separate()[lane]), param);
      output_storer.separate()[lane] = static_cast<OutputT>(unscaled * scale);
    }
    output_storer.store(vector_idx, hidden);
  }
}

template <int nvec, bool ComputeScaleGrad, typename GradT, typename InputT, typename ScaleT,
          typename OutputT, typename GradScaleT, typename ParamOP,
          float (*ActOP)(float, const ParamOP &), float (*DActOP)(float, const ParamOP &)>
__global__ void __launch_bounds__(kReductionThreads, 4)
    scaled_unary_backward_kernel(const GradT *__restrict__ grad_output,
                                 const InputT *__restrict__ input,
                                 const ScaleT *__restrict__ act_scales,
                                 OutputT *__restrict__ grad_input,
                                 GradScaleT *__restrict__ grad_act_scales, const size_t rows,
                                 const size_t hidden, const size_t num_vectors_per_row,
                                 const ParamOP param) {
  __shared__ float smem[kReductionWarps];
  const size_t row = blockIdx.x;
  (void)rows;
  float scale_grad = 0.0f;
  const float scale = static_cast<float>(act_scales[row]);

  VectorizedLoader<GradT, nvec, true> grad_loader(grad_output + row * hidden, hidden);
  VectorizedLoader<InputT, nvec, true> input_loader(input + row * hidden, hidden);
  VectorizedStorer<OutputT, nvec, true> grad_input_storer(grad_input + row * hidden, hidden);
  for (size_t vector_idx = threadIdx.x; vector_idx < num_vectors_per_row;
       vector_idx += blockDim.x) {
    grad_loader.load(vector_idx, hidden);
    input_loader.load(vector_idx, hidden);
#pragma unroll
    for (int lane = 0; lane < nvec; ++lane) {
      const float x = static_cast<float>(input_loader.separate()[lane]);
      const float grad = static_cast<float>(grad_loader.separate()[lane]);
      if constexpr (ComputeScaleGrad) {
        scale_grad += grad * ActOP(x, param);
      }
      grad_input_storer.separate()[lane] = static_cast<OutputT>(grad * scale * DActOP(x, param));
    }
    grad_input_storer.store(vector_idx, hidden);
  }

  if constexpr (ComputeScaleGrad) {
    scale_grad = block_reduce_sum(scale_grad, smem);
    if (threadIdx.x == 0) {
      grad_act_scales[row] = static_cast<GradScaleT>(scale_grad);
    }
  }
}

// ---------------------------------------------------------------------------
// Tensor checks
// ---------------------------------------------------------------------------

void check_gated_forward_tensors(const Tensor *input, const Tensor *act_scales,
                                 const Tensor *output, const int64_t glu_interleave_size,
                                 const char *api_name, size_t *rows, size_t *hidden) {
  const auto input_dims = input->flat_2d_dims();
  const auto output_dims = output->flat_2d_dims();
  NVTE_CHECK(input_dims[0] == output_dims[0], api_name, ": input/output row mismatch.");
  NVTE_CHECK(input_dims[1] == output_dims[1] * 2, api_name,
             ": gated input last dimension must be twice output last dimension.");
  NVTE_CHECK(glu_interleave_size >= 0, api_name, ": glu_interleave_size must be non-negative.");
  if (glu_interleave_size > 0) {
    NVTE_CHECK(glu_interleave_size % 32 == 0, api_name,
               ": nonzero glu_interleave_size must be a multiple of 32.");
    NVTE_CHECK(output_dims[1] % static_cast<size_t>(glu_interleave_size) == 0, api_name,
               ": output last dimension must be divisible by glu_interleave_size.");
  }
  NVTE_CHECK(act_scales->numel() == input_dims[0], api_name,
             ": act_scales must have one value per row.");
  *rows = input_dims[0];
  *hidden = output_dims[1];
}

void check_gated_backward_tensors(const Tensor *grad_output, const Tensor *input,
                                  const Tensor *act_scales, const Tensor *grad_input,
                                  const Tensor *grad_act_scales, const int64_t glu_interleave_size,
                                  const char *api_name, size_t *rows, size_t *hidden) {
  const auto grad_dims = grad_output->flat_2d_dims();
  const auto input_dims = input->flat_2d_dims();
  const auto grad_input_dims = grad_input->flat_2d_dims();
  NVTE_CHECK(grad_dims[0] == input_dims[0] && input_dims[0] == grad_input_dims[0], api_name,
             ": input/grad row mismatch.");
  NVTE_CHECK(input_dims[1] == grad_dims[1] * 2 && grad_input_dims[1] == input_dims[1], api_name,
             ": gated backward dimensions are inconsistent.");
  NVTE_CHECK(glu_interleave_size >= 0, api_name, ": glu_interleave_size must be non-negative.");
  if (glu_interleave_size > 0) {
    NVTE_CHECK(glu_interleave_size % 32 == 0, api_name,
               ": nonzero glu_interleave_size must be a multiple of 32.");
    NVTE_CHECK(grad_dims[1] % static_cast<size_t>(glu_interleave_size) == 0, api_name,
               ": grad last dimension must be divisible by glu_interleave_size.");
  }
  NVTE_CHECK(act_scales->numel() == input_dims[0], api_name,
             ": act_scales must have one value per row.");
  if (grad_act_scales != nullptr) {
    NVTE_CHECK(grad_act_scales->numel() == input_dims[0], api_name,
               ": grad_act_scales must have one value per row.");
  }
  *rows = input_dims[0];
  *hidden = grad_dims[1];
}

void check_unary_forward_tensors(const Tensor *input, const Tensor *act_scales,
                                 const Tensor *output, const char *api_name, size_t *rows,
                                 size_t *hidden) {
  const auto input_dims = input->flat_2d_dims();
  const auto output_dims = output->flat_2d_dims();
  NVTE_CHECK(input_dims[0] == output_dims[0] && input_dims[1] == output_dims[1], api_name,
             ": input/output shapes must match.");
  NVTE_CHECK(act_scales->numel() == input_dims[0], api_name,
             ": act_scales must have one value per row.");
  *rows = input_dims[0];
  *hidden = output_dims[1];
}

void check_unary_backward_tensors(const Tensor *grad_output, const Tensor *input,
                                  const Tensor *act_scales, const Tensor *grad_input,
                                  const Tensor *grad_act_scales, const char *api_name, size_t *rows,
                                  size_t *hidden) {
  const auto grad_dims = grad_output->flat_2d_dims();
  const auto input_dims = input->flat_2d_dims();
  const auto grad_input_dims = grad_input->flat_2d_dims();
  NVTE_CHECK(grad_dims[0] == input_dims[0] && input_dims[0] == grad_input_dims[0], api_name,
             ": input/grad row mismatch.");
  NVTE_CHECK(grad_dims[1] == input_dims[1] && input_dims[1] == grad_input_dims[1], api_name,
             ": unary backward dimensions are inconsistent.");
  NVTE_CHECK(act_scales->numel() == input_dims[0], api_name,
             ": act_scales must have one value per row.");
  if (grad_act_scales != nullptr) {
    NVTE_CHECK(grad_act_scales->numel() == input_dims[0], api_name,
               ": grad_act_scales must have one value per row.");
  }
  *rows = input_dims[0];
  *hidden = grad_dims[1];
}

// A grouped tensor viewed as an unquantized [rows, cols] matrix.
void check_unquantized_grouped_tensor(const GroupedTensor *tensor, const char *name,
                                      const char *api_name, size_t *rows, size_t *cols) {
  NVTE_CHECK(tensor->scaling_mode == NVTE_DELAYED_TENSOR_SCALING && tensor->has_data() &&
                 !is_fp8_dtype(tensor->data.dtype),
             api_name, ": ", name, " must be an unquantized grouped tensor with rowwise data.");
  NVTE_CHECK(tensor->logical_shape.ndim == 2, api_name, ": ", name, " must be 2D.");
  NVTE_CHECK(tensor->all_same_last_dim(), api_name, ": ", name,
             " must have the same last dimension in every group.");
  *rows = tensor->logical_shape.data[0];
  *cols = tensor->logical_shape.data[1];
  NVTE_CHECK(tensor->data.numel() == *rows * *cols, api_name, ": ", name,
             " data does not match its logical shape.");
}

// The rows of a grouped tensor that belong to its groups. With varying first dims, the groups
// may end before the allocation does; tensor_offsets[num_tensors] marks where they end.
ActiveRows grouped_active_rows(const GroupedTensor *groups, const char *api_name) {
  if (groups->all_same_first_dim()) {
    return {};
  }
  NVTE_CHECK(groups->tensor_offsets.has_data() && groups->tensor_offsets.dtype == DType::kInt64 &&
                 groups->tensor_offsets.numel() >= groups->num_tensors + 1,
             api_name, ": groups with varying first dims need int64 tensor_offsets with ",
             groups->num_tensors + 1, " entries.");
  return {reinterpret_cast<const int64_t *>(groups->tensor_offsets.dptr) + groups->num_tensors,
          groups->logical_shape.data[1]};
}

// Grid of a launch: a full grid, or for rows bounded on the device, one wave of CTAs that loop
// over the rows. Each of those CTAs reads the bound once, where the full grid's short CTAs would
// each wait for it before touching any data.
template <typename Kernel>
int launch_grid(const ActiveRows &active_rows, const Kernel kernel, const int threads,
                const size_t full_grid) {
  if (active_rows.active_elements == nullptr) {
    return static_cast<int>(full_grid);
  }
  int blocks_per_sm = 0;
  NVTE_CHECK_CUDA(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads, 0));
  const size_t wave = static_cast<size_t>(std::max(blocks_per_sm, 1)) * cuda::sm_count();
  return static_cast<int>(std::min(full_grid, wave));
}

template <bool kBoundedRows, typename ParamOP, float (*ActOP)(float, const ParamOP &)>
void scaled_gated_forward(const SimpleTensor &input, const SimpleTensor &act_scales,
                          const SimpleTensor &output, const size_t rows, const size_t hidden,
                          const ActiveRows active_rows, const ParamOP &param,
                          const int64_t glu_interleave_size, cudaStream_t stream) {
  if (rows == 0 || hidden == 0) return;

  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(input.dtype, InputT, {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(act_scales.dtype, ScaleT, {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(output.dtype, OutputT, {
        constexpr int nvec = 32 / static_cast<int>(std::max(sizeof(InputT), sizeof(OutputT)));
        const auto input_ptr = reinterpret_cast<const InputT *>(input.dptr);
        const auto scale_ptr = reinterpret_cast<const ScaleT *>(act_scales.dptr);
        auto output_ptr = reinterpret_cast<OutputT *>(output.dptr);
        const size_t segment_size =
            glu_interleave_size > 0 ? static_cast<size_t>(glu_interleave_size) : hidden;
        const size_t num_segments = glu_interleave_size > 0 ? hidden / segment_size : 1;
        const auto align = row_vector_alignment(segment_size, nvec, input_ptr,
                                                input_ptr + segment_size, output_ptr);
        const bool use_vector = align == Alignment::SAME_ALIGNED;
        const size_t num_vectors =
            use_vector ? get_num_aligned_elements(input_ptr, segment_size, nvec, sizeof(InputT))
                       : segment_size;
        const size_t full_grid = std::min<size_t>(
            DIVUP(rows * num_segments * num_vectors, static_cast<size_t>(kThreads)), 65535);
        if (use_vector) {
          auto kernel = scaled_gated_forward_kernel<nvec, kBoundedRows, InputT, ScaleT, OutputT,
                                                    ParamOP, ActOP>;
          kernel<<<launch_grid(active_rows, kernel, kThreads, full_grid), kThreads, 0, stream>>>(
              input_ptr, scale_ptr, output_ptr, rows, active_rows, hidden, segment_size,
              num_segments, num_vectors, param);
        } else {
          auto kernel =
              scaled_gated_forward_kernel<1, kBoundedRows, InputT, ScaleT, OutputT, ParamOP, ActOP>;
          kernel<<<launch_grid(active_rows, kernel, kThreads, full_grid), kThreads, 0, stream>>>(
              input_ptr, scale_ptr, output_ptr, rows, active_rows, hidden, segment_size,
              num_segments, segment_size, param);
        }
      });
    });
  });
  NVTE_CHECK_CUDA(cudaGetLastError());
}

template <bool kBoundedRows, typename ParamOP, float (*ActOP)(float, const ParamOP &),
          float (*DActOP)(float, const ParamOP &)>
void scaled_gated_backward(const SimpleTensor &grad_output, const SimpleTensor &input,
                           const SimpleTensor &act_scales, const SimpleTensor &grad_input,
                           const SimpleTensor *grad_act_scales, const size_t rows,
                           const size_t hidden, const ActiveRows active_rows, const ParamOP &param,
                           const int64_t glu_interleave_size, cudaStream_t stream) {
  if (rows == 0 || hidden == 0) return;

  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(grad_output.dtype, GradT, {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(input.dtype, InputT, {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(act_scales.dtype, ScaleT, {
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(grad_input.dtype, OutputT, {
          constexpr int nvec =
              32 / static_cast<int>(std::max({sizeof(GradT), sizeof(InputT), sizeof(OutputT)}));
          const auto grad_ptr = reinterpret_cast<const GradT *>(grad_output.dptr);
          const auto input_ptr = reinterpret_cast<const InputT *>(input.dptr);
          const auto scale_ptr = reinterpret_cast<const ScaleT *>(act_scales.dptr);
          auto grad_input_ptr = reinterpret_cast<OutputT *>(grad_input.dptr);
          const size_t segment_size =
              glu_interleave_size > 0 ? static_cast<size_t>(glu_interleave_size) : hidden;
          const size_t num_segments = glu_interleave_size > 0 ? hidden / segment_size : 1;
          const auto align = row_vector_alignment(segment_size, nvec, grad_ptr, input_ptr,
                                                  input_ptr + segment_size, grad_input_ptr,
                                                  grad_input_ptr + segment_size);
          const bool use_vector = align == Alignment::SAME_ALIGNED;
          const size_t num_vectors =
              use_vector ? get_num_aligned_elements(input_ptr, segment_size, nvec, sizeof(InputT))
                         : segment_size;
          const int reduction_threads = choose_reduction_threads(num_segments * num_vectors);
          if (grad_act_scales == nullptr) {
            if (use_vector) {
              scaled_gated_backward_kernel<nvec, false, kBoundedRows, GradT, InputT, ScaleT,
                                           OutputT, OutputT, ParamOP, ActOP, DActOP>
                  <<<static_cast<int>(rows), reduction_threads, 0, stream>>>(
                      grad_ptr, input_ptr, scale_ptr, grad_input_ptr, nullptr, rows, active_rows,
                      hidden, segment_size, num_segments, num_vectors, param);
            } else {
              scaled_gated_backward_kernel<1, false, kBoundedRows, GradT, InputT, ScaleT, OutputT,
                                           OutputT, ParamOP, ActOP, DActOP>
                  <<<static_cast<int>(rows), reduction_threads, 0, stream>>>(
                      grad_ptr, input_ptr, scale_ptr, grad_input_ptr, nullptr, rows, active_rows,
                      hidden, segment_size, num_segments, segment_size, param);
            }
          } else {
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(grad_act_scales->dtype, GradScaleT, {
              auto grad_act_scales_ptr = reinterpret_cast<GradScaleT *>(grad_act_scales->dptr);
              if (use_vector) {
                scaled_gated_backward_kernel<nvec, true, kBoundedRows, GradT, InputT, ScaleT,
                                             OutputT, GradScaleT, ParamOP, ActOP, DActOP>
                    <<<static_cast<int>(rows), reduction_threads, 0, stream>>>(
                        grad_ptr, input_ptr, scale_ptr, grad_input_ptr, grad_act_scales_ptr, rows,
                        active_rows, hidden, segment_size, num_segments, num_vectors, param);
              } else {
                scaled_gated_backward_kernel<1, true, kBoundedRows, GradT, InputT, ScaleT, OutputT,
                                             GradScaleT, ParamOP, ActOP, DActOP>
                    <<<static_cast<int>(rows), reduction_threads, 0, stream>>>(
                        grad_ptr, input_ptr, scale_ptr, grad_input_ptr, grad_act_scales_ptr, rows,
                        active_rows, hidden, segment_size, num_segments, segment_size, param);
              }
            });
          }
        });
      });
    });
  });
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace

// ---------------------------------------------------------------------------
// Launch implementations
// ---------------------------------------------------------------------------

using namespace detail::scaled_activation;

template <typename ParamOP, float (*ActOP)(float, const ParamOP &)>
void launch_scaled_gated_forward(const NVTETensor nvte_input, const NVTETensor nvte_act_scales,
                                 NVTETensor nvte_output, ParamOP param, int64_t glu_interleave_size,
                                 cudaStream_t stream, const char *api_name) {
  const Tensor *input = convertNVTETensorCheck(nvte_input);
  const Tensor *act_scales = convertNVTETensorCheck(nvte_act_scales);
  Tensor *output = convertNVTETensorCheck(nvte_output);
  size_t rows = 0;
  size_t hidden = 0;
  check_gated_forward_tensors(input, act_scales, output, glu_interleave_size, api_name, &rows,
                              &hidden);
  scaled_gated_forward<false, ParamOP, ActOP>(input->data, act_scales->data, output->data, rows,
                                              hidden, ActiveRows{}, param, glu_interleave_size,
                                              stream);
}

template <typename ParamOP, float (*ActOP)(float, const ParamOP &),
          float (*DActOP)(float, const ParamOP &)>
void launch_scaled_gated_backward(const NVTETensor nvte_grad_output, const NVTETensor nvte_input,
                                  const NVTETensor nvte_act_scales, NVTETensor nvte_grad_input,
                                  NVTETensor nvte_grad_act_scales, ParamOP param,
                                  int64_t glu_interleave_size, cudaStream_t stream,
                                  const char *api_name) {
  const Tensor *grad_output = convertNVTETensorCheck(nvte_grad_output);
  const Tensor *input = convertNVTETensorCheck(nvte_input);
  const Tensor *act_scales = convertNVTETensorCheck(nvte_act_scales);
  Tensor *grad_input = convertNVTETensorCheck(nvte_grad_input);
  Tensor *grad_act_scales =
      nvte_grad_act_scales == nullptr ? nullptr : convertNVTETensorCheck(nvte_grad_act_scales);
  size_t rows = 0;
  size_t hidden = 0;
  check_gated_backward_tensors(grad_output, input, act_scales, grad_input, grad_act_scales,
                               glu_interleave_size, api_name, &rows, &hidden);
  scaled_gated_backward<false, ParamOP, ActOP, DActOP>(
      grad_output->data, input->data, act_scales->data, grad_input->data,
      grad_act_scales == nullptr ? nullptr : &grad_act_scales->data, rows, hidden, ActiveRows{},
      param, glu_interleave_size, stream);
}

template <typename ParamOP, float (*ActOP)(float, const ParamOP &)>
void launch_group_scaled_gated_forward(const NVTEGroupedTensor nvte_input,
                                       const NVTETensor nvte_act_scales,
                                       NVTEGroupedTensor nvte_output, ParamOP param,
                                       cudaStream_t stream, const char *api_name) {
  const GroupedTensor *input = convertNVTEGroupedTensorCheck(nvte_input);
  const Tensor *act_scales = convertNVTETensorCheck(nvte_act_scales);
  const GroupedTensor *output = convertNVTEGroupedTensorCheck(nvte_output);
  size_t rows = 0, input_cols = 0, output_rows = 0, hidden = 0;
  check_unquantized_grouped_tensor(input, "input", api_name, &rows, &input_cols);
  check_unquantized_grouped_tensor(output, "output", api_name, &output_rows, &hidden);
  NVTE_CHECK(output_rows == rows && input_cols == 2 * hidden, api_name,
             ": input must be [N, 2H] and output [N, H].");
  NVTE_CHECK(act_scales->numel() == rows, api_name, ": act_scales must have one value per row.");
  scaled_gated_forward<true, ParamOP, ActOP>(input->data, act_scales->data, output->data, rows,
                                             hidden, grouped_active_rows(output, api_name), param,
                                             /*glu_interleave_size=*/0, stream);
}

template <typename ParamOP, float (*ActOP)(float, const ParamOP &),
          float (*DActOP)(float, const ParamOP &)>
void launch_group_scaled_gated_backward(const NVTEGroupedTensor nvte_grad_output,
                                        const NVTEGroupedTensor nvte_input,
                                        const NVTETensor nvte_act_scales,
                                        NVTEGroupedTensor nvte_grad_input,
                                        NVTETensor nvte_grad_act_scales, ParamOP param,
                                        cudaStream_t stream, const char *api_name) {
  const GroupedTensor *grad_output = convertNVTEGroupedTensorCheck(nvte_grad_output);
  const GroupedTensor *input = convertNVTEGroupedTensorCheck(nvte_input);
  const Tensor *act_scales = convertNVTETensorCheck(nvte_act_scales);
  const GroupedTensor *grad_input = convertNVTEGroupedTensorCheck(nvte_grad_input);
  const Tensor *grad_act_scales =
      nvte_grad_act_scales == nullptr ? nullptr : convertNVTETensorCheck(nvte_grad_act_scales);
  size_t rows = 0, hidden = 0, input_rows = 0, input_cols = 0, grad_input_rows = 0,
         grad_input_cols = 0;
  check_unquantized_grouped_tensor(grad_output, "grad", api_name, &rows, &hidden);
  check_unquantized_grouped_tensor(input, "input", api_name, &input_rows, &input_cols);
  check_unquantized_grouped_tensor(grad_input, "grad_input", api_name, &grad_input_rows,
                                   &grad_input_cols);
  NVTE_CHECK(input_rows == rows && grad_input_rows == rows && input_cols == 2 * hidden &&
                 grad_input_cols == input_cols,
             api_name, ": grad must be [N, H], and input and grad_input [N, 2H].");
  NVTE_CHECK(act_scales->numel() == rows, api_name, ": act_scales must have one value per row.");
  if (grad_act_scales != nullptr) {
    NVTE_CHECK(grad_act_scales->numel() == rows, api_name,
               ": grad_act_scales must have one value per row.");
  }
  scaled_gated_backward<true, ParamOP, ActOP, DActOP>(
      grad_output->data, input->data, act_scales->data, grad_input->data,
      grad_act_scales == nullptr ? nullptr : &grad_act_scales->data, rows, hidden,
      grouped_active_rows(grad_input, api_name), param, /*glu_interleave_size=*/0, stream);
}

template <typename ParamOP, float (*ActOP)(float, const ParamOP &)>
void launch_scaled_unary_forward(const NVTETensor nvte_input, const NVTETensor nvte_act_scales,
                                 NVTETensor nvte_output, ParamOP param, cudaStream_t stream,
                                 const char *api_name) {
  const Tensor *input = convertNVTETensorCheck(nvte_input);
  const Tensor *act_scales = convertNVTETensorCheck(nvte_act_scales);
  Tensor *output = convertNVTETensorCheck(nvte_output);
  size_t rows = 0;
  size_t hidden = 0;
  check_unary_forward_tensors(input, act_scales, output, api_name, &rows, &hidden);
  if (rows == 0 || hidden == 0) return;

  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(input->data.dtype, InputT, {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(act_scales->data.dtype, ScaleT, {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(output->data.dtype, OutputT, {
        constexpr int nvec = 32 / static_cast<int>(std::max(sizeof(InputT), sizeof(OutputT)));
        const auto input_ptr = reinterpret_cast<const InputT *>(input->data.dptr);
        const auto scale_ptr = reinterpret_cast<const ScaleT *>(act_scales->data.dptr);
        auto output_ptr = reinterpret_cast<OutputT *>(output->data.dptr);
        const auto align = row_vector_alignment(hidden, nvec, input_ptr, output_ptr);
        const bool use_vector = align == Alignment::SAME_ALIGNED;
        const size_t num_vectors =
            use_vector ? get_num_aligned_elements(input_ptr, hidden, nvec, sizeof(InputT)) : hidden;
        const int blocks = static_cast<int>(
            std::min<size_t>(DIVUP(rows * num_vectors, static_cast<size_t>(kThreads)), 65535));
        if (use_vector) {
          scaled_unary_forward_kernel<nvec, InputT, ScaleT, OutputT, ParamOP, ActOP>
              <<<blocks, kThreads, 0, stream>>>(input_ptr, scale_ptr, output_ptr, rows, hidden,
                                                num_vectors, param);
        } else {
          scaled_unary_forward_kernel<1, InputT, ScaleT, OutputT, ParamOP, ActOP>
              <<<blocks, kThreads, 0, stream>>>(input_ptr, scale_ptr, output_ptr, rows, hidden,
                                                hidden, param);
        }
      });
    });
  });
  NVTE_CHECK_CUDA(cudaGetLastError());
}

template <typename ParamOP, float (*ActOP)(float, const ParamOP &),
          float (*DActOP)(float, const ParamOP &)>
void launch_scaled_unary_backward(const NVTETensor nvte_grad_output, const NVTETensor nvte_input,
                                  const NVTETensor nvte_act_scales, NVTETensor nvte_grad_input,
                                  NVTETensor nvte_grad_act_scales, ParamOP param,
                                  cudaStream_t stream, const char *api_name) {
  const Tensor *grad_output = convertNVTETensorCheck(nvte_grad_output);
  const Tensor *input = convertNVTETensorCheck(nvte_input);
  const Tensor *act_scales = convertNVTETensorCheck(nvte_act_scales);
  Tensor *grad_input = convertNVTETensorCheck(nvte_grad_input);
  Tensor *grad_act_scales =
      nvte_grad_act_scales == nullptr ? nullptr : convertNVTETensorCheck(nvte_grad_act_scales);
  size_t rows = 0;
  size_t hidden = 0;
  check_unary_backward_tensors(grad_output, input, act_scales, grad_input, grad_act_scales,
                               api_name, &rows, &hidden);
  if (rows == 0 || hidden == 0) return;

  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(grad_output->data.dtype, GradT, {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(input->data.dtype, InputT, {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(act_scales->data.dtype, ScaleT, {
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(grad_input->data.dtype, OutputT, {
          constexpr int nvec =
              32 / static_cast<int>(std::max({sizeof(GradT), sizeof(InputT), sizeof(OutputT)}));
          const auto grad_ptr = reinterpret_cast<const GradT *>(grad_output->data.dptr);
          const auto input_ptr = reinterpret_cast<const InputT *>(input->data.dptr);
          const auto scale_ptr = reinterpret_cast<const ScaleT *>(act_scales->data.dptr);
          auto grad_input_ptr = reinterpret_cast<OutputT *>(grad_input->data.dptr);
          const auto align =
              row_vector_alignment(hidden, nvec, grad_ptr, input_ptr, grad_input_ptr);
          const bool use_vector = align == Alignment::SAME_ALIGNED;
          const size_t num_vectors =
              use_vector ? get_num_aligned_elements(input_ptr, hidden, nvec, sizeof(InputT))
                         : hidden;
          const int reduction_threads = choose_reduction_threads(num_vectors);
          if (grad_act_scales == nullptr) {
            if (use_vector) {
              scaled_unary_backward_kernel<nvec, false, GradT, InputT, ScaleT, OutputT, OutputT,
                                           ParamOP, ActOP, DActOP>
                  <<<static_cast<int>(rows), reduction_threads, 0, stream>>>(
                      grad_ptr, input_ptr, scale_ptr, grad_input_ptr, nullptr, rows, hidden,
                      num_vectors, param);
            } else {
              scaled_unary_backward_kernel<1, false, GradT, InputT, ScaleT, OutputT, OutputT,
                                           ParamOP, ActOP, DActOP>
                  <<<static_cast<int>(rows), reduction_threads, 0, stream>>>(
                      grad_ptr, input_ptr, scale_ptr, grad_input_ptr, nullptr, rows, hidden, hidden,
                      param);
            }
          } else {
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(grad_act_scales->data.dtype, GradScaleT, {
              auto grad_act_scales_ptr = reinterpret_cast<GradScaleT *>(grad_act_scales->data.dptr);
              if (use_vector) {
                scaled_unary_backward_kernel<nvec, true, GradT, InputT, ScaleT, OutputT, GradScaleT,
                                             ParamOP, ActOP, DActOP>
                    <<<static_cast<int>(rows), reduction_threads, 0, stream>>>(
                        grad_ptr, input_ptr, scale_ptr, grad_input_ptr, grad_act_scales_ptr, rows,
                        hidden, num_vectors, param);
              } else {
                scaled_unary_backward_kernel<1, true, GradT, InputT, ScaleT, OutputT, GradScaleT,
                                             ParamOP, ActOP, DActOP>
                    <<<static_cast<int>(rows), reduction_threads, 0, stream>>>(
                        grad_ptr, input_ptr, scale_ptr, grad_input_ptr, grad_act_scales_ptr, rows,
                        hidden, hidden, param);
              }
            });
          }
        });
      });
    });
  });
  NVTE_CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Explicit instantiations
// ---------------------------------------------------------------------------

template void launch_scaled_gated_forward<Empty, silu<fp32, fp32>>(const NVTETensor,
                                                                   const NVTETensor, NVTETensor,
                                                                   Empty, int64_t, cudaStream_t,
                                                                   const char *);
template void launch_scaled_gated_backward<Empty, silu<fp32, fp32>, dsilu<fp32, fp32>>(
    const NVTETensor, const NVTETensor, const NVTETensor, NVTETensor, NVTETensor, Empty, int64_t,
    cudaStream_t, const char *);

template void launch_group_scaled_gated_forward<Empty, silu<fp32, fp32>>(const NVTEGroupedTensor,
                                                                         const NVTETensor,
                                                                         NVTEGroupedTensor, Empty,
                                                                         cudaStream_t,
                                                                         const char *);
template void launch_group_scaled_gated_backward<Empty, silu<fp32, fp32>, dsilu<fp32, fp32>>(
    const NVTEGroupedTensor, const NVTEGroupedTensor, const NVTETensor, NVTEGroupedTensor,
    NVTETensor, Empty, cudaStream_t, const char *);

template void launch_scaled_gated_forward<ClampedSwiGLUParam, clamped_silu<fp32, fp32>>(
    const NVTETensor, const NVTETensor, NVTETensor, ClampedSwiGLUParam, int64_t, cudaStream_t,
    const char *);
template void launch_scaled_gated_backward<ClampedSwiGLUParam, clamped_silu<fp32, fp32>,
                                           clamped_dsilu<fp32, fp32>>(
    const NVTETensor, const NVTETensor, const NVTETensor, NVTETensor, NVTETensor,
    ClampedSwiGLUParam, int64_t, cudaStream_t, const char *);

template void launch_scaled_gated_forward<SiTUGLUParam, situ_gate<fp32, fp32>>(
    const NVTETensor, const NVTETensor, NVTETensor, SiTUGLUParam, int64_t, cudaStream_t,
    const char *);
template void
launch_scaled_gated_backward<SiTUGLUParam, situ_gate<fp32, fp32>, dsitu_gate<fp32, fp32>>(
    const NVTETensor, const NVTETensor, const NVTETensor, NVTETensor, NVTETensor, SiTUGLUParam,
    int64_t, cudaStream_t, const char *);

template void launch_scaled_unary_forward<Empty, srelu<fp32, fp32>>(const NVTETensor,
                                                                    const NVTETensor, NVTETensor,
                                                                    Empty, cudaStream_t,
                                                                    const char *);
template void launch_scaled_unary_backward<Empty, srelu<fp32, fp32>, dsrelu<fp32, fp32>>(
    const NVTETensor, const NVTETensor, const NVTETensor, NVTETensor, NVTETensor, Empty,
    cudaStream_t, const char *);

}  // namespace transformer_engine
