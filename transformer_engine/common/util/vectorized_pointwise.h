/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_UTIL_VECTORIZED_POINTWISE_H_
#define TRANSFORMER_ENGINE_COMMON_UTIL_VECTORIZED_POINTWISE_H_

#include <type_traits>

#include "../common.h"
#include "../utils.cuh"
#include "math.h"
namespace transformer_engine {

/* \brief Helper class that enables storing multiple values of type DType
          as 1 value of type LType.
*/
template <typename DType, int n>
class VectorizedStorage {
 public:
  using LType = typename transformer_engine::BytesToType<sizeof(DType) * n>::Type;
  constexpr static int nvec = n;
  union vectorized_storage {
    LType aligned;
    DType separate[nvec];  // NOLINT(*)

    inline __device__ vectorized_storage() {}
    inline __device__ ~vectorized_storage() {}
  } scratch_;

  inline __device__ VectorizedStorage() {}
  inline __device__ VectorizedStorage(const VectorizedStorage<DType, n> &y2) {
    scratch_.aligned = y2.scratch_.aligned;
  }
  inline __device__ VectorizedStorage(const LType &y2) { scratch_.aligned = y2; }
  inline __device__ VectorizedStorage<DType, n> &operator+=(
      const VectorizedStorage<DType, n> &rhs) {
#pragma unroll
    for (int i = 0; i < nvec; ++i) {
      scratch_.separate[i] = add_elem(scratch_.separate[i], rhs.scratch_.separate[i]);
    }
    return *this;
  }
  inline __device__ ~VectorizedStorage() {}

  /* \brief Access to separate elements. */
  inline __device__ DType *separate() { return scratch_.separate; }

  inline __device__ const DType *separate() const { return scratch_.separate; }

  inline __device__ LType &aligned() { return scratch_.aligned; }
};

// Returns const LType is DType is const
template <typename DType, typename LType>
struct select_const {
  using type = LType;
};

template <typename DType, typename LType>
struct select_const<const DType, LType> {
  using type = const LType;
};

/* \brief Helper class that enables accessing multiple values of type DType
          as 1 value of type LType. Additional aligned template argument
          allows performance optimizations if the pointer and the size of
          the allocation is aligned to sizeof(LType) / sizeof(DType) elements.
*/
template <typename DType, int nvec, bool aligned = false>
class VectorizedAccessor {
 public:
  using StorageType = VectorizedStorage<typename std::remove_const<DType>::type, nvec>;
  using LType = typename select_const<DType, typename StorageType::LType>::type;
  StorageType storage_;

  LType *aligned_ptr_;
  DType *unaligned_ptr_;
  int alignment_;
  size_t n_elems_;

  inline __device__ VectorizedAccessor(DType *const ptr, const size_t size) {
    unaligned_ptr_ = ptr;
    if (aligned) {
      alignment_ = 0;
      aligned_ptr_ = reinterpret_cast<LType *>(ptr);
      n_elems_ = (size + nvec - 1) / nvec;
    } else {
      size_t ptr_as_number = reinterpret_cast<size_t>(ptr);
      alignment_ = (ptr_as_number % sizeof(LType)) / sizeof(DType);
      aligned_ptr_ = reinterpret_cast<LType *>(ptr - alignment_);
      n_elems_ = (size + alignment_ + nvec - 1) / nvec;
    }
  }

  /* \brief Alignment of the input pointer in elements. */
  inline __device__ int alignment() const { return alignment_; }

  /* \brief Access to separate elements. */
  inline __device__ DType *separate() { return storage_.scratch_.separate; }

  inline __device__ const DType *separate() const { return storage_.scratch_.separate; }

  /* \brief Number of aligned elements that span the entire input tensor. */
  inline __device__ size_t num_aligned_elements() const { return n_elems_; }

  /* \brief Load values from the input.
     \param id Aligned index of the element.
     \param N size of the tensor.
  */
  inline __device__ void load(const size_t id, const size_t N) {
    if (aligned) {
      storage_.scratch_.aligned = aligned_ptr_[id];
    } else {
      if (id > 0 && id < n_elems_ - 1) {
        storage_.scratch_.aligned = aligned_ptr_[id];
      } else {
#pragma unroll
        for (int j = 0; j < nvec; ++j) {
          DType *ptr = reinterpret_cast<DType *>(&(aligned_ptr_[id])) + j;
          if (reinterpret_cast<size_t>(ptr) >= reinterpret_cast<size_t>(unaligned_ptr_) &&
              reinterpret_cast<size_t>(ptr) < reinterpret_cast<size_t>(unaligned_ptr_ + N)) {
            storage_.scratch_.separate[j] = *ptr;
          } else {
            storage_.scratch_.separate[j] = DType();
          }
        }
      }
    }
  }
};

/* \brief Class used for vectorized read-only access. */
template <typename DType, int nvec, bool aligned = false>
class VectorizedLoader : public VectorizedAccessor<const DType, nvec, aligned> {
 public:
  inline __device__ VectorizedLoader(const DType *ptr, const size_t N)
      : VectorizedAccessor<const DType, nvec, aligned>(ptr, N) {}
};

/* \brief Class used for vectorized writable access. */
template <typename DType, int nvec, bool aligned = false>
class VectorizedStorer : public VectorizedAccessor<DType, nvec, aligned> {
 public:
  inline __device__ VectorizedStorer(DType *ptr, const size_t N)
      : VectorizedAccessor<DType, nvec, aligned>(ptr, N) {}

  /* \brief Store values to the output.
     \param id Aligned index of the element.
     \param N size of the tensor.
  */
  inline __device__ void store(const size_t id, const size_t N) {
    if (aligned) {
      this->aligned_ptr_[id] = this->storage_.scratch_.aligned;
    } else {
      if (id > 0 && id < this->n_elems_ - 1) {
        this->aligned_ptr_[id] = this->storage_.scratch_.aligned;
      } else {
#pragma unroll
        for (int j = 0; j < nvec; ++j) {
          DType *ptr = reinterpret_cast<DType *>(&(this->aligned_ptr_[id])) + j;
          if (reinterpret_cast<size_t>(ptr) >= reinterpret_cast<size_t>(this->unaligned_ptr_) &&
              reinterpret_cast<size_t>(ptr) < reinterpret_cast<size_t>(this->unaligned_ptr_ + N)) {
            *ptr = this->storage_.scratch_.separate[j];
          }
        }
      }
    }
  }
};

constexpr int unary_kernel_threads = 512;

template <int nvec, bool aligned, typename ComputeType, typename Param,
          ComputeType (*OP)(ComputeType, const Param &), typename InputType, typename OutputType>
__launch_bounds__(unary_kernel_threads) __global__
    void unary_kernel(const InputType *input, const ComputeType *noop, OutputType *output,
                      const ComputeType *scale, ComputeType *amax, ComputeType *scale_inv, Param p,
                      const size_t N, const size_t num_aligned_elements) {
  if (noop != nullptr && noop[0] == 1.0f) return;

  VectorizedLoader<InputType, nvec, aligned> loader(input, N);
  VectorizedStorer<OutputType, nvec, aligned> storer(output, N);
  ComputeType max = 0;
  ComputeType s = 1;
  const bool requires_amax = (amax != nullptr);
  if constexpr (is_fp8<OutputType>::value) {
    if (scale != nullptr) s = *scale;
  }
  const int warp_id = threadIdx.x / THREADS_PER_WARP;

  const size_t M = num_aligned_elements;

  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < M; tid += gridDim.x * blockDim.x) {
    loader.load(tid, N);
#pragma unroll
    for (int i = 0; i < nvec; ++i) {
      const ComputeType val = static_cast<ComputeType>(loader.separate()[i]);
      ComputeType temp = OP(val, p);
      if (requires_amax) {
        __builtin_assume(max >= 0);
        max = fmaxf(fabsf(temp), max);
      }
      if constexpr (is_fp8<OutputType>::value) {
        temp = temp * s;
      }
      storer.separate()[i] = static_cast<OutputType>(temp);
    }
    storer.store(tid, N);
  }

  // Reduce amax over block
  if (requires_amax) {
    max = reduce_max<unary_kernel_threads / THREADS_PER_WARP>(max, warp_id);
    if (threadIdx.x == 0) {
      static_assert(std::is_same<ComputeType, float>::value);
      atomicMaxFloat(amax, max);
    }
  }

  if constexpr (is_fp8<OutputType>::value) {
    // Update scale-inverse
    if (blockIdx.x == 0 && threadIdx.x == 0 && scale_inv != nullptr) {
      reciprocal<ComputeType>(scale_inv, s);
    }
  }
}

template <int nvec, bool aligned, typename ComputeType, typename Param,
          ComputeType (*OP)(ComputeType, const Param &), typename InputType, typename InputTypeGrad,
          typename OutputType>
__launch_bounds__(unary_kernel_threads) __global__
    void unary_grad_kernel(const InputTypeGrad *grad, const InputType *input, OutputType *output,
                           const ComputeType *scale, ComputeType *amax, ComputeType *scale_inv,
                           Param p, const size_t N, const size_t num_aligned_elements) {
  VectorizedLoader<InputType, nvec, aligned> loader(input, N);
  VectorizedLoader<InputTypeGrad, nvec, aligned> grad_loader(grad, N);
  VectorizedStorer<OutputType, nvec, aligned> storer(output, N);
  ComputeType max = 0;
  ComputeType s = 1;
  const bool requires_amax = (amax != nullptr);
  if constexpr (is_fp8<OutputType>::value) {
    if (scale != nullptr) s = *scale;
  }
  const int warp_id = threadIdx.x / THREADS_PER_WARP;

  const size_t M = num_aligned_elements;

  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < M; tid += gridDim.x * blockDim.x) {
    loader.load(tid, N);
    grad_loader.load(tid, N);
#pragma unroll
    for (int i = 0; i < nvec; ++i) {
      const ComputeType val = static_cast<ComputeType>(loader.separate()[i]);
      const ComputeType g = static_cast<ComputeType>(grad_loader.separate()[i]);
      ComputeType temp = OP(val, p) * g;
      if (requires_amax) {
        __builtin_assume(max >= 0);
        max = fmaxf(fabsf(temp), max);
      }
      if constexpr (is_fp8<OutputType>::value) {
        temp = temp * s;
      }

      storer.separate()[i] = static_cast<OutputType>(temp);
    }
    storer.store(tid, N);
  }

  // Reduce amax over block
  if (requires_amax) {
    max = reduce_max<unary_kernel_threads / THREADS_PER_WARP>(max, warp_id);
    if (threadIdx.x == 0) {
      static_assert(std::is_same<ComputeType, float>::value);
      atomicMaxFloat(amax, max);
    }
  }

  if constexpr (is_fp8<OutputType>::value) {
    // Update scale-inverse
    if (blockIdx.x == 0 && threadIdx.x == 0 && scale_inv != nullptr) {
      reciprocal<ComputeType>(scale_inv, s);
    }
  }
}

namespace {

inline size_t get_num_aligned_elements(const void *ptr, const size_t lead_dim, const int nvec,
                                       const int size) {
  size_t ptr_as_number = reinterpret_cast<size_t>(ptr);
  int alignment = (ptr_as_number % (nvec * size)) / size;
  return DIVUP(lead_dim + alignment, static_cast<size_t>(nvec));
}

enum class Alignment {
  SAME_ALIGNED,    // All tensors aligned
  SAME_UNALIGNED,  // All tensors have the same misalignment
  DIFFERENT        // Tensors have different alignment
};

inline int CalcAlignment(const void *ptr, const int size) {
  size_t ptr_as_number = reinterpret_cast<size_t>(ptr);
  return ptr_as_number % size;
}

/* \brief Check alignment of the inputs and outputs when using vectorized accesses.
   \param lead_dim Leading dimension of the tensors.
   \param other_dim The size of the other dimensions of the tensors.
   \param nvec Length of the vector.
   \param ptrs Inputs and Outputs to the operator.
*/
template <typename... T>
Alignment CheckAlignment(const size_t lead_dim, const int nvec, const T... ptrs) {
  std::vector<int> alignments;
  alignments.reserve(sizeof...(T));

  // calculate the alignments of all ptrs and store them into alignments
  (..., alignments.push_back(CalcAlignment(ptrs, sizeof(*ptrs) * nvec)));

  bool all_same = std::all_of(alignments.cbegin(), alignments.cend(),
                              [alignments](int val) { return val == alignments.front(); });
  if (!all_same) {
    return Alignment::DIFFERENT;
  }

  if (alignments.front() == 0 && lead_dim % nvec == 0) {
    // all alignment are 0
    return Alignment::SAME_ALIGNED;
  } else {
    return Alignment::SAME_UNALIGNED;
  }
}

}  // namespace

template <int nvec, typename Param, fp32 (*OP)(const fp32, const Param &), typename InputType,
          typename OutputType>
void VectorizedUnaryKernelLauncher(const InputType *input, const fp32 *noop, OutputType *output,
                                   const fp32 *scale, fp32 *amax, fp32 *scale_inv, const size_t N,
                                   const Param &params, cudaStream_t stream) {
  if (N != 0) {
    auto align = CheckAlignment(N, nvec, input, output);

    size_t num_aligned_elements = get_num_aligned_elements(input, N, nvec, sizeof(InputType));
    constexpr size_t threads = unary_kernel_threads;
    size_t num_blocks = DIVUP(num_aligned_elements, threads);
    constexpr size_t max_blocks = 65535;
    num_blocks = std::min(num_blocks, max_blocks);

    switch (align) {
      case Alignment::SAME_ALIGNED:
        unary_kernel<nvec, true, fp32, Param, OP><<<num_blocks, threads, 0, stream>>>(
            input, noop, output, scale, amax, scale_inv, params, N, num_aligned_elements);
        break;
      case Alignment::SAME_UNALIGNED:
        unary_kernel<nvec, false, fp32, Param, OP><<<num_blocks, threads, 0, stream>>>(
            input, noop, output, scale, amax, scale_inv, params, N, num_aligned_elements);
        break;
      case Alignment::DIFFERENT: {
        // If the pointers are aligned differently we cannot vectorize
        unary_kernel<1, true, fp32, Param, OP><<<num_blocks, threads, 0, stream>>>(
            input, noop, output, scale, amax, scale_inv, params, N, N);
        break;
      }
    }
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

template <int nvec, typename Param, fp32 (*OP)(fp32, const Param &), typename InputType,
          typename InputTypeGrad, typename OutputType>
void VectorizedUnaryGradKernelLauncher(const InputTypeGrad *grad, const InputType *input,
                                       OutputType *output, const fp32 *scale, fp32 *amax,
                                       fp32 *scale_inv, const size_t N, const Param &params,
                                       cudaStream_t stream) {
  if (N != 0) {
    auto align = CheckAlignment(N, nvec, input, grad, output);

    size_t num_aligned_elements = get_num_aligned_elements(input, N, nvec, sizeof(InputType));
    constexpr size_t threads = unary_kernel_threads;
    size_t num_blocks = DIVUP(num_aligned_elements, threads);
    constexpr size_t max_blocks = 65535;
    num_blocks = std::min(num_blocks, max_blocks);

    switch (align) {
      case Alignment::SAME_ALIGNED:
        unary_grad_kernel<nvec, true, fp32, Param, OP><<<num_blocks, threads, 0, stream>>>(
            grad, input, output, scale, amax, scale_inv, params, N, num_aligned_elements);
        break;
      case Alignment::SAME_UNALIGNED:
        unary_grad_kernel<nvec, false, fp32, Param, OP><<<num_blocks, threads, 0, stream>>>(
            grad, input, output, scale, amax, scale_inv, params, N, num_aligned_elements);
        break;
      case Alignment::DIFFERENT: {
        // If the pointers are aligned differently we cannot vectorize
        unary_grad_kernel<1, true, fp32, Param, OP><<<num_blocks, threads, 0, stream>>>(
            grad, input, output, scale, amax, scale_inv, params, N, N);
        break;
      }
    }
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

// Overload-dispatched pair evaluation so each Param type only instantiates its own
// math.h activation functions, sharing transcendentals (sigmoid / tanh) at compile time.
__device__ __forceinline__ void eval_gated_act_and_grad_impl(
    fp32 (*act)(const fp32, const Empty &), fp32 (*dact)(const fp32, const Empty &), const fp32 x,
    const Empty &p, fp32 &act_out, fp32 &dact_out) {
  if (act == &silu<fp32, fp32> && dact == &dsilu<fp32, fp32>) {
    const fp32 s = sigmoid<fp32, fp32>(x, p);
    const fp32 a = x * s;
    act_out = a;
    dact_out = fmaf(a, 1.0f - s, s);
  } else if (act == &qgelu<fp32, fp32> && dact == &dqgelu<fp32, fp32>) {
    const fp32 ax = 1.702f * x;
    const fp32 s = sigmoid<fp32, fp32>(ax, p);
    act_out = x * s;
    dact_out = fmaf(ax * s, 1.0f - s, s);
  } else if (act == &gelu<fp32, fp32> && dact == &dgelu<fp32, fp32>) {
    constexpr fp32 kBeta = 0.79788456f;
    constexpr fp32 kKappa = 0.044715f;
    const fp32 x_sq = x * x;
    const fp32 t = tanhf(kBeta * x * fmaf(kKappa, x_sq, 1.0f));
    const fp32 half_t_plus_half = fmaf(0.5f, t, 0.5f);
    act_out = x * half_t_plus_half;
    dact_out = fmaf(0.5f * x * fmaf(-t, t, 1.0f), fmaf(3.0f * kKappa * kBeta, x_sq, kBeta),
                    half_t_plus_half);
  } else {
    act_out = act(x, p);
    dact_out = dact(x, p);
  }
}

__device__ __forceinline__ void eval_gated_act_and_grad_impl(
    fp32 (*act)(const fp32, const ClampedSwiGLUParam &),
    fp32 (*dact)(const fp32, const ClampedSwiGLUParam &), const fp32 x, const ClampedSwiGLUParam &p,
    fp32 &act_out, fp32 &dact_out) {
  if (act == &clamped_silu<fp32, fp32> && dact == &clamped_dsilu<fp32, fp32>) {
    const fp32 cx = fminf(p.limit, x);
    const fp32 ax = p.alpha * cx;
    const fp32 s = sigmoid<fp32, fp32>(ax, Empty{});
    const fp32 as = ax * s;
    act_out = cx * s;
    dact_out = (x <= p.limit) ? fmaf(as, 1.0f - s, s) : 0.0f;
  } else {
    act_out = act(x, p);
    dact_out = dact(x, p);
  }
}

__device__ __forceinline__ void eval_gated_act_and_grad_impl(
    fp32 (*act)(const fp32, const SiTUGLUParam &), fp32 (*dact)(const fp32, const SiTUGLUParam &),
    const fp32 x, const SiTUGLUParam &p, fp32 &act_out, fp32 &dact_out) {
  if (act == &situ_gate<fp32, fp32> && dact == &dsitu_gate<fp32, fp32>) {
    const fp32 t1 = tanhf(x / p.beta1);
    const fp32 s = sigmoid<fp32, fp32>(x, Empty{});
    const fp32 b1_t1 = p.beta1 * t1;
    act_out = b1_t1 * s;
    dact_out = fmaf(1.0f - t1 * t1, s, b1_t1 * s * (1.0f - s));
  } else {
    act_out = act(x, p);
    dact_out = dact(x, p);
  }
}

template <typename ComputeType, typename Param>
__device__ __forceinline__ void eval_gated_act_and_grad_impl(
    ComputeType (*act)(const ComputeType, const Param &),
    ComputeType (*dact)(const ComputeType, const Param &), const ComputeType x, const Param &p,
    ComputeType &act_out, ComputeType &dact_out) {
  act_out = act(x, p);
  dact_out = dact(x, p);
}

template <typename ComputeType, typename Param,
          ComputeType (*Activation)(const ComputeType, const Param &),
          ComputeType (*Dactivation)(const ComputeType, const Param &)>
__device__ __forceinline__ void eval_gated_act_and_grad(const ComputeType x, const Param &p,
                                                        ComputeType &act_out,
                                                        ComputeType &dact_out) {
  eval_gated_act_and_grad_impl(Activation, Dactivation, x, p, act_out, dact_out);
}

template <int nvec, typename ComputeType, typename Param,
          ComputeType (*Activation)(const ComputeType, const Param &), typename InAcc0,
          typename InAcc1, typename OutAcc>
__device__ __forceinline__ void eval_gated_act_vec(const InAcc0 &in0, const InAcc1 &in1,
                                                   OutAcc &out, const Param &p, const ComputeType s,
                                                   const bool requires_amax, ComputeType &max) {
  using OutputType = typename std::decay<decltype(out.separate()[0])>::type;
#pragma unroll
  for (int i = 0; i < nvec; ++i) {
    const ComputeType val = static_cast<ComputeType>(in0.separate()[i]);
    ComputeType val2 = static_cast<ComputeType>(in1.separate()[i]);

    if constexpr (std::is_same<Param, ClampedSwiGLUParam>::value) {
      const ComputeType limit = p.limit;
      val2 = std::min(std::max(-limit, val2), limit) + p.glu_linear_offset;
    } else if constexpr (std::is_same<Param, SiTUGLUParam>::value) {
      val2 = situ_up<ComputeType, ComputeType>(val2, p);
    }
    ComputeType temp = static_cast<ComputeType>(Activation(val, p) * val2);
    if (requires_amax) {
      __builtin_assume(max >= 0);
      max = fmaxf(fabsf(temp), max);
    }
    if constexpr (is_fp8<OutputType>::value) {
      temp = temp * s;
    }
    out.separate()[i] = static_cast<OutputType>(static_cast<ComputeType>(temp));
  }
}

template <int nvec, bool aligned, typename ComputeType, typename Param,
          ComputeType (*Activation)(const ComputeType, const Param &), typename InputType,
          typename OutputType>
__launch_bounds__(unary_kernel_threads) __global__
    void gated_act_kernel(const InputType *input, OutputType *output, const ComputeType *scale,
                          ComputeType *amax, ComputeType *scale_inv, const size_t m, const size_t n,
                          const Param p, const size_t num_aligned_elements) {
  const size_t M = num_aligned_elements * m;
  ComputeType max = 0;
  ComputeType s = 1;
  const bool requires_amax = (amax != nullptr);
  if constexpr (is_fp8<OutputType>::value) {
    if (scale != nullptr) s = *scale;
  }
  const int warp_id = threadIdx.x / THREADS_PER_WARP;

  for (size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; tid < M;
       tid += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t id_x = tid % num_aligned_elements;
    const size_t id_y = tid / num_aligned_elements;

    if constexpr (aligned) {
      const size_t in_row_off = id_y * (num_aligned_elements * 2);
      using InLType = typename VectorizedStorage<InputType, nvec>::LType;
      using OutLType = typename VectorizedStorage<OutputType, nvec>::LType;
      const InLType *in0_aligned = reinterpret_cast<const InLType *>(input);
      const InLType *in1_aligned = reinterpret_cast<const InLType *>(input + n);
      OutLType *out_aligned = reinterpret_cast<OutLType *>(output);

      VectorizedStorage<InputType, nvec> loader0, loader1;
      VectorizedStorage<OutputType, nvec> storer;
      loader0.scratch_.aligned = in0_aligned[in_row_off + id_x];
      loader1.scratch_.aligned = in1_aligned[in_row_off + id_x];
      eval_gated_act_vec<nvec, ComputeType, Param, Activation>(loader0, loader1, storer, p, s,
                                                               requires_amax, max);
      out_aligned[id_y * num_aligned_elements + id_x] = storer.scratch_.aligned;
    } else {
      VectorizedLoader<InputType, nvec, false> loader0(input + id_y * n * 2, n);
      VectorizedLoader<InputType, nvec, false> loader1(input + id_y * n * 2 + n, n);
      VectorizedStorer<OutputType, nvec, false> storer(output + id_y * n, n);

      loader0.load(id_x, n);
      loader1.load(id_x, n);
      eval_gated_act_vec<nvec, ComputeType, Param, Activation>(loader0, loader1, storer, p, s,
                                                               requires_amax, max);
      storer.store(id_x, n);
    }
  }

  // Reduce amax over block
  if (requires_amax) {
    max = reduce_max<unary_kernel_threads / THREADS_PER_WARP>(max, warp_id);
    if (threadIdx.x == 0) {
      static_assert(std::is_same<ComputeType, float>::value);
      atomicMaxFloat(amax, max);
    }
  }

  if constexpr (is_fp8<OutputType>::value) {
    // Update scale-inverse
    if (blockIdx.x == 0 && threadIdx.x == 0 && scale_inv != nullptr) {
      reciprocal<ComputeType>(scale_inv, s);
    }
  }
}

template <int nvec, typename ComputeType, typename Param,
          ComputeType (*Activation)(const ComputeType, const Param &), typename InputType,
          typename OutputType>
void GatedActivationKernelLauncher(const InputType *input, OutputType *output, const fp32 *scale,
                                   fp32 *amax, fp32 *scale_inv, const size_t m, const size_t n,
                                   const Param &p, cudaStream_t stream) {
  if (m != 0 && n != 0) {
    size_t num_aligned_elements = get_num_aligned_elements(input, n, nvec, sizeof(InputType));
    constexpr size_t threads = unary_kernel_threads;
    constexpr size_t max_blocks = 65535;
    size_t num_blocks = std::min(DIVUP(num_aligned_elements * m, threads), max_blocks);

    switch (auto align = CheckAlignment(n, nvec, input, input + n, output)) {
      case Alignment::SAME_ALIGNED:
        gated_act_kernel<nvec, true, ComputeType, Param, Activation>
            <<<num_blocks, threads, 0, stream>>>(input, output, scale, amax, scale_inv, m, n, p,
                                                 num_aligned_elements);
        break;
      case Alignment::SAME_UNALIGNED:
        gated_act_kernel<nvec, false, ComputeType, Param, Activation>
            <<<num_blocks, threads, 0, stream>>>(input, output, scale, amax, scale_inv, m, n, p,
                                                 num_aligned_elements);
        break;
      case Alignment::DIFFERENT: {
        // If the pointers are aligned differently we cannot vectorize
        size_t num_blocks_scalar = std::min(DIVUP(n * m, threads), max_blocks);
        gated_act_kernel<1, true, ComputeType, Param, Activation>
            <<<num_blocks_scalar, threads, 0, stream>>>(input, output, scale, amax, scale_inv, m, n,
                                                        p, n);
        break;
      }
    }
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

template <int nvec, typename ComputeType, typename Param,
          ComputeType (*Activation)(const ComputeType, const Param &),
          ComputeType (*Dactivation)(const ComputeType, const Param &), typename GradAcc,
          typename InAcc0, typename InAcc1, typename OutAcc0, typename OutAcc1>
__device__ __forceinline__ void eval_dgated_act_vec(const GradAcc &grad_store,
                                                    const InAcc0 &input_store0,
                                                    const InAcc1 &input_store1, OutAcc0 &storer0,
                                                    OutAcc1 &storer1, const Param &p,
                                                    const ComputeType s, const bool requires_amax,
                                                    ComputeType &max) {
  using OutputType = typename std::decay<decltype(storer0.separate()[0])>::type;
#pragma unroll
  for (int i = 0; i < nvec; ++i) {
    const ComputeType grad_val = static_cast<ComputeType>(grad_store.separate()[i]);
    const ComputeType gelu_in = static_cast<ComputeType>(input_store0.separate()[i]);
    ComputeType gate_in = static_cast<ComputeType>(input_store1.separate()[i]);
    ComputeType dgate_in = 1.0f;

    if constexpr (std::is_same<Param, ClampedSwiGLUParam>::value) {
      const ComputeType limit = p.limit;
      dgate_in = gate_in <= limit && gate_in >= -limit;
      gate_in = std::min(std::max(-limit, gate_in), limit) + p.glu_linear_offset;
    } else if constexpr (std::is_same<Param, SiTUGLUParam>::value) {
      const float t2 = tanhf(static_cast<float>(gate_in) / p.beta2);
      gate_in = static_cast<ComputeType>(p.beta2 * t2);
      dgate_in = static_cast<ComputeType>(fmaf(-t2, t2, 1.0f));
    }

    ComputeType act_val, dact_val;
    eval_gated_act_and_grad<ComputeType, Param, Activation, Dactivation>(gelu_in, p, act_val,
                                                                         dact_val);
    ComputeType after_dgelu = dact_val * grad_val * gate_in;
    ComputeType after_dgate = dgate_in * grad_val * act_val;

    if (requires_amax) {
      __builtin_assume(max >= 0);
      max = fmaxf(fabsf(after_dgelu), max);
      max = fmaxf(fabsf(after_dgate), max);
    }
    if constexpr (is_fp8<OutputType>::value) {
      after_dgelu = after_dgelu * s;
      after_dgate = after_dgate * s;
    }

    storer0.separate()[i] = static_cast<OutputType>(after_dgelu);
    storer1.separate()[i] = static_cast<OutputType>(after_dgate);
  }
}

template <int nvec, bool aligned, typename ComputeType, typename Param,
          ComputeType (*Activation)(const ComputeType, const Param &),
          ComputeType (*Dactivation)(const ComputeType, const Param &), typename InputType,
          typename OutputType>
__launch_bounds__(unary_kernel_threads) __global__
    void dgated_act_kernel(const InputType *grad, const InputType *input, OutputType *output,
                           const ComputeType *scale, ComputeType *amax, ComputeType *scale_inv,
                           const size_t m, const size_t n, const Param p,
                           const size_t num_aligned_elements) {
  const size_t M = num_aligned_elements * m;
  ComputeType max = 0;
  ComputeType s = 1;
  const bool requires_amax = (amax != nullptr);
  if constexpr (is_fp8<OutputType>::value) {
    if (scale != nullptr) s = *scale;
  }
  const int warp_id = threadIdx.x / THREADS_PER_WARP;

  for (size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; tid < M;
       tid += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t id_x = tid % num_aligned_elements;
    const size_t id_y = tid / num_aligned_elements;

    if constexpr (aligned) {
      const size_t in_row_off = id_y * (num_aligned_elements * 2);
      const size_t grad_row_off = id_y * num_aligned_elements;
      using InLType = typename VectorizedStorage<InputType, nvec>::LType;
      using OutLType = typename VectorizedStorage<OutputType, nvec>::LType;
      const InLType *grad_aligned = reinterpret_cast<const InLType *>(grad);
      const InLType *in0_aligned = reinterpret_cast<const InLType *>(input);
      const InLType *in1_aligned = reinterpret_cast<const InLType *>(input + n);
      OutLType *out0_aligned = reinterpret_cast<OutLType *>(output);
      OutLType *out1_aligned = reinterpret_cast<OutLType *>(output + n);

      VectorizedStorage<InputType, nvec> grad_store, input_store0, input_store1;
      VectorizedStorage<OutputType, nvec> storer0, storer1;
      grad_store.scratch_.aligned = grad_aligned[grad_row_off + id_x];
      input_store0.scratch_.aligned = in0_aligned[in_row_off + id_x];
      input_store1.scratch_.aligned = in1_aligned[in_row_off + id_x];

      eval_dgated_act_vec<nvec, ComputeType, Param, Activation, Dactivation>(
          grad_store, input_store0, input_store1, storer0, storer1, p, s, requires_amax, max);

      out0_aligned[in_row_off + id_x] = storer0.scratch_.aligned;
      out1_aligned[in_row_off + id_x] = storer1.scratch_.aligned;
    } else {
      VectorizedLoader<InputType, nvec, false> grad_loader(grad + id_y * n, n);
      VectorizedLoader<InputType, nvec, false> input_loader0(input + id_y * n * 2, n);
      VectorizedLoader<InputType, nvec, false> input_loader1(input + id_y * n * 2 + n, n);
      VectorizedStorer<OutputType, nvec, false> storer0(output + id_y * n * 2, n);
      VectorizedStorer<OutputType, nvec, false> storer1(output + id_y * n * 2 + n, n);

      grad_loader.load(id_x, n);
      input_loader0.load(id_x, n);
      input_loader1.load(id_x, n);

      eval_dgated_act_vec<nvec, ComputeType, Param, Activation, Dactivation>(
          grad_loader, input_loader0, input_loader1, storer0, storer1, p, s, requires_amax, max);

      storer0.store(id_x, n);
      storer1.store(id_x, n);
    }
  }

  // Reduce amax over block
  if (requires_amax) {
    max = reduce_max<unary_kernel_threads / THREADS_PER_WARP>(max, warp_id);
    if (threadIdx.x == 0) {
      static_assert(std::is_same<ComputeType, float>::value);
      atomicMaxFloat(amax, max);
    }
  }

  if constexpr (is_fp8<OutputType>::value) {
    // Update scale-inverse
    if (blockIdx.x == 0 && threadIdx.x == 0 && scale_inv != nullptr) {
      reciprocal<ComputeType>(scale_inv, s);
    }
  }
}

template <int nvec, typename ComputeType, typename Param,
          ComputeType (*Activation)(const ComputeType, const Param &),
          ComputeType (*Dactivation)(const ComputeType, const Param &), typename InputType,
          typename OutputType>
void DGatedActivationKernelLauncher(const InputType *grad, const InputType *input,
                                    OutputType *output, const fp32 *scale, fp32 *amax,
                                    fp32 *scale_inv, const size_t m, const size_t n, const Param &p,
                                    cudaStream_t stream) {
  if (m != 0 && n != 0) {
    size_t num_aligned_elements = get_num_aligned_elements(grad, n, nvec, sizeof(InputType));
    constexpr size_t threads = unary_kernel_threads;
    constexpr size_t max_blocks = 65535;
    size_t num_blocks = std::min(DIVUP(num_aligned_elements * m, threads), max_blocks);

    switch (auto align = CheckAlignment(n, nvec, grad, input, input + n, output, output + n)) {
      case Alignment::SAME_ALIGNED:
        dgated_act_kernel<nvec, true, ComputeType, Param, Activation, Dactivation>
            <<<num_blocks, threads, 0, stream>>>(grad, input, output, scale, amax, scale_inv, m, n,
                                                 p, num_aligned_elements);
        break;
      case Alignment::SAME_UNALIGNED:
        dgated_act_kernel<nvec, false, ComputeType, Param, Activation, Dactivation>
            <<<num_blocks, threads, 0, stream>>>(grad, input, output, scale, amax, scale_inv, m, n,
                                                 p, num_aligned_elements);
        break;
      case Alignment::DIFFERENT: {
        // If the pointers are aligned differently we cannot vectorize
        size_t num_blocks_scalar = std::min(DIVUP(n * m, threads), max_blocks);
        dgated_act_kernel<1, true, ComputeType, Param, Activation, Dactivation>
            <<<num_blocks_scalar, threads, 0, stream>>>(grad, input, output, scale, amax, scale_inv,
                                                        m, n, p, n);
        break;
      }
    }
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_UTIL_VECTORIZED_POINTWISE_H_
