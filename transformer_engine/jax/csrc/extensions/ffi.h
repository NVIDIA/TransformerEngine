/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/transformer_engine.h>
#include <xla/ffi/api/ffi.h>

#include <numeric>
#include <string>
#include <unordered_map>

#include "common/util/logging.h"

namespace transformer_engine {
namespace jax {

using Buffer_Type = xla::ffi::AnyBuffer;
using Result_Type = xla::ffi::Result<xla::ffi::AnyBuffer>;
using Variadic_Buffer_Type = xla::ffi::RemainingArgs;
using Variadic_Result_Type = xla::ffi::RemainingRets;
using Error_Type = xla::ffi::Error;
template <typename T>
using Span_Type = xla::ffi::Span<const T>;
using FFI = xla::ffi::Ffi;
using FFI_Stream_Type = xla::ffi::PlatformStream<cudaStream_t>;
using Dictionary = xla::ffi::Dictionary;

constexpr auto FFI_Prepare = xla::ffi::ExecutionStage::kPrepare;
constexpr auto FFI_Initialize = xla::ffi::ExecutionStage::kInitialize;
constexpr auto FFI_CudaGraph_Traits = {xla::ffi::Traits::kCmdBufferCompatible};

DType convert_ffi_datatype_to_te_dtype(const xla::ffi::DataType& type);

Error_Type ffi_with_cuda_error_check();

// Wraps a caught std::exception as an Error_Type, prefixed with `context`.
Error_Type ffi_internal_error(const std::string& context, const std::exception& e);

// Runs `f`, returning an internal error prefixed with `context` if it throws, else the CUDA error
// status. Exceptions must not propagate into XLA.
template <typename F>
Error_Type ffi_guard(const std::string& context, F&& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return ffi_internal_error(context, e);
  }
  return ffi_with_cuda_error_check();
}

// source_location is not available in C++17, so we implement it ourselves
#if defined(__GNUC__) || defined(__clang__)
#define CURRENT_FILE __builtin_FILE()
#define CURRENT_LINE __builtin_LINE()
#define CURRENT_FUNCTION __builtin_FUNCTION()
#else
#define CURRENT_FILE __FILE__
#define CURRENT_LINE __LINE__
#define CURRENT_FUNCTION __func__
#endif

class source_location {
 public:
  static source_location current(const char* file = CURRENT_FILE, int line = CURRENT_LINE,
                                 const char* function = CURRENT_FUNCTION) {
    return source_location(file, line, function);
  }

  constexpr const char* file_name() const { return file_; }
  constexpr int line() const { return line_; }
  constexpr const char* function_name() const { return function_; }

 private:
  constexpr source_location(const char* file, int line, const char* function)
      : file_(file), line_(line), function_(function) {}

  const char* file_;
  int line_;
  const char* function_;
};

template <typename T>
T get_attr_value(Dictionary& attrs, std::string attr_name,
                 const source_location& loc = source_location::current()) {
  auto attr = attrs.get<T>(attr_name);
  if (attr.has_error()) {
    NVTE_ERROR("Failure in getting attribute value of '", attr_name, "'\n",
               "Called from: ", loc.file_name(), ":", loc.line(), "\n",
               "In function: ", loc.function_name(), "\n",
               "Please ensure the attribute name and datatype match between C++ and Python APIs.");
  }
  return attr.value();
}

template <typename T>
T get_attr_value_or_default(Dictionary& attrs, std::string attr_name, T default_value,
                            const source_location& loc = source_location::current()) {
  auto attr = attrs.get<T>(attr_name);
  if (attr.has_error()) {
    NVTE_WARN("Failure in getting attribute value of '", attr_name, "'\n",
              "Called from: ", loc.file_name(), ":", loc.line(), "\n",
              "In function: ", loc.function_name(), "\n",
              "Please ensure the attribute name and datatype match between C++ and Python APIs. "
              "Currently falling back to a default value.");
    return default_value;
  }
  return attr.value();
}

inline size_t product(const xla::ffi::Span<const int64_t>& data, size_t start_idx = 0,
                      size_t end_idx = 0) {
  end_idx = (end_idx == 0) ? data.size() : end_idx;
  return std::accumulate(data.begin() + start_idx, data.begin() + end_idx, size_t(1),
                         std::multiplies<size_t>());
}

inline static size_t te_dtype_bytes(const DType& type) {
  switch (type) {
    case DType::kByte:
      return 1;
    case DType::kInt32:
      return 4;
    case DType::kInt64:
      return 8;
    case DType::kFloat32:
      return 4;
    case DType::kFloat16:
      return 2;
    case DType::kBFloat16:
      return 2;
    case DType::kFloat8E5M2:
      return 1;
    case DType::kFloat8E4M3:
      return 1;
    case DType::kFloat8E8M0:
      return 1;
    case DType::kFloat4E2M1:
      return 1;
    default:
      NVTE_ERROR("Unsupported DType: ", static_cast<int>(type));
  }
}

// Captures on a TE-owned stream, never the one XLA passes: work other threads enqueue on XLA's
// stream while the capture is open would otherwise be swallowed into the discarded graph.
inline cudaStream_t captureStreamForCurrentDevice() {
  // One stream per thread and device, destroyed when the thread exits.
  struct Streams {
    std::unordered_map<int, cudaStream_t> by_device;
    ~Streams() {
      int current = 0;
      if (cudaGetDevice(&current) != cudaSuccess) return;  // the runtime is already torn down
      for (auto& [device, stream] : by_device) {
        if (stream != nullptr && cudaSetDevice(device) == cudaSuccess) cudaStreamDestroy(stream);
      }
      cudaSetDevice(current);
    }
  };
  thread_local Streams streams;
  int device = 0;
  NVTE_CHECK_CUDA(cudaGetDevice(&device));
  auto& stream = streams.by_device[device];
  if (stream == nullptr) {
    cudaStream_t created;
    NVTE_CHECK_CUDA(cudaStreamCreateWithFlags(&created, cudaStreamNonBlocking));
    stream = created;
  }
  return stream;
}

template <typename... Args>
Error_Type wrapInStreamCapture(std::function<Error_Type(cudaStream_t, Args...)> func,
                               cudaStream_t /*stream*/, Args... args) {
  cudaStream_t capture = captureStreamForCurrentDevice();
  cudaGraph_t graph{};
  NVTE_CHECK_CUDA(cudaStreamBeginCapture(capture, cudaStreamCaptureModeRelaxed));

  Error_Type error = func(capture, std::forward<Args>(args)...);

  NVTE_CHECK_CUDA(cudaStreamEndCapture(capture, &graph));
  NVTE_CHECK_CUDA(cudaGraphDestroy(graph));

  return error;
}

}  // namespace jax
}  // namespace transformer_engine
