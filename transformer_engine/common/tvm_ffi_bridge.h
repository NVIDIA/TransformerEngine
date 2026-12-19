/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_TVM_FFI_BRIDGE_H_
#define TRANSFORMER_ENGINE_COMMON_TVM_FFI_BRIDGE_H_

#include <dlfcn.h>
#include <tvm/ffi/any.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/optional.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common.h"
#include "util/cuda_runtime.h"
#include "util/logging.h"
#include "util/system.h"

namespace transformer_engine {
namespace tvm_ffi_bridge {

bool initialize_python_cutedsl_backend();

// A helper class to pause python GC temporarily. This is needed for CuTeDSL kernels compilation
// which is performed by python, which would trigger GC if it's not paused.

// This is a workaround for the issue that occurs due to the following factors:
// 1. In TE JAX, we do a temporary CUDA graph capture for operations to trigger their "lazy load"
//    before executing them. See https://github.com/NVIDIA/TransformerEngine/pull/2219 for context.
// 2. This process only happens in C++ until we introduce CuTeDSL kernels, where we exit C++ and
//    enter Python again to compile them.
// 3. During this process, Python GC can be triggered if too many objects are created to compile
//    the kernel.
// 4. This GC cleans up JAX objects from earlier that are no longer used, which ultimately may cause
//    the destruction of a `GpuExecutable` and its "thunks".
// Sidenote: JAX executables are compiled and executed by XLA, which has a "thunk"-based runtime,
//    where a thunk represents a single kernel, cuBLAS call, cuDNN call, custom call, etc.
// 5. The problem is that one of these thunks (for example, `CollectiveKernelThunk`) may own some
//    CUDA virtual memory, and when it's destroyed, it will attempt to free that memory.
// 6. Before this virtual memory is deallocated, it must wait for in-flight GPU operations that may
//    still use it, so it calls `cuCtxSynchronize` to wait for all work in that GPU's context.
// 7. Synchronizing the GPU during a CUDA graph capture is invalid and triggers
//    `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`, which also invalidates the capture.
// Note: TE's graph capture is not visible to XLA, so XLA can't know it's unsafe to free its virtual
// memory at this point.
class PythonGCPause {
 public:
  // The class method definitions are in init_python.cpp.
  PythonGCPause();
  ~PythonGCPause();
  PythonGCPause(const PythonGCPause &) = delete;
  PythonGCPause &operator=(const PythonGCPause &) = delete;

 private:
  bool active_;
};

// Held while TE calls into Python to compile or query a CuTeDSL kernel, process-wide: CuTeDSL's
// compile keeps global state (its AST preprocessor's session), so two compiles must not run at
// once, also for different kernels. Recursive: a cache that holds it may call
// TVMFFICentral::load_tvm_ffi_function. Process lifetime, as the kernel caches.
inline std::recursive_mutex &cutedsl_python_mutex() {
  static auto *mutex = new std::recursive_mutex();
  return *mutex;
}

// Locks *lock (over cutedsl_python_mutex(), not yet owning it). If the mutex is taken and this
// thread holds the GIL, releases the GIL while it waits and takes it back after: the holder may
// need the GIL to finish. Defined in init_python.cpp.
void lock_releasing_gil(std::unique_lock<std::recursive_mutex> *lock);

inline DLDataType convert_to_dltype(NVTEDType type) {
  switch (type) {
    case kNVTEFloat32:
      return DLDataType{kDLFloat, 32, 1};
    case kNVTEFloat16:
      return DLDataType{kDLFloat, 16, 1};
    case kNVTEBFloat16:
      return DLDataType{kDLBfloat, 16, 1};
    case kNVTEByte:
      return DLDataType{kDLUInt, 8, 1};
    case kNVTEInt16:
      return DLDataType{kDLInt, 16, 1};
    case kNVTEInt32:
      return DLDataType{kDLInt, 32, 1};
    case kNVTEInt64:
      return DLDataType{kDLInt, 64, 1};
    case kNVTEFloat8E4M3:
      return DLDataType{kDLFloat8_e4m3fn, 8, 1};
    case kNVTEFloat8E5M2:
      return DLDataType{kDLFloat8_e5m2, 8, 1};
    case kNVTEFloat8E8M0:
      return DLDataType{kDLFloat8_e8m0fnu, 8, 1};
    case kNVTEFloat4E2M1:
      return DLDataType{kDLFloat4_e2m1fn, 4, 2};
    default:
      NVTE_ERROR("unsupported NVTEDType: ", static_cast<int>(type));
  }
}

inline NVTEBasicTensor make_basic_tensor(void *dptr, DType dtype,
                                         const std::vector<size_t> &shape) {
  return NVTEBasicTensor{dptr, static_cast<NVTEDType>(dtype),
                         nvte_make_shape(shape.data(), shape.size())};
}

class DLTensorWrapper : public DLTensor {
 public:
  static constexpr int kMaxNDim = sizeof(NVTEShape::data) / sizeof(NVTEShape::data[0]);

  // Null wrapper (data == nullptr): packs as TVM-FFI None, no allocation.
  DLTensorWrapper() : DLTensor{} {}

  explicit DLTensorWrapper(const NVTEBasicTensor &tensor, bool flatten_2D = true,
                           int32_t device_index = -1)
      : DLTensor{} {
    if (device_index < 0) {
      device_index = transformer_engine::cuda::current_device();
    }
    const int n = static_cast<int>(tensor.shape.ndim);
    if (flatten_2D && n > 2) {
      int64_t flat_first = 1;
      for (int i = 0; i + 1 < n; ++i) flat_first *= static_cast<int64_t>(tensor.shape.data[i]);
      const int64_t flat_last = static_cast<int64_t>(tensor.shape.data[n - 1]);
      shape_buf_[0] = flat_first;
      shape_buf_[1] = flat_last;
      strides_buf_[0] = flat_last;
      strides_buf_[1] = 1;
      this->ndim = 2;
    } else if (flatten_2D && n == 1) {
      const int64_t flat_last = static_cast<int64_t>(tensor.shape.data[0]);
      shape_buf_[0] = 1;
      shape_buf_[1] = flat_last;
      strides_buf_[0] = flat_last;
      strides_buf_[1] = 1;
      this->ndim = 2;
    } else {
      int64_t stride = 1;
      for (int i = n - 1; i >= 0; --i) {
        shape_buf_[i] = static_cast<int64_t>(tensor.shape.data[i]);
        strides_buf_[i] = stride;
        stride *= shape_buf_[i];
      }
      this->ndim = n;
    }
    this->data = tensor.data_ptr;
    this->device = DLDevice{kDLCUDA, device_index};
    this->dtype = convert_to_dltype(tensor.dtype);
    this->shape = shape_buf_;
    this->strides = strides_buf_;
    this->byte_offset = 0;

    // TVM-FFI uses packed dtypes for sub-byte values and measures shapes and strides in their units,
    // whereas TE and CuTe DSL use logical sizes of unpacked tensors.
    // If the dtype has lanes > 1, the innermost extent must be packed as the shape and strides
    // are measured in the units of the packed dtype. The packed dtype will be unpacked by CuTe DSL's
    // autogenerated TVM-FFI entrypoint, and the logical dtype, shape, and stride will be restored.
    const int64_t packing = static_cast<int64_t>(this->dtype.lanes);
    if (packing > 1 && this->ndim > 0) {
      int64_t &innermost = shape_buf_[this->ndim - 1];
      NVTE_CHECK(innermost % packing == 0, "Innermost extent of a ", static_cast<int>(dtype.bits),
                 "-bit tensor must be a multiple of ", packing, ", but got ", innermost);
      innermost /= packing;
      for (int i = 0; i + 1 < this->ndim; ++i) strides_buf_[i] /= packing;
    }
  }

  DLTensorWrapper(const DLTensorWrapper &other) : DLTensor{other} {
    std::memcpy(shape_buf_, other.shape_buf_, sizeof(shape_buf_));
    std::memcpy(strides_buf_, other.strides_buf_, sizeof(strides_buf_));
    this->shape = shape_buf_;
    this->strides = strides_buf_;
  }

  DLTensorWrapper &operator=(const DLTensorWrapper &other) {
    if (this != &other) {
      std::memcpy(shape_buf_, other.shape_buf_, sizeof(shape_buf_));
      std::memcpy(strides_buf_, other.strides_buf_, sizeof(strides_buf_));
      this->shape = shape_buf_;
      this->strides = strides_buf_;
      this->data = other.data;
      this->device = other.device;
      this->dtype = other.dtype;
      this->ndim = other.ndim;
      this->byte_offset = other.byte_offset;
    }
    return *this;
  }

 private:
  int64_t shape_buf_[kMaxNDim];
  int64_t strides_buf_[kMaxNDim];
};

}  // namespace tvm_ffi_bridge
}  // namespace transformer_engine

namespace tvm {
namespace ffi {
// Make a (borrowed) DLTensorWrapper* a first-class TVM-FFI argument, so wrappers
// can be passed straight to Function::operator()(&w, ...). Like DLTensor* it is a
// non-owning DLTensorPtr view (the wrapper must outlive the call), but a null
// pointer OR a wrapper over an absent buffer (null data) packs as TVM-FFI None —
// so a kernel's optional args need no special handling at the call site. Only
// the pack-as-argument path (CopyToAnyView) is provided; reading back is unused.
// Declared after DLTensorWrapper: the specialization needs the complete type
// (it reads src->data and static_casts to its DLTensor base).
template <>
struct TypeTraits<transformer_engine::tvm_ffi_bridge::DLTensorWrapper *>
    : public TypeTraits<DLTensor *> {
  TVM_FFI_INLINE static void CopyToAnyView(transformer_engine::tvm_ffi_bridge::DLTensorWrapper *src,
                                           TVMFFIAny *result) {
    if (src == nullptr || src->data == nullptr) {
      TypeTraits<std::nullptr_t>::CopyToAnyView(nullptr, result);  // -> TVM-FFI None
    } else {
      TypeTraits<DLTensor *>::CopyToAnyView(static_cast<DLTensor *>(src), result);
    }
  }
};
}  // namespace ffi
}  // namespace tvm

namespace transformer_engine {
namespace tvm_ffi_bridge {

// Compile-time check that a config provides the lazy-loadable kernel API:
//   - std::string to_key() const
// Builds the globally unique TVM-FFI registry key used when Python compiles and
// registers the CuTeDSL function. The cache itself may use a different key.
//
//   - bool retrieve_func_from_python(const std::string& key) const
// This compiles + globally registers the kernel under `key`; returns whether
// a kernel is now registered / the config is supported
//
//   - std::optional<tvm::ffi::Function> get_kernel() const
// Retrieves the possibly cached function. If the config provides a
// `uint32_t to_id() const` method, it can reuse TVMFFIConfigCache with the
// canonical implementation:
// ```
// std::optional<tvm::ffi::Function> get_kernel() const {
//   static TVMFFIConfigCache &cache = TVMFFIConfigCache::create();
//   return cache.get_or_load(*this);
// }
// ```
// The ID only has to be unique within the config type because the function-local
// cache belongs to that type. Configs that need a different key type or caching
// policy may implement get_kernel() themselves.
//
// Note: TVMFFIConfigCache::create() intentionally gives its cache process lifetime.
// This prevents cached tvm::ffi::Function handles from being destroyed during
// static teardown, when Python or TVM-FFI runtime state may already have been
// finalized. The OS reclaims the allocation when the process exits.
class TVMFFIConfigCache;

namespace detail {
template <typename, typename = void>
struct is_lazyloadable_config : std::false_type {};
template <typename T>
struct is_lazyloadable_config<
    T, std::void_t<
           std::enable_if_t<std::is_same<decltype(&T::to_key), std::string (T::*)() const>::value>,
           std::enable_if_t<std::is_same<decltype(&T::retrieve_func_from_python),
                                         bool (T::*)(const std::string &) const>::value>,
           std::enable_if_t<std::is_same<decltype(&T::get_kernel),
                                         std::optional<tvm::ffi::Function> (T::*)() const>::value>>>
    : std::true_type {};
}  // namespace detail

class TVMFFICentral {
 public:
  static TVMFFICentral &getInstance() {
    static TVMFFICentral instance;
    return instance;
  }

  template <typename Config>
  std::optional<tvm::ffi::Function> load_tvm_ffi_function(const Config &cfg) {
    static_assert(detail::is_lazyloadable_config<Config>::value,
                  "Config must define `std::string to_key() const`, "
                  "`bool retrieve_func_from_python(const std::string&) const`, "
                  "and `std::optional<tvm::ffi::Function> get_kernel() const`.");
    if (!cutedsl_backend_enabled_.load(std::memory_order_relaxed)) {
      return std::nullopt;
    }
    // Only check if libtvm_ffi.so is loaded if user enables the CuTeDSL backend.
    // So if user disables the CuTeDSL backend, don't output this warning message.
    if (!get_tvm_ffi_available()) {
      // Warn once rather than spamming every quantize call while TVM-FFI is unavailable.
      static std::once_flag warned;
      std::call_once(warned, [this] {
        report_not_chosen(
            "Failed to load tvm-ffi function because libtvm_ffi.so is not successfully loaded.");
      });
      return std::nullopt;
    }
    const std::string key = cfg.to_key();
    bool success = false;
    {
      std::unique_lock<std::recursive_mutex> python_lock(cutedsl_python_mutex(), std::defer_lock);
      lock_releasing_gil(&python_lock);
      PythonGCPause gc_pause;
      success = cfg.retrieve_func_from_python(key);
    }
    std::optional<tvm::ffi::Function> fn =
        success ? tvm::ffi::Function::GetGlobal(key) : std::nullopt;
    if (!fn) {
      report_not_chosen("no TVM-FFI kernel is registered for config `", key, "`.");
    }
    return fn;
  }

  // Runtime override of NVTE_ENABLE_CUTEDSL_BACKEND (exposed to Python as
  // nvte_set_cutedsl_backend; used by tests to compare both backends in
  // one process). Safe to toggle at any time.
  void set_cutedsl_backend_enabled(bool enabled) {
    cutedsl_backend_enabled_.store(enabled, std::memory_order_relaxed);
    // If tvm-ffi is not available because it's disabled in the beginning,
    // try to initialize it
    if (enabled && !get_tvm_ffi_available()) {
      std::lock_guard<std::mutex> init_lock(tvm_ffi_init_mutex_);
      // Check again after acquiring the lock, in case another thread already initialized it.
      if (!get_tvm_ffi_available()) {
        set_tvm_ffi_available(prepare_tvm_ffi());
      }
    }
  }

  bool get_tvm_ffi_available() const { return tvm_ffi_available_.load(std::memory_order_acquire); }

  void set_tvm_ffi_available(bool available) {
    tvm_ffi_available_.store(available, std::memory_order_release);
  }

  bool get_cutedsl_backend_enabled() const {
    return cutedsl_backend_enabled_.load(std::memory_order_relaxed);
  }

  // Behavior when a CuTeDSL kernel is not chosen and TE falls back to the CUDA C++ kernel,
  // controlled by NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN.
  enum class ReportNotChosenLevel { kSilent, kWarn, kError };

  ReportNotChosenLevel get_report_not_chosen_level() const { return report_not_chosen_level_; }

  // These are C ABI calls: TVM reports failures through its return code and thread-local error,
  // not C++ exceptions. noexcept prevents an unexpected exception from crossing that ABI boundary.
  int get_global(const TVMFFIByteArray *name, TVMFFIObjectHandle *out) const noexcept {
    return get_global_(name, out);
  }

  void move_error(TVMFFIObjectHandle *result) const noexcept { move_error_(result); }

  // Returns an empty backtrace if libtvm_ffi is not loaded or does not export TVMFFIBacktrace.
  const TVMFFIByteArray *backtrace(const char *filename, int lineno, const char *func,
                                   int cross_ffi_boundary) const noexcept {
    static const TVMFFIByteArray empty{"", 0};
    return backtrace_ != nullptr ? backtrace_(filename, lineno, func, cross_ffi_boundary) : &empty;
  }

  // Optionally warn or fail when CuTeDSL kernels are not chosen based on NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN.
  template <typename... Args>
  // No-op while the CuTeDSL backend is disabled, since falling back is then expected.
  void report_not_chosen(const Args &...reason) const {
    if (!get_cutedsl_backend_enabled()) {
      return;
    }
    switch (report_not_chosen_level_) {
      case ReportNotChosenLevel::kSilent:
        break;
      case ReportNotChosenLevel::kWarn:
        NVTE_WARN("The CuTeDSL kernel is not chosen because ", reason...);
        break;
      case ReportNotChosenLevel::kError:
        NVTE_ERROR("The CuTeDSL kernel is not chosen because ", reason...);
    }
  }

 private:
  ~TVMFFICentral() = default;
  TVMFFICentral()
      : tvm_ffi_available_(false),
        cutedsl_backend_enabled_(is_cutedsl_backend_enabled()),
        report_not_chosen_level_(read_report_not_chosen_level()) {
    set_tvm_ffi_available(prepare_tvm_ffi());
  }

  bool prepare_tvm_ffi() {
    if (!get_cutedsl_backend_enabled() || !initialize_python_cutedsl_backend()) {
      return false;
    }
    if (tvm_ffi_handle_ == nullptr) {
      // Keep the library open for the lifetime of cached tvm::ffi::Function objects.
      tvm_ffi_handle_ = dlopen("libtvm_ffi.so", RTLD_NOW | RTLD_GLOBAL);
    }
    if (tvm_ffi_handle_ == nullptr) {
      NVTE_WARN(
          "The CuTeDSL kernel is not chosen because the TVM-FFI library could not be loaded.");
      return false;
    }

    // TODO(kainingz): Replace these forwarding shims when TVM-FFI provides an official API for
    // dynamically loading its C++ wrappers without creating undefined ELF symbols.
    get_global_ = reinterpret_cast<GetGlobalFn>(dlsym(tvm_ffi_handle_, "TVMFFIFunctionGetGlobal"));
    move_error_ =
        reinterpret_cast<MoveErrorFn>(dlsym(tvm_ffi_handle_, "TVMFFIErrorMoveFromRaised"));
    backtrace_ = reinterpret_cast<BacktraceFn>(dlsym(tvm_ffi_handle_, "TVMFFIBacktrace"));
    if (get_global_ == nullptr || move_error_ == nullptr) {
      NVTE_WARN(
          "The CuTeDSL kernel is not chosen because the TVM-FFI library could not be loaded.");
      return false;
    }
    return true;
  }

  TVMFFICentral(const TVMFFICentral &) = delete;
  TVMFFICentral &operator=(const TVMFFICentral &) = delete;
  TVMFFICentral(TVMFFICentral &&) = delete;
  TVMFFICentral &operator=(TVMFFICentral &&) = delete;

  static bool is_cutedsl_backend_enabled() {
    // On by default; set NVTE_ENABLE_CUTEDSL_BACKEND=0 to disable.
    return transformer_engine::getenv<bool>("NVTE_ENABLE_CUTEDSL_BACKEND", true);
  }

  static ReportNotChosenLevel read_report_not_chosen_level() {
    const std::string value =
        transformer_engine::getenv<std::string>("NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN");
    if (value.empty()) {
      return ReportNotChosenLevel::kSilent;
    }
    if (value == "WARN") {
      return ReportNotChosenLevel::kWarn;
    }
    if (value == "ERROR") {
      return ReportNotChosenLevel::kError;
    }
    NVTE_ERROR("Invalid value `", value,
               "` for NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN. Expected WARN or ERROR.");
  }

  std::atomic<bool> tvm_ffi_available_;  // libtvm_ffi.so loaded; false disables the backend
  std::mutex tvm_ffi_init_mutex_;
  std::atomic<bool> cutedsl_backend_enabled_;
  const ReportNotChosenLevel report_not_chosen_level_;
  void *tvm_ffi_handle_ = nullptr;

  // These are symbols dynamically loaded from TVM-FFI
  using GetGlobalFn = decltype(&::TVMFFIFunctionGetGlobal);
  using MoveErrorFn = decltype(&::TVMFFIErrorMoveFromRaised);
  using BacktraceFn = decltype(&::TVMFFIBacktrace);

  GetGlobalFn get_global_ = nullptr;
  MoveErrorFn move_error_ = nullptr;
  BacktraceFn backtrace_ = nullptr;
};

// A utility class that each Config struct can use to cache the registered TVM-FFI functions
// via `to_id` method, where an id is a unique integer that represents a specific config.
// Defined after TVMFFICentral because get_or_load names it.
//
class TVMFFIConfigCache {
 public:
  static TVMFFIConfigCache &create() { return *new TVMFFIConfigCache(); }

  // Lazy-load the CuTeDSL function for this config and cache the result.
  // Returns std::nullopt if the config is unsupported or CuTeDSL backend is disabled.
  // This requires the config to have a `uint32_t to_id() const` method, which returns an unique
  // identifier among all configs of this type.
  template <typename Config>
  std::optional<tvm::ffi::Function> get_or_load(const Config &cfg) {
    TVMFFICentral &central = TVMFFICentral::getInstance();
    // Checked ahead of the cache so that toggling the backend off still disables
    // already-resolved configs.
    if (!central.get_cutedsl_backend_enabled()) {
      return std::nullopt;
    }
    // Otherwise try the cache first, and ask Python to compile/register the kernel if not found.
    const uint32_t id = cfg.to_id();
    {
      std::shared_lock<std::shared_mutex> read_lock(mutex_);
      auto it = map_.find(id);
      if (it != map_.end()) {
        return it->second;
      }
    }

    std::unique_lock<std::shared_mutex> write_lock(mutex_);
    // After I grab the write lock, check again in case another thread already loaded it.
    auto it = map_.find(id);
    if (it != map_.end()) {
      // Another thread must have loaded it before I obtained the write lock, so just return it.
      return it->second;
    }

    // No other thread has loaded it, and none can load it now while I hold the write lock.
    std::optional<tvm::ffi::Function> fn = central.load_tvm_ffi_function(cfg);
    map_.emplace(id, fn);
    return fn;
  }

 private:
  TVMFFIConfigCache() = default;
  ~TVMFFIConfigCache() = default;

  std::shared_mutex mutex_;
  std::unordered_map<uint32_t, std::optional<tvm::ffi::Function>> map_;
};

// Optionally warn or fail when CuTeDSL kernels are not chosen based on NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN.
template <typename... Args>
inline void report_cutedsl_not_chosen(const Args &...reason) {
  TVMFFICentral::getInstance().report_not_chosen(reason...);
}

}  // namespace tvm_ffi_bridge
}  // namespace transformer_engine

// In tvm/ffi/function.h, tvm::ffi::Function::GetGlobal references these two symbols,
// which need to be dynamically loaded from libtvm_ffi.so and forwarded to TVMFFICentral.
extern "C" inline int TVMFFIFunctionGetGlobal(const TVMFFIByteArray *name,
                                              TVMFFIObjectHandle *out) {
  return transformer_engine::tvm_ffi_bridge::TVMFFICentral::getInstance().get_global(name, out);
}

extern "C" inline void TVMFFIErrorMoveFromRaised(TVMFFIObjectHandle *result) {
  transformer_engine::tvm_ffi_bridge::TVMFFICentral::getInstance().move_error(result);
}

// TVM-FFI error construction (e.g. in try_cast) references this symbol.
extern "C" inline const TVMFFIByteArray *TVMFFIBacktrace(const char *filename, int lineno,
                                                         const char *func, int cross_ffi_boundary) {
  return transformer_engine::tvm_ffi_bridge::TVMFFICentral::getInstance().backtrace(
      filename, lineno, func, cross_ffi_boundary);
}

#endif  // TRANSFORMER_ENGINE_COMMON_TVM_FFI_BRIDGE_H_
