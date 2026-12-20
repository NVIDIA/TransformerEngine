# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""FW agnostic user-end APIs"""

import ctypes
import functools
import glob
import importlib
from importlib.metadata import version, distribution, PackageNotFoundError
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
import logging
from typing import Iterable, Optional, Tuple
import warnings

# Minimum cuDNN version supported by Transformer Engine, as (major, minor, patch).
# Keep in sync with kMinCudnnVersion in transformer_engine/common/cudnn_min_version.h.
MIN_CUDNN_VERSION = (9, 18, 1)


def decode_cudnn_version(encoded_version: int) -> Tuple[int, int, int]:
    """Decode a cudnnGetVersion() result into (major, minor, patch)."""
    major_version_magnitude = 1000 if encoded_version < 90000 else 10000
    major, encoded_version = divmod(encoded_version, major_version_magnitude)
    minor, patch = divmod(encoded_version, 100)
    return (major, minor, patch)


def check_cudnn_version(encoded_version: int) -> None:
    """Raise if the cuDNN runtime is older than the minimum supported version."""
    cudnn_version = decode_cudnn_version(encoded_version)
    if cudnn_version < MIN_CUDNN_VERSION:
        raise RuntimeError(
            f"Transformer Engine requires cuDNN {'.'.join(map(str, MIN_CUDNN_VERSION))} or later,"
            f" but the cuDNN runtime is {'.'.join(map(str, cudnn_version))}."
        )


@functools.lru_cache(maxsize=None)
def _is_package_installed(package) -> bool:
    """Check if the given package is installed via pip."""

    # This is needed because we only want to return true
    # if the python package is installed via pip, and not
    # if it's importable in the current directory due to
    # the presence of the shared library module.
    try:
        distribution(package)
    except PackageNotFoundError:
        return False
    return True


@functools.lru_cache(maxsize=None)
def _is_package_installed_from_wheel(package) -> bool:
    """Check if the given package is installed via PyPI."""

    if not _is_package_installed(package):
        return False

    te_dist = distribution(package)
    te_wheel_file = ""
    for file_path in te_dist.files:
        if file_path.name == "WHEEL":
            te_wheel_file = te_dist.locate_file("") / file_path
    if not te_wheel_file:
        return False

    with te_wheel_file.open("r") as f:
        for line in f:
            if line.startswith("Root-Is-Purelib:"):
                return line.strip().split(":")[1].strip().lower() == "true"
    return False


@functools.lru_cache(maxsize=None)
def _find_shared_object_in_te_dir(te_path: Path, prefix: str) -> Optional[Path]:
    """
    Find a shared object file with the given prefix within the top level TE directory.

    The following locations are searched:
        1. Top level directory (editable install).
        2. `transformer_engine` directory (source install).
        3. `wheel_lib` directory (PyPI install).

    Returns None if no shared object files are found.
    Raises an error if multiple shared object files are found.
    """

    # Ensure top level dir exists and has the module before searching.
    if not te_path.is_dir() or not (te_path / "transformer_engine").exists():
        return None

    files = []
    search_paths = (
        te_path,  # Editable build.
        te_path / "transformer_engine",  # Regular source build.
        te_path / "transformer_engine/wheel_lib",  # PyPI.
    )

    # Search.
    for dir_path in search_paths:
        if not dir_path.is_dir():
            continue
        for file_path in dir_path.iterdir():
            if file_path.name.startswith(prefix) and file_path.suffix == _get_sys_extension():
                files.append(file_path)

    if len(files) == 0:
        return None
    if len(files) == 1:
        return files[0]
    raise RuntimeError(f"Multiple files found: {files}")


@functools.lru_cache(maxsize=None)
def _get_shared_object_file(library: str) -> Path:
    """
    Path to shared object file for a Transformer Engine library.

    TE libraries are 'core', 'torch', or 'jax'. This function first
    searches in the imported TE directory, and then in the
    site-packages directory.

    """

    # Check provided input and determine the correct prefix for .so.
    assert library in ("core", "torch", "jax", "nccl_ep"), f"Unsupported TE library {library}."
    if library == "core":
        so_prefix = "libtransformer_engine"
    elif library == "nccl_ep":
        so_prefix = "libnccl_ep"
    else:
        so_prefix = f"transformer_engine_{library}"

    # Search for shared lib in imported directory
    te_path = Path(importlib.util.find_spec("transformer_engine").origin).parent.parent
    so_path = _find_shared_object_in_te_dir(te_path, so_prefix)
    if so_path is not None:
        return so_path

    # Search for shared lib in site-packages directory
    te_path = Path(sysconfig.get_paths()["purelib"])
    so_path = _find_shared_object_in_te_dir(te_path, so_prefix)
    if so_path is not None:
        return so_path

    raise FileNotFoundError(
        f"Could not find shared object file for Transformer Engine {library} lib."
    )


def get_te_core_package_info() -> Tuple[bool, str, str]:
    """
    Check if Tranformer Engine core package is installed.
    Returns the module name and version if found.
    """

    te_core_packages = ("transformer-engine-cu12", "transformer-engine-cu13")
    for package in te_core_packages:
        if _is_package_installed(package):
            return True, package, version(package)
    return False, "", ""


@functools.lru_cache(maxsize=None)
def load_framework_extension(framework: str) -> None:
    """
    Load shared library with Transformer Engine framework bindings
    and check verify correctness if installed via PyPI.
    """

    # Supported frameworks.
    assert framework in ("jax", "torch"), f"Unsupported framework {framework}"

    # Name of the framework extension library.
    module_name = f"transformer_engine_{framework}"

    # Name of the pip extra dependency for framework extensions from PyPI.
    extra_dep_name = module_name
    if framework == "torch":
        extra_dep_name = "pytorch"

    # Find the TE packages. The core and framework packages can only be installed via PyPI.
    # For the `transformer-engine` package, we need to check explicity.
    te_core_installed, te_core_package_name, te_core_version = get_te_core_package_info()
    te_framework_installed = _is_package_installed(module_name)
    te_installed = _is_package_installed("transformer_engine")
    te_installed_via_pypi = _is_package_installed_from_wheel("transformer_engine")

    assert te_installed, "Could not find `transformer_engine`."

    # If the framework extension pip package is installed, it means that TE is installed via
    # PyPI. For this case we need to make sure that the metapackage, the core lib, and framework
    # extension are all installed via PyPI and have matching versions.
    if te_framework_installed:
        assert te_installed_via_pypi, "Could not find `transformer-engine` PyPI package."
        assert te_core_installed, "Could not find TE core package `transformer-engine-cu*`."

        assert version(module_name) == version("transformer-engine") == te_core_version, (
            "Transformer Engine package version mismatch. Found"
            f" {module_name} v{version(module_name)}, transformer-engine"
            f" v{version('transformer-engine')}, and {te_core_package_name}"
            f" v{te_core_version}. Install transformer-engine using "
            f"'pip3 install --no-build-isolation transformer-engine[{extra_dep_name}]==VERSION'"
        )

    # After all checks are completed, load the shared object file.
    spec = importlib.util.spec_from_file_location(module_name, _get_shared_object_file(framework))
    solib = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = solib
    spec.loader.exec_module(solib)

    # Check if the cuDNN version is supported.
    check_cudnn_version(solib.get_cudnn_version())

    # Plugin system: set NVTE_PLUGIN=<module_name> to let plugin stub take over
    # transformer_engine_torch and register original pybind as _nv for CUDA backend.
    # Only applies to the PyTorch extension — JAX has no plugin stub.
    _nvte_plugin = os.environ.get("NVTE_PLUGIN")
    if _nvte_plugin and framework == "torch":
        _original_module = sys.modules.get(module_name)
        try:
            # Register _nv alias BEFORE importing the plugin, because the
            # plugin module may import transformer_engine_torch_nv at top level.
            sys.modules[module_name + "_nv"] = solib
            _plugin = importlib.import_module(_nvte_plugin)
            _plugin.load_plugins()
            # Apply device patches last: they rewrite process-global state in
            # place and cannot be rolled back, so load_plugins() runs first and
            # must not depend on the patched state. Still ahead of the PyTorch
            # submodules that capture torch.cuda entry points. The submodule is
            # optional: a CUDA-like plugin may omit it, and a single-file plugin
            # has no submodules to search.
            if hasattr(_plugin, "__path__") and (
                importlib.util.find_spec(f"{_nvte_plugin}.patches") is not None
            ):
                importlib.import_module(f"{_nvte_plugin}.patches").apply_patches()
        except Exception as e:  # pylint: disable=broad-exception-caught
            # Rollback to pre-plugin state if plugin failed to fully initialize
            sys.modules.pop(module_name + "_nv", None)
            if _original_module is not None:
                sys.modules[module_name] = _original_module
            else:
                sys.modules.pop(module_name, None)
            warnings.warn(
                f"NVTE_PLUGIN={_nvte_plugin} but plugin loading failed: {e}",
                RuntimeWarning,
                stacklevel=2,
            )


def sanity_checks_for_pypi_installation() -> None:
    """Ensure that package is installed correctly if using PyPI."""

    te_core_installed, te_core_package_name, te_core_version = get_te_core_package_info()
    te_installed = _is_package_installed("transformer_engine")
    te_installed_via_pypi = _is_package_installed_from_wheel("transformer_engine")

    assert te_installed, "Could not find `transformer-engine`."

    # If the core package is installed via PyPI.
    if te_core_installed:
        assert te_installed_via_pypi, "Could not find `transformer-engine` PyPI package."
        assert version("transformer-engine") == te_core_version, (
            "Transformer Engine package version mismatch. Found "
            f"transformer-engine v{version('transformer-engine')} "
            f"and {te_core_package_name} v{te_core_version}."
        )

    # Only the metapackage is found, invalid usecase.
    elif te_installed_via_pypi:
        raise RuntimeError(
            "Found empty `transformer-engine` meta package installed. "
            "Install `transformer-engine` with framework extensions via"
            "'pip3 install --no-build-isolation transformer-engine[pytorch,jax]==VERSION'"
            " or 'pip3 install transformer-engine[core]` for the TE core lib only. The `core_cu12`"
            " or `core_cu13` extra deps can be used to specify CUDA version for the TE core lib."
        )


@functools.lru_cache(maxsize=None)
def _get_sys_extension() -> str:
    """File extension for shared objects."""
    system = platform.system()

    if system == "Linux":
        return ".so"
    if system == "Darwin":
        return ".dylib"
    if system == "Windows":
        return ".dll"
    raise RuntimeError(f"Unsupported operating system ({system})")


def _cuda_runtime_major(cuda_runtime: ctypes.CDLL) -> Optional[int]:
    """Return the major version of the CUDA runtime loaded with Transformer Engine."""

    runtime_version = ctypes.c_int(0)
    get_runtime_version = cuda_runtime.cudaRuntimeGetVersion
    get_runtime_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get_runtime_version.restype = ctypes.c_int
    if get_runtime_version(ctypes.byref(runtime_version)) != 0 or runtime_version.value <= 0:
        return None
    return runtime_version.value // 1000


@functools.lru_cache(maxsize=None)
def _nvidia_cudart_include_dir(cuda_major_version: int) -> str:
    """Returns the include directory for cuda_runtime.h if exists in python environment."""

    # This is primarily here to support editable installs. cuda_runtime.cpp handles the
    # resolution for install via wheel or when using the shared library ABI directly.

    try:
        import nvidia
    except ModuleNotFoundError:
        return ""

    # NVIDIA packages may use either a regular package or a namespace package spread
    # across multiple package roots.
    if nvidia.__file__ is not None:
        nvidia_roots = (Path(nvidia.__file__).parent,)
    else:
        nvidia_roots = tuple(Path(path) for path in nvidia.__path__)

    layouts = [f"cu{cuda_major_version}"]
    if cuda_major_version == 12:
        layouts.append("cuda_runtime")

    for layout in layouts:
        for nvidia_root in nvidia_roots:
            cuda_root = nvidia_root / layout
            if (cuda_root / "cuda_runtime.h").is_file() or (
                cuda_root / "include" / "cuda_runtime.h"
            ).is_file():
                return str(cuda_root)
    return ""


@functools.lru_cache(maxsize=None)
def _load_cuda_library_from_python(lib_name: str, strict: bool = False):
    """
    Attempts to load shared object file installed via python packages.

    `lib_name` : Name of package as found in the `nvidia` dir in python environment.
    `strict` : If set to `True`, throw an error if lib is not found.
    """

    ext = _get_sys_extension()
    nvidia_dir = os.path.join(sysconfig.get_path("purelib"), "nvidia")

    # PyPI packages provided by nvidia libs exist
    # in 4 possible locations inside `nvidia`.
    # Check by order of priority.
    path_found = False
    if os.path.isdir(os.path.join(nvidia_dir, "cu13", lib_name)):
        so_paths = glob.glob(os.path.join(nvidia_dir, "cu13", lib_name, f"lib/lib*{ext}.*[0-9]"))
        path_found = len(so_paths) > 0

    if not path_found and os.path.isdir(os.path.join(nvidia_dir, "cu13")):
        so_paths = glob.glob(os.path.join(nvidia_dir, "cu13", f"lib/lib{lib_name}*{ext}.*[0-9]"))
        path_found = len(so_paths) > 0

    if not path_found and os.path.isdir(os.path.join(nvidia_dir, lib_name)):
        so_paths = glob.glob(os.path.join(nvidia_dir, lib_name, f"lib/lib*{ext}.*[0-9]"))
        path_found = len(so_paths) > 0

    if not path_found:
        so_paths = glob.glob(os.path.join(nvidia_dir, f"cuda_{lib_name}", f"lib/lib*{ext}.*[0-9]"))
        path_found = len(so_paths) > 0

    ctypes_handles = []

    if path_found:
        for so_path in so_paths:
            ctypes_handles.append(ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL))

    if strict and not path_found:
        raise RuntimeError(f"{lib_name} shared object not found.")

    return path_found, ctypes_handles


def _try_load_library_from_paths(file_name: str, paths: Iterable[str]) -> Optional[ctypes.CDLL]:
    """Try loading a library from a sequence of filesystem paths."""
    for path in paths:
        libs = glob.glob(f"{path}/**/{file_name}*", recursive=True)
        libs = [lib for lib in libs if "stub" not in lib]
        libs.sort(reverse=True, key=os.path.basename)
        if libs:
            return ctypes.CDLL(libs[0], mode=ctypes.RTLD_GLOBAL)
    return None


@functools.lru_cache(maxsize=None)
def _try_load_cuda_library_from_envvars(lib_name: str) -> Optional[ctypes.CDLL]:
    """Try loading a CUDA library from paths configured by environment variables."""
    paths = [
        os.environ.get(f"{lib_name.upper()}_HOME"),
        os.environ.get(f"{lib_name.upper()}_PATH"),
        os.environ.get("CUDA_HOME"),
        os.environ.get("CUDA_PATH"),
    ]
    paths = [path for path in paths if path is not None]
    return _try_load_library_from_paths(
        f"lib{lib_name}{_get_sys_extension()}",
        paths,
    )


@functools.lru_cache(maxsize=None)
def _try_load_cuda_library_from_default_path(lib_name: str) -> Optional[ctypes.CDLL]:
    """Try loading a CUDA library from the default toolkit installation path."""
    return _try_load_library_from_paths(
        f"lib{lib_name}{_get_sys_extension()}",
        ["/usr/local/cuda"],
    )


def _try_load_library_from_dynamic_linker(file_name: str) -> Optional[ctypes.CDLL]:
    """Try loading a library from paths known to the dynamic linker."""
    try:
        return ctypes.CDLL(file_name, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        return None


@functools.lru_cache(maxsize=None)
def _load_cuda_library(lib_name: str):
    """
    Load given shared library.
    Prioritize explicit system paths, then Python packages, then system defaults.
    """

    file_name = f"lib{lib_name}{_get_sys_extension()}"

    # Attempt to locate library in explicitly configured system paths.
    handle = _try_load_cuda_library_from_envvars(lib_name)
    if handle is not None:
        return True, handle

    # Attempt to locate library in Python dist-packages.
    found, handle = _load_cuda_library_from_python(lib_name)
    if found:
        return False, handle

    # Fall back to the default system installation and dynamic linker paths.
    handle = _try_load_cuda_library_from_default_path(lib_name)
    if handle is not None:
        return True, handle

    handle = _try_load_library_from_dynamic_linker(file_name)
    if handle is not None:
        return True, handle

    raise RuntimeError(f"{lib_name} shared object not found.")


@functools.lru_cache(maxsize=None)
def _load_tvm_ffi_library() -> bool:
    """
    Attempt to load the tvm-ffi shared library (libtvm_ffi.so) for the optional CuTeDSL backend.
    Returns True if the library is successfully loaded.
    Otherwise, return False. In this case C++ will fail to load libtvmffi.so via dlopen,
    and skip dispatching to CuTeDSL kernels, falling back to the default TE CUDA C++ kernels.
    """
    try:
        import tvm_ffi.libinfo as li

        # No binding flag given, so dlopen defaults to RTLD_LAZY, and function symbols will not be resolved immediately here.
        # RTLD_GLOBAL adds this lib's symbols to the global scope and TVMFFICentral in C++ will reuse this loaded library and bind to these symbols.
        ctypes.CDLL(li.find_libtvm_ffi(), mode=ctypes.RTLD_GLOBAL)
        return True
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(
            "Failed to load tvm-ffi dynamic library for CuTeDSL backend: %s. Will fall back to"
            " default TE CUDA C++ kernels",
            e,
        )
        return False


_EP_GEMM_BACKENDS_REGISTERED = False


def ep_gemm_backends_registered() -> bool:
    """Whether the EP grouped GEMM CuTeDSL backends were registered at import."""
    return _EP_GEMM_BACKENDS_REGISTERED


@functools.lru_cache(maxsize=None)
def _register_cutedsl_backends() -> bool:
    """
    Attempt to register CuTeDSL backends for on-demand compilation via TVM-FFI.
    Returns True if the general quantization backends registered; the EP grouped GEMM backends are
    tracked separately via ep_gemm_backends_registered(). On False, C++ fails to retrieve CuTeDSL
    kernels via TVM-FFI and falls back to the default TE CUDA C++ kernels.
    """
    try:
        from transformer_engine.common import CuTeDSL

        core_registered, ep_registered = CuTeDSL.register_cutedsl_backends()
        global _EP_GEMM_BACKENDS_REGISTERED  # pylint: disable=global-statement
        _EP_GEMM_BACKENDS_REGISTERED = ep_registered
        return core_registered
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(
            "Failed to register CuTeDSL backends: %s. Will fall back to default TE CUDA C++"
            " kernels",
            e,
        )
        return False


@functools.lru_cache(maxsize=None)
def _load_core_library():
    """Load shared library with Transformer Engine C extensions"""
    return ctypes.CDLL(_get_shared_object_file("core"), mode=ctypes.RTLD_GLOBAL | os.RTLD_LAZY)


@functools.lru_cache(maxsize=None)
def _cudnn_frontend_at_least(minimum: str) -> bool:
    """Whether nvidia-cudnn-frontend is installed at version ``minimum`` or newer."""
    from packaging.version import Version  # pylint: disable=import-outside-toplevel

    try:
        return Version(version("nvidia-cudnn-frontend")) >= Version(minimum)
    except PackageNotFoundError:
        return False


if "NVTE_PROJECT_BUILDING" not in os.environ or bool(int(os.getenv("NVTE_RELEASE_BUILD", "0"))):
    sanity_checks_for_pypi_installation()

    # `_load_cuda_library` is used for packages that must be loaded
    # during runtime. Both system and pypi packages are searched
    # and an error is thrown if not found.
    _, _CUDNN_LIB_CTYPES = _load_cuda_library("cudnn")
    system_nvrtc, _NVRTC_LIB_CTYPES = _load_cuda_library("nvrtc")
    system_curand, _CURAND_LIB_CTYPES = _load_cuda_library("curand")

    # This additional step is necessary to be able to install TE wheels
    # and import TE (without any guards) in an environment where the cuda
    # toolkit might be absent without being guarded
    load_libs_for_no_ctk = not system_nvrtc and not system_curand
    if load_libs_for_no_ctk:
        _CUBLAS_LIB_CTYPES = _load_cuda_library_from_python("cublas", strict=True)
        _CUDART_LIB_CTYPES = _load_cuda_library_from_python("cudart", strict=True)

    # Prepare CuTeDSL backend for on-demand compilation via TVM-FFI unless the user disables it.
    if os.environ.get("NVTE_ENABLE_CUTEDSL_BACKEND", "1") != "0":
        _load_tvm_ffi_library()
        _register_cutedsl_backends()

    _TE_LIB_CTYPES = _load_core_library()

    # Needed to find the correct headers for NVRTC kernels.
    _cuda_major_version = _cuda_runtime_major(_TE_LIB_CTYPES)
    if not os.getenv("NVTE_CUDA_INCLUDE_DIR") and _cuda_major_version is not None:
        cuda_include_dir = _nvidia_cudart_include_dir(_cuda_major_version)
        if cuda_include_dir:
            os.environ["NVTE_CUDA_INCLUDE_DIR"] = cuda_include_dir
