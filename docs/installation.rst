..
    Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

    See LICENSE for license information.

Installation
============

Prerequisites
-------------
.. |driver link| replace:: NVIDIA Driver
.. _driver link: https://www.nvidia.com/drivers

1. Linux x86_64
2. `CUDA 12.1+ (12.8+ for Blackwell support) <https://developer.nvidia.com/cuda-downloads>`__
3. |driver link|_ supporting CUDA 12.1 or later.
4. `cuDNN 9.18.1 <https://developer.nvidia.com/cudnn>`__ or later.
5. `cuDNN Frontend 1.35.0 <https://pypi.org/project/nvidia-cudnn-frontend/>`__ or later.
6. `apache-tvm-ffi 0.1.12 <https://pypi.org/project/apache-tvm-ffi/>`__ or later.

``libtransformer_engine.so`` uses the CPython 3.10+ Stable ABI to compile CuTeDSL kernels from C++ at
runtime, so a standalone C++ executable that links it must also link ``libpython``. See
``tests/cpp/CMakeLists.txt`` for an example.

PyTorch and JAX cuDNN attention require ``nvidia-cudnn-frontend`` version
1.35.0 or later. JAX builds pin the runtime dependency to the frontend version
used for the build headers. The JAX extension and frontend Python package must
use matching versions; rebuild the extension after upgrading that package.

If the CUDA Toolkit headers are not available at runtime in a standard
installation path, e.g. within `CUDA_HOME`, set
:envvar:`NVTE_CUDA_INCLUDE_DIR` in the environment.

Transformer Engine in NGC Containers
------------------------------------

Transformer Engine library is preinstalled in the PyTorch container in versions 22.09 and later
on `NVIDIA GPU Cloud <https://ngc.nvidia.com>`_.


pip - from PyPI
---------------

Transformer Engine can be directly installed from `our PyPI <https://pypi.org/project/transformer-engine/>`_, e.g.

.. code-block:: bash

    pip3 install --no-build-isolation transformer_engine[pytorch]

To obtain the necessary Python bindings for Transformer Engine, the frameworks needed must be explicitly specified as extra dependencies in a comma-separated list (e.g. [jax,pytorch]). Transformer Engine ships wheels for the core library. Source distributions are shipped for the JAX and PyTorch extensions.

The core package from Transformer Engine (without any framework extensions) can be installed via:

.. code-block:: bash

    pip3 install transformer_engine[core]

By default, this will install the core library compiled for CUDA 12. The cuda major version can be specified by modified the extra dependency to `core_cu12` or `core_cu13`.

pip - from GitHub
-----------------

Additional Prerequisites
^^^^^^^^^^^^^^^^^^^^^^^^

1. [For PyTorch support] `PyTorch <https://pytorch.org/>`__ with GPU support, version >= 2.8.
2. [For JAX support] `JAX <https://github.com/google/jax/>`__ with GPU support, version >= 0.5.3.
3. Python development headers (``Python.h``), e.g. ``python3-dev`` on Debian/Ubuntu or
   ``python3-devel`` on RHEL-based systems.

Installation (stable release)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Execute the following command to install the latest stable version of Transformer Engine:

.. code-block:: bash

  pip3 install --no-build-isolation git+https://github.com/NVIDIA/TransformerEngine.git@stable

This will automatically detect if any supported deep learning frameworks are installed and build Transformer Engine support for them. To explicitly specify frameworks, set the environment variable `NVTE_FRAMEWORK` to a comma-separated list (e.g. `NVTE_FRAMEWORK=jax,pytorch`).

Installation (development build)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. warning::

   While the development build of Transformer Engine could contain new features not available in
   the official build yet, it is not supported and so its usage is not recommended for general
   use.

Execute the following command to install the latest development build of Transformer Engine:

.. code-block:: bash

  pip3 install --no-build-isolation git+https://github.com/NVIDIA/TransformerEngine.git@main

.. note::

   The development build includes the ``nccl_ep`` extension, which requires
   NCCL 2.31.2 or later headers. Building against an older NCCL (for example
   the 2.30.x shipped in the 26.08 NVIDIA PyTorch container) fails with
   compile errors in ``nccl_ep.cc``. If the system NCCL is older, install a
   newer release and point ``NCCL_HOME`` at it -- Transformer Engine's NCCL
   lookup prefers the system installation over pip packages:

   .. code-block:: bash

      pip3 install "nvidia-nccl-cu13>=2.31.2"
      export NCCL_HOME=$(python -c "import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__file__))")

This will automatically detect if any supported deep learning frameworks are installed and build Transformer Engine support for them. To explicitly specify frameworks, set the environment variable `NVTE_FRAMEWORK` to a comma-separated list (e.g. `NVTE_FRAMEWORK=jax,pytorch`). To only build the framework-agnostic C++ API, set `NVTE_FRAMEWORK=none`.

In order to install a specific PR, execute (after changing NNN to the PR number):

.. code-block:: bash

  pip3 install --no-build-isolation git+https://github.com/NVIDIA/TransformerEngine.git@refs/pull/NNN/merge


Installation (from source)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Execute the following commands to install Transformer Engine from source:

.. code-block:: bash

  # Clone repository, checkout stable branch, clone submodules
  git clone --branch stable --recursive https://github.com/NVIDIA/TransformerEngine.git

  cd TransformerEngine
  export NVTE_FRAMEWORK=pytorch         # Optionally set framework
  pip3 install --no-build-isolation .   # Build and install

If the Git repository has already been cloned, make sure to also clone the submodules:

.. code-block:: bash

  git submodule update --init --recursive

Extra dependencies for testing can be installed by setting the "test" option:

.. code-block:: bash

  pip3 install --no-build-isolation .[test]

To build the C++ extensions with debug symbols, e.g. with the `-g` flag:

.. code-block:: bash

  NVTE_BUILD_DEBUG=1 pip3 install --no-build-isolation .

.. include:: troubleshooting.rst
