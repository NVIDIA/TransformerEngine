# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

set -e

: "${TE_PATH:=/opt/transformerengine}"

pip3 install cpplint==1.6.0 pylint==4.1.3
if [ -z "${PYTHON_ONLY}" ]
then
  cd $TE_PATH
  echo "Checking common API headers"
  python3 -m cpplint --root transformer_engine/common/include --recursive transformer_engine/common/include
  echo "Checking C++ files"
  python3 -m cpplint --recursive --exclude=transformer_engine/common/include --exclude=transformer_engine/build_tools/build transformer_engine/common
  python3 -m cpplint --recursive transformer_engine/jax
  echo "Checking JAX XLA FFI handler definitions"
  if grep -rn --exclude="ffi.h" "XLA_FFI_DEFINE_HANDLER_SYMBOL" transformer_engine/jax/csrc; then
    echo "ERROR: Use NVTE_JAX_DEFINE_FFI_HANDLER instead of XLA_FFI_DEFINE_HANDLER_SYMBOL." >&2
    exit 1
  fi
fi
if [ -z "${CPP_ONLY}" ]
then
  cd $TE_PATH
  echo "Checking Python files"
  python3 -m pylint --recursive=y transformer_engine/common transformer_engine/jax
fi
