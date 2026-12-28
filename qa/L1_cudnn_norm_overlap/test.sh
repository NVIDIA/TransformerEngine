# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

# Run on two otherwise idle, peer-accessible 148-SM B200 GPUs. The installed TE
# must be built with FE >=1.36 and cuDNN >=9.31 headers and runtime.
set -euo pipefail
: "${TE_PATH:=/opt/transformerengine}"
: "${XML_LOG_DIR:=/logs}"
mkdir -p "$XML_LOG_DIR"
python3 -c 'import torch; assert torch.cuda.device_count() >= 2, "Two B200 GPUs are required"'
export NVTE_TEST_CUDNN_NORM_OVERLAP=1
export NVTE_TEST_CUDNN_NORM_LOG_DIR="$XML_LOG_DIR/cudnn_norm_overlap"
export CUDA_MODULE_LOADING=EAGER
# Keep these tests serial: concurrent workers would invalidate SM availability.
python3 -m pytest -v -s --tb=short \
    --junitxml="$XML_LOG_DIR/pytest_cudnn_norm_overlap.xml" \
    "$TE_PATH/tests/pytorch/mxfp8/test_cudnn_norm_overlap.py"
