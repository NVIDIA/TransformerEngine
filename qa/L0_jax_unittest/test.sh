# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas

set -x

function error_exit() {
    echo "Error: $1"
    exit 1
}

function test_fail() {
    RET=1
    FAILED_CASES="$FAILED_CASES $1"
    echo "Error: sub-test failed: $1"
}

RET=0
FAILED_CASES=""

export NVTE_JAX_TEST_TIMING=1

# If CuTeDSL backend is not enabled, this will be ignored
export NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN=ERROR

pip3 install "nltk>=3.8.2,!=3.10.1" || error_exit "Failed to install nltk"
pip3 install pytest==8.4.2 pytest-timeout==2.4.0 pytest-xdist==3.8.0 || error_exit "Failed to install pytest dependencies"

: ${TE_PATH:=/opt/transformerengine}
: ${XML_LOG_DIR:=/logs}
mkdir -p "$XML_LOG_DIR"

# $SPLIT_ACROSS_GPUS runs a file's tests on all GPUs, one pytest-xdist worker per GPU. When you add
# a test command, use it if the tests don't share files on disk, don't depend on test order and need
# only one GPU. Otherwise leave it out: each worker sees only one GPU, so multi-GPU tests are
# silently skipped.
SPLIT_ACROSS_GPUS=""
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
else
    NUM_GPUS=$(nvidia-smi -L | wc -l)
fi
if [ "$NUM_GPUS" -gt 1 ]; then
    export PYTHONPATH=$TE_PATH/qa/pytest_plugins${PYTHONPATH:+:$PYTHONPATH}
    SPLIT_ACROSS_GPUS="-n $NUM_GPUS -p gpu_per_xdist_worker"
fi

# TODO: This picks up every new file under tests/jax, and each worker sees only one GPU. If your test
# needs multiple GPUs, --ignore its file here and run it in a separate command without
# $SPLIT_ACROSS_GPUS, otherwise it will be silently skipped.
python3 -m pytest $SPLIT_ACROSS_GPUS -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_jax_not_distributed.xml $TE_PATH/tests/jax --ignore=$TE_PATH/tests/jax/test_multi_process_ep.py --ignore=$TE_PATH/tests/jax/test_mhc.py --ignore=$TE_PATH/tests/jax/moe/test_moe_fsdp_layout.py --ignore=$TE_PATH/tests/jax/test_dense_mesh_resource.py -k 'not distributed and not different_gpus' || test_fail "tests/jax/*not_distributed_*"
# These need multiple GPUs in one process, so they can't be split across GPUs.
python3 -m pytest -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_jax_different_gpus.xml $TE_PATH/tests/jax/test_fused_attn.py $TE_PATH/tests/jax/test_fused_attn_score_mod.py -k 'different_gpus' || test_fail "tests/jax/*different_gpus*"
python3 -m pytest -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_jax_moe_fsdp_layout.xml $TE_PATH/tests/jax/moe/test_moe_fsdp_layout.py -k 'not distributed' || test_fail "tests/jax/moe/test_moe_fsdp_layout.py"
python3 -m pytest -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_jax_dense_mesh_resource.xml $TE_PATH/tests/jax/test_dense_mesh_resource.py || test_fail "tests/jax/test_dense_mesh_resource.py"

# Keep mHC's full numerical matrix, with autotuning isolated to two integration cases.
NVTE_DISABLE_TRITON_AUTOTUNING=1 python3 -m pytest $SPLIT_ACROSS_GPUS -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_jax_mhc.xml $TE_PATH/tests/jax/test_mhc.py -k 'not test_autotuning' || test_fail "test_mhc.py"
NVTE_DISABLE_TRITON_AUTOTUNING=0 python3 -m pytest $SPLIT_ACROSS_GPUS -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_jax_mhc_autotuning.xml $TE_PATH/tests/jax/test_mhc.py -k test_autotuning || test_fail "test_mhc.py autotuning"

# GPU-free EP unit tests (comm-path gating precedence, multi-device guard, comm-path-switch
# guard); test_multi_process_ep.py is --ignore'd above because the rest of that file needs
# jax.distributed.initialize (see multi_process_launch_ep.sh), but these three classes don't.
python3 -m pytest -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_jax_ep_unit.xml $TE_PATH/tests/jax/test_multi_process_ep.py -k 'TestEpCommSelection or TestEpBootstrapMultiDeviceGuard or TestEpCommPathSwitchGuard' || test_fail "tests/jax/test_multi_process_ep.py (GPU-free EP unit tests)"

NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 python3 -m pytest $SPLIT_ACROSS_GPUS -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_jax_fused_attn_with_determinism.xml $TE_PATH/tests/jax/test_fused_attn.py -k "TestFusedAttnWithDeterminism" || test_fail "tests/jax/test_fused_attn.py"

pip3 install -r $TE_PATH/examples/jax/mnist/requirements.txt || error_exit "Failed to install mnist requirements"
python3 -m pytest -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_mnist.xml $TE_PATH/examples/jax/mnist || test_fail "mnist"

pip3 install -r $TE_PATH/examples/jax/encoder/requirements.txt || error_exit "Failed to install encoder requirements"
# Make encoder tests to have run-to-run deterministic to have the stable CI results
export XLA_FLAGS="${XLA_FLAGS} --xla_gpu_deterministic_ops"
python3 -m pytest -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_test_single_gpu_encoder.xml $TE_PATH/examples/jax/encoder/test_single_gpu_encoder.py || test_fail "test_single_gpu_encoder.py"
# Test without custom calls
NVTE_JAX_CUSTOM_CALLS="false" python3 -m pytest -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_test_single_gpu_encoder_without_custom_call.xml $TE_PATH/examples/jax/encoder/test_single_gpu_encoder.py || test_fail "test_single_gpu_encoder.py without custom calls"

# Exercise the docs/examples/jax tutorials. The multi-GPU tests are
# skipped at runtime when fewer than 4 devices are visible, so this is safe on
# single-GPU runners.
CUDA_VISIBLE_DEVICES=0 python3 -m pytest -c $TE_PATH/tests/jax/pytest.ini -v --junitxml=$XML_LOG_DIR/pytest_docs_examples_jax.xml $TE_PATH/docs/examples/jax/ || test_fail "docs/examples/jax"

if [ $RET -ne 0 ]; then
    echo "Error: some sub-tests failed: $FAILED_CASES"
    exit 1
fi
echo "All tests passed"
exit 0
