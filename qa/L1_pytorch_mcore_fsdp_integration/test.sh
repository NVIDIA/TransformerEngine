# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

set -e

# This test uses the MXFP8 recipe (--fp8-recipe mxfp8), which is only supported
# on Blackwell (compute capability 10.0) and newer.
DEVICE_ARCH_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
DEVICE_ARCH=$(echo "${DEVICE_ARCH_RAW}" | sed 's/[^0-9]//g')
if [[ -z "${DEVICE_ARCH}" || ${DEVICE_ARCH} -lt 100 ]]; then
    echo "Skipping L1_pytorch_mcore_fsdp_integration: MXFP8 requires compute capability 10.0+ (Blackwell), detected compute_cap=${DEVICE_ARCH_RAW:-unknown}."
    exit 0
fi

# Megatron-LM / Megatron-FSDP commit on core_r0.21.0, the Megatron Core release
# branch for DLFW 26.12. It supports wgrad accumulate fusion and Megatron-FSDP NCCL UBR,
# includes the decoupled_grad <> DistOpt fix, and its argument parser works on Python 3.14.
MCORE_REF=${1:-1d49b6149497e721ef5be9d7c09920ee09bf9af4}

# Paths
: ${TE_PATH:=/opt/transformerengine}
: ${MCORE_PATH:=${TE_PATH}/qa/L1_pytorch_mcore_fsdp_integration/Megatron-LM}

# Download Megatron-LM if needed
if [ ! -d "${MCORE_PATH}" ]; then
    pushd $(dirname ${MCORE_PATH})
    git clone https://github.com/NVIDIA/Megatron-LM.git Megatron-LM
    pushd Megatron-LM && git checkout "${MCORE_REF}" && popd
    popd
fi

# Create mock vocab
VOCAB_FILE=${TE_PATH}/qa/L1_pytorch_mcore_fsdp_integration/vocab.json
printf "" > ${VOCAB_FILE}
printf "{" >> ${VOCAB_FILE}
printf "\"<|endoftext|>\": 0" >> ${VOCAB_FILE}
seq 1 4095 | awk '{ printf(", \"%d\": %d", $1, $1) }' >> ${VOCAB_FILE}
printf "}" >> ${VOCAB_FILE}

# Setting CUDA_DEVICE_MAX_CONNECTIONS limits
# Megatron-FSDP stream parallelism.
unset CUDA_DEVICE_MAX_CONNECTIONS
export NVTE_TORCH_COMPILE=0
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
export NVTE_FLASH_ATTN=1
export NVTE_FWD_LAYERNORM_SM_MARGIN=0
export NVTE_BWD_LAYERNORM_SM_MARGIN=0
export NVTE_BIAS_GELU_NVFUSION=0
export NVTE_BIAS_DROPOUT_FUSION=0

# V1 offloading has bugs that are exposed by Megatron-FSDP.
# This test will focus on validating the new offloading code.
# Un-set the Megatron-LM default of V1.
export NVTE_CPU_OFFLOAD_V1=0

# Megatron-LM command to run Megatron-FSDP.
python3 \
-m torch.distributed.launch \
--use_env \
--nnodes=1 \
--nproc_per_node=$(nvidia-smi -L | wc -l) \
${MCORE_PATH}/pretrain_gpt.py \
--tensor-model-parallel-size 1 \
--pipeline-model-parallel-size 1 \
--num-layers 2 \
--hidden-size 128 \
--num-attention-heads 8 \
--swiglu \
--seq-length 128 \
--max-position-embeddings 128 \
--micro-batch-size 1 \
--global-batch-size 8 \
--train-iters 10 \
--eval-iters 10 \
--eval-interval 100 \
--lr 1e-4 \
--mock-data \
--vocab-file ${VOCAB_FILE} \
--merge-file ${TE_PATH}/qa/L1_pytorch_mcore_fsdp_integration/merges.txt \
--transformer-impl transformer_engine \
--use-megatron-fsdp \
--data-parallel-sharding-strategy optim_grads_params \
--use-distributed-optimizer \
--use-precision-aware-optimizer \
--num-distributed-optimizer-instances 2 \
--outer-dp-sharding-strategy optim \
--use-nccl-ub \
--fsdp-double-buffer \
--fsdp-manual-registration \
--fp8-format hybrid \
--fp8-param-gather \
--fp8-recipe mxfp8 \
--cpu-offloading-num-layers 1 \
--overlap-grad-reduce \
--overlap-param-gather \
--ckpt-format fsdp_dtensor \
--init-model-with-meta-device \
--bf16 \
--grad-reduce-in-bf16
