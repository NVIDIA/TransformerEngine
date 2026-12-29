# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

set -euo pipefail

: "${TE_PATH:=/opt/transformerengine}"
: "${XML_LOG_DIR:=/logs}"
mkdir -p "$XML_LOG_DIR"

export NVTE_FLASH_ATTN_V2=1
export NVTE_FLASH_ATTN_V3=0
export NVTE_FLASH_ATTN_V4=0

python3 -m pip install pytest==8.4.2

# Reuse the installed core and build the PyTorch extension in a clean package tree.
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
cp -R "$TE_PATH"/{build_tools,transformer_engine,LICENSE} "$workdir"
cd "$workdir/transformer_engine/pytorch"
NVTE_USE_TORCH_STABLE_API=1 NVTE_WITH_NCCL_EP=0 MAX_JOBS="${MAX_JOBS:-4}" \
    python3 setup.py build_ext --build-lib "$workdir"

cd "$workdir"
# Check that the imported extension actually uses the stable tensor caster.
python3 - <<'PY'
from pathlib import Path
import subprocess

import transformer_engine.pytorch
import transformer_engine_torch as tex

extension = Path(tex.__file__).resolve()
if not extension.is_relative_to(Path.cwd()):
    raise RuntimeError(f"Expected the freshly built extension, found {extension}")
symbols = subprocess.check_output(["nm", "-D", "--undefined-only", extension], text=True)
if "torch_is_tensor_pyobject" not in symbols.split():
    raise RuntimeError(f"{extension} does not use the stable tensor caster")
PY

python3 -m pytest --tb=auto --junitxml="$XML_LOG_DIR/pytest_torch_stable_api.xml" \
    "$TE_PATH/tests/pytorch/test_recipe.py"
