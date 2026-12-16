# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check that migrated sources compile without full-ABI PyTorch headers."""

import shlex
import subprocess
from pathlib import Path

import pytest
import torch
from packaging.version import Version
from torch.utils.cpp_extension import get_cxx_compiler, include_paths


@pytest.mark.skipif(Version(torch.__version__).release < (2, 15), reason="Requires PyTorch 2.15")
@pytest.mark.parametrize("source", ["extensions/recipe.cpp"])
def test_torch_stable_api(source):
    te = Path(__file__).resolve().parents[2] / "transformer_engine"
    csrc = te / "pytorch" / "csrc"
    includes = [te, te / "common" / "include", csrc, *include_paths(device_type="cuda")]
    subprocess.run(
        [
            *shlex.split(get_cxx_compiler()),
            "-std=c++20",
            "-fsyntax-only",
            "-DNVTE_WITH_TORCH_STABLE",
            "-DTORCH_TARGET_VERSION=0x020f000000000000",
            *(f"-I{path}" for path in includes),
            str(csrc / source),
        ],
        check=True,
    )
