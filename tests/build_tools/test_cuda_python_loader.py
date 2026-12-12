# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Regression tests for CUDA wheel discovery in transformer_engine.common."""

import ast
import ctypes
import glob
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


def _load_helper():
    source = Path(__file__).resolve().parents[2] / "transformer_engine/common/__init__.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    loader = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_load_cuda_library_from_python"
    )
    loader.decorator_list = []
    return source, loader


class TestCudaPythonLoader(unittest.TestCase):
    def test_discovers_cuda12_runtime_wheel(self):
        source, loader = _load_helper()
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "nvidia/cuda_runtime/lib/libcudart.so.12"
            library.parent.mkdir(parents=True)
            library.touch()
            load = mock.Mock()
            namespace = {
                "ctypes": mock.Mock(CDLL=load, RTLD_GLOBAL=ctypes.RTLD_GLOBAL),
                "glob": glob,
                "os": os,
                "sysconfig": mock.Mock(get_path=mock.Mock(return_value=directory)),
                "_get_sys_extension": lambda: ".so",
            }
            exec(
                compile(ast.Module(body=[loader], type_ignores=[]), str(source), "exec"), namespace
            )
            found, handles = namespace[loader.name]("cudart", strict=True)
            self.assertTrue(found)
            self.assertEqual(handles, [load.return_value])
            load.assert_called_once_with(str(library), mode=ctypes.RTLD_GLOBAL)

    def test_cuda12_runtime_fallback_preserves_precedence_and_scope(self):
        source, loader = _load_helper()
        with tempfile.TemporaryDirectory() as directory:
            cu13_lib = Path(directory) / "nvidia/cu13/cudart/lib/libcudart.so.13"
            cu12_lib = Path(directory) / "nvidia/cuda_runtime/lib/libcudart.so.12"
            cu13_lib.parent.mkdir(parents=True)
            cu12_lib.parent.mkdir(parents=True)
            cu13_lib.touch()
            cu12_lib.touch()
            load = mock.Mock()
            namespace = {
                "ctypes": mock.Mock(CDLL=load, RTLD_GLOBAL=ctypes.RTLD_GLOBAL),
                "glob": glob,
                "os": os,
                "sysconfig": mock.Mock(get_path=mock.Mock(return_value=directory)),
                "_get_sys_extension": lambda: ".so",
            }
            exec(
                compile(ast.Module(body=[loader], type_ignores=[]), str(source), "exec"), namespace
            )
            found, _ = namespace[loader.name]("cudart", strict=True)
            self.assertTrue(found)
            load.assert_called_once_with(str(cu13_lib), mode=ctypes.RTLD_GLOBAL)
            # Non-cudart lookups must not fall back to nvidia/cuda_runtime.
            other_found, other_handles = namespace[loader.name]("nvrtc", strict=False)
            self.assertFalse(other_found)
            self.assertEqual(other_handles, [])


if __name__ == "__main__":
    unittest.main()
