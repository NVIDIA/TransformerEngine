# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check that test_c_api.c calls every function in the public C API headers."""

import pathlib
import re
import sys

FUNCTION_NAME = re.compile(r"\b(nvte_\w+)\s*\(")
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)


def function_names(path: pathlib.Path) -> set[str]:
    """Names of nvte_* functions appearing in a file, excluding comments."""
    return set(FUNCTION_NAME.findall(COMMENT.sub("", path.read_text())))


def main() -> int:
    include_dir, test_file = map(pathlib.Path, sys.argv[1:])
    declared = set()
    for header in include_dir.rglob("*.h"):
        declared |= function_names(header)
    called = function_names(test_file)

    missing = sorted(declared - called)
    unknown = sorted(called - declared)
    if missing:
        print(f"Functions not called in {test_file}:\n  " + "\n  ".join(missing))
    if unknown:
        print(f"Functions in {test_file} that are not in the C API:\n  " + "\n  ".join(unknown))
    return 1 if missing or unknown else 0


if __name__ == "__main__":
    sys.exit(main())
