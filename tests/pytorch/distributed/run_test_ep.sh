#!/bin/bash
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# Run the EP pytest parent with the direct launcher's timeout and log defaults.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

NVTE_TEST_EP_DIRECT=1 NVTE_TEST_EP_TIMEOUT_S="${TEST_TIMEOUT_S:-120}" \
    exec python3 -m pytest -v -s -rs "${SCRIPT_DIR}/test_ep.py" "$@"
