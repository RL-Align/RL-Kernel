#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run a repository CI suite from any working directory."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "layout": [
        sys.executable,
        "-m",
        "pytest",
        "tests/build",
        "tests/runtime/test_layout_compatibility.py",
    ],
    "miles-unit": [
        sys.executable,
        "-m",
        "pytest",
        "tests/integrations/orchestrators/miles",
        "tests/integrations/common/test_framework_operator_integrations.py",
        "tests/integrations/common/test_linear_logp_provider_public.py",
        "tests/integrations/common/test_selected_logp_provider_public.py",
        "tests/integrations/common/test_execution_readback_persistence.py",
        "tests/integrations/orchestrators/vime/test_vime_linear_logp_provider.py",
        "tests/integrations/orchestrators/vime/test_vime_logprob_provider.py",
        "tests/integrations/orchestrators/vime/test_vime_tp4_example.py",
    ],
    "sglang-unit": [
        sys.executable,
        "-m",
        "pytest",
        "tests/integrations/engines/rollout/sglang",
        "tests/validation/models/test_qwen3_5_moe_fixture.py",
    ],
    "miles-contract": [
        sys.executable,
        "-m",
        "pytest",
        "tests/integrations/orchestrators/miles/contract_miles.py",
    ],
    "ws1": ["bash", "ci/scripts/run_ws1_gtest.sh"],
    "ws1-chain": ["bash", "ci/scripts/run_ws1_chain_gate.sh"],
    "ws1-ascend": ["bash", "ci/scripts/run_ws1_ascend_ci.sh"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=sorted(SUITES))
    args, extra = parser.parse_known_args()
    return subprocess.call([*SUITES[args.suite], *extra], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
