#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Thin CLI wrapper for GLM-5.4 projection GEMM qualification (RFC #1388 row 13).

The reusable validation harness lives in
``rl_engine.validation.operators.glm54_projection_qualification``; this module
only parses CLI arguments, invokes :func:`run_qualification`, and returns the
exit status.  Public harness symbols are re-exported, and unknown attributes
are forwarded lazily, for backward-compatible imports.

Example:
    RL_KERNEL_DET_GEMM_BACKEND=sm90 python \
      tools/validation/operators/check_glm54_projection_gemm.py \
      --device cuda --candidate both \
      --output reports/experiments/glm54-projection-gemm/h20_qualification.json
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections.abc import Sequence
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl_engine.validation.operators import glm54_projection as glm  # noqa: E402
from rl_engine.validation.operators import (  # noqa: E402
    glm54_projection_qualification as _qualification,
)
from rl_engine.validation.operators.glm54_projection_qualification import (  # noqa: E402
    GOLD_CHUNK_ROWS,
    REASON_NON_TREE_SPLIT,
    SCHEMA_VERSION,
    AccuracyCase,
    DeviceProbe,
    Glm54Runtime,
    InvarianceCase,
    QualificationPlan,
    TilingCase,
    build_accuracy_cases,
    build_invariance_cases,
    build_qualification_plan,
    build_tiling_cases,
    collect_device_probe,
    collect_environment,
    collect_extension_info,
    collect_triton_info,
    glm_special_values,
    run_negative_controls,
    run_path_assertions,
    run_qualification,
    static_not_applicable,
    validate_preflight,
)

__all__ = [
    "GOLD_CHUNK_ROWS",
    "REASON_NON_TREE_SPLIT",
    "SCHEMA_VERSION",
    "AccuracyCase",
    "DeviceProbe",
    "Glm54Runtime",
    "InvarianceCase",
    "QualificationPlan",
    "TilingCase",
    "build_accuracy_cases",
    "build_invariance_cases",
    "build_qualification_plan",
    "build_tiling_cases",
    "collect_device_probe",
    "collect_environment",
    "collect_extension_info",
    "collect_triton_info",
    "glm",
    "glm_special_values",
    "main",
    "parse_args",
    "run_negative_controls",
    "run_path_assertions",
    "run_qualification",
    "static_not_applicable",
    "validate_preflight",
]


def __getattr__(name: str) -> Any:
    """Forward legacy attribute imports to the library module."""

    return getattr(_qualification, name)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Qualify GLM-5.4 projection GEMMs (RFC #1388 work item 13) on CUDA SM90.")
    )
    parser.add_argument("--device", default="cuda", help="CUDA device (no CPU fallback).")
    parser.add_argument(
        "--candidate",
        choices=("cuda", "triton", "both"),
        default="both",
        help="Candidate profile(s) to qualify.",
    )
    parser.add_argument("--output", default=None, help="Optional JSON evidence output path.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Local debugging subset only; never valid as PR evidence.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _, exit_code = run_qualification(args)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
