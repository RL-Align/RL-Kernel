# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reusable validation fixtures, acceptance guards, and smoke-only test operators."""

from rl_engine.validation.fixtures.qwen3_6_checkpoint import (
    DEFAULT_MANIFEST_PATH,
    DiagnosticTopologySpec,
    FixtureError,
    reject_if_diagnostic_fixture,
    sha256_file,
)
from rl_engine.validation.fixtures.smoke_ops import (
    SMOKE_ONLY_LOGP_OFFSET_BACKEND_ID,
    SMOKE_ONLY_LOGP_REFERENCE_BACKEND_ID,
    register_smoke_operators,
    smoke_operator_descriptors,
)

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "DiagnosticTopologySpec",
    "FixtureError",
    "SMOKE_ONLY_LOGP_OFFSET_BACKEND_ID",
    "SMOKE_ONLY_LOGP_REFERENCE_BACKEND_ID",
    "register_smoke_operators",
    "reject_if_diagnostic_fixture",
    "sha256_file",
    "smoke_operator_descriptors",
]
