# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Wan / Streaming Wan model-level contracts and objectives."""

from rl_engine.models.wan.tempact_objective import (
    OBJECTIVE_ID,
    TempActLossResult,
    TempActObjectiveConfig,
    TempActObjectiveError,
    compute_tempact_advantages,
    compute_tempact_advantages_fp64,
    compute_tempact_loss,
    compute_tempact_loss_fp64,
    compute_transition_log_prob,
)

__all__ = [
    "OBJECTIVE_ID",
    "TempActLossResult",
    "TempActObjectiveConfig",
    "TempActObjectiveError",
    "compute_tempact_advantages",
    "compute_tempact_advantages_fp64",
    "compute_tempact_loss",
    "compute_tempact_loss_fp64",
    "compute_transition_log_prob",
]
