# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview model components."""

from rl_engine.models.magi2.flow_unipc import (
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_NUM_TRAIN_TIMESTEPS,
    DEFAULT_SHIFT,
    DEFAULT_SOLVER_ORDER,
    DEFAULT_SOLVER_TYPE,
    FlowUniPCConfig,
    FlowUniPCSchedule,
    FlowUniPCState,
    FlowUniPCStateMachine,
    FlowUniPCStepResult,
    build_flow_unipc_schedule,
)

__all__ = [
    "DEFAULT_NUM_INFERENCE_STEPS",
    "DEFAULT_NUM_TRAIN_TIMESTEPS",
    "DEFAULT_SHIFT",
    "DEFAULT_SOLVER_ORDER",
    "DEFAULT_SOLVER_TYPE",
    "FlowUniPCConfig",
    "FlowUniPCSchedule",
    "FlowUniPCState",
    "FlowUniPCStateMachine",
    "FlowUniPCStepResult",
    "build_flow_unipc_schedule",
]
