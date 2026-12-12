# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Isolated engine scorer adapters for the fixed-input ablation harness."""

from rl_engine.validation.ablation.engines.megatron_scorer import MegatronTrainingScorer
from rl_engine.validation.ablation.engines.subprocess_scorer import (
    RUN_TOKEN_ENV,
    WORKER_BATCH_FILENAME,
    WORKER_OUTPUT_FILENAME,
    WORKER_REQUEST_FILENAME,
    SubprocessEngineScorer,
    normalize_worker_runtime_env,
)
from rl_engine.validation.ablation.engines.vllm_scorer import VllmRolloutScorer
from rl_engine.validation.ablation.engines.worker_io import (
    SequenceSlice,
    WorkerInputs,
    load_worker_inputs,
    observe_worker_environment,
    persist_integration_readback,
    validate_worker_batch_contract,
)

__all__ = [
    "MegatronTrainingScorer",
    "RUN_TOKEN_ENV",
    "SequenceSlice",
    "SubprocessEngineScorer",
    "VllmRolloutScorer",
    "WORKER_BATCH_FILENAME",
    "WORKER_OUTPUT_FILENAME",
    "WORKER_REQUEST_FILENAME",
    "WorkerInputs",
    "load_worker_inputs",
    "normalize_worker_runtime_env",
    "observe_worker_environment",
    "persist_integration_readback",
    "validate_worker_batch_contract",
]
