# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ascend NPU sampling backend."""

from rl_engine.backends.ascend.sampling.deterministic_sampling import (
    DeterministicSamplingAscendOp,
)

__all__ = ["DeterministicSamplingAscendOp"]
