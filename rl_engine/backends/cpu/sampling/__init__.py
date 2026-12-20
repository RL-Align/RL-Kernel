# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU / PyTorch deterministic sampling backend."""

from rl_engine.backends.cpu.sampling.deterministic_sampling import (
    PyTorchDeterministicSamplingOp,
)

__all__ = ["PyTorchDeterministicSamplingOp"]
