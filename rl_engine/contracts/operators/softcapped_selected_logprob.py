# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared input and arithmetic configuration for softcapped selected logprob.

This module describes and validates configuration: no validation of input
tensors, reference computation, Triton imports or dispatch policy. The native
PyTorch reference shares the input contract but keeps its independent log_softmax reduction.
The fixed-order PyTorch reference and Triton use the same reduction config.
"""

from dataclasses import dataclass

import torch

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
"""Logits and upstream storage dtypes; arithmetic and forward output are FP32."""

TRITON_SUPPORTED_DEVICES = ("cuda", "hip", "xpu", "musa")
"""Device types accepted by the Triton implementation; ROCm also uses 'cuda'.

This does not restrict the PyTorch references, which can also run on CPU.
Acceptance does not imply that each backend has passed numerical or performance
qualification; those checks must run on the corresponding hardware.
"""


@dataclass(frozen=True)
class SoftcappedLogprobReductionConfig:
    """Arithmetic shared by all schedules and the fixed-order reference.

    All schedules use the shared ordered sum within each tile and add tile
    totals in vocabulary order. Changing the width changes the FP32 pairings.
    """

    tile_size: int = 1024

    def __post_init__(self) -> None:
        """Require a positive power-of-two tile for the shared reduction."""
        if self.tile_size <= 0 or self.tile_size & (self.tile_size - 1):
            raise ValueError("tile_size must be a positive power of two")


REDUCTION_CONFIG = SoftcappedLogprobReductionConfig()
"""Vocabulary tile width shared by the reference and both forward schedules.

Tile totals are accumulated in ascending vocabulary order, starting from FP32
positive zero. Construction checks the configured width. Kernels and the
PyTorch fixed-order helper also check the actual supplied vector width.
"""
