# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Built-in binary functions for ordered PyTorch reductions."""

from collections.abc import Callable

import torch
from torch import Tensor, add, mul

__all__ = ["add", "mul"]

Combine = Callable[[Tensor, Tensor], Tensor]
_SIGNED_STORAGE = {torch.uint16: torch.int16, torch.uint32: torch.int32, torch.uint64: torch.int64}


def _prepare_operands(rows: Tensor, combine_fn: Combine) -> tuple[Tensor, Combine]:
    """Match Triton integer arithmetic before the strategy starts combining pairs."""
    if rows.dtype == torch.bool and combine_fn is add:
        # Triton adds booleans in one bit.
        return rows, torch.logical_xor
    if rows.dtype in _SIGNED_STORAGE and (combine_fn is add or combine_fn is mul):
        # Same-width signed arithmetic preserves the low bits for missing unsigned kernels.
        return rows.view(_SIGNED_STORAGE[rows.dtype]), combine_fn
    return rows, combine_fn
