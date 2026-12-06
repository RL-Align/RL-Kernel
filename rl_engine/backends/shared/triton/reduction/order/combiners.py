# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Built-in binary functions for ordered Triton reductions."""

import triton
import triton.language as tl  # noqa: F401 - Triton's interpreter looks up tl in this module.


@triton.jit
def add(left, right):
    """Built-in addition, matching torch.add in the reference."""
    return left + right


@triton.jit
def mul(left, right):
    """Built-in multiplication, matching torch.mul in the reference."""
    return left * right
