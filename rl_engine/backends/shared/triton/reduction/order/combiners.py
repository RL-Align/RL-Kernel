# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Built-in binary functions for ordered Triton reductions."""

import triton
import triton.language as tl  # noqa: F401 - Triton's interpreter looks up tl in this module.


@triton.jit
def add(left, right):
    """Add two operands elementwise. Pass ``ordered.add`` to match ``torch.add``."""
    return left + right


@triton.jit
def mul(left, right):
    """Multiply two operands elementwise. Pass ``ordered.mul`` to match ``torch.mul``."""
    return left * right
