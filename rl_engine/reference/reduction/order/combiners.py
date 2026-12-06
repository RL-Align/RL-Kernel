# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Built-in binary functions for ordered PyTorch reductions."""

from collections.abc import Callable

from torch import Tensor, add, mul

__all__ = ["add", "mul"]

Combine = Callable[[Tensor, Tensor], Tensor]
