# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strategy identifiers shared by the ordered PyTorch and Triton reductions."""

from enum import Enum


class ReductionOrdering(str, Enum):
    """Select which operands a reduction combines at each step.

    Pass a member's string ``.value`` as ``reduction_ordering`` to both backends
    when comparing them. In a fused Triton kernel this value is a ``tl.constexpr``.
    Passing ``None`` requests the shared default once one is selected.

    Iterate over ``ReductionOrdering`` to discover the registered strategies.
    Add a member with its PyTorch and Triton implementations so the shared
    tests and benchmarks collect it. ``LEFT_FOLD`` visits the axis in input order.
    """

    LEFT_FOLD = "LEFT_FOLD"
