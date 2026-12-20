# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strategy identifiers shared by the ordered PyTorch and Triton reductions."""

from enum import Enum


class ReductionOrdering(str, Enum):
    """Select which operands a reduction combines at each step.

    Pass the same member as ``reduction_ordering`` to both backends when comparing
    them. In a fused Triton kernel the member is a compile-time constant.
    Passing ``None`` requests the shared default.

    Iterate over ``ReductionOrdering`` to discover the registered strategies.
    Add a member together with its PyTorch and Triton implementations so
    the shared tests and benchmarks collect it.
    """

    COLUMN_FOLD_256 = "COLUMN_FOLD_256"
    LEFT_FOLD = "LEFT_FOLD"
    INNER_TREE = "INNER_TREE"


# Both backends use the same tree for an omitted ordering and an explicit None.
DEFAULT_ORDERING = ReductionOrdering.INNER_TREE
