# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent expectations for the sequential fold's first operand and rounding."""

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering
from rl_engine.reference.reduction import ordered

pytestmark = pytest.mark.unit
ORDER = ReductionOrdering.LEFT_FOLD


def test_input_controls_rounding_precision():
    """At 256, each individual addition of one rounds back to 256 in BF16."""
    row = torch.tensor([256, 1, 1, 0], dtype=torch.bfloat16)
    assert ordered.sum(row, reduction_ordering=ORDER).item() == 256
    assert ordered.sum(row.float(), reduction_ordering=ORDER).item() == 258


def test_custom_combiner_on_a_strided_axis():
    """Read a strided PyTorch view in logical order and use each term as the right operand."""

    def double_then_add(acc, term):
        return 2 * acc + term

    values = torch.tensor([[10, 20], [2, 3], [1, 4], [0, 2]], dtype=torch.float32).T
    actual = ordered.reduce(values, -1, double_then_add, ORDER)
    torch.testing.assert_close(actual, values.new_tensor([90, 182]), rtol=0, atol=0)

    flattened = ordered.reduce(values, None, double_then_add, ORDER)
    # Reading the underlying storage in order would give 2698.
    assert flattened.item() == 1622
