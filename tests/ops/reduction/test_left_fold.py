# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent expectations for the sequential fold's first operand and rounding."""

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering
from rl_engine.reference.reduction import ordered

pytestmark = pytest.mark.unit
ORDER = ReductionOrdering.LEFT_FOLD.value


def test_single_negative_zero():
    """Only built-in addition combines the single negative zero with positive zero."""
    leaf = torch.tensor(-0.0)
    assert not torch.signbit(ordered.sum(leaf, reduction_ordering=ORDER))
    assert torch.signbit(ordered.reduce(leaf, 0, torch.mul, ORDER))

    def unexpected_combine(left, right):
        """Fail if the fold combines a single leaf with an invented seed."""
        pytest.fail("A custom fold with one leaf must return it directly")

    assert torch.signbit(ordered.reduce(leaf, -1, unexpected_combine, ORDER))


def test_input_controls_rounding_precision():
    """At 256, each individual addition of one rounds back to 256 in BF16."""
    row = torch.tensor([256, 1, 1], dtype=torch.bfloat16)
    assert ordered.sum(row, reduction_ordering=ORDER).item() == 256
    assert ordered.sum(row.float(), reduction_ordering=ORDER).item() == 258


def test_custom_combiner_on_an_odd_strided_axis():
    """Read a strided PyTorch view in logical order and use each term as the right operand."""
    values = torch.tensor([[10, 20], [2, 3], [1, 4]], dtype=torch.float32).T
    actual = ordered.reduce(values, -1, torch.sub, ORDER)
    torch.testing.assert_close(actual, torch.tensor([7.0, 13.0]), rtol=0, atol=0)
    flattened = ordered.reduce(values, None, torch.sub, ORDER)
    assert flattened.item() == 10 - 2 - 1 - 20 - 3 - 4
