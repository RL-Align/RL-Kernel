# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent expectations for the sequential fold's first operand and rounding."""

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering
from rl_engine.reference.reduction import ordered
from rl_engine.reference.reduction.order.left_fold import _left_fold

pytestmark = pytest.mark.unit
ORDER = ReductionOrdering.LEFT_FOLD


def test_input_controls_rounding_precision():
    """At 256, each individual addition of one rounds back to 256 in BF16."""
    row = torch.tensor([256, 1, 1, 0], dtype=torch.bfloat16)
    assert ordered.sum(row, reduction_ordering=ORDER).item() == 256
    assert ordered.sum(row.float(), reduction_ordering=ORDER).item() == 258


def test_custom_combiner_on_a_strided_axis():
    """Read a strided PyTorch view in logical order and use each term as the right operand."""
    values = torch.tensor([[10, 20], [2, 3], [1, 4], [0, 2]], dtype=torch.float32).T
    actual = ordered.reduce(values, -1, torch.sub, ORDER)
    torch.testing.assert_close(actual, torch.tensor([7.0, 11.0]), rtol=0, atol=0)
    flattened = ordered.reduce(values, None, torch.sub, ORDER)
    assert flattened.item() == 10 - 2 - 1 - 0 - 20 - 3 - 4 - 2


def test_continued_fold_on_a_nonlast_axis():
    """Each output keeps its own accumulator when the next tile starts."""
    first = torch.tensor([[10, 20], [2, 3]], dtype=torch.float32)
    second = torch.tensor([[1, 4], [0, 2]], dtype=torch.float32)
    partial = ordered.reduce(first, 0, torch.sub, ORDER)
    actual = _left_fold(second, 0, torch.sub, initial=partial)
    whole = ordered.reduce(torch.cat((first, second)), 0, torch.sub, ORDER)
    assert actual.tolist() == whole.tolist() == [7.0, 11.0]
