# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU reference and API contract for every reduction ordering."""

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import DEFAULT_ORDERING
from rl_engine.reference.reduction import ordered

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "order,expected", [("LEFT_FOLD", 1.0), ("INNER_TREE", 0.0), ("COLUMN_FOLD_256", 2.0)]
)
def test_rfc_example(order, expected):
    x = torch.tensor([1e8, 1, -1e8, 1], dtype=torch.float32)
    result = ordered.sum(x, reduction_ordering=order)
    assert torch.equal(result.view(torch.int32), torch.tensor(expected).view(torch.int32))
    assert abs(result.double() - x.double().sum()) == abs(expected - 2.0)


def test_precision(order):
    bf16 = torch.tensor([256, 1, 1], dtype=torch.bfloat16)
    assert ordered.sum(bf16, reduction_ordering=order).dtype == torch.bfloat16
    assert ordered.sum(bf16.float(), reduction_ordering=order).item() == 258


@pytest.mark.parametrize("combine", [None, torch.add, torch.mul, torch.sub])
def test_empty_axis(order, combine):
    def run(x, axis, **kwargs):
        if combine is None:
            return ordered.sum(x, axis, order, **kwargs)
        return ordered.reduce(x, axis, combine, order, **kwargs)

    for shape, axis, out_shape in [((2, 0), -1, (2,)), ((2, 0), None, ()), ((0, 0), 1, (0,))]:
        x = torch.empty(shape, dtype=torch.int64)
        for omitted_or_none in ({}, {"empty_value": None}):
            with pytest.raises(ValueError, match="empty_value"):
                run(x, axis, **omitted_or_none)
        for value in (0, 2**55 + 1):
            result = run(x, axis, empty_value=value)
            assert result.dtype == x.dtype and result.shape == out_shape
            assert torch.equal(result, torch.full(out_shape, value, dtype=x.dtype))
    assert run(torch.empty(0, 3), 1).shape == (0,)
    zeros = torch.zeros(2, 3)
    assert torch.equal(
        run(zeros, 1).view(torch.int32), run(zeros, 1, empty_value=9).view(torch.int32)
    )


def test_layout_axis_and_custom_combiner(order):
    matrix = torch.arange(15, dtype=torch.float32).reshape(5, 3).T
    for axis in (-1, 0, None):
        actual = ordered.reduce(matrix, axis, torch.sub, order)
        same = ordered.reduce(matrix.contiguous(), axis, torch.sub, order)
        assert torch.equal(actual, same)
        if axis is None:
            assert actual.shape == ()
            assert torch.equal(actual, ordered.reduce(matrix.reshape(-1), 0, torch.sub, order))
        else:
            assert actual.shape == (matrix.shape[1 - axis % 2],)
    with pytest.raises(IndexError):
        ordered.sum(matrix, 2, order)
    with pytest.raises(ValueError):
        ordered.sum(matrix, 0, "unknown")


@pytest.mark.parametrize(
    "order,negative", [("LEFT_FOLD", False), ("INNER_TREE", True), ("COLUMN_FOLD_256", False)]
)
def test_builtin_and_custom_singleton(order, negative):
    negative_zero = torch.tensor([-0.0])
    actual = ordered.sum(negative_zero, reduction_ordering=order)
    custom = ordered.reduce(negative_zero, 0, lambda a, b: a + b, order)
    assert actual.signbit().item() == negative
    assert custom.signbit().item()
    assert ordered.reduce(negative_zero, 0, torch.mul, order).signbit().item()
    assert (
        ordered.sum(torch.tensor([120, 10], dtype=torch.int8), reduction_ordering=order).item()
        == -126
    )


def test_empty_gradient_and_default():
    x = torch.empty(2, 0, requires_grad=True)
    ordered.sum(x, 1, empty_value=-0.0).sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    x = torch.tensor([1e8, 1, -1e8, 1])
    expected = ordered.reduce(x, 0, torch.add, DEFAULT_ORDERING)
    assert torch.equal(ordered.sum(x).view(torch.int32), expected.view(torch.int32))
    assert torch.equal(ordered.sum(x, reduction_ordering=None), expected)
