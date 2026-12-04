# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exercise the API and strategy dispatch with CPU tensors."""

from unittest.mock import Mock

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import DEFAULT_ORDERING, ReductionOrdering
from rl_engine.reference.reduction import ordered

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("axis", [None, 0, -1])
def test_reduce_dispatches_logical_rows(order, axis, monkeypatch):
    x = torch.arange(15, dtype=torch.int32).reshape(5, 3).T
    strategy = Mock(return_value=torch.empty(0))
    monkeypatch.setitem(ordered._IMPLEMENTATIONS, ReductionOrdering(order), strategy)

    result = ordered.reduce(x, axis, torch.sub, order, empty_value=7)

    assert result is strategy.return_value
    strategy.assert_called_once()
    rows, combine = strategy.call_args.args
    expected = x.contiguous().view(-1) if axis is None else x.movedim(axis, -1)
    assert torch.equal(rows, expected) and rows.dtype == x.dtype
    assert combine is torch.sub


def test_sum_delegates_to_reduce(order, monkeypatch):
    x = torch.empty(2, 0)
    reduce = Mock()
    monkeypatch.setattr(ordered, "reduce", reduce)
    assert ordered.sum(x, 1, order, empty_value=5) is reduce.return_value
    reduce.assert_called_once_with(x, 1, torch.add, order, 5)


def test_default_order_and_scalar(monkeypatch):
    x = torch.tensor(5)
    strategy = Mock()
    monkeypatch.setitem(ordered._IMPLEMENTATIONS, ReductionOrdering(DEFAULT_ORDERING), strategy)
    for kwargs in ({}, {"reduction_ordering": None}, {"reduction_ordering": DEFAULT_ORDERING}):
        assert ordered.sum(x, **kwargs) is strategy.return_value
        rows, combine = strategy.call_args.args
        assert torch.equal(rows, x.reshape(1)) and combine is torch.add
    assert strategy.call_count == 3


@pytest.mark.parametrize("size", [1, 4])
def test_missing_strategy_reports_its_name(order, size, monkeypatch):
    monkeypatch.delitem(ordered._IMPLEMENTATIONS, ReductionOrdering(order), raising=False)
    with pytest.raises(NotImplementedError, match=order):
        ordered.sum(torch.empty(size), reduction_ordering=order)


def test_invalid_arguments():
    x = torch.empty(2, 3)
    with pytest.raises(ValueError, match="unknown"):
        ordered.sum(x, reduction_ordering="unknown")
    with pytest.raises(IndexError):
        ordered.sum(x, axis=2)
    with pytest.raises(TypeError, match="combine_fn"):
        ordered.reduce(x, 1, None)


@pytest.mark.parametrize("combine", [None, torch.add, torch.mul, torch.sub])
def test_empty_axis(order, combine):
    def run(x, axis, **kwargs):
        if combine is None:
            return ordered.sum(x, axis, order, **kwargs)
        return ordered.reduce(x, axis, combine, order, **kwargs)

    for shape, axis, out_shape in [((2, 0), -1, (2,)), ((2, 0), None, ()), ((0, 0), 1, (0,))]:
        x = torch.empty(shape, dtype=torch.int64)
        for kwargs in ({}, {"empty_value": None}):
            with pytest.raises(ValueError, match="empty_value"):
                run(x, axis, **kwargs)
        for value in (0, 2**55 + 1):
            result = run(x, axis, empty_value=value)
            assert result.dtype == x.dtype
            assert torch.equal(result, torch.full(out_shape, value, dtype=x.dtype))
    assert run(torch.empty(0, 3), 1).shape == (0,)


def test_empty_gradient_and_fill_sign():
    x = torch.empty(2, 0, requires_grad=True)
    result = ordered.sum(x, 1, empty_value=-0.0)
    assert result.signbit().all()
    result.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape


def test_comparison_checks_each_path(check_row_results, order):
    x = torch.tensor([-0.0, 3.0])[::2]
    reference = Mock(return_value=x)
    training = Mock(return_value=x.clone())

    def inference(values, *, reduction_ordering):
        assert torch.is_inference_mode_enabled() and reduction_ordering == order
        return values.clone()

    check_row_results(x, reference=reference, training=training, inference=inference)
    reference.assert_called_once_with(x, reduction_ordering=order)
    training.assert_called_once_with(x, reduction_ordering=order)
    # Ordinary equality treats these zeros as equal. The acceptance check must catch both paths.
    for path in ("training", "inference"):
        calls = dict(reference=reference, training=training, inference=inference)
        calls[path] = Mock(return_value=torch.tensor([0.0]))
        with pytest.raises(AssertionError, match=path):
            check_row_results(x, **calls)
