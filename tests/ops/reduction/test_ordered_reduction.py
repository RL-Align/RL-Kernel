# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check the shared API and any registered PyTorch orderings on CPU."""

from unittest.mock import Mock

import pytest
import torch

from rl_engine.reference.reduction import ordered

pytestmark = pytest.mark.unit


def test_registered_ordering(order):
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    expected = torch.tensor([3, 7], dtype=x.dtype)
    result = ordered.sum(x, axis=1, reduction_ordering=order)
    assert result.dtype == expected.dtype
    assert torch.equal(result, expected)


@pytest.mark.parametrize("length", [1, 5, 255, 256, 257, 513])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sum_row_boundaries(order, length, dtype):
    x = torch.zeros((3, length), dtype=dtype)
    x[:, ::8] = torch.tensor([[1], [-1], [2]], dtype=dtype)
    x[:, 255::256] += 2
    x[:, -1] += 3
    # Every possible subtotal is a small, exactly representable integer, even in BF16.
    expected = x.to(torch.float64).sum(dim=-1).to(dtype)
    actual = ordered.sum(x, axis=-1, reduction_ordering=order)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "magnitude", "bits"),
    [(torch.float32, 1e8, torch.int32), (torch.bfloat16, 1024, torch.int16)],
)
def test_cancellation_row(order, dtype, magnitude, bits):
    row = torch.tensor([magnitude, 1, -magnitude, 1], dtype=dtype)
    solo = ordered.sum(row, reduction_ordering=order)
    assert solo.shape == () and solo.dtype == dtype
    # Both magnitudes are large enough to lose a unit term in the input dtype.
    rfc_sums = {"LEFT_FOLD": 1.0, "INNER_TREE": 0.0, "COLUMN_FOLD_256": 2.0}
    expected = row.new_tensor(rfc_sums[order])
    assert torch.equal(solo.view(bits), expected.view(bits))

    batch = torch.stack((torch.ones_like(row), row, -torch.ones_like(row)))
    strided = torch.full((3, 8), torch.nan, dtype=row.dtype)[:, ::2]
    strided.copy_(batch)
    for x in (batch, strided):
        result = ordered.sum(x, axis=-1, reduction_ordering=order)
        with torch.inference_mode():
            inferred = ordered.sum(x, axis=-1, reduction_ordering=order)
        assert torch.equal(result[1].view(bits), solo.view(bits))
        assert torch.equal(inferred[1].view(bits), solo.view(bits))


@pytest.mark.parametrize(
    ("combine", "expected"),
    [(torch.add, [-1, 1, 0]), (torch.mul, [-6, -20, 0]), (torch.sub, [5, -9, 0])],
)
def test_nonempty_reduce(order, combine, expected):
    x = torch.tensor([[2, -3], [-4, 5], [0, 0]], dtype=torch.float32)
    # A supplied empty value must also be ignored for the nonempty all-zero row.
    result = ordered.reduce(x, -1, combine, reduction_ordering=order, empty_value=7)
    torch.testing.assert_close(result, x.new_tensor(expected), rtol=0, atol=0)


def test_invalid_combiner():
    x = torch.empty(2, 0)
    with pytest.raises(TypeError, match="combine_fn"):
        ordered.reduce(x, 1, None)


def test_column_order_and_tail():
    order = "COLUMN_FOLD_256"
    row = torch.zeros(513)
    row[::256] = torch.tensor([1e8, -1e8, 1])
    assert ordered.sum(row, reduction_ordering=order).item() == 1
    # Five occupied columns: ((13 - 5) - 3) - (2 - 4) = 7.
    assert ordered.reduce(torch.tensor([13, 2, 3, 4, 5]), 0, torch.sub, order).item() == 7
    for length in (5, 255, 257, 513):
        # A fabricated empty leaf would change this result.
        assert (
            ordered.reduce(torch.full((length,), 7.0), 0, lambda a, b: (a + b) / 2, order).item()
            == 7
        )


def test_column_seeds_and_scalar():
    x = torch.tensor(-0.0)
    order = "COLUMN_FOLD_256"
    assert not ordered.sum(x, reduction_ordering=order).signbit()
    assert ordered.reduce(x, -1, lambda a, b: a + b, order).signbit()
    assert ordered.reduce(x, 0, torch.mul, order).signbit()
    with pytest.raises(ValueError):
        ordered.sum(x, reduction_ordering="UNKNOWN")


@pytest.mark.parametrize("combine", [None, torch.add, torch.mul, torch.sub])
def test_empty_axis(combine):
    def run(x, axis, **kwargs):
        if combine is None:
            return ordered.sum(x, axis, **kwargs)
        return ordered.reduce(x, axis, combine, **kwargs)

    for shape, axis, out_shape in [
        ((2, 0), -1, (2,)),
        ((2, 0), None, ()),
        ((0, 0), 1, (0,)),
        ((2, 0, 3), -2, (2, 3)),
    ]:
        x = torch.empty(shape, dtype=torch.int64)
        for kwargs in ({}, {"empty_value": None}):
            with pytest.raises(ValueError, match="empty_value"):
                run(x, axis, **kwargs)
        for value in (0, 2**55 + 1):
            result = run(x, axis, empty_value=value)
            assert result.dtype == x.dtype
            assert torch.equal(result, torch.full(out_shape, value, dtype=x.dtype))
    assert run(torch.empty(0, 3), 1).shape == (0,)


def test_triton_empty_reduction_before_launch():
    pytest.importorskip("triton.runtime.jit")
    from rl_engine.backends.shared.triton.reduction import ordered as triton_ordered

    x = torch.empty(2, 0, requires_grad=True)
    with pytest.raises(ValueError, match="empty_value"):
        triton_ordered.reduce_if_empty(x, axis=-1)
    filled = triton_ordered.reduce_if_empty(x, axis=-1, empty_value=-0.0)
    assert filled.shape == (2,) and filled.dtype == x.dtype and filled.device == x.device
    assert filled.signbit().all()
    filled.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert triton_ordered.reduce_if_empty(x.T, axis=1).shape == (0,)
    assert triton_ordered.reduce_if_empty(torch.zeros(2, 3), axis=1, empty_value=7) is None
    assert triton_ordered.reduce_if_empty(torch.tensor(0)) is None


def test_empty_gradient_and_fill_sign():
    x = torch.empty(2, 0, requires_grad=True)
    result = ordered.sum(x, 1, empty_value=-0.0)
    assert result.signbit().all()
    result.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape


def test_comparison_checks_each_path(check_row_results):
    x = torch.tensor([-0.0, 3.0])[::2]
    reference = Mock(return_value=x)
    training = Mock(return_value=x.clone())

    def inference(values, *, reduction_ordering):
        assert torch.is_inference_mode_enabled() and reduction_ordering is None
        return values.clone()

    check_row_results(x, reference=reference, training=training, inference=inference)
    reference.assert_called_once_with(x, reduction_ordering=None)
    training.assert_called_once_with(x, reduction_ordering=None)
    # Ordinary equality treats these zeros as equal. The acceptance check must catch both paths.
    for path in ("training", "inference"):
        calls = dict(reference=reference, training=training, inference=inference)
        calls[path] = Mock(return_value=torch.tensor([0.0]))
        with pytest.raises(AssertionError, match=path):
            check_row_results(x, **calls)
