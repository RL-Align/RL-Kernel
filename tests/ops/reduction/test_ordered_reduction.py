# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check both public signatures and run each registered PyTorch ordering on CPU.

The signature and empty-shape tests run with an empty registry. Registering a
strategy enables the row, cancellation and combiner cases through ``order``.
"""

import ast
from importlib.resources import files
from inspect import Parameter, Signature, signature
from unittest.mock import Mock

import pytest
import torch

from rl_engine.reference.reduction import ReductionOrdering, ordered

pytestmark = pytest.mark.unit

# Keep the expected caller signatures independent of both backend declarations.
_PUBLIC_SIGNATURES = {
    "sum": "(input, axis=None, reduction_ordering=None)",
    "reduce": "(input, axis, combine_fn, reduction_ordering=None)",
}


def _call_signature(fn):
    """Keep the parameter names, kinds and defaults when comparing the two backends."""
    params = [p.replace(annotation=Parameter.empty) for p in signature(fn).parameters.values()]
    return str(Signature(params))


@pytest.mark.parametrize(("name", "expected"), _PUBLIC_SIGNATURES.items())
def test_public_signatures(name, expected):
    """Check the eager callable and the Triton source declaration on any CPU installation."""
    fn = getattr(ordered, name)
    assert _call_signature(fn) == expected
    assert signature(fn).parameters["reduction_ordering"].annotation == ReductionOrdering | None

    # Check the kernel declaration even on hosts where Triton cannot be imported.
    source = files("rl_engine").joinpath("backends/shared/triton/reduction/ordered.py")
    module = ast.parse(source.read_text(encoding="utf-8"))
    matches = [
        node.args for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert (
        len(matches) == 1
    ), f"Expected one top-level Triton definition of {name}, got {len(matches)}"
    args = matches[0]
    for param in ast.walk(args):
        if isinstance(param, ast.arg):
            param.annotation = None
    assert f"({ast.unparse(args)})" == expected


@pytest.mark.parametrize(("name", "expected"), _PUBLIC_SIGNATURES.items())
def test_triton_jit_signatures(name, expected):
    """Check the callable wrapped by Triton's JIT when the package is installed."""
    pytest.importorskip("triton.runtime.jit", reason="Inspecting the JIT wrapper requires Triton")
    from rl_engine.backends.shared.triton.reduction import ordered as triton_ordered

    assert ordered.ReductionOrdering is triton_ordered.ReductionOrdering is ReductionOrdering
    assert _call_signature(getattr(triton_ordered, name).fn) == expected


def test_registered_ordering(order):
    """Select a strategy by its enum member and check one result per row."""
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    expected = torch.tensor([3, 7], dtype=x.dtype)
    result = ordered.sum(x, axis=1, reduction_ordering=order)
    assert result.dtype == expected.dtype
    assert torch.equal(result, expected)


@pytest.mark.parametrize("length", [1, 5, 255, 256, 257, 513])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sum_row_boundaries(order, length, dtype):
    """Check exactly representable row sums at small widths and around a 256-column boundary."""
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
def test_cancellation_row(order, dtype, magnitude, bits, check_row_results):
    """Check the tree's expected rounding bits for one row alone, batched and strided."""
    row = torch.tensor([magnitude, 1, -magnitude, 1], dtype=dtype)
    # Both magnitudes are large enough to lose a unit term in the input dtype.
    rfc_sums = {"LEFT_FOLD": 1.0, "INNER_TREE": 0.0, "COLUMN_FOLD_256": 2.0}
    name = order.name
    assert name in rfc_sums, f"Add the expected cancellation result for {name}"
    expected = row.new_tensor(rfc_sums[name])

    batch = torch.stack((torch.ones_like(row), row, -torch.ones_like(row)))
    strided = torch.full((3, 8), torch.nan, dtype=row.dtype)[:, ::2]
    strided.copy_(batch)

    def single_row_sum(rows, *, reduction_ordering):
        """Check the standalone row against the RFC's expected output bits."""
        value = ordered.sum(rows[1].contiguous(), reduction_ordering=reduction_ordering)
        assert value.shape == () and value.dtype == dtype
        assert torch.equal(value.view(bits), expected.view(bits))
        return value

    def batched_sum(rows, *, reduction_ordering):
        """Reduce all rows in their original layout and select the middle output."""
        return ordered.sum(rows, axis=-1, reduction_ordering=reduction_ordering)[1]

    for x in (batch, strided):
        check_row_results(
            x,
            reference=single_row_sum,
            training=batched_sum,
            inference=batched_sum,
            reduction_ordering=order,
        )


@pytest.mark.parametrize(
    ("combine", "expected"),
    [(ordered.add, [-1, 1, 0]), (ordered.mul, [-6, -20, 0]), (torch.sub, [5, -9, 0])],
)
def test_nonempty_reduce(order, combine, expected):
    """Check the built-in combiners and left/right operand order for custom subtraction."""
    x = torch.tensor([[2, -3], [-4, 5], [0, 0]], dtype=torch.float32)
    result = ordered.reduce(x, -1, combine, reduction_ordering=order)
    torch.testing.assert_close(result, x.new_tensor(expected), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint16, torch.uint32, torch.uint64])
@pytest.mark.parametrize("combine_fn", [torch.add, torch.mul])
def test_integer_combiner_uses_native_torch_arithmetic(order, dtype, combine_fn):
    """One pair produces the supplied PyTorch operation's result or its native error."""
    x = torch.tensor([1, 1], dtype=dtype)
    try:
        expected = combine_fn(x[:1], x[1:])
    except RuntimeError as error:
        with pytest.raises(type(error)):
            ordered.reduce(x, 0, combine_fn, order)
    else:
        result = ordered.reduce(x, 0, combine_fn, order)
        assert result.dtype == expected.dtype and torch.equal(result, expected[0])


def test_invalid_combiner():
    """Reject a non-callable combiner before attempting to select a strategy."""
    x = torch.ones(2, 1)
    with pytest.raises(TypeError, match="combine_fn"):
        ordered.reduce(x, 1, None)


def test_column_order_and_tail():
    order = ReductionOrdering.COLUMN_FOLD_256
    row = torch.zeros(513)
    row[::256] = torch.tensor([1e8, -1e8, 1])
    assert ordered.sum(row, reduction_ordering=order).item() == 1
    negative_zeros = torch.full((513,), -0.0)
    total = ordered.sum(negative_zeros, reduction_ordering=order)
    assert torch.equal(total.view(torch.int32), negative_zeros[0].view(torch.int32))
    # Five occupied columns: ((13 - 5) - 3) - (2 - 4) = 7.
    assert ordered.reduce(torch.tensor([13, 2, 3, 4, 5]), 0, torch.sub, order).item() == 7
    for length in (5, 255, 257, 513):
        # A fabricated empty leaf would change this result.
        assert (
            ordered.reduce(torch.full((length,), 7.0), 0, lambda a, b: (a + b) / 2, order).item()
            == 7
        )


@pytest.mark.parametrize("bits", [-0x80000000, 0x7F800001], ids=["negative_zero", "signaling_nan"])
def test_single_column_leaf_preserves_bits(bits):
    """A scalar keeps its shape and bits without calling the combiner."""
    x = torch.tensor(bits, dtype=torch.int32).view(torch.float32)
    order = ReductionOrdering.COLUMN_FOLD_256
    combine = Mock()
    for result in (
        ordered.sum(x, reduction_ordering=order),
        ordered.reduce(x, 0, torch.add, order),
        ordered.reduce(x, 0, torch.mul, order),
        ordered.reduce(x, -1, combine, order),
    ):
        assert result.shape == ()
        assert result.view(torch.int32).item() == bits
    combine.assert_not_called()


@pytest.mark.parametrize("axis", [-2, 1])
def test_scalar_axis_out_of_range(axis):
    """A scalar still rejects an invalid axis before returning its value."""
    with pytest.raises(IndexError):
        ordered.sum(torch.tensor(5.0), axis=axis)


def test_unknown_order():
    with pytest.raises(ValueError):
        ordered.sum(torch.tensor(0.0), reduction_ordering="UNKNOWN")


@pytest.mark.parametrize(("shape", "axis"), [((2, 0), -1), ((2, 0, 3), -2), ((0, 3), None)])
def test_zero_length_axis_is_rejected(shape, axis):
    """Reject an empty reduction axis for both explicit-axis and whole-tensor calls."""
    x = torch.empty(shape)
    with pytest.raises(ValueError, match="nonempty reduction axis"):
        ordered.sum(x, axis)
    with pytest.raises(ValueError, match="nonempty reduction axis"):
        ordered.reduce(x, axis, torch.sub)


def test_empty_batch_with_nonempty_axis():
    """Preserve the output shape, dtype and gradient connection when there are zero rows."""
    x = torch.empty(0, 3, requires_grad=True)
    combine = Mock()
    result = ordered.reduce(x, 1, combine)
    combine.assert_not_called()
    assert result.shape == (0,) and result.dtype == x.dtype
    result.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape


def test_comparison_checks_each_path(check_row_results):
    """Verify that the shared comparison catches a signed-zero mismatch in either path."""
    x = torch.tensor([-0.0, 3.0])[::2]
    reference = Mock(return_value=x)
    training = Mock(return_value=x.clone())

    def inference(values, *, reduction_ordering):
        """Check the mode and ordering that the comparison fixture passes to inference."""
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


def test_comparison_preserves_strided_input(check_row_results):
    """Catch a write through the original offset view before another path reads it."""
    x = torch.arange(6, dtype=torch.float32)[1::2]

    def alias(values, *, reduction_ordering):
        """Return a view of the original stride-two input."""
        assert values.stride() == (2,) and values.storage_offset() == 1
        return values[:]

    def overwrite(values, *, reduction_ordering):
        """Simulate a provider that writes into the reference's backing storage."""
        return values.add_(1)

    inference = Mock(side_effect=alias)
    with pytest.raises(AssertionError, match="training modified the input values"):
        check_row_results(x, reference=alias, training=overwrite, inference=inference)
    inference.assert_not_called()


def test_comparison_catches_reused_output(check_row_results):
    """Catch incorrect training bits even if inference would overwrite the same buffer."""
    x = torch.tensor([0.0])
    buffer = torch.empty_like(x)

    def copy_input(values, *, reduction_ordering):
        """Write the expected result into the shared output buffer."""
        return buffer.copy_(values)

    def wrong_sign(values, *, reduction_ordering):
        """Overwrite that buffer with the opposite sign of zero."""
        return torch.neg(values, out=buffer)

    with pytest.raises(AssertionError, match="training"):
        check_row_results(x, reference=copy_input, training=wrong_sign, inference=copy_input)
