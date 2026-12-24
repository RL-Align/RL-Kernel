# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check the public signatures and run each registered PyTorch ordering on CPU."""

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
    "add": "(left, right)",
    "mul": "(left, right)",
    "sum": "(input, axis=None, reduction_ordering={ordering})",
    "reduce": "(input, axis, combine_fn, reduction_ordering={ordering})",
}


def _call_signature(fn):
    """Keep the parameter names, kinds and defaults when comparing the two backends."""
    params = [p.replace(annotation=Parameter.empty) for p in signature(fn).parameters.values()]
    return str(Signature(params))


@pytest.mark.parametrize(("name", "expected"), _PUBLIC_SIGNATURES.items())
def test_public_signatures(name, expected):
    """Check the eager callable and the Triton source declaration on any CPU installation."""
    fn = getattr(ordered, name)
    assert _call_signature(fn) == expected.format(ordering=repr(ReductionOrdering.INNER_TREE))
    if name in ("sum", "reduce"):
        assert signature(fn).parameters["reduction_ordering"].annotation == ReductionOrdering | None
        filename = "ordered.py"
    else:
        filename = "order/combiners.py"

    # Check the kernel declaration even on hosts where Triton cannot be imported.
    source = files("rl_engine").joinpath("backends/shared/triton/reduction", filename)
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
    assert f"({ast.unparse(args)})" == expected.format(ordering="_DEFAULT_ORDERING")


@pytest.mark.parametrize(("name", "expected"), _PUBLIC_SIGNATURES.items())
def test_triton_jit_signatures(name, expected):
    """Check the callable wrapped by Triton's JIT when the package is installed."""
    pytest.importorskip("triton.runtime.jit", reason="Inspecting the JIT wrapper requires Triton")
    import triton.language as tl

    from rl_engine.backends.shared.triton.reduction import ordered as triton_ordered

    assert ordered.ReductionOrdering is triton_ordered.ReductionOrdering is ReductionOrdering
    default = tl.constexpr(ReductionOrdering.INNER_TREE)
    assert _call_signature(getattr(triton_ordered, name).fn) == expected.format(
        ordering=repr(default)
    )


@pytest.mark.parametrize("axis", [None, -3, -2, -1, 0, 1, 2])
def test_registered_ordering(order, axis):
    """Select each axis of a strided tensor using exactly representable sums."""
    x = torch.arange(64, dtype=torch.float32).reshape(2, 4, 8).transpose(0, 1)
    expected = x.sum(dim=axis)
    result = ordered.sum(x, axis=axis, reduction_ordering=order)
    assert result.dtype == expected.dtype
    assert torch.equal(result, expected)


@pytest.mark.parametrize("length", [1, 5, 255, 256, 257, 513])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sum_row_boundaries(order, length, dtype):
    """Fill the valid lanes, then reduce the same zero-padded width used by a Triton caller."""
    width = 1 << (length - 1).bit_length()
    x = torch.zeros((3, width), dtype=dtype)
    valid = x[:, :length]
    valid[:, ::8] = torch.tensor([[1], [-1], [2]], dtype=dtype)
    valid[:, 255::256] += 2
    valid[:, -1] += 3
    # Every possible subtotal is a small, exactly representable integer, even in BF16.
    expected = valid.to(torch.float64).sum(dim=-1).to(dtype)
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
@pytest.mark.parametrize(
    ("combine_fn", "native"), [(ordered.add, torch.add), (ordered.mul, torch.mul)]
)
def test_integer_combiner_uses_native_torch_arithmetic(order, dtype, combine_fn, native):
    """One pair produces the supplied PyTorch operation's result or its native error."""
    x = torch.tensor([1, 1], dtype=dtype)
    try:
        expected = native(x[:1], x[1:])
    except RuntimeError as error:
        with pytest.raises(type(error)):
            ordered.reduce(x, 0, combine_fn, order)
    else:
        result = ordered.reduce(x, 0, combine_fn, order)
        assert result.dtype == expected.dtype and torch.equal(result, expected[0])


def test_invalid_combiner(order):
    """Combining two values calls the supplied binary function."""
    with pytest.raises(TypeError):
        ordered.reduce(torch.ones(2), 0, None, order)


def test_column_order_and_padding():
    order = ReductionOrdering.COLUMN_FOLD_256
    row = torch.zeros(1024)
    row[:513:256] = torch.tensor([1e8, -1e8, 1])
    assert ordered.sum(row, reduction_ordering=order).item() == 1
    negative_zeros = torch.full((1024,), -0.0)
    total = ordered.sum(negative_zeros, reduction_ordering=order)
    assert torch.equal(total.view(torch.int32), negative_zeros[0].view(torch.int32))
    # The three zero lanes supplied by the caller participate in the averaging tree.
    tile = torch.tensor([7.0, 7.0, 7.0, 7.0, 7.0, 0.0, 0.0, 0.0])
    assert ordered.reduce(tile, 0, lambda a, b: (a + b) / 2, order).item() == 35 / 8


def test_column_fold_combiner_operands():
    """Track a non-last axis through the block fold and all eight half merges."""
    tile = torch.arange(1024).reshape(1, 1024, 1).expand(2, 1024, 2)
    calls = []

    def keep_left(left, right):
        calls.append((tuple(left.shape), left[0, 0].item(), right[0, 0].item()))
        return left

    result = ordered.reduce(tile, 1, keep_left, ReductionOrdering.COLUMN_FOLD_256)
    assert result.shape == (2, 2)
    assert calls == [((4, 256), 0, offset) for offset in (256, 512, 768)] + [
        ((4, distance), 0, distance) for distance in (128, 64, 32, 16, 8, 4, 2, 1)
    ]


@pytest.mark.parametrize("bits", [-0x80000000, 0x7F800001], ids=["negative_zero", "signaling_nan"])
def test_single_leaf_preserves_bits(order, bits):
    """A scalar keeps its shape and bits without calling the combiner."""
    x = torch.tensor(bits, dtype=torch.int32).view(torch.float32)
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


@pytest.mark.parametrize(("dtype", "magnitude"), [(torch.float32, 1e8), (torch.bfloat16, 1024)])
def test_default_ordering(dtype, magnitude):
    """An omitted ordering and None must select the same tree for both entry points."""
    x = torch.tensor([[magnitude, 1, -magnitude, 1], [-0.0] * 4], dtype=dtype)
    expected = x.new_tensor([0.0, -0.0])
    for kwargs in (
        {},
        {"reduction_ordering": None},
        {"reduction_ordering": ReductionOrdering.INNER_TREE},
    ):
        for result in (ordered.sum(x, 1, **kwargs), ordered.reduce(x, 1, torch.add, **kwargs)):
            assert result.dtype == dtype and result.shape == expected.shape
            assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))


def test_inner_tree_caller_padding_signed_zero():
    order = ReductionOrdering.INNER_TREE
    tile = torch.tensor([-0.0] * 5 + [0.0] * 3, dtype=torch.float32)
    with pytest.raises(ValueError, match="power-of-two tile width"):
        ordered.sum(tile[:5], reduction_ordering=order)
    assert ordered.sum(tile, reduction_ordering=order).view(torch.int32).item() == 0


@pytest.mark.parametrize(
    ("shape", "axis"),
    [((), -2), ((), 1), ((4,), -2), ((4,), 1), ((2, 4), -3), ((2, 4), 2)],
)
def test_axis_out_of_range(order, shape, axis):
    """Reject either end of the axis range with the Triton assertion's message."""
    with pytest.raises(IndexError, match="^axis out of range$"):
        ordered.sum(torch.ones(shape), axis=axis, reduction_ordering=order)


def test_unknown_order():
    with pytest.raises(ValueError, match="^unknown reduction_ordering$"):
        ordered.sum(torch.tensor(0.0), reduction_ordering="UNKNOWN")


@pytest.mark.parametrize(
    ("shape", "axis", "message"),
    [
        ((2, 0), 1, "nonempty reduction axis"),
        ((0, 8), None, "nonempty reduction axis"),
        ((3, 4), 0, "power-of-two tile width"),
        ((2, 768), -1, "power-of-two tile width"),
        ((2, 3), None, "power-of-two tile width"),
    ],
)
def test_invalid_reduction_width(order, shape, axis, message):
    """Reject unprepared widths before any strategy calls the combiner."""
    x = torch.empty(shape)
    with pytest.raises(ValueError, match=message):
        ordered.sum(x, axis, order)
    combine = Mock()
    with pytest.raises(ValueError, match=message):
        ordered.reduce(x, axis, combine, order)
    combine.assert_not_called()


def test_caller_handles_logical_empty_rows(order):
    """A caller can distinguish a fully masked row from a row of real zeros."""
    x = torch.tensor([[9.0, 9.0], [0.0, 0.0]])
    lengths = torch.tensor([0, 2])
    valid = torch.arange(2) < lengths[:, None]
    totals = ordered.sum(torch.where(valid, x, 0.0), 1, order)
    assert totals.tolist() == [0.0, 0.0]
    assert torch.where(lengths == 0, 7.0, totals).tolist() == [7.0, 0.0]


@pytest.mark.parametrize(("shape", "axis"), [((0, 4), 1), ((2, 3, 0), 0)])
def test_empty_batch_with_nonempty_axis(order, shape, axis):
    """Preserve the output shape, dtype and gradient connection when there are zero rows."""
    x = torch.empty(shape, requires_grad=True)
    result = ordered.reduce(x, axis, torch.add, order)
    assert result.shape == shape[:axis] + shape[axis + 1 :] and result.dtype == x.dtype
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
