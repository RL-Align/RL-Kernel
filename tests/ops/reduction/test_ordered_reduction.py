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

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering
from rl_engine.reference.reduction import ordered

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
    assert _call_signature(getattr(ordered, name)) == expected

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

    assert _call_signature(getattr(triton_ordered, name).fn) == expected


def test_registered_ordering(order):
    """Select a strategy by its public string value and check one result per row."""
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
def test_cancellation_row(order, dtype, magnitude, bits):
    """Check the tree's expected rounding bits for one row alone, batched and strided."""
    row = torch.tensor([magnitude, 1, -magnitude, 1], dtype=dtype)
    solo = ordered.sum(row, reduction_ordering=order)
    assert solo.shape == () and solo.dtype == dtype
    # Both magnitudes are large enough to lose a unit term in the input dtype.
    rfc_sums = {"LEFT_FOLD": 1.0, "INNER_TREE": 0.0, "COLUMN_FOLD_256": 2.0}
    name = ReductionOrdering(order).name
    assert name in rfc_sums, f"Add the expected cancellation result for {name}"
    expected = row.new_tensor(rfc_sums[name])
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
    """Check the built-in combiners and left/right operand order for custom subtraction."""
    x = torch.tensor([[2, -3], [-4, 5], [0, 0]], dtype=torch.float32)
    result = ordered.reduce(x, -1, combine, reduction_ordering=order)
    torch.testing.assert_close(result, x.new_tensor(expected), rtol=0, atol=0)


def test_invalid_combiner():
    """Reject a non-callable combiner before attempting to select a strategy."""
    x = torch.ones(2, 1)
    with pytest.raises(TypeError, match="combine_fn"):
        ordered.reduce(x, 1, None)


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
    result = ordered.sum(x, axis=1)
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
