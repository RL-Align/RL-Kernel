# SPDX-License-Identifier: Apache-2.0
"""Fixed-path RMSNorm checks, with independent mathematics kept separate."""

import pytest
import torch

from rl_engine.reference.norm.fused_add_rmsnorm import (
    NativeFusedAddRMSNormOp,
    _rmsnorm_row_correction,
    _rmsnorm_row_statistics,
    ordered_backward,
    ordered_forward,
    ordered_row_sum,
)
from tests.helpers.tensor_checks import assert_bitwise


def test_feature_sum_has_a_declared_order_not_an_exact_sum():
    """Only the first unit increment is lost before pairs of ones join the large value."""
    values = torch.ones((2, 16), dtype=torch.float32)
    values[:, 0] = 2**24
    assert_bitwise(ordered_row_sum(values), torch.full((2, 1), 2**24 + 14.0))
    assert_bitwise(ordered_row_sum(values[:, :7]), torch.full((2, 1), 2**24 + 4.0))
    assert values.double().sum(dim=-1)[0].item() == 2**24 + 15
    # Squaring belongs to the operator, not the shared reduction helper.
    sum_squares, _ = _rmsnorm_row_statistics(values.sqrt(), eps=1e-5)
    assert_bitwise(sum_squares, ordered_row_sum(values))


def test_padded_feature_reductions_use_the_shared_inner_tree():
    """The two half-ULP terms meet before the large value in the shared tree.

    Pad 57 features to 64 lanes. Terms 2 and 3 form one ULP before joining
    terms 0 and 1. Adding them to 1.0 individually would lose both.
    """
    values = torch.zeros((1, 57), dtype=torch.float32)
    values[0, 0] = 1.0
    values[0, [2, 3]] = 2**-24
    expected = torch.tensor([[1.0 + 2**-23]], dtype=torch.float32)
    assert_bitwise(ordered_row_sum(values), expected)
    sum_squares, _ = _rmsnorm_row_statistics(values.sqrt(), eps=1e-5)
    correction_sum, correction = _rmsnorm_row_correction(values, torch.ones_like(values))
    assert_bitwise(sum_squares, expected)
    assert_bitwise(correction_sum, expected)
    assert_bitwise(correction, expected / torch.tensor(57, dtype=torch.float32))


@pytest.mark.parametrize("shape", [(7,), (3, 7), (2, 3, 129), (2, 0, 7)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("branch", ["both", "y_only", "residual_only"])
def test_ordered_reference_against_independent_fp64(shape, dtype, branch):
    """Use FP64 RMSNorm and autograd with the same residual and output dtypes."""
    generator = torch.Generator().manual_seed(461)
    x = torch.randn(shape, generator=generator).to(dtype)
    residual = torch.randn(shape, generator=generator).to(dtype)
    weight = torch.randn(shape[-1], generator=generator)
    gy = torch.randn(shape, generator=generator) if branch != "residual_only" else None
    gr = torch.randn(shape, generator=generator) if branch != "y_only" else None
    output, updated_residual, inverse_rms = ordered_forward(x, residual, weight, eps=1e-5)
    assert_bitwise(updated_residual, x + residual)
    assert output.dtype == dtype
    assert inverse_rms.shape == (x.numel() // shape[-1],)
    assert inverse_rms.dtype == torch.float32
    actual_gradients = ordered_backward(
        updated_residual,
        inverse_rms,
        weight,
        gy if gy is not None else torch.zeros_like(updated_residual),
        gr if gr is not None else torch.zeros_like(updated_residual),
        x_dtype=x.dtype,
        residual_dtype=residual.dtype,
    )
    leaves = tuple(value.double().requires_grad_(True) for value in (x, residual, weight))
    u = (leaves[0] + leaves[1]).to(dtype)
    values = u.double()
    rms = (values.square().mean(dim=-1, keepdim=True) + 1e-5).sqrt()
    y = ((values / rms) * leaves[2]).to(dtype)
    outputs, upstream = [], []
    for reference, grad in ((y, gy), (u, gr)):
        if grad is not None:
            outputs.append(reference)
            upstream.append(grad)
    gradients = torch.autograd.grad(outputs, leaves, upstream, allow_unused=True)
    gradients = tuple(
        torch.zeros_like(value) if gradient is None else gradient
        for value, gradient in zip(leaves, gradients, strict=True)
    )
    for actual, expected in zip(
        (output, updated_residual, *actual_gradients),
        (y, u, *gradients),
        strict=True,
    ):
        tolerance = {torch.float16: 3e-3, torch.bfloat16: 2e-2, torch.float32: 2e-5}[actual.dtype]
        torch.testing.assert_close(
            actual, expected.to(actual.dtype), rtol=tolerance, atol=tolerance
        )
        assert not actual.requires_grad


def test_parameter_fold_retains_row_order_and_final_cast():
    u = torch.ones((33, 7))
    zeros = torch.zeros_like(u)
    gy = torch.zeros_like(u)
    gy[0], gy[1], gy[32] = 2**24, -(2**24), 1
    op = NativeFusedAddRMSNormOp()
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        weight = torch.ones(7, dtype=dtype)
        _, _, grad_weight = ordered_backward(
            u, torch.ones(33), weight, gy, zeros, x_dtype=dtype, residual_dtype=torch.float32
        )
        assert_bitwise(grad_weight, torch.ones_like(weight))
        # 1 + eps rounds to 1 in FP32, so the exported normalized values are all ones.
        rows = op.parameter_vjp_contributions_fp32(
            x=u, residual=zeros, weight=weight, grad_output=gy, eps=1e-9
        )["weight"]
        assert_bitwise(rows, gy)
        grad_x, grad_residual, grad_weight = ordered_backward(
            u, torch.ones(33), weight, zeros, zeros, x_dtype=dtype, residual_dtype=torch.float32
        )
        assert_bitwise(grad_weight, torch.zeros_like(weight))
        assert_bitwise(grad_x, zeros.to(dtype))
        assert_bitwise(grad_residual, zeros)


def test_ordered_rows_keep_their_bits_under_repacking():
    x = torch.randn((5, 34), generator=torch.Generator().manual_seed(462))[:, ::2]
    assert not x.is_contiguous()
    full = ordered_forward(x, -0.25 * x, torch.ones(17), eps=1e-5)
    full_sums, _ = _rmsnorm_row_statistics(full[1], eps=1e-5)
    for indices in (torch.tensor([4, 2, 0]), torch.tensor([1]), torch.tensor([3])):
        part = ordered_forward(x[indices], -0.25 * x[indices], torch.ones(17), eps=1e-5)
        for value, reference in zip(part, full, strict=True):
            assert_bitwise(value, reference[indices])
        part_sums, _ = _rmsnorm_row_statistics(part[1], eps=1e-5)
        assert_bitwise(part_sums, full_sums[indices])


def test_native_uses_the_shared_padded_tree_in_both_directions(monkeypatch):
    """Check the two actual calls made through the public autograd interface."""
    import rl_engine.reference.norm.fused_add_rmsnorm as reference

    operands = []
    ordered_sum = reference.ordered.sum

    def record_sum(values, axis):
        assert axis == -1
        operands.append(values)
        return ordered_sum(values, axis=axis)

    monkeypatch.setattr(reference.ordered, "sum", record_sum)
    x = torch.arange(14, dtype=torch.bfloat16).reshape(2, 7).requires_grad_()
    r = torch.ones_like(x, requires_grad=True)
    w = torch.arange(1, 8, dtype=torch.float32, requires_grad=True)
    y, u = NativeFusedAddRMSNormOp()(x, r, w)
    saved_u, inverse_rms, _ = y.grad_fn.saved_tensors
    assert saved_u.data_ptr() == u.data_ptr()
    assert len(operands) == 1
    values = u.to(torch.float32)
    assert_bitwise(operands[0], torch.nn.functional.pad(values * values, (0, 1)))
    gy = torch.full_like(y, 0.5)
    torch.autograd.grad((y, u), (x, r, w), (gy, torch.ones_like(u)))
    assert len(operands) == 2
    correction_terms = (gy.to(torch.float32) * w) * (values * inverse_rms[:, None])
    assert_bitwise(operands[1], torch.nn.functional.pad(correction_terms, (0, 1)))
