# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exact gradient comparisons, distinct from independent-reference accuracy tests."""

import importlib

import pytest
import torch

from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32
from rl_engine.reference.norm.fused_add_rmsnorm import NativeFusedAddRMSNormOp
from tests.helpers.tensor_checks import assert_bitwise


@pytest.fixture(scope="module")
def kernels():
    if not torch.cuda.is_available():
        pytest.skip("A CUDA or ROCm GPU is required")
    triton = pytest.importorskip("triton")
    if not hasattr(triton, "jit"):
        pytest.skip("A working Triton runtime is required")
    return importlib.import_module("rl_engine.backends.shared.triton.norm.fused_add_rmsnorm")


@pytest.fixture(params=["native", "triton"])
def implementation(request):
    if request.param == "native":
        return NativeFusedAddRMSNormOp(), "cpu"
    return request.getfixturevalue("kernels").TritonFusedAddRMSNormOp(), "cuda"


def test_summing_reduced_microbatches_is_not_the_logical_row_protocol():
    """Rounding each microbatch sum can change the final weight gradient."""
    rows = torch.tensor([[1e20], [1.0], [-1e20], [1.0]], dtype=torch.float32)
    whole = reduce_rows_fp32(rows)
    collapsed = reduce_rows_fp32(rows[:2]) + reduce_rows_fp32(rows[2:])
    assert whole.item() == 1.0 and collapsed.item() == 0.0
    # Retaining the original contributions restores the same arithmetic.
    assert_bitwise(reduce_rows_fp32(torch.cat((rows[:2], rows[2:]))), whole)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [33, 65, 257])
def test_weight_gradient_preserves_row_order_under_cancellation(kernels, dtype, weight_dtype, rows):
    """Adding rows 0 and 32 before row 1 would round away the half-ULP contribution."""
    shape = (rows, 129)
    inputs = (
        torch.ones(shape, device="cuda", dtype=dtype, requires_grad=True),
        torch.zeros(shape, device="cuda", dtype=dtype, requires_grad=True),
        torch.ones(shape[-1], device="cuda", dtype=weight_dtype, requires_grad=True),
    )
    grad_y = torch.zeros(shape, device="cuda", dtype=torch.float32)
    # All three values must also be representable in FP16.
    grad_y[0], grad_y[1], grad_y[32] = 2**14, -(2**14), 2**-10
    grad_residual = torch.full(shape, 0.25, device="cuda")
    # 1 + eps rounds to exactly 1 in FP32, so normalized == 1 and dw is the row sum.
    outputs = kernels.TritonFusedAddRMSNormOp()(*inputs, eps=1e-9)
    gradients = torch.autograd.grad(outputs, inputs, (grad_y, grad_residual))
    assert_bitwise(gradients[2], torch.full_like(inputs[2], 2**-10))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("branch", ["both", "residual_only"])
def test_logical_row_contributions_preserve_all_gradients_across_microbatches(
    implementation, dtype, branch
):
    """Exercise actual backward plus its exported contributions under changed layouts.

    Physical chunks arrive out of order and have different sizes. Keep each
    token's upstream unchanged, restore the complete logical row set, then use
    the project's FP32 row-fold accumulator and one final weight-dtype cast.
    This deliberately does not claim that summing microbatch weight.grad works.
    """
    op, device = implementation
    generator = torch.Generator().manual_seed(461)
    m, d = 65, 129
    tensors = [torch.randn(shape, generator=generator) for shape in ((m, d), (m, d), (d,))]
    inputs = tuple(t.to(device=device, dtype=dtype).requires_grad_(True) for t in tensors)
    upstream = tuple(torch.randn((m, d), generator=generator).to(device) for _ in range(2))
    if branch == "residual_only":
        upstream = (None, upstream[1])

    def evaluate(values, grads):
        outputs = op(*values)
        if grads[0] is None:
            gradients = torch.autograd.grad(outputs[1], values, grads[1], allow_unused=True)
        else:
            gradients = torch.autograd.grad(outputs, values, grads)
        gradients = tuple(
            torch.zeros_like(value) if grad is None else grad
            for value, grad in zip(values, gradients, strict=True)
        )
        contributions = op.parameter_vjp_contributions_fp32(
            x=values[0], residual=values[1], weight=values[2], grad_output=grads[0]
        )["weight"]
        assert contributions.dtype == torch.float32
        assert_bitwise(reduce_rows_fp32(contributions).to(values[2].dtype), gradients[2])
        return outputs, gradients, contributions

    whole_outputs, whole_grads, whole_rows = evaluate(inputs, upstream)
    # Unequal chunks, reversed arrival, and row permutation within each chunk.
    chunks = [
        torch.arange(lo, hi, device=device).flip(0)
        for lo, hi in ((0, 1), (1, 17), (17, 33), (33, 65))
    ]
    restored_rows = torch.empty_like(whole_rows)
    for ids in reversed(chunks):
        values = tuple(t[ids].detach().requires_grad_(True) for t in inputs[:2]) + (
            inputs[2].detach().requires_grad_(True),
        )
        grads = tuple(None if g is None else g[ids] for g in upstream)
        outputs, gradients, contributions = evaluate(values, grads)
        for actual, expected in zip(
            outputs + gradients[:2], whole_outputs + whole_grads[:2], strict=True
        ):
            assert_bitwise(actual, expected[ids])
        assert_bitwise(contributions, whole_rows[ids])
        restored_rows[ids] = contributions
    assert_bitwise(reduce_rows_fp32(restored_rows).to(inputs[2].dtype), whole_grads[2])


@pytest.mark.parametrize("shape", [(2, 3, 7), (2, 0, 7)])
@pytest.mark.parametrize("residual_dtype", [torch.bfloat16, torch.float32])
def test_export_rounds_upstream_before_flattening_tokens(implementation, shape, residual_dtype):
    """Check the FP32 rows directly, including a BF16 rounding boundary and zero tokens."""
    op, device = implementation
    x = torch.ones(shape, device=device, dtype=torch.bfloat16, requires_grad=True)
    residual = torch.zeros_like(x, dtype=residual_dtype)
    weight = torch.ones(shape[-1], device=device, dtype=torch.float16)
    values = torch.arange(2 * x.numel(), device=device, dtype=torch.float32)
    grad_y = (values + 0.125).reshape(*shape, 2)[..., 0]
    y, updated = op(x, residual, weight)
    inverse_rms = y.grad_fn.saved_tensors[1]
    normalized = updated.to(torch.float32) * inverse_rms.reshape(*shape[:-1], 1)
    expected = grad_y.to(y.dtype).to(torch.float32) * normalized
    rows = op.parameter_vjp_contributions_fp32(
        x=x, residual=residual, weight=weight, grad_output=grad_y
    )["weight"]
    assert not rows.requires_grad
    assert_bitwise(rows, expected.reshape(-1, shape[-1]))


def test_contribution_export_handles_noncurrent_device_and_strides(kernels):
    """The optional integration path has the same device/stream guard as backward."""
    if torch.cuda.device_count() < 2:
        pytest.skip("Two GPUs are required")
    with torch.cuda.device(0):
        x = torch.ones((3, 14), device="cuda:1")[:, ::2]
        residual = torch.zeros_like(x)
        weight = torch.ones(7, device="cuda:1")
        grad_y = torch.ones((3, 14), device="cuda:1")[:, ::2]
        op = kernels.TritonFusedAddRMSNormOp()
        rows = op.parameter_vjp_contributions_fp32(
            x=x, residual=residual, weight=weight, grad_output=grad_y, eps=1e-9
        )["weight"]
        assert torch.cuda.current_device() == 0
        assert rows.device == x.device
        assert_bitwise(rows, torch.ones_like(x))
