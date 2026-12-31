# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RMSNorm in BF16 with one and with two roundings, at the widths and epsilons of Cosmos3."""

from functools import partial
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.shared.triton.norm import rmsnorm
from rl_engine.backends.shared.triton.norm.rmsnorm import (
    _TRITON_AVAILABLE,
    RMSNormTritonOp,
    TwoRoundingsOp,
)
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32
from rl_engine.validation.common.batch_invariance import bits_equal

NORMS = {1: RMSNormTritonOp(), 2: TwoRoundingsOp()} if _TRITON_AVAILABLE else {}
# Cosmos3-Edge has one rounding, Cosmos3-Nano has two.
each_form = pytest.mark.parametrize(
    "roundings, width, eps", [(1, 128, 1e-5), (1, 2048, 1e-5), (2, 128, 1e-6), (2, 4096, 1e-6)]
)
pytestmark = [
    each_form,
    pytest.mark.skipif(not (NORMS and torch.cuda.is_available()), reason="needs a GPU and Triton"),
]


def assert_tier(actual, expected, judgment):
    tier = resolve_tolerance(
        load_contract(), judgment=judgment, op_class="reduction", dtype=actual.dtype
    )
    torch.testing.assert_close(actual.double(), expected.double(), atol=tier.atol, rtol=tier.rtol)


def make_inputs(rows, width):
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(rows, width, generator=generator)
    weight = torch.rand(width, generator=generator) + 0.5
    return hidden.bfloat16().cuda(), weight.bfloat16().cuda()


def run_backward(fn, hidden, weight, grad):
    hidden, weight = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    output = fn(hidden, weight)
    output.backward(grad)
    return output.detach(), hidden.grad, weight.grad


def split_contributions(roundings, eps, hidden, weight, grad):
    """The weight gradient of every row in FP32, from two calls."""
    fn = NORMS[roundings].parameter_vjp_contributions_fp32
    parts = [
        fn(x=hidden[rows], weight=weight, grad_output=grad[rows], eps=eps)["weight"]
        for rows in (slice(0, 1), slice(1, None))
    ]
    return torch.cat(parts)


def reference(hidden, weight, eps, roundings):
    """With two roundings, autograd rounds in between as well."""
    normed = hidden * (hidden.square().mean(-1, keepdim=True) + eps).rsqrt()
    if roundings == 2:
        normed = normed.bfloat16().double()
    return normed * weight


def test_output(roundings, width, eps):
    hidden, weight = make_inputs(256, width)
    # In the smallest rows the output depends on epsilon.
    hidden *= torch.logspace(-3, 0, 256, device="cuda")[:, None]
    exact = reference(hidden.double(), weight.double(), eps, roundings)
    output = NORMS[roundings](hidden, weight, eps=eps)
    other = NORMS[3 - roundings](hidden, weight, eps=eps)
    assert output.dtype == torch.bfloat16
    for value in (output, other):
        assert_tier(value, exact, "forward_accuracy")
    assert (output != exact.bfloat16()).double().mean() <= 0.01
    assert (other != exact.bfloat16()).double().mean() > 0.2
    strided = (value.repeat_interleave(2, dim=0)[::2] for value in (hidden, weight))
    assert bits_equal(NORMS[roundings](*strided, eps=eps), output)

    if roundings == 1:
        # The same kernel with an FP32 output, so the value before the rounding.
        unrounded, rstd = torch.empty_like(hidden, dtype=torch.float32), torch.empty(
            256, device="cuda"
        )
        rmsnorm._rmsnorm_fwd_kernel[(256,)](
            hidden, weight, unrounded, rstd, 256, width, eps, BLOCK_H=width
        )
        assert bits_equal(unrounded.bfloat16(), output)
        assert_tier(unrounded, exact, "forward_accuracy")
        # In vLLM-Omni, Q and K use the function of PyTorch, the hidden states a formula in FP32.
        for native in (
            F.rms_norm(hidden, (width,), weight, eps),
            reference(hidden.float(), weight.float(), eps, roundings).bfloat16(),
        ):
            assert_tier(output, native, "forward_accuracy")


def test_gradients(roundings, width, eps):
    """FP64 with the same roundings. Each gradient has an RMS near 1."""
    hidden, weight = make_inputs(256, width)
    hidden /= 16
    inputs = hidden, weight, hidden.flip(0)
    actual = run_backward(partial(NORMS[roundings], eps=eps), *inputs)[1:]
    exact = run_backward(
        partial(reference, eps=eps, roundings=roundings), *(value.double() for value in inputs)
    )[1:]
    split = reduce_rows_fp32(split_contributions(roundings, eps, *inputs)).bfloat16()
    assert bits_equal(split, actual[1])
    for ours, wanted in zip(actual, exact):
        assert 0.5 < wanted.square().mean().sqrt() < 2
        assert ours.dtype == torch.bfloat16
        assert_tier(ours, wanted, "gradient_accuracy")
        assert (ours != wanted.bfloat16()).double().mean() <= 0.01


def test_strided_gradient(roundings, width, eps):
    """The gradient of a sum is one stored value with strides of zero."""
    hidden, weight = make_inputs(4, width)
    fn = partial(NORMS[roundings], eps=eps)
    ones = torch.ones_like(hidden)
    dense = run_backward(fn, hidden, weight, ones)
    # A kernel that reads the gradient as contiguous finds zeros.
    ones[1:] = 0
    strided = run_backward(fn, hidden, weight, ones[:1, :1].expand_as(hidden))
    assert all(map(bits_equal, strided, dense))


def test_row_counts(roundings, width, eps):
    """A row has the same bits as a vector, in any batch and with a head axis."""
    hidden, weight = make_inputs(4096, width)
    grad = hidden.flip(0)
    grad[2048:] = 0  # padding
    fn = partial(NORMS[roundings], eps=eps)
    output, dx, dw = run_backward(fn, hidden, weight, grad)
    for rows in (0, slice(0, 1), slice(5, 12), slice(100, 1100)):
        part = run_backward(fn, hidden[rows], weight, grad[rows])
        assert bits_equal(part[0], output[rows]) and bits_equal(part[1], dx[rows])
    empty = run_backward(fn, hidden[:0], weight, grad[:0])
    assert empty[0].shape == empty[1].shape == (0, width) and not empty[2].any()
    batch = [value[:2048].view(2, 64, 16, width) for value in (hidden, grad, output, dx)]
    batched = run_backward(fn, batch[0], weight, batch[1])
    assert all(map(bits_equal, batched, (*batch[2:], dw)))


def test_reduction_order(roundings, width, eps):
    """FP32 sums the weight gradient in the same order with padding and with split contributions."""
    hidden = torch.full((64, width), 16, dtype=torch.bfloat16, device="cuda")
    grad = torch.zeros_like(hidden)
    rows = [0, 17, 18]
    grad[rows] = torch.tensor([[2], [-255 / 256], [5 * 2**-26]], dtype=grad.dtype, device="cuda")
    weight = torch.ones_like(hidden[0])
    fn = partial(NORMS[roundings], eps=eps)
    active = hidden[rows], weight, grad[rows]
    values = (
        run_backward(fn, hidden, weight, grad)[2],
        run_backward(fn, *active)[2],
        reduce_rows_fp32(split_contributions(roundings, eps, *active)).bfloat16(),
    )
    assert all((value == 1.0078125).all() for value in values)


def test_contribution_rows(roundings, width, eps):
    """From width 2,048 on, the order of this FP32 sum matters. It does not depend on the batch."""
    hidden = torch.ones(16, width, dtype=torch.bfloat16, device="cuda")
    hidden[0] = 0
    hidden[0, 0], hidden[0, 1], hidden[0, 128::128] = 32, 5.3125, 7 / 1024
    weight, grad = hidden[1], hidden.flip(0)
    # The same rows with a head axis and other strides.
    strided, heads = (x.T.contiguous().T.unflatten(0, (4, 4)) for x in (hidden, grad))
    fn = NORMS[roundings].parameter_vjp_contributions_fp32
    together = fn(x=strided, weight=weight, grad_output=heads, eps=eps)["weight"]
    split = split_contributions(roundings, eps, hidden, weight, grad)
    assert bits_equal(together.flatten(0, 1), split)


def test_frozen_weight(roundings, width, eps, monkeypatch):
    """The rows are summed once for a trained weight, and not at all for a frozen one."""
    sums = Mock(wraps=reduce_rows_fp32)
    monkeypatch.setattr(rmsnorm, "reduce_rows_fp32", sums)
    hidden, weight = make_inputs(16, width)
    grad = hidden.flip(0)
    dx = run_backward(partial(NORMS[roundings], eps=eps), hidden, weight, grad)[1]
    sums.assert_called_once()
    kernel_ids = [
        "rl_engine.backends.shared.triton.norm.rmsnorm._rmsnorm_bwd_dx_kernel",
        "rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32",
    ]
    assert snapshot_backward_runtime()["rms_norm"]["kernel_ids"] == kernel_ids
    hidden.requires_grad_()
    NORMS[roundings](hidden, weight, eps=eps).backward(grad)
    sums.assert_called_once()
    assert snapshot_backward_runtime()["rms_norm"]["kernel_ids"] == kernel_ids[:1]
    assert bits_equal(hidden.grad, dx)
    # A trained weight with a frozen input still records the row reduction.
    NORMS[roundings](hidden[:2].detach(), weight.clone().requires_grad_(), eps=eps).backward(
        grad[:2]
    )
    expected = kernel_ids if roundings == 1 else kernel_ids[1:]
    assert snapshot_backward_runtime()["rms_norm"]["kernel_ids"] == expected
