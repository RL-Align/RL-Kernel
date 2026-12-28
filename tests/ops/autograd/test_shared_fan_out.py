# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``fan_out``: the gradients of all blocks add up in block order, in FP32, with one rounding.

The expected gradient is a left fold over the blocks, written here, and its FP64 sum.
"""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.autograd import shared_fan_out
from rl_engine.ops.autograd.shared_fan_out import fan_out

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
BLOCKS, SHAPE = 32, (3, 16384)
SHUFFLED = torch.randperm(BLOCKS, generator=torch.Generator().manual_seed(7)).tolist()
ORDERS = {"forwards": range(BLOCKS), "backwards": range(BLOCKS)[::-1], "shuffled": SHUFFLED}
TIER = resolve_tolerance(
    load_contract(), judgment="gradient_accuracy", op_class="elementwise", dtype="bfloat16"
)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return request.param


def draw(seed, *shape, dtype=BF16):
    """Drawn on the CPU, so that every card gets the same values."""
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def block_gradients(case):
    """RMS 1 in the sum. "cancel": blocks 0 and 1 hold a large term that only this order removes."""
    grads = draw(1, BLOCKS, *SHAPE, dtype=FP32) * BLOCKS**-0.5
    if case == "cancel":
        grads[0] = 2.0**20 * draw(2, *SHAPE)
        grads[1] = -grads[0]
    return grads.to(BF16)


def fold(grads, order):
    total = torch.zeros_like(grads[0], dtype=FP32)
    for block in order:
        total = total + grads[block].float()
    return total


def ratio(actual, expected):
    """Largest error as a share of the tier. A value that is not finite is infinitely wrong."""
    assert (actual.dtype, expected.dtype) == (BF16, FP64) and actual.shape == expected.shape
    if not (actual.isfinite().all() and expected.isfinite().all()):
        return float("inf")
    limit = TIER.atol + TIER.rtol * expected.abs()
    return ((actual.to(FP64) - expected).abs() / limit).max().item()


def gradient(split, grads, order, reentrant=None):
    """The gradient of the shared value. The blocks run in ``order``; block i gives grads[i]."""
    value = draw(3, *SHAPE).to(grads.device).requires_grad_()
    parts, state = split(value), torch.zeros_like(value)

    def block(state, part, grad):
        return state + part * grad

    for i in order:
        if reentrant is None:
            state = block(state, parts[i], grads[i])
        else:
            state = checkpoint(block, state, parts[i], grads[i], use_reentrant=reentrant)
    state.backward(torch.ones_like(state))
    return value.grad


def plain(value):
    return (value,) * BLOCKS


def ordered(value):
    return fan_out(value, BLOCKS)


@pytest.mark.parametrize("case", ["random", "cancel"])
def test_order(device, case):
    """The same bits for every order in which the blocks run, with and without checkpointing."""
    grads = block_gradients(case).to(device)
    in_order, reverse = fold(grads, range(BLOCKS)), fold(grads, range(BLOCKS)[::-1])
    exact = grads.to(FP64).sum(0)
    assert not torch.equal(in_order, reverse)

    for name, order in ORDERS.items():
        for reentrant in (None, False, True):
            actual = gradient(ordered, grads, order, reentrant)
            assert actual.dtype == BF16
            assert torch.equal(actual, in_order.to(BF16)), (name, reentrant)
    leaf = draw(3, *SHAPE).to(device).requires_grad_()
    (graph,) = torch.autograd.grad(ordered(leaf), leaf, tuple(grads), create_graph=True)
    assert torch.equal(graph, actual)
    assert ratio(actual, exact) <= 1
    print(f"{device} {case}: fan_out x {ratio(actual, exact):.3f} of the tier")

    nan = torch.full_like(actual, float("nan")).where(torch.arange(SHAPE[1]).to(device) == 5, 0)
    wrong = {"zeros": actual * 0, "half": actual * 0.5, "+10 %": actual * 1.1, "NaN": actual + nan}
    for name, value in wrong.items():
        assert ratio(value, exact) > 1, name
    assert ratio(actual, exact + nan) > 1

    runs = {name: gradient(plain, grads, order) for name, order in ORDERS.items()}
    for name in ("backwards", "shuffled"):
        assert not torch.equal(runs[name], runs["forwards"]), name
    for name, value in runs.items():
        print(f"plain autograd, {name}: x {ratio(value, exact):.2f} of the tier")
    if case == "cancel":  # here the order is seen in BF16 too
        assert ratio(reverse.to(BF16), exact) > 1
        assert ratio(runs["forwards"], exact) > 1


@pytest.mark.parametrize("dtype", [BF16, FP32])
def test_left_fold(device, dtype):
    """The sum is an FP32 left fold from block 0. Every other sum gives other bits here."""
    if dtype == FP32:  # the last bits show the order
        grads = draw(4, BLOCKS, *SHAPE, dtype=FP32)
    else:  # half a BF16 step above a random value; the fold loses the small terms after it
        grads = torch.full((BLOCKS, *SHAPE), 2.0**-26, dtype=BF16)
        grads[0] = 1 + torch.randint(128, SHAPE, generator=torch.Generator().manual_seed(5)) / 128
        grads[1] = 2.0**-8
    grads = grads.to(device)
    value = draw(3, *SHAPE, dtype=dtype).to(device).requires_grad_()
    for create_graph in (False, True):
        (actual,) = torch.autograd.grad(
            ordered(value), value, tuple(grads), create_graph=create_graph
        )
        assert actual.dtype == dtype
        assert torch.equal(actual, fold(grads, range(BLOCKS)).to(dtype)), create_graph
    wrong = {
        "backwards": fold(grads, range(BLOCKS)[::-1]),
        "sum": grads.float().sum(0),
        "FP64": grads.to(FP64).sum(0),
    }
    for name, value in wrong.items():
        assert not torch.equal(actual, value.to(dtype)), name


def test_second_derivative(device, monkeypatch):
    """Right although the compiled reduction, stood in for here, returns a sum without a graph."""
    reduce = shared_fan_out.reduce_rows_fp32
    monkeypatch.setattr(shared_fan_out, "reduce_rows_fp32", lambda rows: reduce(rows).detach())
    value = draw(3, *SHAPE, dtype=FP32).to(device).requires_grad_()

    def first(**kwargs):
        # The last term keeps a graph alive, so that a missing one raises no error.
        cubes = [(i + 1) * part.pow(3).sum() for i, part in enumerate(fan_out(value, 3))]
        return torch.autograd.grad(sum(cubes) + value.pow(2).sum(), value, **kwargs)[0]

    grad = first(create_graph=True)
    assert torch.equal(grad, first())
    (actual,) = torch.autograd.grad(grad.sum(), value)
    torch.testing.assert_close(actual, 36 * value.detach() + 2)


def test_values_and_partial_use(device):
    """Each output has the value of the input, and a block that is not used adds nothing."""
    grads = block_gradients("random").to(device)
    value = draw(3, *SHAPE).to(device)
    parts = fan_out(value, BLOCKS)
    assert isinstance(parts, tuple) and len(parts) == BLOCKS
    assert not any(part.requires_grad for part in parts)
    assert all(part.dtype == BF16 and torch.equal(part, value) for part in parts)
    assert all(part.data_ptr() == value.data_ptr() for part in parts)  # no copy for each block

    assert torch.equal(gradient(ordered, grads, [30, 2]), fold(grads, [2, 30]).to(BF16))
    only = gradient(lambda x: fan_out(x, 1), grads, [0])
    assert torch.equal(only, grads[0])


def test_refused_inputs(device):
    value = draw(3, *SHAPE).to(device)
    for count in (0, -1):
        with pytest.raises(ValueError):
            fan_out(value, count)
    for wrong, count in ((value.to(FP64), 2), (value.int(), 2), (value, 2.0), (value, True)):
        with pytest.raises(TypeError):
            fan_out(wrong, count)
