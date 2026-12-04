# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Real-device framework checks and strict conformance tests for each strategy."""

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    from rl_engine.backends.shared.triton.reduction import ordered

    @triton.jit
    def _tile_sum(
        x, out, ROWS: tl.constexpr, COLS: tl.constexpr, AXIS: tl.constexpr, ORDER: tl.constexpr
    ):
        offsets = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
        tile = tl.load(x + offsets)
        result = ordered.sum(tile * tile, axis=AXIS, reduction_ordering=ORDER)
        if AXIS is None:
            tl.store(out, result)
        elif AXIS == 0:
            tl.store(out + tl.arange(0, COLS), result)
        else:
            tl.store(out + tl.arange(0, ROWS), result)


pytestmark = [
    pytest.mark.ws1,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"),
]


@pytest.fixture(params=list(ReductionOrdering), ids=lambda order: order.name)
def order(request):
    return request.param.value


def assert_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    # Flatten scalars before reinterpreting the storage; equal() alone loses signed zero.
    assert torch.equal(
        actual.contiguous().reshape(-1).view(torch.uint8),
        expected.contiguous().reshape(-1).view(torch.uint8),
    )


@pytest.mark.parametrize("op", ["sum", "add", "mul", "sub"])
def test_empty_and_singleton(order, op):
    from benchmarks.operators.reduction.workload import torch_rows, triton_rows

    x = torch.empty((2, 0), device="cuda")
    for kwargs in ({}, {"empty_value": None}):
        with pytest.raises(ValueError, match="empty_value"):
            triton_rows(x, op, order, **kwargs)
    for value in (-0.0, 7):
        assert_bits(
            triton_rows(x, op, order, empty_value=value),
            torch_rows(x, op, order, empty_value=value),
        )
    assert_bits(triton_rows(x.T, op, order), torch_rows(x.T, op, order))
    leaves = torch.tensor([[-0.0], [2.0]], device="cuda")
    assert_bits(triton_rows(leaves, op, order, empty_value=7), torch_rows(leaves, op, order))


def test_conformance(order):
    """The accepting PR for each multi-element tree must pass this case without an xfail."""
    from benchmarks.operators.reduction.workload import make_rows, torch_rows, triton_rows

    distinguishing = torch.tensor([[1e8, 1, -1e8, 1]], device="cuda")
    assert_bits(
        triton_rows(distinguishing, ordering=order), torch_rows(distinguishing, ordering=order)
    )
    for length in (1, 5, 255, 256, 257, 513):
        for op in ("sum", "add", "mul", "sub"):
            for dtype in (torch.float32, torch.bfloat16):
                x = make_rows(3, length, "strided", op, device="cuda", dtype=dtype)
                expected = torch_rows(x, op, order)
                actual = triton_rows(x, op, order)
                assert_bits(actual, expected)
                assert_bits(triton_rows(x.contiguous(), op, order, empty_value=9), expected)
                # Score row A on its own, then in the middle of [B, A, C].
                with torch.inference_mode():
                    assert_bits(triton_rows(x[1:2], op, order), actual[1:2])
                assert_bits(triton_rows(x, op, order, split_load=True), expected)


@pytest.mark.parametrize("shape,axis", [((1, 1), None), ((1, 4), 0), ((4, 1), -1)])
def test_fused_singleton_axes(order, shape, axis):
    from rl_engine.reference.reduction import ordered as torch_ordered

    x = torch.arange(shape[0] * shape[1], device="cuda", dtype=torch.float32).reshape(shape)
    expected = torch_ordered.sum(x * x, axis, order)
    out = torch.empty_like(expected)
    _tile_sum[(1,)](x, out, *shape, axis, order, enable_fp_fusion=False)
    assert_bits(out, expected)


def test_backward_and_rollout(order):
    from benchmarks.operators.reduction.workload import torch_rows, triton_rows

    class ScaleRows(torch.autograd.Function):
        @staticmethod
        def forward(ctx, values, weights):
            ctx.save_for_backward(values)
            return values * weights[:, None]

        @staticmethod
        def backward(ctx, grad_output):
            (values,) = ctx.saved_tensors
            return None, triton_rows(values * grad_output, ordering=order)

    # The weight gradient and inference receive the same per-row contributions.
    values = torch.tensor([[-0.0], [3.0]], device="cuda")
    weights = torch.ones(2, device="cuda", requires_grad=True)
    ScaleRows.apply(values, weights).sum().backward()
    with torch.inference_mode():
        rollout = triton_rows(values, ordering=order)
    assert_bits(weights.grad, rollout)
    assert_bits(rollout, torch_rows(values, ordering=order))


def test_benchmark_providers_and_native_loads():
    from benchmarks.operators.reduction.benchmark_ordered_reduction import measurements
    from benchmarks.operators.reduction.workload import make_rows, triton_rows

    x = make_rows(3, 5, "strided", "sum", device="cuda")
    providers = [(p, o) for p, o, _ in measurements(x, "sum")]
    ordered_pairs = [(p, order.value) for order in ReductionOrdering for p in ("triton", "pytorch")]
    assert providers == [("tl.sum", None), ("torch.sum", None), *ordered_pairs]
    assert [(p, o) for p, o, _ in measurements(x, "mul")] == ordered_pairs
    assert_bits(triton_rows(x, "native", split_load=True), triton_rows(x, "native"))
