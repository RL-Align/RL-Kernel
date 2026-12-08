# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Compare the compiled INNER_TREE helper with its eager reference."""

from importlib import import_module

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering
from rl_engine.reference.reduction import ordered as torch_ordered

triton = pytest.importorskip("triton")
tl = import_module("triton.language")
triton_ordered = import_module("rl_engine.backends.shared.triton.reduction.ordered")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required"),
]


@triton.jit
def _weighted_add(left, right):
    return (left + 2 * right).to(left.dtype)


@triton.jit
def _reduce_tile(
    input_ptr,
    output_ptr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    AXIS: tl.constexpr,
    CAST_FP32: tl.constexpr,
    CUSTOM: tl.constexpr,
    ORDER: tl.constexpr,
):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    values = tl.load(input_ptr + rows[:, None] * ROW_STRIDE + cols[None, :] * COL_STRIDE)
    if CAST_FP32:
        values = values.to(tl.float32)
    if CUSTOM:
        result = triton_ordered.reduce(values, AXIS, _weighted_add, reduction_ordering=ORDER)
    else:
        result = triton_ordered.sum(values, AXIS, reduction_ordering=ORDER)
    if AXIS is None:
        tl.store(output_ptr, result)
    elif AXIS == 0:
        tl.store(output_ptr + cols, result)
    else:
        tl.store(output_ptr + rows, result)


@pytest.mark.parametrize("axis", [-1, 0, None])
@pytest.mark.parametrize(
    "dtype,cast_fp32", [(torch.float32, False), (torch.bfloat16, False), (torch.bfloat16, True)]
)
def test_inner_tree_compiled_sum_matches_reference(axis, dtype, cast_fp32):
    """Exercise both layout directions and a caller-requested FP32 accumulation."""
    source = torch.tensor(
        [[1e8, 1, -1e8, 1], [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
        dtype=torch.float32,
        device="cuda",
    ).to(dtype)
    input = torch.empty((4, 8), dtype=source.dtype, device="cuda")[:, ::2]
    input.copy_(source)
    values = input.to(torch.float32) if cast_fp32 else input
    expected = torch_ordered.sum(values, axis, ReductionOrdering.INNER_TREE.value)
    actual = torch.empty_like(expected)
    _reduce_tile[(1,)](
        input,
        actual,
        *input.stride(),
        4,
        4,
        axis,
        cast_fp32,
        False,
        ReductionOrdering.INNER_TREE.value,
    )
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))


def test_inner_tree_compiled_custom_combiner():
    """A noncommutative combiner sees the canonical left and right operands."""

    def combine(left, right):
        return left + 2 * right

    input = torch.tensor([[1, 2, 4, 8]], dtype=torch.float32, device="cuda")
    expected = torch_ordered.reduce(input, -1, combine, ReductionOrdering.INNER_TREE.value)
    actual = torch.empty_like(expected)
    _reduce_tile[(1,)](
        input,
        actual,
        *input.stride(),
        1,
        4,
        -1,
        False,
        True,
        ReductionOrdering.INNER_TREE.value,
    )
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    "length,axis", [(1, -1), (1, None), (5, -1), (255, -1), (256, -1), (257, -1), (513, -1)]
)
def test_inner_tree_matches_reference_on_prepared_singleton_and_padded_row(length, axis):
    """Preserve singleton bits and use identical tile padding on both backends."""
    width = triton.next_power_of_2(length)
    pattern = [1024.0, 1.0, -1024.0, 1.0]
    values = [-0.0] if length == 1 else [pattern[i % len(pattern)] for i in range(length)]
    values += [0.0] * (width - length)
    input = torch.tensor([values], dtype=torch.bfloat16, device="cuda")
    expected = torch_ordered.sum(input, axis, ReductionOrdering.INNER_TREE.value)
    actual = torch.empty_like(expected)
    _reduce_tile[(1,)](
        input,
        actual,
        *input.stride(),
        1,
        width,
        axis,
        False,
        False,
        ReductionOrdering.INNER_TREE.value,
    )
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
