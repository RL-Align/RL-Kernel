# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from enum import Enum
from unittest.mock import Mock, call

import pytest
import torch

from benchmarks.operators.reduction.benchmark_ordered_reduction import (
    benchmark_inputs,
    run_benchmark,
)
from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

pytestmark = pytest.mark.unit


class _ExampleOrdering(str, Enum):
    """Exercise multi-strategy dispatch while the production registry is empty."""

    FIRST = "first"
    SECOND = "second"


@pytest.mark.parametrize(("operation", "padding"), [("sum", 0), ("mul", 1)])
def test_benchmark_inputs_share_values_across_layouts(operation, padding):
    inputs = {
        (length, x.shape[0], x.dtype, x.stride(-1)): x for length, x in benchmark_inputs(operation)
    }
    for length, width in [(255, 256), (256, 256), (257, 512), (513, 1024), (4096, 4096)]:
        batch = inputs[length, 32, torch.bfloat16, 1]
        assert batch.shape == (32, width)
        assert (batch[:, length:] == padding).all()
        values = batch[:, :length]
        assert values.min() < padding < values.max()
        for rows in (1, 32):
            for dtype in (torch.bfloat16, torch.float32):
                expected = batch[:rows].to(dtype)
                for stride in (1, 2):
                    assert torch.equal(inputs[length, rows, dtype, stride], expected)


@pytest.mark.parametrize("operation", ["sum", "add", "mul", "sub"])
@pytest.mark.parametrize(
    ("options", "expected_orders"),
    [({}, ReductionOrdering), ({"orderings": _ExampleOrdering}, _ExampleOrdering)],
    ids=["registered", "injected"],
)
def test_benchmark_visits_both_backends_for_each_strategy(operation, options, expected_orders):
    providers = {name: Mock() for name in ("tl.sum", "torch.sum", "triton", "pytorch")}
    barrier = Mock()
    samples = run_benchmark(
        operation, providers, synchronize=barrier, warmup=1, repeats=2, **options
    )

    for name in ("tl.sum", "torch.sum"):
        if operation in ("sum", "add"):
            assert providers[name].call_args_list == [call()] * 3
            assert len(samples[name, None]) == 2
        else:
            providers[name].assert_not_called()
            assert (name, None) not in samples

    for name in ("triton", "pytorch"):
        expected_calls = []
        for order in expected_orders:
            expected_calls.extend([call(reduction_ordering=order.value)] * 3)
            assert len(samples[name, order.value]) == 2
        assert providers[name].call_args_list == expected_calls
    assert barrier.call_count == len(samples) * 3


@pytest.mark.parametrize("operation", ["sum", "sub"])
def test_empty_rows_return_before_launch(operation):
    pytest.importorskip("triton.runtime.jit")
    from benchmarks.operators.reduction.workload import triton_rows

    x = torch.empty(2, 0, requires_grad=True)
    with pytest.raises(ValueError, match="empty_value"):
        triton_rows(x, operation)
    result = triton_rows(x, operation, empty_value=7)
    assert result.tolist() == [7.0, 7.0]
    result.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert triton_rows(x.T, operation).shape == (0,)
