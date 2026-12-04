# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from unittest.mock import Mock, call

import pytest

from benchmarks.operators.reduction.benchmark_ordered_reduction import run_benchmark
from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("operation", ["sum", "add", "mul", "sub"])
def test_benchmark_visits_both_backends_for_each_strategy(operation):
    providers = {name: Mock() for name in ("tl.sum", "torch.sum", "triton", "pytorch")}
    barrier = Mock()
    samples = run_benchmark(operation, providers, synchronize=barrier, warmup=1, repeats=2)

    for name in ("tl.sum", "torch.sum"):
        if operation in ("sum", "add"):
            assert providers[name].call_args_list == [call()] * 3
            assert len(samples[name, None]) == 2
        else:
            providers[name].assert_not_called()
            assert (name, None) not in samples

    for name in ("triton", "pytorch"):
        expected_calls = []
        for order in ReductionOrdering:
            expected_calls.extend([call(reduction_ordering=order.value)] * 3)
            assert len(samples[name, order.value]) == 2
        assert providers[name].call_args_list == expected_calls
    assert barrier.call_count == len(samples) * 3


def test_strategy_pr_can_benchmark_one_ordering():
    selected = ReductionOrdering.LEFT_FOLD
    providers = {"triton": Mock(), "pytorch": Mock()}
    samples = run_benchmark("mul", providers, synchronize=Mock(), orderings=[selected], repeats=1)
    assert list(samples) == [("triton", selected.value), ("pytorch", selected.value)]
