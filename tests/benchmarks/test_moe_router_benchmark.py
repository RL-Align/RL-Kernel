# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU checks for the MoE router benchmark's workloads and accuracy gate, not timing."""

import json

import pytest
import torch

from benchmarks.operators.moe.benchmark_moe_router import (
    MODES,
    _check_accuracy,
    _make_workload,
    _markdown,
    _slots,
    build_arg_parser,
    main,
    plain_route,
    run_benchmark,
)
from rl_engine.reference.moe.router import NativeMoERouterOp

REFERENCE = _slots(NativeMoERouterOp())


def _inputs():
    generator = torch.Generator().manual_seed(642)
    return torch.randn(5, 16, generator=generator), torch.randn(5, 4, generator=generator)


def test_dry_run_needs_no_gpu(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["benchmark", "--dry-run", "--tokens", "1", "7"])
    main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["shapes"] == [[1, 256], [7, 256]]
    assert plan["measured"] is False


def test_cpu_measurements_are_rejected():
    args = build_arg_parser().parse_args(["--device", "cpu"])
    with pytest.raises(RuntimeError, match="real CUDA GPU"):
        run_benchmark(args)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", (plain_route, REFERENCE))
def test_workloads_can_repeat(route, mode):
    logits, grad_weights = _inputs()
    workload = _make_workload(route, logits, 4, grad_weights, mode)
    assert workload() is None
    assert workload() is None
    assert not logits.requires_grad


def test_plain_router_does_the_same_job():
    # Random FP32 logits have no ties, so both routers must pick the same experts.
    logits, grad_weights = _inputs()
    assert _check_accuracy(plain_route, logits, 4, grad_weights)["checked_tokens"] == 5


def test_accuracy_gate_rejects_wrong_results():
    logits, grad_weights = _inputs()

    def wrong_ids(x, top_k):
        ids, weights = REFERENCE(x, top_k)
        return ids.flip(1), weights

    def wrong_weights(x, top_k):
        ids, weights = REFERENCE(x, top_k)
        return ids, weights + 0.1

    def wrong_gradient(x, top_k):
        ids, weights = REFERENCE(x, top_k)
        return ids, 2 * weights - weights.detach()

    for route in (wrong_ids, wrong_weights, wrong_gradient):
        with pytest.raises(AssertionError):
            _check_accuracy(route, logits, 4, grad_weights)


def test_markdown_has_one_row_per_result():
    env = dict.fromkeys(
        "gpu torch runtime git_commit num_experts top_k inputs timer warmup repeat".split(), "x"
    )
    row = {"tokens": 1, "mode": "forward", "provider": "cuda", "median_us": 2.0, "std_us": None}
    report = {"environment": env, "results": [{**row, "peak_extra_mib": 0.5}]}
    assert "| 1 | forward | cuda | 2.0 | n/a | 0.500 |" in _markdown(report)
