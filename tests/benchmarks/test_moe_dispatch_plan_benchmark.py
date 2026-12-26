# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Exercise dispatch benchmark inputs and exact integer checks without an accelerator."""

from dataclasses import replace

import pytest
import torch

from benchmarks.operators.moe.benchmark_dispatch_plan import (
    _check_exact,
    _make_ids,
    build_arg_parser,
    run_benchmark,
)
from rl_engine.reference.moe.dispatch_plan import PyTorchMoEDispatchPlanOp


def test_plan_and_gpu_requirement():
    parser = build_arg_parser()
    report = run_benchmark(parser.parse_args(["--dry-run"]))
    assert not report["measured"]
    assert report["settings"]["top_k"] == 8
    assert report["settings"]["experts"] == 256
    with pytest.raises(RuntimeError, match="real CUDA or ROCm GPU"):
        run_benchmark(parser.parse_args(["--device", "cpu"]))
    with pytest.raises(ValueError, match="distinct experts"):
        run_benchmark(parser.parse_args(["--dry-run", "--experts", "2"]))


def test_routing_patterns():
    experts = torch.tensor([2, 0, 3, 1])
    op = PyTorchMoEDispatchPlanOp()
    balanced = _make_ids(8, 2, experts, "balanced")
    skewed = _make_ids(8, 2, experts, "skewed")
    assert op(balanced, 4).expert_counts.tolist() == [4, 4, 4, 4]
    assert op(skewed, 4).expert_counts.tolist() == [8, 0, 8, 0]


def test_preflight_detects_unit_error_above_fp32_precision():
    plan = PyTorchMoEDispatchPlanOp()(torch.tensor([[0]]), 1)
    expected = replace(plan, slot_to_row=torch.tensor([[2**24]]))
    actual = replace(plan, slot_to_row=torch.tensor([[2**24 + 1]]))
    with pytest.raises(RuntimeError, match="slot_to_row"):
        _check_exact(expected, actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or ROCm GPU")
def test_gpu_benchmark():
    pytest.importorskip("triton")
    args = build_arg_parser().parse_args(["--tokens", "17", "--warmup", "1", "--repeat", "3"])
    results = run_benchmark(args)["results"]
    assert {row["routing"] for row in results} == {"balanced", "skewed"}
    for row in results:
        reference = row["pytorch"]["median_us"]
        candidate = row["triton"]["median_us"]
        assert reference > 0 and candidate > 0
        assert row["pytorch_over_triton"] == reference / candidate
