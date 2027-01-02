# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The benchmark can plan on CPU and must check bitwise agreement before timing."""

import pytest
import torch

from benchmarks.operators.moe.benchmark_fixed_slot_combine import (
    _check_outputs,
    build_arg_parser,
    run_benchmark,
)
from rl_engine.reference.moe.fixed_slot_combine import PyTorchFixedSlotCombineOp


def test_default_plan_includes_large_token_counts():
    """Check the whole sweep without allocating the largest expert buffer in CPU CI."""
    args = build_arg_parser().parse_args(["--dry-run"])
    report = run_benchmark(args)
    token_counts = [1, 32, 512, 4096, 8192, 16384, 32768]
    assert report["shapes"] == [[tokens, 8, 2048] for tokens in token_counts]
    assert not report["measured"]


def test_dry_run_needs_no_accelerator():
    args = build_arg_parser().parse_args(["--dry-run", "--tokens", "1", "7"])
    report = run_benchmark(args)
    assert report["shapes"] == [[1, 8, 2048], [7, 8, 2048]]
    assert not report["measured"]


def test_rejects_cpu_timing():
    args = build_arg_parser().parse_args(["--device", "cpu"])
    with pytest.raises(RuntimeError, match="real CUDA or ROCm GPU"):
        run_benchmark(args)


def test_accuracy_preflight_detects_a_lost_zero_sign():
    inputs = {
        "expert_outputs": torch.full((8, 1), -0.0),
        "gate_weights": torch.full((1, 8), 0.125),
        "slot_to_row": torch.arange(8).view(1, 8),
    }
    reference = PyTorchFixedSlotCombineOp()
    _check_outputs(reference, reference, inputs)
    with pytest.raises(RuntimeError, match="bitwise"):
        _check_outputs(reference, lambda **kwargs: torch.zeros(1, 1), inputs)


def test_accuracy_preflight_rejects_strided_output():
    """A strided candidate can hold the same values while violating the output contract."""
    inputs = {
        "expert_outputs": torch.ones(16, 3),
        "gate_weights": torch.full((2, 8), 0.125),
        "slot_to_row": torch.arange(16).view(2, 8),
    }
    reference = PyTorchFixedSlotCombineOp()
    with pytest.raises(RuntimeError, match="bitwise"):
        _check_outputs(reference, lambda **kwargs: torch.ones(3, 2).T, inputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or ROCm GPU")
def test_gpu_timing_and_ratio():
    pytest.importorskip("triton")
    args = build_arg_parser().parse_args(
        ["--tokens", "3", "--hidden", "257", "--warmup", "1", "--repeat", "3", "--dtype", "fp32"]
    )
    result = run_benchmark(args)["results"][0]
    reference = result["pytorch"]["median_us"]
    candidate = result["triton"]["median_us"]
    assert reference > 0 and candidate > 0
    assert result["pytorch_over_triton"] == reference / candidate
