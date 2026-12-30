# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Planning, correctness gate, and CUDA performance checks for row 09 attention."""

from __future__ import annotations

import json

import pytest
import torch

from benchmarks.operators.attention import benchmark_unmasked_self_attention as bench


def test_parse_args_and_dry_run_plan(capsys):
    argv = [
        "--dry-run",
        "--batch",
        "1",
        "2",
        "--head-dim",
        "72",
        "64",
        "--iters",
        "2",
        "--rounds",
        "1",
    ]
    args = bench.parse_args(argv)
    plan = bench.case_plan(args)
    assert plan["providers"] == ["fa4_op", "fa4_direct", "fa4_public", "sdpa_efficient"]
    assert plan["metrics"] == ["forward"]
    assert len(plan["cases"]) == 4
    assert plan["cases"][0] == {"batch": 1, "heads": 16, "seq": 256, "head_dim": 72}
    returned = bench.main(argv)
    payload = json.loads(capsys.readouterr().out)
    assert returned == payload == plan


@pytest.mark.parametrize(
    "argv",
    [
        ["--batch", "0"],
        ["--head-dim", "-1"],
        ["--heads", "0"],
        ["--seq", "0"],
        ["--warmup", "0"],
        ["--iters", "0"],
        ["--rounds", "0"],
        ["--batch", "1", "1"],
        ["--head-dim", "72", "72"],
    ],
)
def test_reject_invalid_plan(argv):
    with pytest.raises(SystemExit):
        bench.parse_args(argv)


def test_bitwise_gate_rejects_value_and_dtype_changes():
    expected = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    bench.assert_bits(expected.clone(), expected, "same")
    with pytest.raises(AssertionError, match="bits differ"):
        bench.assert_bits(expected + 1, expected, "value")
    with pytest.raises(AssertionError, match="shape/dtype mismatch"):
        bench.assert_bits(expected.float(), expected, "dtype")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="row 09 attention benchmark needs CUDA")
def test_pi05_attention_forward_and_direct_path_speedup():
    result = bench.benchmark_case(
        batch=2,
        heads=16,
        seq=256,
        head_dim=72,
        seed=1538,
        warmup=20,
        iters=50,
        rounds=3,
    )
    assert result["max_abs_error_vs_fp32"] > 0
    assert result["speedups"]["direct_vs_public"] >= 1.05, result
