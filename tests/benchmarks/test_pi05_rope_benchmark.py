# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Planning, correctness gate, and CUDA performance checks for pi0.5 RoPE."""

from __future__ import annotations

import json

import pytest
import torch

from benchmarks.operators.rope import benchmark_pi05_rope as bench


def test_parse_args_and_dry_run_plan(capsys):
    argv = [
        "--dry-run",
        "--batch",
        "1",
        "2",
        "--heads",
        "8",
        "1",
        "--iters",
        "2",
        "--rounds",
        "1",
    ]
    args = bench.parse_args(argv)
    plan = bench.case_plan(args)
    assert plan["providers"] == ["triton", "rlinf_eager"]
    assert plan["metrics"] == ["forward", "backward", "fresh_fwd_bwd"]
    assert len(plan["cases"]) == 4
    assert plan["cases"][0] == {
        "batch": 1,
        "seq": 968,
        "heads": 8,
        "head_dim": 256,
        "theta": 10_000.0,
    }
    returned = bench.main(argv)
    payload = json.loads(capsys.readouterr().out)
    assert returned == payload == plan


@pytest.mark.parametrize(
    "argv",
    [
        ["--batch", "0"],
        ["--heads", "-1"],
        ["--seq", "0"],
        ["--head-dim", "0"],
        ["--iters", "0"],
        ["--rounds", "0"],
        ["--theta", "0"],
        ["--batch", "1", "1"],
        ["--heads", "8", "8"],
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pi0.5 RoPE benchmark needs CUDA")
def test_pi05_rope_bytewise_checks():
    result = bench.benchmark_case(
        batch=2,
        seq=968,
        heads=8,
        head_dim=256,
        theta=10_000.0,
        seed=1538,
        warmup=10,
        iters=50,
        rounds=3,
    )
    assert result["shape"] == {
        "batch": 2,
        "seq": 968,
        "heads": 8,
        "head_dim": 256,
    }
