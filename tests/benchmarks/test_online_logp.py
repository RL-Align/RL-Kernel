# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import sys

import pytest
import torch

from benchmarks.operators.logprob import benchmark_online_logp as bench


@pytest.mark.parametrize("stride", [1, 4])
@pytest.mark.parametrize("strided", [False, True])
def test_chunked_reference(monkeypatch, stride, strided):
    # Force several chunks and a short tail, even on CPU.
    monkeypatch.setattr(bench, "_REFERENCE_ELEMENTS", 2 * 13)
    logits = torch.randn(13, 19, dtype=torch.bfloat16).T
    if not strided:
        logits = logits.contiguous()
    ids = torch.arange(19) % 13
    expected = torch.log_softmax(logits.float(), -1)[torch.arange(19), ids]
    expected[torch.arange(19) % stride != 0] = 0
    torch.testing.assert_close(bench._reference(logits, ids, stride), expected)


def test_plan_only(monkeypatch, tmp_path):
    path = tmp_path / "plan.jsonl"
    monkeypatch.setattr(sys, "argv", ["bench", "--plan-only", "--output", str(path)])
    monkeypatch.setattr(bench, "_measure", lambda *a: pytest.fail("unexpected measurement"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: pytest.fail("unexpected CUDA query"))
    bench.main()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 6
    assert {r["rows"] for r in records} == {8192, 16384, 32768}
    assert all(r["status"] == "planned" and r["workspace_bytes"] == 0 for r in records)
    assert records[-1]["total_bytes"] == (8 << 30) + (256 << 20) + 32768 * 14


def test_insufficient_budget_before_allocation(monkeypatch, tmp_path):
    path = tmp_path / "budget.jsonl"
    monkeypatch.setattr(
        sys, "argv", ["bench", "--strided", "--budget-mib", "5000", "--output", str(path)]
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (4 << 30, 16 << 30))
    monkeypatch.setattr(bench, "_measure", lambda *a: pytest.fail("unexpected allocation"))
    with pytest.raises(SystemExit, match="1"):
        bench.main()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 6
    assert all(r["status"] == "oom" and "budget" in r["reason"] for r in records)
    assert all(r["workspace_bytes"] == r["logits_bytes"] for r in records)
    assert "free_bytes" in records[0] and "free_bytes" not in records[-1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_measurement_smoke(monkeypatch, tmp_path):
    path = tmp_path / "measured.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--lengths",
            "19",
            "--vocab",
            "257",
            "--strided",
            "--warmup",
            "1",
            "--repeat",
            "2",
            "--output",
            str(path),
        ],
    )
    bench.main()
    dense, indexed = [json.loads(line) for line in path.read_text().splitlines()]
    for row in (dense, indexed):
        assert row["status"] == "pass"
        assert row["candidate_peak_delta_bytes"] >= row["workspace_bytes"] + row["output_bytes"]
        assert row["median_ms"] >= 0
