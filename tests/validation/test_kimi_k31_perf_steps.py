# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the row-55 step builder; its rows must pass #994's summarize()."""

from __future__ import annotations

import pytest

from tools.validation import kimi_k31_perf_report as report
from tools.validation import kimi_k31_perf_steps as steps

pytestmark = pytest.mark.unit

GIB = 2**30


def _probe(n_steps: int = 3, ranks: int = 2) -> list[dict]:
    rows: list[dict] = [
        {"kind": "sync", "rollout_id": None, "t0": 0.0, "t1": 5.0, "host": "a", "pid": 1}
    ]
    t = 5.0
    for k in range(n_steps):
        rows.append(
            {
                "kind": "phase",
                "name": "rollout",
                "t0": t + 0.1,
                "t1": t + 3.0,
                "host": "a",
                "pid": 2,
            }
        )
        rows.append(
            {
                "kind": "tokens",
                "rollout_id": k,
                "samples": 4,
                "generated_tokens": 400 + k,
                "optimized_tokens": 390 + k,
                "host": "a",
                "pid": 2,
            }
        )
        for r in range(ranks):
            rows.append(
                {
                    "kind": "phase",
                    "name": "train",
                    "t0": t + 3.5 + 0.01 * r,
                    "t1": t + 6.0 + 0.02 * r,
                    "host": "a",
                    "pid": 10 + r,
                    "cuda": {
                        "device": r,
                        "max_allocated": (10 + k) * GIB,
                        "max_reserved": 20 * GIB,
                    },
                }
            )
            rows.append(
                {
                    "kind": "phase",
                    "name": "log_probs",
                    "t0": t + 3.6,
                    "t1": t + 4.0,
                    "host": "a",
                    "pid": 10 + r,
                }
            )
        if k < n_steps - 1:
            rows.append(
                {
                    "kind": "sync",
                    "rollout_id": k,
                    "t0": t + 6.5,
                    "t1": t + 7.0,
                    "host": "a",
                    "pid": 1,
                }
            )
            t += 7.0
    return rows


def _mem(t_end: float = 40.0) -> dict:
    samples = []
    t = 0.0
    while t <= t_end:
        samples.append(
            {
                "t": t,
                "gpu_used_bytes": [int((50 + t) * GIB), int(60 * GIB)],
                "host_used_bytes": int((100 + t) * GIB),
                "cgroup_bytes": None,
            }
        )
        t += 0.5
    return {"a": samples}


def test_rows_follow_driver_boundaries_and_pass_994_summarize():
    rows, meta = steps.build_rows(_probe(), _mem(), "run-n", 3)
    assert [r["step"] for r in rows] == [0, 1, 2]
    assert rows[0]["step_s"] == pytest.approx(7.0)
    assert rows[0]["sync_s"] == pytest.approx(0.5)
    assert rows[0]["rollout_s"] == pytest.approx(2.9)
    assert rows[0]["train_s"] == pytest.approx(6.02 - 3.5)
    assert rows[0]["logprob_s"] == pytest.approx(0.4)
    # last step: Miles skips the sync, the step ends with the last train phase
    assert rows[2]["sync_s"] == 0.0 and rows[2]["step_s"] == pytest.approx(6.02)
    assert rows[1]["peak_hbm_bytes_by_rank"][1] == 60 * GIB
    assert rows[1]["trainer_allocator_peak_bytes"] == 11 * GIB
    assert meta["last_step_has_sync"] is False and meta["trainer_processes"] == 2
    summary = report.summarize(rows, "run-n", gpus=2, nodes=1, warmup=1)
    assert summary["measured_steps"] == 2
    assert summary["generated_tokens_per_e2e_s"] == pytest.approx((401 + 402) / (7.0 + 6.02))


def test_missing_middle_sync_is_rejected():
    probe = [r for r in _probe() if not (r["kind"] == "sync" and r["rollout_id"] == 0)]
    with pytest.raises(ValueError, match="missing driver sync"):
        steps.build_rows(probe, _mem(), "r", 3)


def test_missing_initial_sync_and_tokens_are_rejected():
    probe = [r for r in _probe() if not (r["kind"] == "sync" and r["rollout_id"] is None)]
    with pytest.raises(ValueError, match="initial"):
        steps.build_rows(probe, _mem(), "r", 3)
    probe = [r for r in _probe() if not (r["kind"] == "tokens" and r["rollout_id"] == 1)]
    with pytest.raises(ValueError, match="token"):
        steps.build_rows(probe, _mem(), "r", 3)


def test_too_few_phases_and_missing_memory_are_rejected():
    with pytest.raises(ValueError, match="phases for 4 steps"):
        steps.build_rows(_probe(), _mem(), "r", 4)
    with pytest.raises(ValueError, match="no memory sample"):
        steps.build_rows(
            _probe(), {"a": [{"t": 999.0, "gpu_used_bytes": [1, 1], "host_used_bytes": 1}]}, "r", 3
        )
    with pytest.raises(ValueError, match="missing for 1 node"):
        steps.build_rows(_probe(), _mem(), "r", 3, host_order=["a", "b"])


def test_two_rollout_managers_are_rejected():
    probe = _probe() + [
        {"kind": "phase", "name": "rollout", "t0": 1, "t1": 2, "host": "b", "pid": 99}
    ]
    with pytest.raises(ValueError, match="one rollout-manager"):
        steps.build_rows(probe, _mem(), "r", 3)


def test_host_peak_is_node_wide_and_ignores_the_cgroup_counter():
    mem = _mem()
    for sample in mem["a"]:
        sample["cgroup_bytes"] = 1600 * GIB  # root cgroup page cache inside the container
    rows, _ = steps.build_rows(_probe(), mem, "r", 3)
    # step 0 window is [t1 of the initial sync, 7.0 + 0.5]; host_used grows with t
    assert all(r["peak_host_bytes_by_node"][0] < 200 * GIB for r in rows)


def test_response_lengths_and_hbm_by_role_follow_the_peak_sample():
    probe = _probe()
    for row in probe:
        if row["kind"] == "tokens":
            row["response_lengths"] = [90, 110, 100, 100]
    mem = _mem()
    for sample in mem["a"]:
        used = sample["gpu_used_bytes"]
        # GPU 0 grows by 1 GiB per second and passes GPU 1 (60 GiB) after t = 10
        sample["gpu_processes"] = [
            [[10, 30 * GIB], [77, used[0] - 31 * GIB]],
            [[11, 20 * GIB], [78, 30 * GIB], [5, 2 * GIB]],
        ]
    titles = {("a", 77): "sglang::scheduler_TP0", ("a", 78): "sglang::scheduler_TP1"}
    rows, _ = steps.build_rows(probe, mem, "r", 3, titles=titles)
    assert (rows[0]["response_length_min"], rows[0]["response_length_max"]) == (90, 110)
    first, last = rows[0]["hbm_by_role"]["rollout"], rows[2]["hbm_by_role"]["step"]
    assert first == {
        "used": 60 * GIB, "trainer": 20 * GIB, "sglang": 30 * GIB, "other": 2 * GIB,
        "unattributed": 8 * GIB,
    }  # fmt: skip
    assert last["trainer"] == 30 * GIB and last["other"] == 0 and last["unattributed"] == GIB
    assert last["used"] == max(rows[2]["peak_hbm_bytes_by_rank"])
    assert "hbm_by_role" not in steps.build_rows(_probe(), _mem(), "r", 3)[0][0]
