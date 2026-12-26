# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the row-55 interleaved-repeat report: what it refuses and when it claims."""

from __future__ import annotations

import copy
import sys

import pytest

from tools.validation import kimi_k31_perf_repeats as rep

pytestmark = pytest.mark.unit
GIB = 2**30
ORDER = ["native-1", "strict-1", "native-2", "strict-2"]
RB = "strict-readback"
LEN, SAMPLES = 3072, 64


def _launch(arm: str) -> dict:
    env = {f"{rep.PREFIX}PERF_DIR": f"/x/{arm}/perf"}
    if arm.startswith("strict"):
        env[f"{rep.PREFIX}STRICT"] = "1"
    if arm == RB:
        env[f"{rep.PREFIX}READBACK_DIR"] = "/x/rb"
    return {
        "run_id": f"job-{arm}", "layers": 4, "num_nodes": 1, "hardware": "B200",
        "loss": "recipe", "train_args": "--seed 1", "derived": {"num_gpus": 2},
        "fixed_response_len": LEN, "arm_env": env,
    }  # fmt: skip


def _rows(arm: str, rollout: list[float], train: list[float]) -> list[dict]:
    out = []
    for k, (r, t) in enumerate(zip(rollout, train)):
        sync = 0.0 if k == len(rollout) - 1 else 4.0
        out.append(
            {
                "schema": "kimi-k31.perf-step.v1", "run_id": f"job-{arm}", "step": k,
                "clock": "synchronized_wall", "step_s": r + t + sync, "rollout_s": r,
                "train_s": t, "logprob_s": t / 3, "sync_s": sync, "samples": SAMPLES,
                "generated_tokens": SAMPLES * LEN, "optimized_tokens": SAMPLES * LEN,
                "peak_hbm_bytes_by_rank": [40 * GIB] * 2, "peak_host_bytes_by_node": [GIB],
            }
        )  # fmt: skip
    return out


def _data(native_train=(200, 50, 51, 52), strict_train=(90, 48, 53, 51)):
    launches = {a: _launch(a) for a in [*ORDER, RB]}
    rows = {}
    for a in [*ORDER, RB]:
        strict = a.startswith("strict")
        rows[a] = _rows(
            a, [90, 66, 67, 68] if strict else [80, 55, 54, 56],
            list(strict_train if strict else native_train),
        )  # fmt: skip
    return launches, rows


def test_claim_needs_separate_ranges_in_every_block():
    result = rep.build(*_data(), ORDER, RB, warmup=1)
    rollout = result["strict_vs_native"]["rollout_s"]
    assert rollout["verdict"] == "slower" and rollout["ratio"] == pytest.approx(67 / 55)
    assert [b["ratio"] for b in rollout["blocks"]] == pytest.approx([67 / 55] * 2)
    assert result["strict_vs_native"]["train_s"]["verdict"] == "no claim"
    assert result["readback_vs_strict"]["rollout_s"] == {"ratio": 1.0, "verdict": "no claim"}
    assert result["tokens_per_step"] == SAMPLES * LEN
    # warm-up excluded; the last step has no weight sync, so it is not an E2E step sample
    assert result["arms"]["native-1"]["phases_s"]["rollout_s"]["max"] == 56
    assert len(result["arms"]["native-1"]["steps_s"]["step_s"]) == 2


def test_one_overlapping_block_or_opposite_blocks_give_no_claim():
    launches, rows = _data()
    rows["strict-2"][2]["rollout_s"] = 55.5
    assert (
        rep.build(launches, rows, ORDER, RB, 1)["strict_vs_native"]["rollout_s"]["verdict"]
        == "no claim"
    )
    launches, rows = _data()
    for row in rows["strict-2"]:
        row["rollout_s"] = 40.0
    result = rep.build(launches, rows, ORDER, RB, 1)["strict_vs_native"]["rollout_s"]
    assert [b["ranges"] for b in result["blocks"]] == ["slower", "faster"]
    assert result["verdict"] == "no claim"


def test_readback_cost_is_reported():
    launches, rows = _data()
    for row in rows[RB]:
        row["rollout_s"] += 10
        row["step_s"] += 10
    result = rep.build(launches, rows, ORDER, RB, 1)["readback_vs_strict"]["rollout_s"]
    assert result["verdict"] == "slower" and result["ratio"] == pytest.approx(77 / 67)


def test_unequal_work_is_refused():
    launches, rows = _data()
    rows["native-2"][3]["generated_tokens"] -= 1
    with pytest.raises(ValueError, match="unequal work"):
        rep.build(launches, rows, ORDER, RB, 1)
    launches, rows = _data()
    for arm in rows.values():
        for row in arm:
            row["generated_tokens"] = row["optimized_tokens"] = SAMPLES * LEN - 5
    with pytest.raises(ValueError, match="64 samples of 3072"):
        rep.build(launches, rows, ORDER, RB, 1)


@pytest.mark.parametrize(
    ("arm", "change", "match"),
    [
        ("strict-1", {"env": {"READBACK_DIR": "/x"}}, "readback must be on"),
        (RB, {"env": {"READBACK_DIR": None}}, "readback must be on"),
        ("strict-2", {"env": {"STRICT": None}}, "without STRICT"),
        ("strict-2", {"env": {"ARITH": "v2"}}, "strict variables differ"),
        ("native-1", {"env": {"STRICT": "1"}}, "native arm with"),
        ("native-2", {"env": {"READBACK_DIR": "/x"}}, "native arm with"),
        ("strict-1", {"train_args": "--seed 2"}, "arguments or layout"),
        ("strict-1", {"fixed_response_len": 1024}, "fixed response length"),
    ],
)
def test_arms_that_are_not_like_for_like_are_refused(arm, change, match):
    launches, rows = _data()
    launch = launches[arm]
    for key, value in change.items():
        if key != "env":
            launch[key] = value
            continue
        for name, v in value.items():
            if v is None:
                del launch["arm_env"][rep.PREFIX + name]
            else:
                launch["arm_env"][rep.PREFIX + name] = v
    with pytest.raises(ValueError, match=match):
        rep.build(launches, rows, ORDER, RB, 1)


def test_order_and_length_are_required():
    launches, rows = _data()
    for order in (ORDER[:2], ["native-1", "native-2", "strict-1", "strict-2"], ORDER[:3]):
        with pytest.raises(ValueError):
            rep.build(launches, rows, order, RB, 1)
    for launch in launches.values():
        launch["fixed_response_len"] = None
    with pytest.raises(ValueError, match="--fixed-response-len"):
        rep.build(launches, rows, ORDER, RB, 1)


def test_cli_writes_tables_and_chart(tmp_path, monkeypatch, capsys):
    import json

    pytest.importorskip("matplotlib")
    launches, rows = _data()
    split = {"used": 40 * GIB, "trainer": 20 * GIB, "sglang": 18 * GIB, "other": 0,
             "unattributed": 2 * GIB}  # fmt: skip
    for arm in rows:
        for row in rows[arm]:
            row["hbm_by_role"] = {w: copy.copy(split) for w in ("step", "rollout", "train")}
        (tmp_path / arm).mkdir()
        (tmp_path / arm / "launch.json").write_text(json.dumps(launches[arm]))
        (tmp_path / f"{arm}-perf.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows[arm])
        )
    argv = ["x", "--launch-dir", str(tmp_path), "--perf-dir", str(tmp_path)]
    argv += ["--out", str(tmp_path / "o.json"), "--chart", str(tmp_path / "o.png")]
    monkeypatch.setattr(sys, "argv", argv)
    rep.main()
    out = capsys.readouterr().out
    assert (
        "| Rollout | 55.0 (54.0 to 56.0) | 67.0 (66.0 to 68.0) | 1.22 | 1.22 | 1.22 | slower |"
        in out
    )
    assert "| native-1 | step | 40.0 | 20.0 | 18.0 | 0.0 | 2.0 |" in out
    assert (tmp_path / "o.png").stat().st_size > 0
