# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from rl_engine.validation.models.inkling2.e2e_acceptance import validate_pair
from rl_engine.validation.models.inkling2.miles_ab_summary import summarize
from rl_engine.validation.models.inkling2.miles_run_report import (
    collect,
    parse_train_log,
    parse_utc_offset,
)
from rl_engine.validation.models.inkling2.performance import compare_performance

IDENTITY = dict(
    mode="native",
    platform="cuda",
    hardware="B200",
    gpu_count=8,
    ep=8,
    rollout_tp=1,
    precision="bf16-dequant",
    miles_revision="m",
    sglang_revision="s",
    checkpoint_sha256="a" * 64,
    dataset_sha256="b" * 64,
    recipe_sha256="c" * 64,
)


def write_run(root, steps=3, hour=0):
    """``hour``: the hour the train.log / nvidia-smi clock shows at epoch 1767225600 (UTC 00:00)."""
    lines, mem, scrapes = [], [], []
    for n in range(steps):
        t = 100 * (n + 1)
        stamp = f"2026-01-01 {hour:02d}:{t // 60:02d}:{t % 60:02d}.000"
        prefix = f"(Actor pid=1) [{stamp} actor_rank0] log_utils.py:1 -"
        lines.append(f"{prefix} rollout {n}: {{'rollout/response_lengths': 10.0}}")
        lines.append(f"{prefix} step {n}: {{'train/loss': 0.5, 'train/train_rollout_kl': nan}}")
        lines.append(f"{prefix} perf {n}: {{'perf/step_time': 100.0, 'rollout/raw_reward': 0.25}}")
        m = t - 50
        mem.append(f"2026/01/01 {hour:02d}:{m // 60:02d}:{m % 60:02d}.000, 0, {n + 1} MiB, 0 %")
    for k in range(steps + 1):
        engine = {
            "time_to_first_token_seconds_sum": 0.5 * k,
            "time_to_first_token_seconds_count": 10 * k,
            "inter_token_latency_seconds_sum": 0.1 * k,
            "inter_token_latency_seconds_count": 100 * k,
        }
        scrapes.append(json.dumps({"t": 1767225600 + 100 * k, "1": engine}))
    scrapes.append(json.dumps({"t": 1767225650, "1": {"error": "URLError"}}))
    (root / "train.log").write_text("\n".join(lines) + "\n")
    (root / "gpu_mem.csv").write_text("\n".join(mem) + "\n")
    (root / "sglang_metrics.jsonl").write_text("\n".join(scrapes) + "\n")
    dump = root / "dump"
    (dump / "policy_loss_debug").mkdir(parents=True)
    (dump / "rollout_data").mkdir()
    for n in range(steps):
        lp = torch.tensor([-0.5, 0.0, -1.0, -2.0])
        roll = torch.tensor([-0.5, -0.0, -1.25, -2.0])
        mask = torch.tensor([1, 1, 1, 0])
        sample = dict(local_loss_mask=mask, old_log_probs=lp, rollout_log_probs=roll)
        torch.save({"samples": [sample]}, dump / "policy_loss_debug" / f"rank_0_call_{n}.pt")
        torch.save({"step": n}, dump / "rollout_data" / f"{n}.pt")
    return dump


def test_parse_skips_unparseable_and_maps_nan():
    rows, end = parse_train_log(
        "[2026-01-01 00:00:01.000 x] perf 0: {'perf/step_time': 1.0}\n"
        "[2026-01-01 00:00:02.000 x] step 0: {'a': nan}\n"
        "[2026-01-01 00:00:03.000 x] step 1: {broken\n"
    )
    assert rows[0] == {"perf/step_time": 1.0, "a": None} and list(end) == [0]


def test_collect_counts_and_gate_fields(tmp_path):
    dump = write_run(tmp_path)
    perf, e2e = collect(tmp_path, IDENTITY, dump=dump, engines=1, samples_per_step=4)
    assert perf["steps"] == 3 and len(perf["samples"]) == 2
    s = perf["samples"][0]
    assert s["generated_tokens"] == 40 and s["prefill_ms"] == pytest.approx(50.0)
    assert s["decode_ms"] == pytest.approx(1.0) and s["peak_memory_bytes"] == 2 << 20
    row = e2e["step_metrics"][0]
    # +0.0 vs -0.0 is a bit mismatch but not a value mismatch; the masked token is excluded.
    assert (row["selected_tokens"], row["bit_mismatches"], row["value_mismatches"]) == (3, 2, 1)
    assert len(row["replay_sha256"]) == 64 and row["kl"] is None
    ratio = compare_performance(perf, {**perf, "mode": "strict"})["strict_over_native"]
    assert ratio["tokens_per_second"] == 1.0


def test_collected_reports_feed_the_cuda_gate(tmp_path):
    dump = write_run(tmp_path, steps=1)
    _, native = collect(tmp_path, IDENTITY, warmup=0, dump=dump, engines=1)
    native["step_metrics"][0]["kl"] = 0.0  # the fixture log has kl=nan
    strict = json.loads(json.dumps({**native, "mode": "strict"}))
    strict["step_metrics"][0].update(bit_mismatches=0, fallback_free=True, logical_visits=48)
    result = validate_pair(native, strict, platform="cuda", steps=1)
    assert result["counts"]["native"] == {"selected_tokens": 3, "bit_mismatches": 2}
    assert result["strict_zero_mismatch"]


def test_collect_rejects_uneven_dump(tmp_path):
    dump = write_run(tmp_path)
    (dump / "policy_loss_debug" / "rank_0_call_9.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="evenly"):
        collect(tmp_path, IDENTITY, dump=dump, engines=1)


def reports(tmp_path, steps=1):
    dump = write_run(tmp_path, steps=steps)
    perf, e2e = collect(tmp_path, IDENTITY, warmup=0, dump=dump, engines=1, samples_per_step=4)
    for r in e2e["step_metrics"]:
        r["kl"] = 0.0  # the fixture log has kl=nan
    return perf, e2e


def test_native_only_is_pending(tmp_path):
    perf, e2e = reports(tmp_path)
    slow = json.loads(json.dumps(perf))
    slow["samples"][0]["step_seconds"] = 125.0
    out = summarize(e2e, [perf, slow])
    assert out["strict"].startswith("pending") and out["gates"] is None
    c, p = out["native"]["consistency"], out["native"]["performance"]
    assert (c["selected_tokens"], c["bit_mismatches"], c["value_mismatches"]) == (3, 2, 1)
    assert p["mean_step_seconds"] == 112.5 and p["noise_fraction"] == pytest.approx(25 / 112.5)


def test_pair_runs_upstream_gates(tmp_path):
    perf, e2e = reports(tmp_path)
    strict = json.loads(json.dumps({**e2e, "mode": "strict"}))
    strict["step_metrics"][0].update(
        bit_mismatches=0, value_mismatches=0, fallback_free=True, logical_visits=48
    )
    out = summarize(e2e, [perf], strict, [{**perf, "mode": "strict"}])
    assert out["gates"]["validate_pair"]["strict_zero_mismatch"]
    assert out["gates"]["compare_performance"][0]["strict_over_native"]["tokens_per_second"] == 1
    strict["step_metrics"][0]["fallback_free"] = False
    with pytest.raises(ValueError, match="fallback"):
        summarize(e2e, [perf], strict, [{**perf, "mode": "strict"}])


def write_readback(root, steps, *, fallback_step=None):
    rb = root / "readback"
    rb.mkdir()
    lines = []
    for n in range(steps):
        t = 1767225600 + 100 * (n + 1) - 10  # inside step n's window
        ok = n != fallback_step
        lines.append(
            json.dumps(
                dict(
                    t=t,
                    side="trainer",
                    logical_visits=48,
                    complete=True,
                    fallback_free=ok,
                    fallbacks=[] if ok else ["native:attention"],
                )
            )
        )
    (rb / "trainer-rank0.jsonl").write_text("\n".join(lines) + "\n")
    return rb


def test_readback_fills_strict_gate_fields(tmp_path):
    dump = write_run(tmp_path, steps=2)
    rb = write_readback(tmp_path, 2, fallback_step=1)
    perf, e2e = collect(tmp_path, IDENTITY, warmup=0, dump=dump, engines=1, readback=rb)
    rows = e2e["step_metrics"]
    assert (rows[0]["fallback_free"], rows[0]["logical_visits"]) == (True, 48)
    assert rows[1]["fallback_free"] is False and rows[1]["fallbacks"] == ["native:attention"]
    assert [p["readback_forwards"] for p in perf["provenance"]] == [1, 1]


def test_readback_missing_window_is_not_fallback_free(tmp_path):
    dump = write_run(tmp_path, steps=1)
    rb = tmp_path / "readback"
    rb.mkdir()
    _, e2e = collect(tmp_path, IDENTITY, warmup=0, dump=dump, engines=1, readback=rb)
    row = e2e["step_metrics"][0]
    assert row["fallback_free"] is False and row["logical_visits"] == 0


def test_readback_contract_must_agree_across_sides():
    from rl_engine.validation.models.inkling2.miles_run_report import step_provenance

    cuda = {
        "TRITON_PTXAS_PATH": None,
        "TRITON_PTXAS_BLACKWELL_PATH": {"path": "/p", "release": "13.0"},
    }
    base = {"complete": True, "fallback_free": True, "logical_visits": 48, "arith": "v3"}
    lines = [
        {**base, "t": 1.0, "side": "trainer", "ptxas": cuda},
        {**base, "t": 1.5, "side": "sglang", "ptxas": cuda},
        {**base, "t": 2.5, "side": "trainer", "ptxas": cuda},
        {
            **base,
            "t": 2.6,
            "side": "sglang",
            "ptxas": {**cuda, "TRITON_PTXAS_BLACKWELL_PATH": None},
        },
        {**{k: v for k, v in base.items() if k != "arith"}, "t": 3.5, "side": "sglang"},
    ]
    out = step_provenance(lines, [1, 2, 3], {1: 0, 2: 2, 3: 3}, {1: 2, 2: 3, 3: 4})
    assert out[1]["contract_agrees"] and out[1]["arith"] == ["v3"] and out[1]["ptxas"] == [cuda]
    assert not out[2]["contract_agrees"] and len(out[2]["ptxas"]) == 2
    assert not out[3]["contract_agrees"] and out[3]["arith"] == []
    assert not step_provenance([], [1], {1: 0}, {1: 1})[1]["contract_agrees"]


def test_parse_utc_offset():
    assert parse_utc_offset("+01:00") == 3600 and parse_utc_offset("-0530") == -19800
    assert parse_utc_offset("Z") == 0
    with pytest.raises(ValueError):
        parse_utc_offset("CET")


def test_local_time_logs_need_the_offset(tmp_path):
    # Nodes on UTC+1: train.log and nvidia-smi stamp local time, scrapes and readback epoch time.
    dump = write_run(tmp_path, steps=2, hour=1)
    rb = write_readback(tmp_path, 2)
    perf, e2e = collect(
        tmp_path, IDENTITY, warmup=0, dump=dump, engines=1, readback=rb, utc_offset=3600
    )
    assert [p["readback_forwards"] for p in perf["provenance"]] == [1, 1]
    assert perf["samples"][1]["prefill_ms"] == pytest.approx(50.0)
    assert perf["samples"][1]["peak_memory_bytes"] == 2 << 20
    assert e2e["log_utc_offset_seconds"] == 3600
    with pytest.raises(ValueError, match="log-utc-offset"):
        collect(tmp_path, IDENTITY, warmup=0, dump=dump, engines=1, readback=rb)
