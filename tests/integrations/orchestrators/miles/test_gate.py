# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the in-loop exact gate (plan W9 test_gate.py: +-0, NaN, Inf, exact k3, loss
returned unchanged, NC-C flips exactly k, enforce raises, observe records)."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.orchestrators.miles import gate, hooks


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    for k in ("RL_KERNEL_MUSE_GATE_SELFTEST", "RL_KERNEL_MUSE_GATE_MODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_DIR", str(tmp_path / "gate"))
    monkeypatch.setitem(hooks.STATE, "rollout_id", 7)
    # a valid adapter ack by default (install == export); the ack tests replace it
    monkeypatch.setitem(hooks.STATE, "exports", [dict(export_index=0, sha256="c" * 64)])
    rb = tmp_path / "rb0"
    rb.mkdir()
    (rb / "sglang-gpu1-4.jsonl").write_text(json.dumps(dict(
        kind="lora_install", t=1.0, slot_sha256="c" * 64, streamed_sha256="c" * 64, installed=True)) + "\n")
    monkeypatch.setenv("RL_KERNEL_MUSE_READBACK_DIR", str(rb))
    gate._COUNTER.clear()
    return tmp_path


def _call(train, rollout, masks=None):
    masks = masks or [torch.ones(t.numel(), dtype=torch.int32) for t in train]
    pg = torch.arange(sum(t.numel() for t in train), dtype=torch.float32)
    out = gate.exact_gate(
        SimpleNamespace(),
        pg_loss=pg,
        train_log_probs=train,
        rollout_log_probs=rollout,
        loss_masks=masks,
        total_lengths=None,
        response_lengths=[t.numel() for t in train],
        parallel_state=SimpleNamespace(tp=SimpleNamespace(rank=0, size=1)),
        max_seq_lens=None,
    )
    return pg, masks, out


def _records(tmp_path):
    return [json.loads(line) for line in open(tmp_path / "gate" / "gate-rank0.jsonl")]


def test_equal_passes_and_returns_loss_and_masks_unchanged(_env):
    t = [torch.tensor([-0.5, -1.25, -3.0]), torch.tensor([-0.125])]
    pg, masks, (pg_out, masks_out, metrics) = _call(t, [x.clone() for x in t])
    assert pg_out is pg and masks_out is masks
    assert set(metrics) == {"rlk_mismatch_frac", "rlk_k3"}
    assert metrics["rlk_mismatch_frac"].shape == pg.shape and float(metrics["rlk_mismatch_frac"].sum()) == 0
    (rec,) = _records(_env)
    assert rec["passed"] and rec["tokens"] == 4 and rec["mismatches"] == 0 and rec["k3_sum"] == 0.0
    assert rec["rollout_id"] == 7 and rec["microbatch"] == 0


def test_signed_zero_is_a_mismatch_with_zero_k3(_env, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_MODE", "observe")
    _call([torch.tensor([0.0, -1.0])], [torch.tensor([-0.0, -1.0])])
    (rec,) = _records(_env)
    assert rec["mismatches"] == 1 and rec["k3_sum"] == 0.0 and not rec["passed"]
    assert rec["first_diff"] == {"sample": 0, "pos": 0, "train_hex": "0x00000000", "rollout_hex": "0x80000000"}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_is_a_mismatch(_env, monkeypatch, bad):
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_MODE", "observe")
    _call([torch.tensor([bad, -1.0])], [torch.tensor([bad, -1.0])])
    (rec,) = _records(_env)
    assert rec["nonfinite"] == 1 and rec["mismatches"] == 1 and not rec["passed"]


def test_one_ulp_counts_and_k3_is_exact_fp64(_env, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_MODE", "observe")
    a = torch.tensor([-1.0])
    b = torch.tensor([-1.0]).view(torch.int32).add(1).view(torch.float32)
    _call([a], [b])
    (rec,) = _records(_env)
    d = float(a.double() - b.double())
    assert rec["mismatches"] == 1 and rec["k3_sum"] > 0
    assert math.isclose(rec["k3_sum"], d * d / 2, rel_tol=1e-6)


def test_masked_positions_are_not_compared(_env):
    t = [torch.tensor([-1.0, -2.0])]
    r = [torch.tensor([-9.0, -2.0])]
    _call(t, r, [torch.tensor([0, 1], dtype=torch.int32)])
    (rec,) = _records(_env)
    assert rec["passed"] and rec["tokens"] == 1


def test_enforce_raises_on_mismatch(_env):
    with pytest.raises(gate.GateViolation, match="strict gate FAILED"):
        _call([torch.tensor([-1.0])], [torch.tensor([-2.0])])
    assert _records(_env)[0]["mismatches"] == 1  # recorded before raising


@pytest.mark.parametrize("k", [1, 3, 8])
def test_selftest_flips_exactly_k_never_position_0(_env, monkeypatch, k):
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_SELFTEST", str(k))
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_MODE", "observe")
    t = [torch.linspace(-3, -0.1, 6), torch.linspace(-2, -0.2, 5)]
    _call(t, [x.clone() for x in t])
    (rec,) = _records(_env)
    assert rec["mismatches"] == k and rec["k3_sum"] != 0.0
    assert 0 not in rec["selftest_positions"] and 6 not in rec["selftest_positions"]


def test_selftest_is_seeded(_env, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_SELFTEST", "2")
    a = gate.selftest_positions([6, 5], [torch.ones(6), torch.ones(5)], 2, "7:0:0")
    b = gate.selftest_positions([6, 5], [torch.ones(6), torch.ones(5)], 2, "7:0:0")
    assert a == b


def test_bad_inputs_fail_closed(_env):
    with pytest.raises(gate.GateViolation, match="FP32"):
        _call([torch.tensor([-1.0], dtype=torch.float64)], [torch.tensor([-1.0])])
    with pytest.raises(gate.GateViolation, match="lengths"):
        _call([torch.tensor([-1.0, -2.0])], [torch.tensor([-1.0])])
    with pytest.raises(gate.GateViolation, match="both"):
        gate.exact_gate(SimpleNamespace(), pg_loss=torch.zeros(1), train_log_probs=None,
                        rollout_log_probs=[torch.zeros(1)], loss_masks=[torch.ones(1)])
    with pytest.raises(RuntimeError, match="TP-F"):
        gate.exact_gate(SimpleNamespace(), pg_loss=torch.zeros(1), train_log_probs=[torch.zeros(1)],
                        rollout_log_probs=[torch.zeros(1)], loss_masks=[torch.ones(1)],
                        parallel_state=SimpleNamespace(tp=SimpleNamespace(rank=0, size=2)))


def test_unknown_gate_mode_and_bad_selftest_raise(_env, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_MODE", "lenient")
    with pytest.raises(RuntimeError, match="GATE_MODE"):
        _call([torch.tensor([-1.0])], [torch.tensor([-2.0])])
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_SELFTEST", "zero")
    with pytest.raises(RuntimeError, match="not an integer"):
        _call([torch.tensor([-1.0])], [torch.tensor([-1.0])])


def test_adapter_ack_mismatch_fails_in_loop(_env, monkeypatch, tmp_path):
    rb = tmp_path / "rb"
    rb.mkdir()
    (rb / "sglang-gpu1-5.jsonl").write_text(json.dumps(dict(kind="lora_install", t=1.0, slot_sha256="b" * 64,
                                                            streamed_sha256="b" * 64, installed=True)) + "\n")
    monkeypatch.setenv("RL_KERNEL_MUSE_READBACK_DIR", str(rb))
    monkeypatch.setitem(hooks.STATE, "exports", [dict(export_index=0, sha256="a" * 64)])
    with pytest.raises(gate.GateViolation, match="adapter_ack"):
        _call([torch.tensor([-1.0])], [torch.tensor([-1.0])])
    monkeypatch.setitem(hooks.STATE, "exports", [dict(export_index=0, sha256="b" * 64)])
    _call([torch.tensor([-1.0])], [torch.tensor([-1.0])])
    assert _records(_env)[-1]["adapter_ack"] is True and _records(_env)[-1]["passed"]


def test_missing_adapter_evidence_fails_in_loop(_env, monkeypatch, tmp_path):
    # no trainer export: a missing ack is a failed ack, never a pass (review lens fallback 4)
    monkeypatch.setitem(hooks.STATE, "exports", [])
    with pytest.raises(gate.GateViolation, match='"adapter_ack": false'):
        _call([torch.tensor([-1.0])], [torch.tensor([-1.0])])
    # no SGLang install line
    monkeypatch.setitem(hooks.STATE, "exports", [dict(export_index=0, sha256="c" * 64)])
    monkeypatch.setenv("RL_KERNEL_MUSE_READBACK_DIR", str(tmp_path / "empty"))
    with pytest.raises(gate.GateViolation, match='"adapter_ack": false'):
        _call([torch.tensor([-1.0])], [torch.tensor([-1.0])])


def test_selftest_short_microbatch_flips_what_it_has(_env, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_MODE", "observe")
    monkeypatch.setenv("RL_KERNEL_MUSE_GATE_SELFTEST", "3")
    _call([torch.tensor([-1.0, -2.0, -3.0])], [torch.tensor([-1.0, -2.0, -3.0])])
    (rec,) = _records(_env)
    assert rec["selftest_positions"] == [1, 2] and rec["mismatches"] == 2 and rec["k3_sum"] > 0


def test_gate_needs_parallel_state(_env):
    with pytest.raises(gate.GateViolation, match="parallel_state"):
        gate.exact_gate(SimpleNamespace(), pg_loss=torch.zeros(1), train_log_probs=[torch.tensor([-1.0])],
                        rollout_log_probs=[torch.tensor([-1.0])], loss_masks=[torch.ones(1)], parallel_state=None)


def _dump(run, call, train, rollout):
    d = run / "dump" / "policy_loss_debug"
    d.mkdir(parents=True, exist_ok=True)
    samples = [dict(old_log_probs=t, rollout_log_probs=r, local_loss_mask=torch.ones(t.numel())) for t, r in zip(train, rollout)]
    torch.save(dict(rank=0, call=call, samples=samples), d / f"rank_0_call_{call}.pt")


def test_offline_recount_agrees_with_the_in_loop_records(_env, tmp_path):
    from rl_engine.validation.models.muse_glimmer import miles_run_report as rep

    t = [torch.tensor([-0.5, -1.25, -3.0])]
    _call(t, [x.clone() for x in t])
    _dump(tmp_path, 0, t, [x.clone() for x in t])
    out = rep.recount(tmp_path)
    assert out["status"] == "AGREE" and out["calls"] == 1 and out["tokens"] == 3 and out["mismatches"] == 0
    # a dump that disagrees with what the gate saw (e.g. a different recorded rollout) is a DISAGREE
    _dump(tmp_path, 0, t, [torch.tensor([-0.5, -1.25, -3.5])])
    out = rep.recount(tmp_path)
    assert out["status"] == "DISAGREE" and out["mismatches"] == 1
    assert rep.main(["--run", str(tmp_path)]) == 1
