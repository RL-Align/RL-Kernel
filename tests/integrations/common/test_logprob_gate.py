# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The exact trainer/rollout log-probability gate and the forward-evidence schema."""

from __future__ import annotations

import math
import struct

import pytest
import torch

from rl_engine.integrations.common.logprob_gate import (
    FORWARD_EVIDENCE_SCHEMA,
    check_forward_evidence,
    compare_logprobs,
    forward_evidence,
    validate_forward_evidence,
)
from rl_engine.integrations.common.response_bitwise import compare_fp32_bytes


def _logp(n=64, seed=0):
    return -torch.rand(n, generator=torch.Generator().manual_seed(seed)) * 8


def _next_up(x: float) -> float:
    (bits,) = struct.unpack("<I", struct.pack("<f", x))
    return struct.unpack("<f", struct.pack("<I", bits + (1 if x > 0 else -1)))[0]


def test_identical_values_pass_with_zero_k3():
    t = _logp()
    gate = compare_logprobs(t, t.clone())
    assert gate.passed and (gate.tokens, gate.mismatches, gate.nonfinite) == (64, 0, 0)
    assert gate.k3_sum == 0.0 and gate.first_difference is None
    assert gate.as_dict()["status"] == "PASS"


def test_signed_zero_is_a_mismatch_with_zero_k3():
    t = torch.tensor([-1.0, 0.0, -2.0])
    r = torch.tensor([-1.0, -0.0, -2.0])
    gate = compare_logprobs(t, r)
    assert not gate.passed and gate.mismatches == 1 and gate.k3_sum == 0.0
    assert gate.first_difference == dict(
        token_index=1, train=0.0, rollout=-0.0, train_bits="0x00000000", rollout_bits="0x80000000"
    )


def test_nonfinite_values_fail_even_with_equal_bits():
    for bad in (float("nan"), float("inf"), float("-inf")):
        t = torch.tensor([-1.0, bad, -3.0])
        gate = compare_logprobs(t, t.clone())
        assert (gate.mismatches, gate.nonfinite) == (1, 1) and not gate.passed, bad
        assert gate.k3_sum == 0.0  # nonfinite pairs are left out of the sum
    gate = compare_logprobs(torch.tensor([-1.0, -2.0]), torch.tensor([-1.0, float("-inf")]))
    assert (gate.mismatches, gate.nonfinite, gate.first_difference["token_index"]) == (1, 1, 1)
    assert math.isfinite(gate.k3_sum)


def test_k3_is_exact_in_fp64_down_to_one_ulp():
    """One FP32 ulp of a log-probability is at most ~1e-6, so k3 is ~1e-12 or less: FP32
    ``exp(r) - 1 - r`` cancels to noise; the FP64 series keeps it positive and accurate."""
    for x in (-0.5, -3.0, -11.0):
        y = _next_up(x)
        gate = compare_logprobs(torch.tensor([x]), torch.tensor([y]))
        r = x - y
        assert gate.mismatches == 1 and gate.k3_sum > 0
        assert gate.k3_sum == pytest.approx(r * r / 2, rel=1e-6, abs=0)
        tf, rf = torch.tensor([x]), torch.tensor([y])
        fp32 = float(torch.exp(tf - rf) - 1 - (tf - rf))
        assert fp32 != pytest.approx(gate.k3_sum, rel=0.5, abs=0), (x, fp32, gate.k3_sum)
    # Above the series cut the direct form is used; k3 is the reference value.
    gate = compare_logprobs(torch.tensor([-1.0, -2.0]), torch.tensor([-1.5, -1.0]))
    want = math.fsum(math.expm1(r) - r for r in (0.5, -1.0))
    assert gate.k3_sum == want and gate.mismatches == 2


def test_mask_and_per_sample_sequences():
    a, b = _logp(10, 1), _logp(7, 2)
    ra, rb = a.clone(), b.clone()
    ra[4] += 1.0
    rb[2] = -rb[2]
    mask = [torch.ones(10, dtype=torch.bool), torch.ones(7, dtype=torch.int64)]
    mask[0][4] = False
    gate = compare_logprobs([a, b], [ra, rb], mask)
    assert gate.tokens == 16 and gate.mismatches == 1
    assert gate.first_difference["token_index"] == 10 + 2  # the unmasked flattened order
    assert compare_logprobs([a, b], [a, rb], [torch.ones(10), torch.zeros(7)]).passed
    with pytest.raises(ValueError, match="0 or 1"):
        compare_logprobs(a, a, torch.full((10,), 2))
    with pytest.raises(ValueError, match="mask has"):
        compare_logprobs(a, a, torch.ones(9))
    with pytest.raises(ValueError, match="tokens"):
        compare_logprobs(a, b)
    # Equal totals do not align samples of different lengths.
    with pytest.raises(ValueError, match=r"rollout per-sample lengths \[7, 10\]"):
        compare_logprobs([a, b], [rb, ra])
    with pytest.raises(ValueError, match="mask per-sample lengths"):
        compare_logprobs([a, b], [ra, rb], [mask[1], mask[0]])
    assert compare_logprobs(torch.cat([a, b]), [a, b], mask).passed  # one side flat
    with pytest.raises(ValueError, match="float32"):
        compare_logprobs(a.double(), a.double())
    assert not compare_logprobs(a, a, torch.zeros(10)).passed  # nothing compared


def test_agrees_with_compare_fp32_bytes():
    t = _logp(32, 3)
    r = t.clone()
    r[5] = _next_up(float(r[5]))
    r[9] = -0.0
    t[9] = 0.0
    gate = compare_logprobs(t, r)
    evidence = compare_fp32_bytes(t.numpy().tobytes(), r.numpy().tobytes(), 32)
    assert gate.mismatches == evidence["mismatch_count"] == 2
    assert gate.first_difference["token_index"] == evidence["first_difference"]["token_index"]
    assert gate.first_difference["train_bits"] == evidence["first_difference"]["left_bits"]
    assert gate.first_difference["rollout_bits"] == evidence["first_difference"]["right_bits"]


def _record(**changes):
    fields = dict(
        side="trainer",
        engine="torchtitan",
        mode="train",
        variant="1.0",
        rows=128,
        layers=52,
        kernel_ids=["b", "a"],
        fallback_free=True,
        adapter_sha256="a" * 64,
        weight_version=3,
    )
    return forward_evidence(**{**fields, **changes})


def test_forward_evidence_schema():
    record = _record()
    assert record["schema"] == FORWARD_EVIDENCE_SCHEMA and record["kernel_ids"] == ["a", "b"]
    assert validate_forward_evidence(record) == record
    for change, match in (
        (dict(side="reference"), "side"),
        (dict(mode="speculative"), "mode"),
        (dict(rows=0), "rows"),
        (dict(layers=True), "layers"),
        (dict(kernel_ids=[]), "kernel_ids"),
        (dict(kernel_ids=["a", "a"]), "kernel_ids"),
        (dict(adapter_sha256="A" * 64), "adapter_sha256"),
        (dict(base_sha256="abc"), "base_sha256"),
        (dict(weight_version=-1), "weight_version"),
        (dict(tp_world=3), "tp_world"),
        (dict(tp_rank=2, tp_world=2), "tp_rank"),
        (dict(fallback_free=1), "fallback_free"),
        (dict(engine=""), "engine"),
    ):
        with pytest.raises(ValueError, match=match):
            _record(**change)
    with pytest.raises(ValueError, match="extra"):
        validate_forward_evidence({**record, "note": "x"})
    with pytest.raises(ValueError, match="schema"):
        validate_forward_evidence({**record, "schema": "rlk.muse.forward_evidence.v0"})


def test_check_forward_evidence():
    trainer = _record()
    rollout = _record(side="rollout", engine="sglang", mode="decode", rows=4)
    verdict = check_forward_evidence([trainer, rollout], expected_layers=52)
    assert verdict["status"] == "PASS" and verdict["problems"] == []
    assert verdict["kernel_ids"] == ["a", "b"]
    assert verdict["adapter"] == dict(weight_version=3, adapter_sha256="a" * 64)
    base = dict(adapter_sha256=None, weight_version=None)
    plain = check_forward_evidence(
        [_record(**base), _record(side="rollout", **base)], expected_layers=52
    )
    assert plain["status"] == "PASS" and plain["adapter"] == base  # no adapters on either side
    stale = _record(side="rollout", weight_version=2, adapter_sha256="d" * 64)
    cases = (
        ([trainer], "no rollout"),
        ([trainer, _record(side="rollout", fallback_free=False)], "fell back"),
        ([trainer, _record(side="rollout", layers=51)], "51 of 52"),
        ([trainer, _record(side="rollout", kernel_ids=["a"])], "kernel ids differ"),
        ([trainer, _record(side="rollout", variant="1.5")], "variants differ"),
        ([trainer, {**rollout, "rows": 0}], "record 1"),
        ([trainer, _record(side="rollout", base_sha256="e" * 64)], "base weight digests differ"),
        # One version, another digest.
        ([trainer, _record(side="rollout", adapter_sha256="b" * 64)], "adapters differ"),
        # A skipped sync: the trainer is at version 3 and the rollout still at version 2.
        ([trainer, stale], "adapters differ"),
        # No digest on the trainer against a rollout at version 2.
        ([_record(**base), stale], "adapters differ"),
        # Adapters on the trainer, none installed on the rollout (sync skipped from the start).
        ([trainer, _record(side="rollout", **base)], "adapters differ"),
        # A digest without a version, or a version without a digest, is another pair.
        ([trainer, _record(side="rollout", weight_version=None)], "adapters differ"),
        ([trainer, _record(side="rollout", adapter_sha256=None)], "adapters differ"),
        # Both sides report both versions: the step still mixes two adapters.
        ([trainer, rollout, stale, _record(weight_version=2, adapter_sha256="d" * 64)], "differ"),
    )
    for records, match in cases:
        verdict = check_forward_evidence(records, expected_layers=52)
        assert verdict["status"] == "FAIL", match
        assert any(match in p for p in verdict["problems"]), (match, verdict["problems"])
    verdict = check_forward_evidence([trainer, stale], expected_layers=52)
    assert verdict["adapter"] is None
    assert f"'trainer': [(3, '{'a' * 64}')], 'rollout': [(2, '{'d' * 64}')]" in "".join(
        verdict["problems"]
    )
