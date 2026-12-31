# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the SANA-Video 2.5 threshold registry (RFC #1177 row 07)."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from rl_engine.models.sana_video25.evidence import (
    REL_L2_EPS_VERSION,
    ComparisonMetrics,
    ThresholdRef,
)
from rl_engine.models.sana_video25.threshold_registry import (
    SANA25_THRESHOLDS,
    CalibrationSample,
    RevisionApproval,
    ThresholdEntry,
    ThresholdError,
    ThresholdRegistry,
    derive_rule2_limits,
    judge,
    tier_tolerance,
)

pytestmark = pytest.mark.unit

CAL = "sana25-base-5s-seed17"
VAL = "sana25-base-5s-seed42"
SOURCE = {"row": "18", "artifact": "sha256:" + "0" * 64}
APPROVAL = RevisionApproval(
    approved_by="maintainer", review="RL-Align/RL-Kernel#0000", reason="row 18 limits"
)
RERUN = replace(APPROVAL, reason="tighter attention limit", rerun="ws1-rerun-0001")


def _measured(tid="video.self_attn.out", rel_l2=0.01, max_abs=0.05):
    return ThresholdEntry(
        tid, "measured", "rule2", SOURCE, rel_l2=rel_l2, max_abs_over_ref_rms=max_abs
    )


def _tier(tid="op.linear_attention.out"):
    return ThresholdEntry(
        tid,
        "ws1_tier",
        "rule1",
        {"row": "10"},
        op_class="attention",
        dtype="bfloat16",
        judgment="forward_accuracy",
    )


CELL = tier_tolerance(_tier())


def _metrics(rel_l2, max_abs, *, numel=16, finite=16, violations=None):
    return ComparisonMetrics(
        numel=numel,
        max_abs=max_abs,
        rel_l2=rel_l2,
        cosine=None,
        finite_lhs=finite,
        finite_rhs=numel,
        bitwise_equal=max_abs == 0,
        violations=violations,
    )


def test_split_is_sealed_in_revision_one() -> None:
    assert SANA25_THRESHOLDS.revision == 1 and not SANA25_THRESHOLDS.history
    assert SANA25_THRESHOLDS.calibration_cases == {CAL}
    assert VAL in SANA25_THRESHOLDS.validation_cases
    with pytest.raises(ThresholdError, match="cannot move between the sealed splits"):
        SANA25_THRESHOLDS.revised([], calibration_cases=[VAL], approval=APPROVAL)
    with pytest.raises(ThresholdError, match="in both the calibration and validation"):
        ThresholdRegistry.initial(calibration_cases=[CAL], validation_cases=[CAL])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(rel_l2=1.0), r"rel_l2 limit 1.0 >= 1 would pass an all-zero tensor"),
        (dict(rel_l2=float("nan")), r"rel_l2 must be finite"),
        (dict(max_abs=float("inf")), r"max_abs_over_ref_rms must be finite"),
        (dict(rel_l2=0.0), r"must be positive; .* use the FP32 reduction tier"),
        (dict(max_abs=-1.0), r"max_abs_over_ref_rms=-1.0 must be positive"),
    ],
)
def test_invalid_measured_limits_are_rejected(kwargs, message) -> None:
    with pytest.raises(ThresholdError, match=message):
        _measured(**kwargs)


def test_entries_need_a_name_rule_source_and_one_kind() -> None:
    with pytest.raises(ThresholdError, match="must name a tensor class"):
        _measured(tid="")
    with pytest.raises(ThresholdError, match="source must record"):
        ThresholdEntry("x", "measured", "rule2", {}, rel_l2=0.1, max_abs_over_ref_rms=0.1)
    with pytest.raises(ThresholdError, match="kind must be one of"):
        ThresholdEntry("x", "loose", "rule2", SOURCE)
    with pytest.raises(ThresholdError, match="takes its numbers from the contract"):
        ThresholdEntry(
            "x",
            "ws1_tier",
            "rule1",
            SOURCE,
            rel_l2=0.1,
            op_class="attention",
            dtype="bfloat16",
            judgment="forward_accuracy",
        )
    with pytest.raises(ThresholdError, match="op_class must be one of"):
        ThresholdEntry(
            "x",
            "ws1_tier",
            "rule1",
            SOURCE,
            op_class="mlp",
            dtype="bfloat16",
            judgment="forward_accuracy",
        )


def test_revisions_add_and_replace_only_explicitly() -> None:
    r2 = SANA25_THRESHOLDS.revised([_measured(), _tier()], approval=APPROVAL)
    r3 = r2.revised([_measured("lora.grad.blocks.0.attn.q.lora_a", 0.2, 0.3)], approval=APPROVAL)
    with pytest.raises(ThresholdError, match="must name it in replaces"):
        r3.revised([_measured(rel_l2=0.02)], approval=APPROVAL)
    with pytest.raises(ThresholdError, match="replaces names"):
        r3.revised([], replaces=["video.self_attn.out"], approval=RERUN)
    with pytest.raises(ThresholdError, match="appear twice"):
        r3.revised([_measured(), _measured()], replaces=["video.self_attn.out"], approval=RERUN)
    r4 = r3.revised([_measured(rel_l2=0.02)], replaces=["video.self_attn.out"], approval=RERUN)
    # A report keeps the limit of the revision it was scored under.
    assert r4.resolve(ThresholdRef("video.self_attn.out", 2, "measured")).rel_l2 == 0.01
    assert r4.resolve(ThresholdRef("video.self_attn.out", 4, "measured")).rel_l2 == 0.02
    assert r4.ref("video.self_attn.out") == ThresholdRef("video.self_attn.out", 4, "measured")
    assert r4.ref("op.linear_attention.out").kind == "ws1_tier"
    with pytest.raises(ThresholdError, match="not in revision 2"):
        r4.resolve(ThresholdRef("lora.grad.blocks.0.attn.q.lora_a", 2, "measured"))
    with pytest.raises(ThresholdError, match="newer than"):
        r2.resolve(ThresholdRef("video.self_attn.out", 3, "measured"))
    # A report that states the wrong kind would be validated by the wrong rule.
    with pytest.raises(ThresholdError, match="is a measured limit, the reference says ws1_tier"):
        r4.resolve(ThresholdRef("video.self_attn.out", 4, "ws1_tier"))
    # replaces must name a limit that an earlier revision has.
    with pytest.raises(ThresholdError, match=r"replaces \['new.limit'\], which no earlier"):
        r4.revised([_measured("new.limit")], replaces=["new.limit"], approval=RERUN)


def test_every_revision_records_its_approval() -> None:
    """Rule 6: a limit enters or changes only in a reviewed revision."""
    with pytest.raises(ThresholdError, match="needs an approval"):
        SANA25_THRESHOLDS.revised([_measured()])
    for field in ("approved_by", "review", "reason"):
        with pytest.raises(ThresholdError, match=field):
            replace(APPROVAL, **{field: ""})
    r2 = SANA25_THRESHOLDS.revised([_measured()], approval=APPROVAL)
    assert r2.approvals == {2: APPROVAL}
    with pytest.raises(ThresholdError, match="needs a full rerun"):
        r2.revised([_measured(rel_l2=0.02)], replaces=["video.self_attn.out"], approval=APPROVAL)
    r3 = r2.revised([_measured(rel_l2=0.02)], replaces=["video.self_attn.out"], approval=RERUN)
    assert r3.approvals == {2: APPROVAL, 3: RERUN}
    assert r3.to_dict()["approvals"]["3"]["rerun"] == "ws1-rerun-0001"
    with pytest.raises(ThresholdError, match=r"revisions \[2\] have no approval"):
        ThresholdRegistry(2, r2.calibration_cases, r2.validation_cases, r2.history)


def test_loaded_registry_gets_the_checks_of_revised() -> None:
    """from_dict cannot bring in a limit at r1 or a replacement without a full rerun."""
    r2 = SANA25_THRESHOLDS.revised([_measured()], approval=APPROVAL)
    r3 = r2.revised([_measured(rel_l2=0.02)], replaces=["video.self_attn.out"], approval=RERUN)
    data = r3.to_dict()
    assert ThresholdRegistry.from_dict(json.loads(json.dumps(data))) == r3
    at_r1 = json.loads(json.dumps(data))
    at_r1["history"]["video.self_attn.out"][0]["revision"] = 1
    with pytest.raises(ThresholdError, match="r1 holds only the split"):
        ThresholdRegistry.from_dict(at_r1)
    no_rerun = json.loads(json.dumps(data))
    no_rerun["approvals"]["3"]["rerun"] = None
    with pytest.raises(ThresholdError, match=r"revision 3 replaces .* names no full rerun"):
        ThresholdRegistry.from_dict(no_rerun)


def test_approvals_cover_exactly_the_revisions() -> None:
    r2 = SANA25_THRESHOLDS.revised([_measured()], approval=APPROVAL)
    data = json.loads(json.dumps(r2.to_dict()))
    data["approvals"]["5"] = data["approvals"]["2"]
    with pytest.raises(ThresholdError, match=r"approvals \[5\] are outside revisions 2 to 2"):
        ThresholdRegistry.from_dict(data)


def test_degenerate_calibration_names_the_tier_fallback() -> None:
    wide = [CalibrationSample(CAL, f"step{i}", 0.6, 0.1) for i in range(6)]
    with pytest.raises(ThresholdError, match="use the FP32 reduction tier"):
        derive_rule2_limits("x", wide, SANA25_THRESHOLDS, source=SOURCE)


def test_measured_limit_binds_the_rel_l2_epsilon() -> None:
    """A limit set under one relative-L2 epsilon does not judge metrics under another."""
    entry = _measured()
    assert entry.rel_l2_eps_version == REL_L2_EPS_VERSION
    assert entry.to_dict()["rel_l2_eps_version"] == REL_L2_EPS_VERSION
    old = replace(entry, rel_l2_eps_version="rel_l2_eps.v0")
    verdict = judge(old, _metrics(0.001, 0.001), ref_rms=1.0)
    assert not verdict.passed and "rel_l2_eps.v0" in verdict.reasons[0]
    with pytest.raises(ThresholdError, match="no relative-L2 epsilon"):
        replace(_tier(), rel_l2_eps_version=REL_L2_EPS_VERSION)


def test_round_trip_and_digest() -> None:
    reg = SANA25_THRESHOLDS.revised([_measured(), _tier()], approval=APPROVAL)
    text = json.dumps(reg.to_dict())
    again = ThresholdRegistry.from_dict(json.loads(text))
    assert again == reg and again.digest == reg.digest
    changed = SANA25_THRESHOLDS.revised([_measured(rel_l2=0.011), _tier()], approval=APPROVAL)
    assert changed.digest != reg.digest


def _samples(n, case=CAL):
    return [CalibrationSample(case, f"step{i}", 0.001 * (i + 1), 0.01 * (i + 1)) for i in range(n)]


def test_rule2_limit_is_twice_the_largest_calibration_difference() -> None:
    entry = derive_rule2_limits(
        "video.self_attn.out", _samples(6), SANA25_THRESHOLDS, source=SOURCE
    )
    assert entry.rel_l2 == pytest.approx(0.012)
    assert entry.max_abs_over_ref_rms == pytest.approx(0.12)
    assert entry.source["inputs"] == 6
    with pytest.raises(ThresholdError, match="5 recorded inputs, rule 2 needs at least 6"):
        derive_rule2_limits("x", _samples(5), SANA25_THRESHOLDS, source=SOURCE)
    with pytest.raises(ThresholdError, match=r"not calibration cases"):
        derive_rule2_limits("x", _samples(6) + _samples(1, VAL), SANA25_THRESHOLDS, source=SOURCE)


def test_rule2_exception_needs_measured_and_finite_metrics() -> None:
    entry = _measured(rel_l2=0.01, max_abs=0.05)
    closer = dict(native_vs_fp32=_metrics(0.001, 0.001), official_vs_fp32=_metrics(0.01, 0.01))
    # A missing measurement fails on its own; the FP32 comparison cannot stand in for it.
    unmeasured = judge(entry, _metrics(None, 0.1), ref_rms=1.0, **closer)
    assert not unmeasured.passed
    assert unmeasured.reasons == ("rel_l2 and max_abs must both be measured",)
    # The FP32 comparisons must themselves be finite to rescue a tensor over the limit.
    nonfinite = dict(closer, native_vs_fp32=_metrics(0.001, 0.001, finite=10))
    assert not judge(entry, _metrics(0.02, 0.1), ref_rms=1.0, **nonfinite).passed
    assert judge(entry, _metrics(0.02, 0.1), ref_rms=1.0, **closer).passed


def test_judge_measured_limits() -> None:
    entry = _measured(rel_l2=0.01, max_abs=0.05)
    assert judge(entry, _metrics(0.01, 0.1), ref_rms=2.0).passed
    failed = judge(entry, _metrics(0.02, 0.2), ref_rms=2.0)
    assert not failed.passed and len(failed.reasons) == 2
    # Over the limit, but the native run is at least as close to FP32 as the official one.
    rescued = judge(
        entry,
        _metrics(0.02, 0.2),
        ref_rms=2.0,
        native_vs_fp32=_metrics(0.003, 0.01),
        official_vs_fp32=_metrics(0.004, 0.01),
    )
    assert rescued.passed
    assert not judge(
        entry,
        _metrics(0.02, 0.2),
        ref_rms=2.0,
        native_vs_fp32=_metrics(0.005, 0.01),
        official_vs_fp32=_metrics(0.004, 0.01),
    ).passed


def test_judge_nonfinite_zero_reference_and_tier() -> None:
    entry = _measured()
    assert judge(entry, _metrics(0.0, 0.0, finite=15), ref_rms=1.0).reasons == (
        "NaN or Inf present",
    )
    assert not judge(entry, _metrics(None, 0.0), ref_rms=0.0).passed
    assert not judge(entry, _metrics(None, 1e-9), ref_rms=0.0).passed
    tier = _tier()
    assert judge(tier, _metrics(0.5, 0.5, violations=0), ref_rms=1.0, tolerance=CELL).passed
    assert not judge(tier, _metrics(0.0, 0.01, violations=3), ref_rms=1.0).passed
    assert not judge(tier, _metrics(0.0, 0.01), ref_rms=1.0).passed


def test_judge_zero_reference_still_needs_a_tier_count() -> None:
    tier = _tier()
    assert judge(tier, _metrics(0.0, 0.0, violations=0), ref_rms=0.0, tolerance=CELL).passed
    assert not judge(tier, _metrics(0.0, 0.0), ref_rms=0.0).passed
    assert not judge(tier, _metrics(0.0, 0.0, violations=1), ref_rms=0.0).passed


@pytest.mark.parametrize("ref_rms", [math.nan, math.inf, -1.0])
def test_judge_rejects_an_invalid_reference_rms(ref_rms) -> None:
    verdict = judge(_measured(), _metrics(0.001, 0.1), ref_rms=ref_rms)
    assert not verdict.passed
    assert verdict.reasons == (f"reference RMS {ref_rms} is not finite and >= 0",)


def test_tier_verdict_needs_the_contract_cell_it_names() -> None:
    """Violations only count when they were measured against the entry's own cell."""
    tier, cell = _tier(), tier_tolerance(_tier())
    zero = _metrics(0.0, 0.01, violations=0)
    assert judge(tier, zero, ref_rms=1.0, tolerance=cell).passed
    missing = judge(tier, zero, ref_rms=1.0)
    assert not missing.passed and "the tolerance the violations were counted with" in (
        missing.reasons[0]
    )
    looser = replace(cell, atol=cell.atol * 10)
    other = judge(tier, zero, ref_rms=1.0, tolerance=looser)
    assert not other.passed and "counted against" in other.reasons[0]
    unknown = replace(tier, dtype="float8_e4m3fn")
    verdict = judge(unknown, zero, ref_rms=1.0, tolerance=cell)
    assert not verdict.passed and "no WS1 contract cell" in verdict.reasons[0]


def test_non_finite_scalar_metrics_never_pass() -> None:
    """A NaN metric that got past ComparisonMetrics must still fail every comparison."""
    entry = _measured()
    for name in ("rel_l2", "max_abs"):
        bad = _metrics(0.001, 0.001)
        object.__setattr__(bad, name, math.nan)
        assert not judge(entry, bad, ref_rms=1.0).passed
        closer = {"native_vs_fp32": bad, "official_vs_fp32": _metrics(0.5, 0.5)}
        assert not judge(entry, _metrics(0.5, 0.5), ref_rms=1.0, **closer).passed


def test_tier_entry_resolves_from_the_ws1_contract() -> None:
    spec = tier_tolerance(_tier())
    assert (spec.op_class, spec.dtype_name) == ("attention", "bfloat16")
    assert (spec.atol, spec.rtol) == (5e-2, 2e-2)
    with pytest.raises(ThresholdError, match="not a WS1 tier"):
        tier_tolerance(_measured())


def test_score_only_accepts_sealed_validation_cases() -> None:
    reg = SANA25_THRESHOLDS.revised([_measured(rel_l2=0.01, max_abs=0.05)], approval=APPROVAL)
    ref = reg.ref("video.self_attn.out")
    assert reg.score(ref, _metrics(0.005, 0.01), case_id=VAL, ref_rms=1.0).passed
    assert not reg.score(ref, _metrics(0.5, 0.01), case_id=VAL, ref_rms=1.0).passed
    with pytest.raises(ThresholdError, match="calibration case and cannot be scored"):
        reg.score(ref, _metrics(0.005, 0.01), case_id=CAL, ref_rms=1.0)
    with pytest.raises(ThresholdError, match="not a validation case .* seal it first"):
        reg.score(ref, _metrics(0.005, 0.01), case_id="sana25-reload-heldout", ref_rms=1.0)
    sealed = reg.revised([], validation_cases=["sana25-reload-heldout"], approval=APPROVAL)
    assert sealed.score(
        ref, _metrics(0.005, 0.01), case_id="sana25-reload-heldout", ref_rms=1.0
    ).passed


def test_rule2_rejects_inconsistent_inputs() -> None:
    samples = _samples(6)
    with pytest.raises(ThresholdError, match="duplicate calibration"):
        derive_rule2_limits(
            "x", samples + [replace(samples[0], rel_l2=0.4)], SANA25_THRESHOLDS, source=SOURCE
        )
    old = replace(_measured(), rel_l2_eps_version="old")
    assert not judge(old, _metrics(0.0, 0.0), ref_rms=0.0).passed
    assert judge(_measured(), _metrics(0.0, 0.0), ref_rms=0.0).passed
    assert not judge(
        _measured(),
        _metrics(0.02, 0.1),
        ref_rms=1.0,
        native_vs_fp32=_metrics(0.001, 0.001, numel=1, finite=1),
        official_vs_fp32=_metrics(0.02, 0.1),
    ).passed


def test_revision_preserves_one_shot_case_iterators() -> None:
    registry = SANA25_THRESHOLDS.revised(
        [],
        approval=APPROVAL,
        calibration_cases=iter(["new-cal"]),
        validation_cases=iter(["new-val"]),
    )
    assert registry.calibration_cases == SANA25_THRESHOLDS.calibration_cases | {"new-cal"}
    assert registry.validation_cases == SANA25_THRESHOLDS.validation_cases | {"new-val"}
    with pytest.raises(ThresholdError, match="cannot move"):
        registry.revised([], approval=APPROVAL, validation_cases=iter(["new-cal"]))


def test_history_key_must_name_its_entry() -> None:
    """Entry B stored under key A would apply B's limit to a report that names A."""
    data = json.loads(
        json.dumps(SANA25_THRESHOLDS.revised([_measured()], approval=APPROVAL).to_dict())
    )
    data["history"]["video.cross_attn.out"] = data["history"].pop("video.self_attn.out")
    with pytest.raises(ThresholdError, match=r"history key 'video.cross_attn.out' holds"):
        ThresholdRegistry.from_dict(data)


def test_negative_calibration_difference_is_rejected() -> None:
    for field_name in ("rel_l2", "max_abs_over_ref_rms"):
        samples = _samples(6)
        samples[0] = replace(samples[0], **{field_name: -0.001})
        with pytest.raises(ThresholdError, match="negative difference on step0"):
            derive_rule2_limits("x", samples, SANA25_THRESHOLDS, source=SOURCE)


def test_registry_pins_the_ws1_contract_version() -> None:
    """A tier verdict uses the contract version the registry was reviewed against."""
    assert SANA25_THRESHOLDS.contract_version == "ws1-c1-v2"
    reg = SANA25_THRESHOLDS.revised([_tier()], approval=APPROVAL)
    assert reg.contract_version == "ws1-c1-v2"
    assert reg.to_dict()["contract_version"] == "ws1-c1-v2"
    ref, zero = reg.ref("op.linear_attention.out"), _metrics(0.0, 0.0, violations=0)
    assert reg.score(ref, zero, case_id=VAL, ref_rms=1.0, tolerance=CELL).passed
    stale = replace(reg, contract_version="ws1-c1-v1")
    verdict = stale.score(ref, zero, case_id=VAL, ref_rms=1.0, tolerance=CELL)
    assert not verdict.passed and "pins WS1 contract ws1-c1-v1" in verdict.reasons[0]
    with pytest.raises(ThresholdError, match="contract_version"):
        data = reg.to_dict()
        del data["contract_version"]
        ThresholdRegistry.from_dict(data)
    with pytest.raises(ThresholdError, match="changing the WS1 contract needs a full rerun"):
        reg.revised([], contract_version="ws1-c1-v3", approval=APPROVAL)
    moved = reg.revised([], contract_version="ws1-c1-v3", approval=RERUN)
    assert moved.contract_version == "ws1-c1-v3" and moved.digest != reg.digest


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda d: d.pop("revision"),
        lambda d: d.pop("history"),
        lambda d: d.pop("calibration_cases"),
        lambda d: d["history"]["video.self_attn.out"][0].pop("entry"),
        lambda d: d.__setitem__("history", ["not", "a", "mapping"]),
        lambda d: d["approvals"]["2"].pop("reason"),
    ],
)
def test_malformed_registry_document_raises_a_threshold_error(corrupt) -> None:
    data = json.loads(
        json.dumps(SANA25_THRESHOLDS.revised([_measured()], approval=APPROVAL).to_dict())
    )
    corrupt(data)
    with pytest.raises(ThresholdError):
        ThresholdRegistry.from_dict(data)
