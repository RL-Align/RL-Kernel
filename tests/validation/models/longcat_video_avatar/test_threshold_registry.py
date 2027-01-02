# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Expected numbers are worked out by hand from a reference of norm 5 and RMS 2.5."""

import json
import math
from collections import Counter
from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract
from rl_engine.validation.models.longcat_video_avatar import fixture_comparators
from rl_engine.validation.models.longcat_video_avatar import threshold_registry as registry
from rl_engine.validation.models.longcat_video_avatar.strict_profile import load_profiles
from rl_engine.validation.models.longcat_video_avatar.threshold_registry import (
    RunCheck,
    RunTensor,
    approve,
    grade,
    load_registry,
    propose,
    save,
    within_fp32_reduction_tier,
)

PROFILE, FIXTURE, STREAM, BLOCK = "cuda-test", "ai2v-v1", "self_attn.output", "blocks.0"
URL = "https://github.com/RL-Align/RL-Kernel/pull/1500#pullrequestreview-123"
BF16, FP32 = torch.bfloat16, torch.float32
BASE = (3.0, 4.0, 0.0, 0.0)
# One block with six inputs. The relative L2 is largest for SPREAD (0.5 / 5 = 0.1), the maximum
# over the RMS for SINGLE (0.375 / 2.5 = 0.15), and neither is the first or the last sample.
SMALL, SPREAD, SINGLE = (0, 0, 0, 0.0625), (0.25,) * 4, (0, 0, 0, 0.375)
ERRORS = [SMALL, SMALL, SPREAD, SINGLE, SMALL, SMALL]
RELATIVE_L2, MAX_OVER_RMS = 0.1, 0.15


def _sha(i):
    return f"{i:064x}"


def _values(error=(0,) * 4, dtype=BF16):
    return torch.tensor(BASE, dtype=dtype) + torch.as_tensor(error, dtype=dtype)


def _run(run_id, error=(0,) * 4, *, dtype=BF16, tensor=None, case="seed42", sha=_sha(999)):
    return RunTensor(_values(error, dtype) if tensor is None else tensor, run_id, case, sha)


def _official(run_id, error=(0,) * 4, *, record=6, **changes):
    check = RunCheck("official", run_id, _sha(record))
    return replace(_run(run_id, error, **changes), check=check)


def _fp32(error=(0,) * 4, *, run_id="fp32", check=None, **changes):
    run = _run(run_id, error, **{"dtype": FP32, **changes})
    return replace(run, check=check or RunCheck("fp32", run_id, _sha(7)))


def _samples(errors=ERRORS, *, dtype=BF16, repeats=((0,) * 4,) * 6):
    samples = []
    for i, (error, repeat) in enumerate(zip(errors, repeats)):
        where = {"case": "seed17", "sha": _sha(i)}
        official = _official("official-1", error, record=4, dtype=dtype, **where)
        repeated = torch.tensor(error) + torch.tensor(repeat)
        again = _official("official-2", repeated, record=5, dtype=dtype, **where)
        samples.append((official, again, _fp32(run_id="fp32-cal", **where)))
    return samples


def _proposed(samples=None, **options):
    names = {"profile_id": PROFILE, "fixture_version": FIXTURE, "stream": STREAM, "block": BLOCK}
    options = {**names, **options}
    return propose(_samples() if samples is None else samples, **options)


def _approved(entry=None):
    entry = entry or _proposed()
    return approve(entry, reviewed_sha256=entry.values_sha256, approval_url=URL)


def _fp32_tier():
    samples = _samples([(0,) * 4] * 6, dtype=FP32)
    return _proposed(samples, stream="speech", block="whisper", tier="fp32_reduction")


def _grade(native, official=None, entries=None, **options):
    entries = [_approved()] if entries is None else entries
    options = {
        "profile_id": PROFILE,
        "fixture_version": FIXTURE,
        "stream": STREAM,
        "block": BLOCK,
        "boundary": "step3",
        **options,
    }
    return grade(entries, native, official or _official("official"), **options)


# Schema


def test_schema_records_the_largest_differences():
    entry = _proposed()
    assert entry.measured_relative_l2 == pytest.approx(RELATIVE_L2, rel=1e-12)
    assert entry.measured_max_abs_over_rms == pytest.approx(MAX_OVER_RMS, rel=1e-12)
    assert entry.limits.relative_l2 == pytest.approx(0.2, rel=1e-12)
    assert entry.limits.max_abs_over_rms == pytest.approx(0.3, rel=1e-12)
    assert entry.inputs == tuple(_sha(i) for i in range(6))
    assert dict(entry.official_records) == {"official-1": _sha(4), "official-2": _sha(5)}
    assert dict(entry.fp32_records) == {"fp32-cal": _sha(7)}
    assert (entry.stream, entry.block, entry.dtype) == (STREAM, BLOCK, "torch.bfloat16")
    assert (entry.revision, entry.calibration_case_id, entry.approved) == (1, "seed17", False)


def test_schema_records_the_repeat_variance():
    # Neither maximum is at the first or the last sample, and each is at another one.
    none = (0,) * 4
    repeats = [none, none, (0.25,) * 4, (0, 0, 0, 0.25), none, none]
    entry = _proposed(_samples(repeats=repeats))
    spread, single = math.sqrt(3.25**2 + 4.25**2 + 2 * 0.25**2), math.sqrt(25 + 0.375**2)
    assert entry.repeat_relative_l2 == pytest.approx(0.5 / spread, rel=1e-12)
    assert entry.repeat_max_abs_over_rms == pytest.approx(0.5 / single, rel=1e-12)
    assert entry.limits == _proposed().limits  # the first official run sets them, not the repeat


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"limit": 0.2}, "limit"),
        ({"stream": " "}, "stream"),
        ({"profile_id": 3}, "profile_id"),
        ({"dtype": "torch.int64"}, "dtype"),
        ({"tier": "attention"}, "tier"),
        ({"revision": 0}, "revision"),
        ({"revision": True}, "revision"),
        (
            {"measured_relative_l2": 0.5},
            "relative L2 of 0.5",
        ),  # a limit of exactly 1 passes all zeros
        ({"measured_relative_l2": 0.0}, "measured"),
        ({"measured_max_abs_over_rms": 0.0}, "measured"),
        ({"measured_max_abs_over_rms": -0.1}, "measured_max_abs_over_rms"),
        ({"repeat_relative_l2": True}, "repeat_relative_l2"),
        ({"repeat_relative_l2": -0.1}, "repeat_relative_l2"),
        ({"repeat_relative_l2": 0.21}, "repeat"),
        ({"repeat_max_abs_over_rms": 0.31}, "repeat"),
        ({"tier": "fp32_reduction", "dtype": "torch.float32"}, "fp32_reduction"),
        ({"block": " "}, "block"),
        ({"inputs": []}, "distinct"),
        ({"inputs": [_sha(i) for i in range(5)]}, "distinct"),
        ({"inputs": [_sha(i) for i in (0, 1, 2, 3, 4, 4)]}, "distinct"),
        ({"inputs": ["x"] * 6}, "SHA-256"),
        ({"inputs": {BLOCK: [_sha(i) for i in range(6)]}}, "SHA-256"),
        ({"inputs": 1}, "structure"),
        ({"fp32_records": {}}, "fp32_records"),
        ({"fp32_records": {"fp32-cal": "x"}}, "SHA-256"),
        ({"fp32_records": {" ": _sha(7)}}, "fp32_records"),
        ({"fp32_records": {"official-2": _sha(7)}}, "both an official and an FP32 run"),
        ({"fp32_records": {"fp32-cal": _sha(4)}}, "one record under two run IDs"),
        (
            {"official_records": {"official-1": _sha(4), "official-2": _sha(4)}},
            "one record under two run IDs",
        ),
        ({"official_records": {}}, "official_records"),
        ({"official_records": {"official-1": _sha(4)}}, "official_records"),  # no repeat
        ({"official_records": {"official-1": _sha(4), "official-2": "x"}}, "SHA-256"),
        ({"official_records": {"official-1": _sha(4), "": _sha(5)}}, "official_records"),
        ({"official_records": None}, "structure"),
        ({"approval_url": URL}, "approv"),
        ({"approved_sha256": _sha(1)}, "approv"),
    ],
)
def test_schema_rejects_an_invalid_entry(tmp_path, changes, reason):
    path = tmp_path / "thresholds.json"
    save([_proposed()], path)
    document = json.loads(path.read_text())
    document["entries"][0].update(changes)
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=reason):
        load_registry([PROFILE], path)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_schema_rejects_nonfinite_numbers(bad):
    for entry in (_proposed(), _fp32_tier()):
        for name in ("measured_relative_l2", "measured_max_abs_over_rms"):
            for field in (name, name.replace("measured", "repeat")):
                with pytest.raises(ValueError):
                    replace(entry, **{field: bad})


def test_schema_fp32_tier_has_no_repeat_variance():
    for name in ("repeat_relative_l2", "repeat_max_abs_over_rms"):
        with pytest.raises(ValueError, match="fp32_reduction"):
            replace(_fp32_tier(), **{name: 0.01})


@pytest.mark.parametrize(
    "edit, reason",
    [
        (lambda text: text.replace(registry.SCHEMA, "v0"), "schema"),
        (lambda text: text.replace('"entries"', '"note": 1, "entries"'), "schema"),
        (lambda text: text.replace('"revision": 1', '"revision": 1, "revision": 1'), "duplicate"),
        (lambda text: text.replace('"revision": 1,', ""), "revision"),
        (
            lambda text: text.replace('"repeat_relative_l2": 0.0', '"repeat_relative_l2": NaN'),
            "NaN",
        ),
        (lambda text: "[]", "schema"),
        (lambda text: text.replace('"entries": [', '"entries": [3, '), "structure"),
    ],
)
def test_schema_rejects_a_malformed_file(tmp_path, edit, reason):
    path = tmp_path / "thresholds.json"
    save([_proposed()], path)
    edited = edit(path.read_text())
    assert edited != path.read_text()
    path.write_text(edited)
    with pytest.raises(ValueError, match=reason):
        load_registry([PROFILE], path)


def test_schema_round_trip_and_known_profiles(tmp_path):
    path = tmp_path / "thresholds.json"
    entries = (_approved(), _fp32_tier())
    save(entries, path)
    assert load_registry([PROFILE], path) == entries
    with pytest.raises(ValueError, match="cuda-test.*unknown profile"):
        load_registry(["other"], path)
    with pytest.raises(ValueError, match="duplicate"):
        save([_approved(), _proposed(supersedes=_approved())], tmp_path / "new.json")
    document = json.loads(path.read_text())
    document["entries"] *= 2
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="duplicate"):
        load_registry([PROFILE], path)


def test_proposed_file_loads(tmp_path):
    """The limits of row 41: five blocks with ten tensors each, and three of the whole model."""
    entries = load_registry(load_profiles())
    blocks = Counter(entry.block for entry in entries)
    assert blocks == {
        **{f"blocks.{i}": 10 for i in (0, 12, 24, 36, 47)},
        **dict.fromkeys(("model", "x_embedder", "t_embedder"), 1),
    }
    for entry in entries:
        assert entry.approval_url is None  # so ``grade`` refuses it
        assert len(set(entry.inputs)) == 8  # one for each step
        assert entry.calibration_case_id == "ai2v-seed17"
    save(entries, tmp_path / "thresholds.json")
    assert registry.THRESHOLDS_PATH.read_text() == (tmp_path / "thresholds.json").read_text()


def test_schema_comparator_version_covers_its_constants():
    """A change of any of these needs a new COMPARATOR_VERSION, and new measurements."""
    tier = load_contract()["judgments"]["forward_accuracy"]["by_op_class"]["reduction"]["float32"]
    assert registry.COMPARATOR_VERSION == "longcat-fixture-comparator-v1"
    assert fixture_comparators.RELATIVE_L2_EPS_V1 == 1e-12
    assert (registry.LIMIT_FACTOR, registry.MIN_INPUTS) == (2, 6)
    assert (tier["atol"], tier["rtol"]) == (1e-4, 1e-4)


# Calibration


def test_calibration_needs_enough_consistent_samples():
    samples = _samples()
    case = tuple(replace(run, case_id="seed42") for run in samples[5])
    for wrong, reason in (
        ([], "one case and dtype"),
        (samples[:5], "distinct"),
        (samples[:5] + samples[4:5], "distinct"),
        (samples[:5] + _samples(dtype=FP32)[5:], "one case and dtype"),
        (samples[:5] + [case], "one case and dtype"),
    ):
        with pytest.raises(ValueError, match=reason):
            _proposed(wrong)
    assert _proposed(iter(samples)) == _proposed(samples)  # one sample in memory is enough


def test_calibration_tier_must_fit_the_measurements():
    entry, equal = _fp32_tier(), [(0,) * 4] * 6
    assert (entry.tier, entry.measured_relative_l2) == ("fp32_reduction", 0)
    with pytest.raises(ValueError, match="is zero"):
        _proposed(_samples(equal, dtype=FP32))
    for samples in (_samples(dtype=FP32), _samples(equal)):  # different, or not in FP32
        with pytest.raises(ValueError, match="fp32_reduction"):
            _proposed(samples, tier="fp32_reduction")


def test_calibration_rejects_an_official_run_that_is_all_wrong():
    for error in ((-3, -4, 0, 0), (3, 4, 0, 0)):  # all zeros, and twice the FP32 values
        # Rule 6 asks for a report of this difference, so the error gives its name and size.
        with pytest.raises(ValueError, match=f"{STREAM}/{BLOCK}.* relative L2 of 1.0 "):
            _proposed(_samples([SMALL] * 5 + [error]))


def test_calibration_with_an_all_zero_fp32_tensor():
    *samples, (official, again, fp32) = _samples()
    fp32 = replace(fp32, tensor=torch.zeros(4))
    for value in (0, 1e-20):
        tensor = torch.full((4,), value, dtype=BF16)
        runs = replace(official, tensor=tensor), replace(again, tensor=tensor.clone())
        if value == 0:
            assert _proposed([*samples, (*runs, fp32)]).limits == _proposed().limits
        else:
            with pytest.raises(ValueError, match="all zeros"):
                _proposed([*samples, (*runs, fp32)])


def test_calibration_repeat_of_an_all_zero_official_tensor():
    zeros, *samples = _samples()
    zeros = tuple(replace(run, tensor=torch.zeros_like(run.tensor)) for run in zeros)
    assert _proposed([zeros, *samples]).repeat_max_abs_over_rms == 0
    again = replace(zeros[1], tensor=torch.full((4,), 1e-14, dtype=BF16))
    with pytest.raises(ValueError, match="all zeros"):
        _proposed([(zeros[0], again, zeros[2]), *samples])


def _with_run(sample, side, run_id, record):
    sample = list(sample)
    check = replace(sample[side].check, run_id=run_id, record_sha256=_sha(record))
    sample[side] = replace(sample[side], run_id=run_id, check=check)
    return tuple(sample)


@pytest.mark.parametrize("side", range(3))
def test_calibration_keeps_the_record_of_every_run(side):
    samples = _samples()
    own = samples[0][side].run_id
    several = [_with_run(sample, side, f"run-{i}", 100 + i) for i, sample in enumerate(samples)]
    expected = {"official-1": _sha(4), "official-2": _sha(5), "fp32-cal": _sha(7)}
    del expected[own]
    expected |= {f"run-{i}": _sha(100 + i) for i in range(6)}
    entry = _proposed(several)
    assert {**entry.official_records, **entry.fp32_records} == expected
    assert len(entry.fp32_records) == (6 if side == 2 else 1)
    for i in (0, 3, 5):
        one_other = [*samples[:i], _with_run(samples[i], side, own, 8), *samples[i + 1 :]]
        with pytest.raises(ValueError, match=f"{own}.*two records"):
            _proposed(one_other)


def test_calibration_records_cannot_change():
    entry, records = _proposed(), {"fp32-cal": _sha(7)}
    copied = replace(entry, fp32_records=records)
    records["other"] = _sha(8)
    assert copied == entry
    for mapping in (entry.official_records, entry.fp32_records):
        with pytest.raises(TypeError):
            mapping["other"] = _sha(8)


def test_calibration_run_has_one_role():
    first, *samples = _samples()
    for run_id in ("official-1", "official-2"):  # it has the other role in the other samples
        mixed = _with_run(_with_run(first, 0, "other-0", 1), 1, "other-1", 2)
        with pytest.raises(ValueError, match="both an official and an FP32 run"):
            _proposed([_with_run(mixed, 2, run_id, 9), *samples])


@pytest.mark.parametrize("side", range(3))
def test_calibration_needs_the_check_of_each_run(side):
    first, *samples = _samples()
    run = first[side]
    kind, other = ("fp32", "official") if side == 2 else ("official", "fp32")
    function = {"official": "check_reference_run", "fp32": "check_fp32_run"}[kind]
    assert run.check == RunCheck(kind, run.run_id, run.check.record_sha256)
    for check in (None, True, replace(run.check, kind=other), replace(run.check, run_id="x")):
        sample = list(first)
        sample[side] = replace(run, check=check)
        with pytest.raises(ValueError, match=f"{run.run_id}.*did not pass {function}"):
            _proposed([tuple(sample), *samples])


@pytest.mark.parametrize("side", range(3))
@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"case_id": "seed42"}, "case_id"),
        ({"input_sha256": _sha(500)}, "input_sha256"),
        ({"tensor": torch.tensor([3.0, 4.0, 0.0, math.nan])}, "3/4 finite"),
        ({"tensor": torch.ones(2, 2)}, "shape"),
    ],
)
def test_calibration_runs_must_belong_together(side, changes, reason):
    samples = _samples(dtype=FP32)
    _proposed(samples)
    sample = list(samples[4])
    sample[side] = replace(sample[side], **changes)
    with pytest.raises(ValueError, match=reason):
        _proposed([*samples[:4], tuple(sample), *samples[5:]])


def test_calibration_needs_three_runs():
    samples = _samples()
    first, again, fp32 = samples[0]
    renamed = [_with_run(samples[0], 2, name, 7)[2] for name in ("official-1", "official-2")]
    for runs, reason in (
        ((first, first, fp32), "run_id"),
        ((first, again, renamed[0]), "run_id"),
        ((first, again, renamed[1]), "run_id"),
        ((first, replace(again, tensor=first.tensor), fp32), "same tensor"),
        ((first, replace(again, tensor=first.tensor.detach()), fp32), "same tensor"),
        ((first, replace(again, tensor=again.tensor.float()), fp32), "dtype"),
        ((first, again, replace(fp32, tensor=fp32.tensor.to(BF16))), "float32"),
    ):
        with pytest.raises(ValueError, match=reason):
            _proposed([runs, *samples[1:]])


# Approval


def test_approval_records_the_reviewed_numbers():
    entry = _proposed()
    approved = _approved(entry)
    assert (approved.approved, approved.limits.approved) == (True, True)
    assert (approved.approval_url, approved.approved_sha256) == (URL, entry.values_sha256)
    assert (entry.approved, entry.limits.approved) == (False, False)
    with pytest.raises(ValueError, match="reviewed"):  # the entry was edited after the review
        edited = replace(entry, measured_relative_l2=0.11)
        approve(edited, reviewed_sha256=entry.values_sha256, approval_url=URL)
    with pytest.raises(ValueError, match="already approved"):
        approve(approved, reviewed_sha256=entry.values_sha256, approval_url=URL)


@pytest.mark.parametrize(
    "url",
    [
        "",
        None,
        "approved by the maintainer",
        "https://github.com/RL-Align/RL-Kernel/pull/1500",
        "https://github.com/other/RL-Kernel/pull/1500#pullrequestreview-123",
        "https://example.com/?" + URL,
        URL + "\n",
    ],
)
def test_approval_needs_a_link_to_a_review(url):
    entry = _proposed()
    with pytest.raises(ValueError, match="approv"):
        approve(entry, reviewed_sha256=entry.values_sha256, approval_url=url)


@pytest.mark.parametrize(
    "name, value",
    [
        ("profile_id", "other"),
        ("fixture_version", "v2"),
        ("comparator_version", "v2"),
        ("stream", "ffn.output"),
        ("dtype", "torch.float32"),
        ("revision", 2),
        ("measured_relative_l2", 0.11),
        ("measured_max_abs_over_rms", 0.16),
        ("repeat_relative_l2", 0.01),
        ("repeat_max_abs_over_rms", 0.01),
        ("block", "blocks.1"),
        ("inputs", [_sha(i) for i in range(7)]),
        ("calibration_case_id", "seed1337"),
        ("official_records", {"official-1": _sha(4), "official-2": _sha(8)}),
        ("official_records", {"official-1": _sha(4), "c": _sha(5)}),
        ("fp32_records", {"c": _sha(8)}),
    ],
)
def test_approval_does_not_cover_an_edit(tmp_path, name, value):
    path = tmp_path / "thresholds.json"
    save([_approved()], path)
    document = json.loads(path.read_text())
    assert document["entries"][0][name] != value
    document["entries"][0][name] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="changed after its approval"):
        load_registry([PROFILE, "other"], path)


def test_approval_of_a_change_needs_a_new_revision(tmp_path):
    path = tmp_path / "thresholds.json"
    first = _approved()
    changed = _samples([SMALL] * 5 + [SINGLE])
    save([_proposed()], path)
    save([_proposed(changed)], path)  # nothing is approved yet
    save([_proposed()], path)
    save([first], path)
    for entries in ([_proposed(changed)], [_approved(_proposed(changed))], [_proposed()]):
        with pytest.raises(ValueError, match="new revision"):
            save(entries, path)
    with pytest.raises(ValueError, match="drop"):
        save([], path)
    assert load_registry([PROFILE], path) == (first,)
    save([first, _fp32_tier()], path)  # an unchanged entry stays next to a new one
    save([first, _approved(_fp32_tier())], path)
    path.unlink()
    save([first], path)

    second = _proposed(changed, supersedes=first)
    assert second.revision == 2
    save([second], path)
    with pytest.raises(ValueError, match="only proposed"):
        _grade(_run("native"), entries=load_registry([PROFILE], path))
    with pytest.raises(ValueError, match="new revision"):
        save([first], path)
    save([_approved(second)], path)
    assert _grade(_run("native"), entries=load_registry([PROFILE], path))
    with pytest.raises(ValueError, match="supersede"):
        _proposed(stream="ffn.output", supersedes=first)
    with pytest.raises(ValueError, match="supersede"):
        _proposed(block="blocks.1", supersedes=first)


# Rule 2


@pytest.mark.parametrize(
    "error, relative, scaled, passed",
    [
        ((0, 0, 0, 0), 0, 0, True),
        ((0, 0, 0, 0.75), 0.15, 0.3, True),  # exactly the limit of the maximum
        ((0, 0, 0, 0.8125), 0.1625, 0.325, False),  # only the maximum is over
        ((0.5,) * 4, 0.2, 0.2, True),  # exactly the limit of the relative L2
        ((0.53125,) * 4, 0.2125, 0.2125, False),  # only the relative L2 is over
        ((-3, -4, 0, 0), 1, 1.6, False),  # all zeros
        ((-1.5, -2, 0, 0), 0.5, 0.8, False),  # half
    ],
)
def test_rule_2_limits(error, relative, scaled, passed):
    verdict = _grade(_run("native", error))
    assert (verdict.passed, bool(verdict)) == (passed, passed)
    assert verdict.native_vs_official.relative_l2 == pytest.approx(relative, rel=1e-12)
    assert verdict.native_vs_official.max_abs_over_rms == pytest.approx(scaled, rel=1e-12)
    assert verdict.entry_id.endswith(f"{STREAM}/{BLOCK}/r1")
    assert (verdict.limits.approved, verdict.native_vs_fp32) == (True, None)


def test_rule_2_each_block_has_its_own_limit(tmp_path):
    """The last block of the official code is 20 % away from FP32, the first one 1.25 %."""
    path, far = tmp_path / "thresholds.json", (0, 0, 0, 1.0)
    first, last = _proposed(_samples([SMALL] * 6)), _proposed(
        _samples([far] * 6), block="blocks.47"
    )
    save([_approved(first), _approved(last)], path)
    entries = load_registry([PROFILE], path)
    assert first.limits.relative_l2 == pytest.approx(0.025, rel=1e-12)
    assert last.limits.relative_l2 == pytest.approx(0.4, rel=1e-12)
    official = _official("official")
    for factor in (1.1, 0.75):  # 10 % too large, and 25 % too small
        native = _run("native", tensor=(factor * official.tensor.float()).to(BF16))
        verdict = _grade(native, official, entries)
        assert not verdict and verdict.reason.startswith(f"{STREAM}/{BLOCK}/step3")
        assert verdict.native_vs_official.boundary == f"{BLOCK}/step3"
        assert _grade(native, official, entries, block="blocks.47")
        with pytest.raises(ValueError, match="there is no threshold"):
            _grade(native, official, entries, block="blocks.5")


def _error(first=0.0, last=0.0):
    return first, first, first, last


@pytest.mark.parametrize(
    "native, official, passed",
    [
        # Every case is over the limit against the official run.
        (_error(last=0.5), _error(last=-0.5), True),  # as close to FP32 as the official run
        (_error(last=0.53125), _error(last=-0.5), False),  # further away in both metrics
        (_error(last=-0.8125), (0.5,) * 4, False),  # closer in relative L2, not in the maximum
        ((-0.5,) * 4, _error(last=0.75), False),  # closer in the maximum, not in relative L2
        ((-3, -4, 0, 0), (3, 4, 0, 0), False),  # all zeros, official 100 % away from FP32
        ((0, -4, 0, 0), (3, 4, 0, 0), False),  # closer, but official 100 % away from FP32
        ((3, 4, 0, 0), (-3, -4, 0, 0), False),  # nonzero against an all-zero official tensor
    ],
)
def test_rule_2_fp32_exception(native, official, passed):
    runs = _run("native", native), _official("official", official)
    assert not _grade(*runs)
    verdict = _grade(*runs, fp32=_fp32())
    assert verdict.passed is passed
    assert None not in (verdict.native_vs_fp32, verdict.official_vs_fp32)
    assert ("at least as close" in verdict.reason) is passed


def test_rule_2_no_exception_with_an_all_zero_fp32_tensor():
    zeros = _fp32(tensor=torch.zeros(4))
    assert not _grade(_run("native", (-1.5, -2, 0, 0)), fp32=zeros)


def test_rule_2_fp32_run_does_not_fail_a_tensor_within_its_limit():
    far = _run("native", (0, 0, 0, 0.5)), _official("official")
    assert _grade(*far, fp32=_fp32())


@pytest.mark.parametrize(
    "make, reason",
    [
        (lambda: _run("fp32", dtype=FP32), "check_fp32_run"),
        (lambda: _fp32(check=RunCheck("official", "fp32", _sha(7))), "check_fp32_run"),
        (lambda: _fp32(check=RunCheck("fp32", "other", _sha(7))), "check_fp32_run"),
        (lambda: _fp32(check=True), "check_fp32_run"),
        (lambda: _fp32(dtype=BF16), "float32"),
        (lambda: _fp32(run_id="native"), "run_id"),
        (lambda: _fp32(run_id="official"), "run_id"),
        (lambda: _fp32(sha=_sha(998)), "input_sha256"),
        (lambda: _fp32(case="seed1337"), "case_id"),
        (lambda: _fp32(tensor=torch.tensor([3.0, 4.0, 0.0, math.inf])), "3/4 finite"),
        (lambda: _fp32(tensor=torch.ones(1, 4)), "shape"),
    ],
)
def test_rule_2_exception_needs_a_checked_fp32_run(make, reason):
    """Also for a tensor within its limit, so that a wrong call does not wait for a bad one."""
    for error in ((0, 0, 0, 0), (0, 0, 0, 1)):
        with pytest.raises(ValueError, match=reason):
            _grade(_run("native", error), fp32=make())


def test_rule_2_needs_a_checked_official_run():
    """A tensor of the official code is no native tensor either."""
    native, official = _run("native"), _official("official")
    assert _grade(native, official)
    for check in (
        None,
        True,
        RunCheck("fp32", "official", _sha(6)),
        RunCheck("official", "other", _sha(6)),
    ):
        for fp32 in (None, _fp32()):
            with pytest.raises(ValueError, match="'official' did not pass check_reference_run"):
                _grade(native, replace(official, check=check), fp32=fp32)
    for kind in ("official", "fp32"):
        with pytest.raises(ValueError, match="'native' .*not a native run"):
            _grade(replace(native, check=RunCheck(kind, "native", _sha(6))), official)


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"kind": "native"}, "kind"),
        ({"kind": None}, "kind"),
        ({"run_id": " "}, "run_id"),
        ({"record_sha256": ""}, "SHA-256"),
    ],
)
def test_run_check_names_its_record(changes, reason):
    with pytest.raises(ValueError, match=reason):
        replace(RunCheck("official", "run", _sha(6)), **changes)


def test_rule_2_relative_l2_below_the_denominator_floor():
    """Below the floor of 1e-12, a tensor 100 % away has a relative L2 below 1."""
    tiny = torch.tensor([3e-13, 4e-13, 0, 0])
    official = _official("official", tensor=(2 * tiny).to(BF16))
    with pytest.raises(ValueError, match="floor"):
        _grade(
            _run("native", tensor=(3 * tiny).to(BF16)), _official("official", tensor=tiny.to(BF16))
        )
    with pytest.raises(ValueError, match="floor"):
        _grade(_run("native", tensor=1.5 * official.tensor), official, fp32=_fp32(tensor=tiny))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_rule_2_nonfinite_values(bad):
    corrupt = torch.tensor([3, 4, 0, bad], dtype=BF16)
    for fp32 in (None, _fp32()):
        verdict = _grade(_run("native", tensor=corrupt), fp32=fp32)
        assert not verdict and "3/4 finite" in verdict.reason
        with pytest.raises(ValueError, match="3/4 finite"):
            _grade(_run("native"), _official("official", tensor=corrupt), fp32=fp32)


def test_rule_2_all_zeros():
    zeros = torch.zeros(4, dtype=BF16)
    official = _official("official", tensor=zeros)
    assert _grade(_run("native", tensor=zeros.clone()), official)
    tiny = torch.tensor([0, 0, 0, 1e-30], dtype=BF16)
    for fp32 in (None, _fp32(tensor=zeros.float()), _fp32()):
        assert not _grade(_run("native", tensor=tiny), official, fp32=fp32)


def test_rule_2_fp32_tier_where_the_official_code_runs_in_fp32():
    entries, options = [_approved(_fp32_tier())], {"stream": "speech", "block": "whisper"}
    official = _official("official", dtype=FP32)
    # An RMS of 2.5 scales the absolute part: 2.5e-4 at a value of zero.
    for error, passed in ((2.4e-4, True), (2.6e-4, False), (-2.6e-4, False)):
        native = _run("native", (0, 0, 0, error), dtype=FP32)
        verdict = _grade(native, official, entries, **options)
        assert verdict.passed is passed and "the fp32_reduction limit" in verdict.reason
    for factor in (0, 0.5, 1.1):
        native = _run("native", tensor=factor * official.tensor)
        assert not _grade(native, official, entries, **options)


def test_rule_2_fp32_tier_needs_an_official_run_equal_to_its_fp32_run():
    """The tier is for code that runs in FP32, so there is no exception to earn."""
    options = {"entries": [_approved(_fp32_tier())], "stream": "speech", "block": "whisper"}
    official = _official("official", dtype=FP32)
    assert _grade(_run("native", dtype=FP32), official, fp32=_fp32(), **options)
    for error in ((0, 0, 0, 1e-6), (0, 0, 0, 1)):
        for native in (_run("native", error, dtype=FP32), _run("native", dtype=FP32)):
            with pytest.raises(ValueError, match="differs from its FP32 run"):
                _grade(native, official, fp32=_fp32(error), **options)


def test_grade_refuses_one_tensor_under_two_run_ids():
    native, official = _run("native"), _official("official")
    with pytest.raises(ValueError, match="same tensor"):
        _grade(replace(official, run_id="native", check=None), official)
    entries, where = [_approved(_fp32_tier())], {"stream": "speech", "block": "whisper"}
    fp32 = _fp32()
    with pytest.raises(ValueError, match="same tensor"):
        _grade(
            replace(native, tensor=fp32.tensor),
            _official("official", dtype=FP32),
            entries,
            fp32=fp32,
            **where,
        )


@pytest.mark.parametrize("run_id", ["official-1", "official-2", "fp32-cal"])
def test_grade_refuses_a_calibration_run(run_id):
    """Also under a held-out case and input, and in another role than in the calibration."""
    native, official, fp32 = _run("native"), _official("official"), _fp32()
    assert _grade(native, official, fp32=fp32)
    for runs in (
        (_run(run_id), official, None),
        (_run(run_id), official, fp32),
        (native, _official(run_id), None),
        (native, _official(run_id), fp32),
        (native, official, _fp32(run_id=run_id)),
    ):
        with pytest.raises(ValueError, match=f"'{run_id}'] is a calibration run"):
            _grade(*runs[:2], fp32=runs[2])


def test_grade_needs_an_approved_entry():
    native, entry = _run("native"), _approved()
    assert _grade(native, entries=[_approved(_fp32_tier()), entry])
    with pytest.raises(ValueError, match="only proposed"):
        _grade(native, entries=[_proposed()])
    with pytest.raises(ValueError, match="duplicate"):
        _grade(native, entries=[entry, _approved(_proposed(supersedes=entry))])
    for entries, options in (
        ([], {}),
        ([entry], {"profile_id": "other"}),
        ([entry], {"fixture_version": "v2"}),
        ([entry], {"stream": "ffn.output"}),
        ([entry], {"block": "blocks.1"}),
        ([_approved(_proposed(block="blocks.47"))], {}),
        ([_approved(replace(_proposed(), comparator_version="v0"))], {}),
    ):
        with pytest.raises(ValueError, match="there is no threshold"):
            _grade(native, entries=entries, **options)


@pytest.mark.parametrize("error", [(0, 0, 0, 0), (0, 0, 0, 1)])
@pytest.mark.parametrize(
    "native, official, reason",
    [
        ({}, {"run_id": "native"}, "run_id"),
        ({}, {"input_sha256": _sha(998)}, "input_sha256"),
        ({}, {"case_id": "seed1337"}, "case_id"),
        ({"case_id": "seed17"}, {"case_id": "seed17"}, "calibration"),
        ({"case_id": "Seed17 "}, {"case_id": "Seed17 "}, "calibration"),
        ({"input_sha256": _sha(4)}, {"input_sha256": _sha(4)}, "calibration"),
        ({}, {"tensor": _values(dtype=FP32)}, "dtype"),
        ({"tensor": _values(dtype=FP32)}, {}, "dtype"),
        ({"tensor": _values(dtype=FP32)}, {"tensor": _values(dtype=FP32)}, "dtype"),
        ({"tensor": torch.ones(1, dtype=BF16)}, {}, "shape"),
    ],
)
def test_grade_refuses_runs_that_do_not_belong_together(error, native, official, reason):
    ours = replace(_run("native", error), **native)
    with pytest.raises(ValueError, match=reason):
        _grade(ours, replace(_official(official.get("run_id", "official")), **official))


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"run_id": ""}, "run_id"),
        ({"case_id": None}, "case_id"),
        ({"input_sha256": "abc"}, "SHA-256"),
        ({"tensor": torch.ones(4, dtype=torch.int64)}, "floating-point"),
        ({"tensor": [1.0]}, "floating-point"),
    ],
)
def test_run_tensor_needs_its_origin(changes, reason):
    with pytest.raises(ValueError, match=reason):
        replace(_run("native"), **changes)


# Rule 5


@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e6])
def test_fp32_reduction_tier_scales_with_the_reference(scale):
    ref = scale * torch.tensor([1.0, -1.0, 2**0.5, 0.0])  # RMS 1 before scaling
    # The allowed error is 1e-4 at zero, and 1e-4 + 1e-4 at one.
    for index, error, passed in ((3, 0.9e-4, True), (3, 1.1e-4, False)) + (
        (1, 1.9e-4, True),
        (1, 2.1e-4, False),
    ):
        x = ref.clone()
        x[index] += scale * error
        assert within_fp32_reduction_tier(x, ref) is passed
    for factor in (0, 0.5, 1.001, -1):  # a wrong overall factor is not normalized away
        assert not within_fp32_reduction_tier(factor * ref, ref)


def test_fp32_reduction_tier_rejects_wrong_inputs():
    ref, zeros = torch.tensor([3.0, 4.0]), torch.zeros(2)
    assert within_fp32_reduction_tier(zeros, zeros)
    assert not within_fp32_reduction_tier(torch.tensor([0, 1e-40]), zeros)
    for bad in (math.nan, math.inf):
        corrupt = torch.tensor([3.0, bad])
        assert not within_fp32_reduction_tier(corrupt, ref)
        assert not within_fp32_reduction_tier(corrupt, zeros)
        with pytest.raises(ValueError, match="finite"):
            within_fp32_reduction_tier(ref, corrupt)
    for x, y in ((ref[:1], ref), (ref[None], ref), (ref[:0], ref[:0])):
        with pytest.raises(ValueError, match="shape"):
            within_fp32_reduction_tier(x, y)
    for x, y in ((ref.to(BF16), ref), (ref, ref.double())):
        with pytest.raises(ValueError, match="float32"):
            within_fp32_reduction_tier(x, y)
