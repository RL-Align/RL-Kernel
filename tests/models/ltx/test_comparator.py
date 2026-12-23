# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the LTX-2.5 comparator and its numeric limits (RFC #1208 row 07).

The tensors and limits are synthetic. Expected distances are worked out by hand: the usual pair
is ``[3, 4, 0, 0]`` (norm 5, RMS 2.5) and ``[3, 4.5, 0, 0]``, which is 0.1 away in relative L2
and 0.2 away in maximum error over RMS.
"""

from __future__ import annotations

import functools
import json
import math
import struct
from dataclasses import fields, replace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.ltx.comparator import (
    COMPARATOR_VERSION,
    RecordedRun,
    measure,
    score_exact,
    score_limits,
)
from rl_engine.models.ltx.evidence import (
    EvidenceError,
    EvidenceReport,
    EvidenceTrace,
    TensorRecord,
    VerdictRecord,
)
from rl_engine.models.ltx.numeric_limits import (
    APPROVAL,
    LIMITS_SCHEMA_VERSION,
    LimitRegistry,
    NumericLimit,
)
from rl_engine.models.ltx.strict_profile import STRICT_PROFILES
from tests.models.ltx.test_evidence_schema import (
    RUN_IDS,
    SHORT_SIGMAS,
    _drift,
    _fp32_run,
    _manifest,
    _run,
)

PATH = "captures[0]"
PROFILE = "native-cpu-synthetic"  # the execution profile of a native ``_manifest()``
HELD_OUT = {"split": "held_out", "case_id": "held-out-1"}
REFERENCE, CANDIDATE = [3.0, 4.0, 0.0, 0.0], [3.0, 4.5, 0.0, 0.0]
NAN, INF = float("nan"), float("inf")
BF16, FP32 = torch.bfloat16, torch.float32
(STRICT_PROFILE,) = STRICT_PROFILES.values()
CUDA_RUNTIME = STRICT_PROFILE.runtime(STRICT_PROFILE.operators)
ROCM_RUNTIME = {
    "device_kind": "rocm",
    "device_name": "AMD Instinct MI300X",
    "torch_version": "2.13.0+rocm7.1",
    "cuda_version": "None",
    "compute_dtype": "bfloat16",
    "attention_route": "aten::_scaled_dot_product_flash_attention",
    "max_batch_size": 1,
    "tf32": False,
    "deterministic": True,
}


def _probe(values, dtype=BF16, *, name="probe", stream="video", layout=None, **changes):
    """A run that captured one tensor outside of the denoising steps."""
    tensor = values if isinstance(values, torch.Tensor) else torch.tensor(values, dtype=dtype)
    layout = "BTC"[: tensor.ndim] if layout is None else layout
    record = TensorRecord.capture(tensor, name=name, layout=layout, stream=stream)
    fields = {"inputs": (), "absent_inputs": (), "plan": None, "run_id": f"probe-{next(RUN_IDS)}"}
    manifest = _manifest(**{**fields, **HELD_OUT, **changes})
    return RecordedRun(EvidenceTrace.seal(manifest, captures=(record,)), {PATH: tensor})


def _official(values=REFERENCE, dtype=BF16, **changes):
    return _probe(values, dtype, producer="official", **changes)


def _fp32(values, dtype=FP32, runtime=None, **changes):
    runtime = {**_manifest().runtime, "compute_dtype": "float32", **(runtime or {})}
    return _probe(values, dtype, **{"producer": "official", "runtime": runtime, **changes})


def _proposed(**changes):
    fields = dict(
        revision=1,
        profile_id=PROFILE,
        tensor_name="probe",
        stream="video",
        fixture_version="synthetic-v1",
        comparator=COMPARATOR_VERSION,
        tier="measured",
        measured_rel_l2=0.05,
        measured_max_abs_over_rms=0.1,
        repeat_rel_l2=0.0,
        repeat_max_abs_over_rms=0.0,
        recorded_inputs=6,
        calibration_case_id="calibration-1",
        status="proposed",
        approved_by=None,
        approval_url=None,
        values_sha256=None,
    )
    return NumericLimit(**{**fields, **changes})


def _approved(**changes):
    return _proposed(**changes).approve("maintainer", "https://example.com/approval")


FP32_TIER = dict(tier="fp32_reduction", measured_rel_l2=0.0, measured_max_abs_over_rms=0.0)


def _registry(*entries):
    return LimitRegistry(LIMITS_SCHEMA_VERSION, entries)


def _refuses(reason, function, *args, path=PATH, **kwargs):
    with pytest.raises(EvidenceError, match=reason) as caught:
        function(path, *args, **kwargs)
    assert caught.value.path.startswith(path)


# Metrics


def test_metrics_match_hand_computed_values():
    candidate = _probe([[3.0, 4.5], [0.0, -0.25]])
    reference = _official([[3.0, 4.0], [0.0, 0.0]])
    verdict = measure(PATH, candidate, reference)
    metrics = verdict.metrics
    assert (verdict.mode, verdict.status, verdict.limit_id) == ("report_only", "reported", None)
    assert verdict.comparator == COMPARATOR_VERSION
    assert (metrics.numel, metrics.mismatched_elements, metrics.first_mismatch) == (4, 2, (0, 1))
    assert (metrics.nonfinite_candidate, metrics.nonfinite_reference) == (0, 0)
    assert metrics.max_abs == 0.5
    assert metrics.max_abs_over_rms == 0.5 / 2.5
    assert metrics.rel_l2 == pytest.approx(math.sqrt(0.5**2 + 0.25**2) / 5, rel=1e-15)
    assert metrics.violations == 0
    # The reference sets the scale, so the comparison has a direction.
    back = measure(PATH, reference, candidate).metrics
    assert back.rel_l2 == pytest.approx(math.sqrt(0.3125 / 29.3125), rel=1e-15)


def test_metrics_are_computed_in_fp64():
    """The FP32 sum of these squares loses the small terms."""
    values = torch.ones(4097)
    values[0] = 4096.0
    metrics = measure(PATH, _probe(values + 1), _official(values)).metrics
    assert metrics.rel_l2 == pytest.approx(math.sqrt(4097 / (4096**2 + 4096)), rel=1e-14)
    # 1 + 2**-30 is 1.0 in FP32.
    wide = torch.tensor([1.0 + 2**-30], dtype=torch.float64)
    metrics = measure(PATH, _probe([1.0], FP32), _official(wide)).metrics
    assert metrics.max_abs == 2**-30 and metrics.mismatched_elements == 1


def test_dtypes_are_compared_by_value():
    exact = measure(PATH, _probe(CANDIDATE), _official(CANDIDATE, FP32)).metrics
    assert (exact.mismatched_elements, exact.first_mismatch, exact.max_abs) == (0, None, 0.0)
    # 0.1 rounds to 0x3DCD in BF16 and to 0x3DCCCCCD in FP32.
    rounded, stored = (
        struct.unpack("<f", struct.pack("<I", bits))[0] for bits in (0x3DCD0000, 0x3DCCCCCD)
    )
    metrics = measure(PATH, _probe([1.0, 0.1]), _official([1.0, 0.1], FP32)).metrics
    assert metrics.first_mismatch == (1,) and metrics.max_abs == rounded - stored


def test_mismatch_within_a_dtype_counts_bits():
    metrics = measure(PATH, _probe([1.0, 0.0, -0.0]), _official([1.0, 0.0, 0.0])).metrics
    assert (metrics.mismatched_elements, metrics.first_mismatch) == (1, (2,))
    assert (metrics.max_abs, metrics.rel_l2) == (0.0, 0.0)
    for dtype in (torch.float64, torch.float16, torch.int64, torch.uint8, torch.bool):
        metrics = measure(PATH, _probe([1, 0], dtype), _official([1, 1], dtype)).metrics
        assert (metrics.mismatched_elements, metrics.first_mismatch) == (1, (1,))
        assert metrics.max_abs == 1.0


def test_first_mismatch_of_scalar_strided_and_many():
    metrics = measure(PATH, _probe(2.5, FP32), _official(2.0, FP32)).metrics
    assert (metrics.first_mismatch, metrics.max_abs, metrics.rel_l2) == ((), 0.5, 0.25)
    reference = torch.zeros(7, 5, 2)
    candidate = reference.clone()
    candidate[3:, 2, 1] = candidate[:, 3:, 1] = 1.0
    pair = (_probe(candidate.permute(2, 1, 0)), _official(reference.permute(2, 1, 0)))
    metrics = measure(PATH, *pair).metrics
    assert (metrics.mismatched_elements, metrics.first_mismatch) == (18, (1, 2, 3))


# Bitwise verdicts


def test_exact_verdict():
    verdict = score_exact(PATH, _probe(REFERENCE), _probe(REFERENCE))
    assert (verdict.mode, verdict.status, verdict.limit_id) == ("bitwise", "pass", None)
    one_ulp = torch.tensor(REFERENCE, dtype=BF16)
    one_ulp.view(torch.int16)[1] += 1
    for values in (one_ulp, [3.0, 4.0, 0.0, -0.0]):
        verdict = score_exact(PATH, _probe(values), _probe(REFERENCE))
        assert (verdict.status, verdict.metrics.mismatched_elements) == ("fail", 1)
    assert score_exact(PATH, _probe(REFERENCE, FP32), _probe(REFERENCE)).status == "fail"
    assert score_exact(PATH, _probe([REFERENCE]), _probe(REFERENCE)).status == "fail"
    verdict = score_exact(PATH, _probe([1.0, NAN]), _probe([1.0, NAN]))  # equal bits do not help
    assert (verdict.status, verdict.metrics.mismatched_elements) == ("fail", 0)


@pytest.mark.parametrize(
    "key", ["device_name", "torch_version", "attention_route", "tf32", "extra"]
)
def test_exact_across_runtimes_is_refused(key):
    """Equal bits from two runtimes are not a repeat."""
    other = {**_manifest().runtime, key: 0 if key == "tf32" else "other"}  # 0 == False in Python
    _refuses(key, score_exact, _probe(REFERENCE), _probe(REFERENCE, runtime=other))
    _refuses(key, score_exact, _probe(REFERENCE, runtime=other), _probe(REFERENCE))


def test_exact_needs_one_profile_and_one_case():
    _refuses("profiles", score_exact, _probe(REFERENCE), _official(REFERENCE))
    _refuses("seed", score_exact, _probe(REFERENCE), _probe(REFERENCE, seed=18))


# Bounded verdicts


@pytest.mark.parametrize(
    "rel_l2, max_over_rms, violations",
    [(0.05, 0.1, 0), (0.0499, 0.1, 1), (0.05, 0.0999, 1), (0.0499, 0.0999, 2)],
)
def test_calibrated_limit_is_twice_the_measurement(rel_l2, max_over_rms, violations):
    limit = _approved(measured_rel_l2=rel_l2, measured_max_abs_over_rms=max_over_rms)
    verdict = score_limits(PATH, _probe(CANDIDATE), _official(), _registry(limit))
    assert (verdict.metrics.rel_l2, verdict.metrics.max_abs_over_rms) == (0.1, 0.2)
    assert verdict.metrics.violations == violations
    assert verdict.status == ("fail" if violations else "pass")
    assert (verdict.mode, verdict.limit_id) == ("bounded", limit.limit_id)
    assert VerdictRecord.from_json(verdict.to_json()) == verdict


def test_limit_id_names_the_entry_and_its_revision():
    ids = {_approved().limit_id, _approved(revision=2).limit_id, _approved(stream=None).limit_id}
    ids |= {_approved(tensor_name="other").limit_id, _approved(fixture_version="v2").limit_id}
    assert len(ids) == 5


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("side", ["candidate", "reference", "both"])
@pytest.mark.parametrize("value", [NAN, INF, -INF])
@pytest.mark.parametrize("tier", [{}, FP32_TIER])
def test_nonfinite_values_fail(exact, side, value, tier):
    broken = [3.0, value, 0.0, 0.0]
    candidate = _probe(REFERENCE if side == "reference" else broken, FP32)
    make = _probe if exact else _official
    reference = make(REFERENCE if side == "candidate" else broken, FP32)
    if exact:
        verdict = score_exact(PATH, candidate, reference)
    else:
        limits = _registry(_approved(**tier))
        fp32 = _fp32([3.0, 4.25, 0.0, 0.0])
        verdict = score_limits(PATH, candidate, reference, limits, fp32=fp32)
        violations = verdict.metrics.violations
        assert violations > 0 if tier else violations == 2
        # Nor does an FP32 run that is broken in the same way excuse it.
        fp32 = _fp32(broken)
        assert score_limits(PATH, candidate, reference, limits, fp32=fp32).status == "fail"
    metrics = verdict.metrics
    assert verdict.status == "fail"
    assert metrics.nonfinite_candidate == (side != "reference")
    assert metrics.nonfinite_reference == (side != "candidate")
    assert metrics.max_abs is metrics.max_abs_over_rms is metrics.rel_l2 is None


def test_shape_layout_and_dtype_mismatches_fail():
    limits, reference = _registry(_approved()), _official([REFERENCE])
    fp32 = _fp32([REFERENCE])
    # Broadcasting would make the first two equal.
    for candidate in (
        _probe(REFERENCE),
        _probe([REFERENCE, REFERENCE]),
        _probe([[*REFERENCE, 0.0]]),
        _probe([REFERENCE], layout="CT"),
    ):
        for verdict in (
            score_limits(PATH, candidate, reference, limits, fp32=fp32),
            score_exact(PATH, candidate, _probe([REFERENCE])),
        ):
            assert (verdict.status, verdict.metrics) == ("fail", None)
        assert measure(PATH, candidate, reference).status == "reported"
    # A candidate that is wider than its reference was cast by mistake.
    verdict = score_limits(PATH, _probe([REFERENCE], FP32), reference, limits, fp32=fp32)
    assert (verdict.status, verdict.metrics.violations) == ("fail", 0)
    for ours, theirs, status in (
        (BF16, FP32, "pass"),
        (torch.int64, torch.int64, "pass"),
        (torch.int32, torch.int64, "fail"),  # only floating dtypes may differ
    ):
        runs = (_probe([3, 4], ours), _official([3, 4], theirs))
        assert score_limits(PATH, *runs, limits).status == status


def test_distances_that_overflow_fail():
    """The values are finite, but their squares are not, even in FP64."""
    reference = _official([1e200, 1e200], torch.float64)
    limits = _registry(_approved())
    verdict = score_limits(PATH, _probe([1e200, 2e200], torch.float64), reference, limits)
    assert (verdict.status, verdict.metrics.rel_l2) == ("fail", None)


@pytest.mark.parametrize("dtype", [BF16, FP32])
@pytest.mark.parametrize("scale", [1.0, 2.0**-100])
def test_all_zero_candidate_fails(dtype, scale):
    """With an epsilon of 1e-12, zeros would pass against a real gradient of 1e-30."""
    limits = _registry(_approved(measured_rel_l2=0.4999, measured_max_abs_over_rms=100.0))
    reference = _official(torch.tensor(REFERENCE, dtype=dtype) * scale)
    verdict = score_limits(PATH, _probe([0.0] * 4, dtype), reference, limits)
    metrics = verdict.metrics
    assert (verdict.status, metrics.violations) == ("fail", 1)
    assert (metrics.rel_l2, metrics.max_abs_over_rms, metrics.epsilon) == (1.0, 1.6, 2.0**-149)


@pytest.mark.parametrize("tier", [{}, FP32_TIER])
@pytest.mark.parametrize("has_fp32", [False, True])
def test_all_zero_reference_accepts_only_zeros(tier, has_fp32):
    """Section 3, rule 6. The candidate is closer to the FP32 run, and that does not help."""
    limits, reference = _registry(_approved(**tier)), _official([0.0] * 4, FP32)
    fp32 = _fp32([1e-3] * 4) if has_fp32 else None

    def score(value):
        candidate = _probe([0.0, 0.0, value, 0.0], FP32)
        return score_limits(PATH, candidate, reference, limits, fp32=fp32)

    for value in (1e-3, -1e-30, 2.0**-149):
        verdict = score(value)
        assert verdict.status == "fail" and verdict.metrics.violations > 0
    assert score(0.0).status == "pass"
    negative = score(-0.0)  # a zero with other bits
    assert (negative.status, negative.metrics.mismatched_elements) == ("pass", 1)


@pytest.mark.parametrize(
    "candidate, reference, oracle, status",
    [
        (CANDIDATE, REFERENCE, [3.0, 4.25, 0.0, 0.0], "pass"),  # equally close
        (CANDIDATE, REFERENCE, [3.0, 4.375, 0.0, 0.0], "pass"),
        (CANDIDATE, REFERENCE, [3.0, 4.125, 0.0, 0.0], "fail"),
        # Closer in one distance only: maximum error 0.25 against 0.375, but L2 0.5 against 0.375.
        ([4.25] * 4, [4.375, 4.0, 4.0, 4.0], [4.0] * 4, "fail"),
        # The other way round: L2 0.5 against 0.75, but maximum error 0.5 against 0.375.
        ([4.5, 4.0, 4.0, 4.0], [4.375] * 4, [4.0] * 4, "fail"),
    ],
)
def test_fp32_exception(candidate, reference, oracle, status):
    """Section 3, rule 2. Over the limit, only being as close to FP32 as the official run helps."""
    limits = _registry(_approved(measured_rel_l2=0.001, measured_max_abs_over_rms=0.001))
    runs = (_probe(candidate), _official(reference))
    assert score_limits(PATH, *runs, limits).status == "fail"
    verdict = score_limits(PATH, *runs, limits, fp32=_fp32(oracle))
    assert (verdict.status, verdict.metrics.violations) == (status, 2)
    assert verdict.fp32.dtype == "float32"
    # A tensor within its limit needs no exception.
    runs, limits = (_probe(CANDIDATE), _official()), _registry(_approved())
    assert score_limits(PATH, *runs, limits, fp32=_fp32(REFERENCE)).status == "pass"


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"producer": "native"}, "official"),  # it would share the native run's mistakes
        ({"runtime": {"compute_dtype": "bfloat16"}}, "compute_dtype"),
        ({"runtime": {"tf32": True}}, "tf32"),
        ({"case_id": "held-out-2"}, "case_id"),
        ({"seed": 18}, "seed"),
        ({"dtype": BF16}, "float32"),
        ({"layout": "C"}, "layout"),
        ({"values": [*CANDIDATE, 0.0]}, "shape"),
        ({"values": [0.0]}, "shape"),  # it would broadcast
        ({"name": "other"}, "name"),
    ],
)
def test_fp32_run_must_be_the_official_one_on_the_same_input(changes, reason):
    runs, limits = (_probe(CANDIDATE), _official()), _registry(_approved())
    _refuses(reason, score_limits, *runs, limits, fp32=_fp32(**{"values": CANDIDATE, **changes}))


@pytest.mark.parametrize("scale", [2.0**-40, 1.0, 2.0**40])
@pytest.mark.parametrize(
    "index, error, violations",
    [
        # |r| / RMS is 1.6 here, so the tolerance is (1 + 1.6) * 1e-4 of the RMS.
        (1, 2.5e-4, 0),
        (1, 2.7e-4, 1),
        # It is 0 here, so only the absolute part is left.
        (2, 0.9e-4, 0),
        (2, 1.1e-4, 1),
        (slice(2, 4), 1.1e-4, 2),
    ],
)
def test_fp32_tier_scales_the_reference_to_unit_rms(scale, index, error, violations):
    """Where the official code already runs in FP32. The contract's FP32 reduction is 1e-4/1e-4."""
    reference = torch.tensor(REFERENCE) * scale
    candidate = reference.clone()
    candidate[index] += error * 2.5 * scale
    limits = _registry(_approved(**FP32_TIER))
    verdict = score_limits(PATH, _probe(candidate), _official(reference), limits)
    assert verdict.metrics.violations == violations
    assert verdict.status == ("fail" if violations else "pass")


def test_fp32_tier_has_the_same_tolerance_for_gradients():
    tolerances = [
        resolve_tolerance(load_contract(), judgment=name, op_class="reduction", dtype="float32")
        for name in ("forward_accuracy", "gradient_accuracy")
    ]
    assert [(t.atol, t.rtol) for t in tolerances] == [(1e-4, 1e-4)] * 2


def test_fp32_tier_needs_an_fp32_reference():
    limits = _registry(_approved(**FP32_TIER))
    _refuses("bfloat16", score_limits, _probe(REFERENCE), _official(), limits)
    # Rounding the native result to BF16 is an error of the native run.
    values = [3.01, 4.0, 0.0, 0.0]
    verdict = score_limits(PATH, _probe(values), _official(values, FP32), limits)
    assert (verdict.status, verdict.metrics.violations) == ("fail", 1)


# Refusals


@pytest.mark.parametrize(
    "entries, reason",
    [
        ((), "no numeric limit"),
        ((_proposed(),), "proposed"),
        ((_approved(profile_id="other"),), "profile_id"),
        ((_approved(tensor_name="probe2"),), "tensor_name"),
        ((_approved(stream="audio"),), "stream"),
        ((_approved(stream=None),), "stream"),
        ((_approved(fixture_version="synthetic-v2"),), "fixture_version"),
        ((_approved(comparator="other-v1"),), "comparator"),
    ],
)
@pytest.mark.parametrize("values", [REFERENCE, [NAN] * 4])
def test_score_refuses(entries, reason, values):
    """Neither equal tensors nor a sure failure give a verdict without an approved limit."""
    _refuses(reason, score_limits, _probe(values), _official(), _registry(*entries))
    # The same entry with one field put right is accepted, so the reason is the right one.
    assert score_limits(PATH, _probe(REFERENCE), _official(), _registry(_approved()))


def test_calibration_case_is_not_scored():
    limits = _registry(_approved())
    for changes in ({"case_id": "calibration-1"}, {"split": "calibration"}):
        runs = (_probe(CANDIDATE, **changes), _official(**changes))
        _refuses("calibration", score_limits, *runs, limits)
        assert measure(PATH, *runs).status == "reported"


@pytest.mark.parametrize("key", ["device_kind", "device_name", "torch_version", "cuda_version"])
def test_bounded_across_runtimes_needs_permission(key):
    limits = _registry(_approved())
    runs = (_probe(CANDIDATE), _official(runtime={**_manifest().runtime, key: "other"}))
    _refuses(key, score_limits, *runs, limits)
    assert score_limits(PATH, *runs, limits, cross_runtime=True).status == "pass"


def test_bounded_allows_the_official_route():
    """The official run uses the vendor's own kernels, and its manifest says so."""
    runtime = {**_manifest().runtime, "attention_route": "vendor", "deterministic": False}
    official = _official(runtime=runtime)
    assert score_limits(PATH, _probe(CANDIDATE), official, _registry(_approved())).status == "pass"


def test_runs_must_share_their_case_and_hold_the_tensor():
    limits, candidate = _registry(_approved()), _probe(CANDIDATE)
    _refuses("seed", score_limits, candidate, _official(seed=18), limits)
    _refuses("fixture_version", score_limits, candidate, _official(fixture_version="v2"), limits)
    _refuses("candidate", measure, candidate, _official(), path="captures[1]")
    edited = replace(candidate, tensors={PATH: torch.tensor(REFERENCE, dtype=BF16)})
    _refuses("recorded digest", score_limits, edited, _official(), limits)
    _refuses("recorded digest", score_exact, _probe(CANDIDATE), edited)
    _refuses("reference", measure, candidate, replace(_official(), tensors={}))


def test_a_run_is_not_compared_with_itself():
    """The tensors are equal, but the manifests name one execution."""
    limits, runs = _registry(_approved()), {}
    for side, make in (("candidate", _probe), ("reference", _official), ("fp32", _fp32)):
        runs[side] = make(REFERENCE, run_id="one")
    other = _official()
    for function in (measure, score_exact):
        _refuses("run_id 'one'", function, runs["candidate"], _probe(REFERENCE, run_id="one"))
    _refuses("run_id 'one'", score_limits, runs["candidate"], runs["reference"], limits)
    for pair in ((runs["candidate"], other), (_probe(REFERENCE), runs["reference"])):
        _refuses("run_id 'one'", score_limits, *pair, limits, fp32=runs["fp32"])
        assert score_limits(PATH, *pair, limits, fp32=_fp32(REFERENCE)).status == "pass"


def test_rocm_record_uses_the_same_comparator(monkeypatch):
    def unavailable(*args, **kwargs):
        raise AssertionError("the comparator touched CUDA")

    for name in ("_lazy_init", "is_available", "device_count"):
        monkeypatch.setattr(torch.cuda, name, unavailable)
    rocm = _probe(CANDIDATE, runtime=ROCM_RUNTIME)
    assert score_exact(PATH, rocm, _probe(CANDIDATE, runtime=ROCM_RUNTIME)).status == "pass"
    limits = _registry(_approved())
    assert score_limits(PATH, rocm, _official(runtime=ROCM_RUNTIME), limits).status == "pass"

    official = _official(runtime=CUDA_RUNTIME)
    _refuses("device_kind", score_limits, rocm, official, limits)
    assert score_limits(PATH, rocm, official, limits, cross_runtime=True).status == "pass"
    _refuses("runtime", score_exact, rocm, _probe(CANDIDATE, runtime=CUDA_RUNTIME))
    assert measure(PATH, rocm, official).status == "reported"


# Registry


def test_shipped_registry_is_empty():
    """Row 19 adds the first limits."""
    assert LimitRegistry.load(STRICT_PROFILES).entries == ()


def test_registry_round_trips_and_knows_its_profiles(tmp_path):
    profile_id = STRICT_PROFILE.profile_id
    strict = functools.partial(_approved, profile_id=profile_id)
    entries = (strict(), _proposed(profile_id=profile_id, stream="audio"))
    registry = _registry(*entries, strict(stream=None, **FP32_TIER))
    file = tmp_path / "limits.json"
    file.write_text(registry.to_json())
    assert LimitRegistry.load(STRICT_PROFILES, file) == registry
    file.write_text(_registry(strict(), _approved()).to_json())
    with pytest.raises(EvidenceError, match=PROFILE) as caught:
        LimitRegistry.load(STRICT_PROFILES, file)
    assert caught.value.path == "entries[1].profile_id"


def _rejects_registry(edit, path, reason):
    document = json.loads(_registry(_approved()).to_json())
    edit(document)
    with pytest.raises(EvidenceError, match=reason) as caught:
        LimitRegistry.from_json(json.dumps(document))
    assert caught.value.path == path


@pytest.mark.parametrize(
    "name",
    [f.name for f in fields(NumericLimit) if f.name not in ("tier", "status", *APPROVAL)],
)
def test_edited_entry_loses_its_approval(name):
    value = getattr(_proposed(), name)
    if name == "stream":
        value = "audio"
    else:
        value += {str: "-2", int: 1, float: 0.01}[type(value)]

    def edit(document):
        document["entries"][0][name] = value

    _rejects_registry(edit, "entries[0].values_sha256", "changed after its approval")
    # A new approval covers the new value.
    _proposed(**{name: value}).approve("maintainer", "https://example.com/approval-2")


@pytest.mark.parametrize(
    "changes, path",
    [
        ({"measured_rel_l2": 0.5}, "measured_rel_l2"),  # a limit of exactly 1
        ({"measured_rel_l2": 0.7}, "measured_rel_l2"),
        ({"measured_rel_l2": 0.0}, "measured_rel_l2"),
        ({"measured_max_abs_over_rms": 0.0}, "measured_max_abs_over_rms"),
        ({"measured_rel_l2": -0.1}, "measured_rel_l2"),
        ({"measured_rel_l2": NAN}, "measured_rel_l2"),
        ({"measured_max_abs_over_rms": INF}, "measured_max_abs_over_rms"),
        ({"repeat_rel_l2": -0.1}, "repeat_rel_l2"),
        ({"repeat_rel_l2": 0.1001}, "measured_rel_l2"),
        ({"repeat_max_abs_over_rms": 0.2001}, "measured_max_abs_over_rms"),
        ({"recorded_inputs": 5}, "recorded_inputs"),
        ({"revision": 0}, "revision"),
        ({**FP32_TIER, "measured_rel_l2": 0.01}, "measured_rel_l2"),
        ({**FP32_TIER, "repeat_max_abs_over_rms": 0.01}, "repeat_max_abs_over_rms"),
        ({**FP32_TIER, "recorded_inputs": 5}, "recorded_inputs"),
        ({"tier": "attention"}, "tier"),
        ({"approved_by": "maintainer"}, "approved_by"),
        ({"status": "approved"}, "approved_by"),
        ({"status": "approved", "approved_by": "maintainer"}, "approval_url"),
        ({"status": "approved", "approved_by": "m", "approval_url": "u"}, "values_sha256"),
    ],
)
def test_invalid_limits(changes, path):
    with pytest.raises(EvidenceError) as caught:
        _proposed(**changes)
    assert caught.value.path == path
    _proposed(measured_rel_l2=0.4999, repeat_rel_l2=0.9998)  # the last valid values


@pytest.mark.parametrize(
    "edit, path, reason",
    [
        (lambda d: d.pop("entries"), "entries", "missing"),
        (lambda d: d.update(schema_version="v0"), "schema_version", "ltx-2.5"),
        (lambda d: d.update(note="x"), "note", "unknown field"),
        (lambda d: d.update(entries={}), "entries", "list"),
        (lambda d: d["entries"].append(3), "entries[1]", "object"),
        (lambda d: d["entries"][0].pop("stream"), "entries[0].stream", "missing"),
    ],
)
def test_malformed_registry_is_rejected(edit, path, reason):
    _rejects_registry(edit, path, reason)


@pytest.mark.parametrize(
    "name, value, reason",
    [
        ("limit", 1.0, "unknown field"),
        ("stream", "depth", "video"),
        ("revision", "1", "int"),
        ("revision", True, "int"),
        ("measured_rel_l2", "0", "float"),
        ("tensor_name", "", "nonempty"),
    ],
)
def test_malformed_entry_is_rejected(name, value, reason):
    _rejects_registry(lambda d: d["entries"][0].update({name: value}), f"entries[0].{name}", reason)


def test_two_revisions_of_one_limit_are_rejected():
    with pytest.raises(EvidenceError, match="duplicate") as caught:
        _registry(_approved(), _proposed(revision=2))
    assert caught.value.path == "entries[1]"


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", "3", '{"entries": [], "entries": []}', '{"entries": NaN}', "[" * 100_000],
)
def test_malformed_json_is_rejected(text, tmp_path):
    file = tmp_path / "limits.json"
    file.write_text(text)
    with pytest.raises(EvidenceError):
        LimitRegistry.load(STRICT_PROFILES, file)


# Reports


def _velocity_limits(rel_l2, max_over_rms):
    measured = dict(measured_rel_l2=rel_l2, measured_max_abs_over_rms=max_over_rms)
    entries = (_approved(tensor_name="velocity", stream=s, **measured) for s in ("video", "audio"))
    return _registry(*entries)


def _recorded(run=_run, **changes):
    return RecordedRun(*run(**{**HELD_OUT, "sigmas": SHORT_SIGMAS, **changes}))


def _seal(modes, candidate, reference, score, fp32=None):
    verdicts = tuple(
        score[modes[record.name]](path, candidate, reference)
        for path, record in candidate.trace.tensors()
        if record.name in modes
    )
    traces = (candidate.trace, reference.trace)
    report = EvidenceReport.seal(modes, *traces, verdicts, None if fp32 is None else fp32.trace)
    assert EvidenceReport.from_json(report.to_json()) == report
    return report


def test_teacher_forced_run_gives_a_full_report():
    """Every velocity is graded from the official state, and the update is only reported."""
    official = _recorded(producer="official")
    fed = {"states": official.tensors, "state_source": "reference"}
    native = _recorded(change=_drift, **fed)
    fp32 = _recorded(_fp32_run, states=official.tensors)
    modes = {"velocity": "bounded", "next_latent": "report_only"}

    def report(limits, fp32=None):
        bounded = functools.partial(score_limits, limits=limits, fp32=fp32)
        score = {"bounded": bounded, "report_only": measure}
        return _seal(modes, native, official, score, fp32)

    passed = report(_velocity_limits(0.4999, 10.0))
    assert (passed.status, passed.first_failure) == ("pass", None)
    assert len(passed.verdicts) == 2 * (4 * 2 + 2)
    # The FP32 run is within 1e-3 of the official one, so it does not excuse the native drift.
    failed = report(_velocity_limits(1e-4, 1e-4), fp32)
    assert (failed.status, failed.first_failure) == ("fail", "steps[0].passes[0].velocity.video")
    assert failed.verdicts[0].fp32 == fp32.trace.records[failed.first_failure]


def test_repeat_gives_a_bitwise_report():
    def last_audio(path, tensor):
        return tensor + 1 if path == "steps[1].next_latent.audio" else tensor

    first, second, third = _recorded(), _recorded(), _recorded(change=last_audio)
    modes, score = {"velocity": "bitwise", "next_latent": "bitwise"}, {"bitwise": score_exact}
    assert _seal(modes, first, second, score).status == "pass"
    report = _seal(modes, third, first, score)
    assert (report.status, report.first_failure) == ("fail", "steps[1].next_latent.audio")


def test_step_is_not_scored_after_the_states_diverge():
    def diverge(path, tensor):
        return tensor + 1 if path == "steps[0].next_latent.audio" else tensor

    official, native = _recorded(producer="official"), _recorded(change=diverge)
    limits = _velocity_limits(0.1, 0.1)
    first, second = (f"steps[{i}].passes[0].velocity.video" for i in range(2))
    assert score_limits(first, native, official, limits).status == "pass"
    _refuses("states", score_limits, native, official, limits, path=second)
    assert measure(second, native, official).status == "reported"
    # The same holds for the FP32 run, which here was fed the states of the diverged run.
    fed = _recorded(states=official.tensors, state_source="reference")
    fp32 = _recorded(_fp32_run, states=native.tensors)
    assert score_limits(first, fed, official, limits, fp32=fp32).status == "pass"
    _refuses("states", score_limits, fed, official, limits, fp32=fp32, path=second)
