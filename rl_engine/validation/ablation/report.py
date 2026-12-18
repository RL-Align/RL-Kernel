# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Per-configuration ablation report and strict matrix reproducibility gate."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional

import torch

from rl_engine.validation.ablation._common import (
    freeze_json_value,
    freeze_str_mapping,
    read_json_object,
)
from rl_engine.validation.ablation.fixed_input import (
    FIXED_INPUT_CASE_ID,
    FixedInputError,
    FixedInputManifest,
    fixed_input_fingerprint,
    load_fixed_input,
)
from rl_engine.validation.ablation.runner import (
    MATRIX_MANIFEST_FILENAME,
    AblationRunnerError,
    MatrixManifest,
    load_matrix_manifest,
)
from rl_engine.validation.ablation.scoring import REFERENCE_SCORER_IMPLEMENTATION_FINGERPRINT
from rl_engine.validation.ablation.selection import (
    GROUP_IDS,
    UNIT_IDS,
    AblationCase,
    GroupSelection,
    GroupSelectionError,
    ablation_case_fingerprint,
    ablation_case_from_dict,
    build_default_matrix,
)
from rl_engine.validation.cross_config.artifacts import ArtifactError, ArtifactStore
from rl_engine.validation.cross_config.schema import (
    AlignmentStatus,
    ScoreSide,
    SerializableModel,
)

__all__ = [
    "ABLATION_REPORT_SCHEMA_VERSION",
    "AblationReport",
    "AblationReportError",
    "CaseReportRow",
    "CaseReproducibilityResult",
    "DEFAULT_CLIP_EPSILON",
    "DEFAULT_TIS_CAP",
    "REPRODUCIBILITY_SCHEMA_VERSION",
    "ReproducibilityReport",
    "build_matrix_report",
    "discover_recorded_cases",
    "render_markdown",
    "validate_report_thresholds",
    "verify_matrix_reproducibility",
    "write_report",
]

ABLATION_REPORT_SCHEMA_VERSION = "ablation.matrix_report.v1"
REPRODUCIBILITY_SCHEMA_VERSION = "ablation.reproducibility.v1"

DEFAULT_CLIP_EPSILON = 0.2
DEFAULT_TIS_CAP = 2.0

REQUESTED_ARTIFACT = "requested.json"
ACTUAL_ARTIFACT = "actual.json"
COMPARISON_ARTIFACT = "comparison.json"
COMPLETE_ARTIFACT = "COMPLETE"
TOKEN_DIFFS_ARTIFACT = "token_diffs.pt"
SCORE_ROLLOUT_ARTIFACT = "score_rollout.pt"
SCORE_TRAINING_ARTIFACT = "score_training.pt"
MATRIX_REPORT_JSON_FILENAME = "matrix_report.json"
MATRIX_REPORT_MARKDOWN_FILENAME = "matrix_report.md"

VALID_COMPARISON_STATUSES = frozenset(
    {
        AlignmentStatus.PASS.value,
        AlignmentStatus.FAIL.value,
    }
)

_BITWISE_INT_DTYPE: Mapping[torch.dtype, torch.dtype] = {
    torch.float32: torch.int32,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float64: torch.int64,
}


class AblationReportError(RuntimeError):
    """A sealed attempt is missing, malformed, or cannot be reported."""


def validate_report_thresholds(clip_epsilon: float, tis_cap: float) -> tuple[float, float]:
    """Validate finite PPO clip epsilon and TIS upper cap thresholds."""

    if (
        isinstance(clip_epsilon, bool)
        or not isinstance(clip_epsilon, (int, float))
        or not math.isfinite(float(clip_epsilon))
        or not (0.0 < float(clip_epsilon) < 1.0)
    ):
        raise ValueError(f"clip_epsilon must be finite and in (0.0, 1.0); got {clip_epsilon!r}")
    if (
        isinstance(tis_cap, bool)
        or not isinstance(tis_cap, (int, float))
        or not math.isfinite(float(tis_cap))
        or float(tis_cap) <= 1.0
    ):
        raise ValueError(f"tis_cap must be finite and > 1.0; got {tis_cap!r}")
    return float(clip_epsilon), float(tis_cap)


def _freeze_backends(
    backends: Optional[Mapping[str, Iterable[str]]],
) -> Mapping[str, tuple[str, ...]]:
    if not backends:
        return MappingProxyType({})
    return MappingProxyType(
        {str(unit): tuple(str(item) for item in items) for unit, items in sorted(backends.items())}
    )


@dataclass(frozen=True)
class CaseReportRow(SerializableModel):
    """One configuration's measured deviation, read from sealed evidence."""

    case_id: str
    category: str
    units: Mapping[str, str]
    present: bool
    status: str
    attempt_id: str
    active_token_count: int
    mismatch_count: int
    mismatch_bits: Optional[int]
    fixed_threshold: Optional[float]
    granularity: str = "unit"
    runtime_granularity: str = "none"
    mismatch_rate: Optional[float] = None
    logp_abs_mean: Optional[float] = None
    logp_abs_p50: Optional[float] = None
    logp_abs_p99: Optional[float] = None
    logp_abs_max: Optional[float] = None
    log_ratio_mean: Optional[float] = None
    log_ratio_p50: Optional[float] = None
    log_ratio_p99: Optional[float] = None
    log_ratio_min: Optional[float] = None
    log_ratio_max: Optional[float] = None
    importance_ratio_mean: Optional[float] = None
    importance_ratio_p50: Optional[float] = None
    importance_ratio_p99: Optional[float] = None
    importance_ratio_min: Optional[float] = None
    importance_ratio_max: Optional[float] = None
    importance_ratio_abs_p50: Optional[float] = None
    importance_ratio_abs_p99: Optional[float] = None
    importance_ratio_abs_max: Optional[float] = None
    clip_rate: Optional[float] = None
    tis_trunc_rate: Optional[float] = None
    ratio_overflow_count: Optional[int] = None
    invalid_metrics: bool = False
    failure_reason: Optional[str] = None
    selection_match: Optional[bool] = None
    rollout_backends: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    training_backends: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    fallback_detected: bool = False
    readback_valid: Optional[bool] = None
    unverified_strict: bool = False
    group_readback_degraded: bool = False
    synthetic_model: bool = False
    prompt_logp_route: Optional[str] = None
    cost: Optional[Mapping[str, Any]] = None
    schema_version: str = ABLATION_REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "units", freeze_str_mapping(self.units))
        object.__setattr__(self, "present", bool(self.present))
        object.__setattr__(self, "invalid_metrics", bool(self.invalid_metrics))
        object.__setattr__(self, "fallback_detected", bool(self.fallback_detected))
        object.__setattr__(self, "unverified_strict", bool(self.unverified_strict))
        object.__setattr__(self, "group_readback_degraded", bool(self.group_readback_degraded))
        object.__setattr__(self, "synthetic_model", bool(self.synthetic_model))
        object.__setattr__(self, "rollout_backends", _freeze_backends(self.rollout_backends))
        object.__setattr__(self, "training_backends", _freeze_backends(self.training_backends))
        if self.cost is not None:
            object.__setattr__(self, "cost", freeze_json_value(dict(self.cost)))


@dataclass(frozen=True)
class AblationReport(SerializableModel):
    """The whole matrix in run order, with bitwise and contract verdicts per row."""

    experiment_id: str
    rows: tuple[CaseReportRow, ...]
    clip_epsilon: float = DEFAULT_CLIP_EPSILON
    tis_cap: float = DEFAULT_TIS_CAP
    schema_version: str = ABLATION_REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        clip_eps, cap = validate_report_thresholds(self.clip_epsilon, self.tis_cap)
        object.__setattr__(self, "clip_epsilon", clip_eps)
        object.__setattr__(self, "tis_cap", cap)
        object.__setattr__(self, "rows", tuple(self.rows))

    @property
    def strict_row(self) -> Optional[CaseReportRow]:
        for row in self.rows:
            if row.category == "strict":
                return row
        return None

    @property
    def native_row(self) -> Optional[CaseReportRow]:
        for row in self.rows:
            if row.category == "native-baseline":
                return row
        return None


@dataclass(frozen=True)
class CaseReproducibilityResult(SerializableModel):
    """Bitwise and readback reproducibility verdict for one matrix case."""

    case_id: str
    comparable: bool
    rollout_identical: bool
    training_identical: bool
    status_identical: bool
    identity_identical: bool = False
    readback_identical: Optional[bool] = None
    status_a: Optional[str] = None
    status_b: Optional[str] = None
    attempt_id_a: Optional[str] = None
    attempt_id_b: Optional[str] = None
    execution_fingerprint_a: Optional[str] = None
    execution_fingerprint_b: Optional[str] = None
    detail: Optional[str] = None


@dataclass(frozen=True)
class ReproducibilityReport(SerializableModel):
    """Matrix-level reproducibility verification across two sealed roots."""

    experiment_id: str
    reproducible: bool
    fixed_input_fingerprint_a: Optional[str] = None
    fixed_input_fingerprint_b: Optional[str] = None
    fixed_input_match: bool = False
    matrix_match: bool = False
    check_readback: bool = True
    cases: tuple[CaseReproducibilityResult, ...] = ()
    detail: Optional[str] = None
    schema_version: str = REPRODUCIBILITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "reproducible", bool(self.reproducible))
        object.__setattr__(self, "fixed_input_match", bool(self.fixed_input_match))
        object.__setattr__(self, "matrix_match", bool(self.matrix_match))
        object.__setattr__(self, "check_readback", bool(self.check_readback))
        object.__setattr__(self, "cases", tuple(self.cases))


def build_matrix_report(
    store: ArtifactStore,
    experiment_id: str,
    *,
    cases: Optional[Iterable[AblationCase]] = None,
    clip_epsilon: float = DEFAULT_CLIP_EPSILON,
    tis_cap: float = DEFAULT_TIS_CAP,
) -> AblationReport:
    """Build the per-configuration table from sealed attempts."""

    resolved_clip, resolved_cap = validate_report_thresholds(clip_epsilon, tis_cap)
    resolved = _resolve_cases(store, experiment_id, cases=cases)
    manifest = _try_load_fixed_manifest(store, experiment_id)
    rows = tuple(
        _case_row(
            store,
            experiment_id,
            case,
            clip_epsilon=resolved_clip,
            tis_cap=resolved_cap,
            manifest=manifest,
        )
        for case in resolved
    )
    return AblationReport(
        experiment_id=experiment_id,
        rows=rows,
        clip_epsilon=resolved_clip,
        tis_cap=resolved_cap,
    )


def verify_matrix_reproducibility(
    store_a: ArtifactStore,
    store_b: ArtifactStore,
    experiment_id: str,
    *,
    cases: Optional[Iterable[AblationCase]] = None,
    check_readback: bool = True,
) -> ReproducibilityReport:
    """Compare two independent runs of the same matrix, bit by bit and by identity."""

    fp_a, err_a = _load_fixed_input_fingerprint(store_a, experiment_id)
    fp_b, err_b = _load_fixed_input_fingerprint(store_b, experiment_id)
    if err_a is not None or err_b is not None:
        reasons = [msg for msg in (err_a, err_b) if msg is not None]
        return ReproducibilityReport(
            experiment_id=experiment_id,
            reproducible=False,
            fixed_input_fingerprint_a=fp_a,
            fixed_input_fingerprint_b=fp_b,
            fixed_input_match=False,
            matrix_match=False,
            check_readback=check_readback,
            cases=(),
            detail="; ".join(reasons),
        )
    assert fp_a is not None and fp_b is not None
    if fp_a != fp_b:
        return ReproducibilityReport(
            experiment_id=experiment_id,
            reproducible=False,
            fixed_input_fingerprint_a=fp_a,
            fixed_input_fingerprint_b=fp_b,
            fixed_input_match=False,
            matrix_match=False,
            check_readback=check_readback,
            cases=(),
            detail="fixed_input_fingerprint mismatch between store_a and store_b",
        )

    resolved, matrix_match, matrix_detail = _resolve_repro_cases(
        store_a,
        store_b,
        experiment_id,
        fixed_fp=fp_a,
        cases=cases,
    )
    if not resolved:
        return ReproducibilityReport(
            experiment_id=experiment_id,
            reproducible=False,
            fixed_input_fingerprint_a=fp_a,
            fixed_input_fingerprint_b=fp_b,
            fixed_input_match=True,
            matrix_match=False,
            check_readback=check_readback,
            cases=(),
            detail=matrix_detail or "empty case set",
        )

    per_case: list[CaseReproducibilityResult] = []
    all_comparable = True
    for case in resolved:
        result = _compare_repro_case(
            store_a,
            store_b,
            experiment_id,
            case,
            expected_fixed_fp=fp_a,
            check_readback=check_readback,
        )
        per_case.append(result)
        all_comparable = all_comparable and result.comparable

    if cases is not None:
        matrix_match = matrix_match and all(
            entry.attempt_id_a is not None and entry.attempt_id_b is not None for entry in per_case
        )

    overall = bool(matrix_match and all_comparable)
    detail = matrix_detail
    if detail is None and not all_comparable:
        detail = "one or more cases failed reproducibility checks"
    return ReproducibilityReport(
        experiment_id=experiment_id,
        reproducible=overall,
        fixed_input_fingerprint_a=fp_a,
        fixed_input_fingerprint_b=fp_b,
        fixed_input_match=True,
        matrix_match=matrix_match,
        check_readback=check_readback,
        cases=tuple(per_case),
        detail=detail,
    )


def render_markdown(report: AblationReport) -> str:
    """Render the matrix and readback evidence as deterministic markdown tables."""

    switch_mode = _resolve_switch_column_mode(report.rows)
    switch_header = {
        "group": "G1..G5",
        "unit": "attention/ffn/logp",
        "mixed": "config",
    }[switch_mode]

    lines = [
        f"# Fixed-input ablation report: {report.experiment_id}",
        "",
        f"Thresholds: `clip_epsilon={report.clip_epsilon}`, `tis_cap={report.tis_cap}`",
        "",
        f"| case_id | category | {switch_header} | active_tokens | mismatch_bits | mismatch_rate |"
        " logp_abs_mean | logp_abs_p99 | logp_abs_max | log_ratio_mean | ratio_p99 |"
        " ratio_overflow | clip_rate | tis_trunc_rate | flags |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---"
        " | --- |",
    ]
    for row in report.rows:
        lines.append(
            "| {case_id} | {category} | {switches} | {active} | {bits} | {mrate} |"
            " {abs_mean} | {abs_p99} | {abs_max} | {lr_mean} | {ratio_p99} |"
            " {ratio_overflow} | {clip} | {tis} | {flags} |".format(
                case_id=row.case_id,
                category=row.category,
                switches=_format_switches(row, switch_mode),
                active=row.active_token_count if row.present else "-",
                bits=_format_int(row.mismatch_bits),
                mrate=_format_float(row.mismatch_rate),
                abs_mean=_format_float(row.logp_abs_mean),
                abs_p99=_format_float(row.logp_abs_p99),
                abs_max=_format_float(row.logp_abs_max),
                lr_mean=_format_float(row.log_ratio_mean),
                ratio_p99=_format_float(row.importance_ratio_p99),
                ratio_overflow=_format_int(row.ratio_overflow_count),
                clip=_format_float(row.clip_rate),
                tis=_format_float(row.tis_trunc_rate),
                flags=_format_flags(row),
            )
        )

    lines.extend(
        [
            "",
            "## Backend & Readback Evidence",
            "",
            "| case_id | rollout_backends | training_backends | fallback |"
            " readback_valid | runtime_granularity | prompt_logp_route | notes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in report.rows:
        notes: list[str] = []
        if row.failure_reason:
            notes.append(row.failure_reason)
        if row.ratio_overflow_count:
            notes.append(f"ratio_overflow_count={row.ratio_overflow_count}")
        lines.append(
            "| {case_id} | {rollout_b} | {training_b} | {fallback} |"
            " {rb_valid} | {runtime_granularity} | {route} | {notes} |".format(
                case_id=row.case_id,
                rollout_b=_format_backends(row.rollout_backends) if row.present else "-",
                training_b=_format_backends(row.training_backends) if row.present else "-",
                fallback=("yes" if row.fallback_detected else "no") if row.present else "-",
                rb_valid=(
                    "-"
                    if not row.present or row.readback_valid is None
                    else ("yes" if row.readback_valid else "no")
                ),
                runtime_granularity=row.runtime_granularity if row.present else "-",
                route=(row.prompt_logp_route or "-") if row.present else "-",
                notes=_escape_markdown_cell("; ".join(notes)) if notes else "-",
            )
        )

    lines.extend(
        (
            "",
            "Two verdicts: `mismatch_bits` is bitwise inequality on active tokens"
            " (strict must be zero without degraded flags);"
            " `mismatch_count` (in JSON) counts tokens beyond the fixed contract threshold.",
            "",
        )
    )
    return "\n".join(lines)


def write_report(report: AblationReport, output_dir: str | Path) -> dict[str, Path]:
    """Write `matrix_report.json` and `matrix_report.md`."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / MATRIX_REPORT_JSON_FILENAME
    markdown_path = directory / MATRIX_REPORT_MARKDOWN_FILENAME
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": markdown_path}


def discover_recorded_cases(store: ArtifactStore, experiment_id: str) -> dict[str, AblationCase]:
    """Discover recorded AblationCase definitions from an experiment's cases directory."""

    cases_dir = store.experiment_dir(experiment_id) / "cases"
    if not cases_dir.is_dir():
        return {}
    discovered: dict[str, AblationCase] = {}
    for case_dir in sorted(path for path in cases_dir.iterdir() if path.is_dir()):
        if case_dir.name == FIXED_INPUT_CASE_ID:
            continue
        attempt_dir = store.completed_attempt(experiment_id, case_dir.name)
        candidate_dirs: list[Path] = []
        if attempt_dir is not None:
            candidate_dirs.append(attempt_dir)
        else:
            candidate_dirs.extend(
                sorted(
                    (
                        p
                        for p in case_dir.iterdir()
                        if p.is_dir() and (p / REQUESTED_ARTIFACT).is_file()
                    ),
                    reverse=True,
                )
            )
        for candidate in candidate_dirs:
            req_path = candidate / REQUESTED_ARTIFACT
            if not req_path.is_file():
                continue
            try:
                requested = _read_json(req_path)
                raw_case = requested.get("case", {}).get("requested", {}).get("ablation_case")
                if isinstance(raw_case, Mapping):
                    discovered[case_dir.name] = ablation_case_from_dict(dict(raw_case))
                    break
            except (AblationReportError, GroupSelectionError, KeyError, TypeError, ValueError):
                continue
    return discovered


def _load_fixed_input_fingerprint(
    store: ArtifactStore,
    experiment_id: str,
) -> tuple[Optional[str], Optional[str]]:
    try:
        record = load_fixed_input(store, experiment_id)
    except (FixedInputError, ArtifactError, OSError, ValueError) as exc:
        return None, f"invalid fixed input in {store.root}: {exc}"
    return fixed_input_fingerprint(record.manifest), None


def _try_load_fixed_manifest(
    store: ArtifactStore,
    experiment_id: str,
) -> Optional[FixedInputManifest]:
    try:
        return load_fixed_input(store, experiment_id).manifest
    except (FixedInputError, ArtifactError, OSError, ValueError):
        return None


def _try_load_matrix_manifest(
    store: ArtifactStore,
    experiment_id: str,
) -> tuple[Optional[MatrixManifest], Optional[str]]:
    path = store.experiment_dir(experiment_id) / MATRIX_MANIFEST_FILENAME
    if not path.exists():
        return None, None
    try:
        return load_matrix_manifest(store, experiment_id), None
    except AblationRunnerError as exc:
        return None, f"invalid {MATRIX_MANIFEST_FILENAME} in {store.root}: {exc}"


def _compare_repro_case(
    store_a: ArtifactStore,
    store_b: ArtifactStore,
    experiment_id: str,
    case: AblationCase,
    *,
    expected_fixed_fp: str,
    check_readback: bool,
) -> CaseReproducibilityResult:
    attempt_a = store_a.completed_attempt(experiment_id, case.case_id)
    attempt_b = store_b.completed_attempt(experiment_id, case.case_id)
    if attempt_a is None or attempt_b is None:
        return CaseReproducibilityResult(
            case_id=case.case_id,
            comparable=False,
            rollout_identical=False,
            training_identical=False,
            status_identical=False,
            identity_identical=False,
            readback_identical=False if check_readback else None,
            attempt_id_a=attempt_a.name if attempt_a is not None else None,
            attempt_id_b=attempt_b.name if attempt_b is not None else None,
            detail="a completed attempt is missing in at least one root",
        )

    try:
        requested_a = _read_json(attempt_a / REQUESTED_ARTIFACT)
        requested_b = _read_json(attempt_b / REQUESTED_ARTIFACT)
        actual_a = _read_json(attempt_a / ACTUAL_ARTIFACT)
        actual_b = _read_json(attempt_b / ACTUAL_ARTIFACT)
        comp_a = _read_json(attempt_a / COMPARISON_ARTIFACT)
        comp_b = _read_json(attempt_b / COMPARISON_ARTIFACT)
        rollout_a = store_a.load_tensor_bundle(attempt_a / SCORE_ROLLOUT_ARTIFACT)
        rollout_b = store_b.load_tensor_bundle(attempt_b / SCORE_ROLLOUT_ARTIFACT)
        training_a = store_a.load_tensor_bundle(attempt_a / SCORE_TRAINING_ARTIFACT)
        training_b = store_b.load_tensor_bundle(attempt_b / SCORE_TRAINING_ARTIFACT)
    except (AblationReportError, ArtifactError, OSError, ValueError) as exc:
        return CaseReproducibilityResult(
            case_id=case.case_id,
            comparable=False,
            rollout_identical=False,
            training_identical=False,
            status_identical=False,
            identity_identical=False,
            readback_identical=False if check_readback else None,
            attempt_id_a=attempt_a.name,
            attempt_id_b=attempt_b.name,
            detail=f"failed to load sealed artifacts: {exc}",
        )

    details: list[str] = []
    identity_ok, exec_fp_a, exec_fp_b, id_detail = _verify_case_identities(
        case,
        requested_a,
        requested_b,
        actual_a,
        actual_b,
        expected_fixed_fp=expected_fixed_fp,
    )
    if not identity_ok and id_detail is not None:
        details.append(id_detail)

    status_a = str(comp_a.get("status", ""))
    status_b = str(comp_b.get("status", ""))
    status_identical = status_a == status_b
    status_valid = (
        status_a in VALID_COMPARISON_STATUSES
        and status_b in VALID_COMPARISON_STATUSES
        and bool(comp_a.get("comparable", False))
        and bool(comp_b.get("comparable", False))
    )
    if not status_identical:
        details.append(f"comparison status mismatch ({status_a!r} != {status_b!r})")
    elif not status_valid:
        details.append(f"comparison status is not a valid comparable state ({status_a!r})")

    rollout_identical, r_detail = _tensors_bitwise_identical(rollout_a, rollout_b)
    if not rollout_identical and r_detail is not None:
        details.append(f"rollout: {r_detail}")
    training_identical, t_detail = _tensors_bitwise_identical(training_a, training_b)
    if not training_identical and t_detail is not None:
        details.append(f"training: {t_detail}")

    readback_identical: Optional[bool] = None
    if check_readback:
        sig_a = _extract_repro_readback_signature(actual_a)
        sig_b = _extract_repro_readback_signature(actual_b)
        readback_identical = sig_a == sig_b
        if not readback_identical:
            details.append("readback signature differed across runs")

    comparable = (
        identity_ok
        and status_identical
        and status_valid
        and rollout_identical
        and training_identical
        and (readback_identical is not False)
    )
    return CaseReproducibilityResult(
        case_id=case.case_id,
        comparable=comparable,
        rollout_identical=rollout_identical,
        training_identical=training_identical,
        status_identical=status_identical and status_valid,
        identity_identical=identity_ok,
        readback_identical=readback_identical,
        status_a=status_a,
        status_b=status_b,
        attempt_id_a=attempt_a.name,
        attempt_id_b=attempt_b.name,
        execution_fingerprint_a=exec_fp_a,
        execution_fingerprint_b=exec_fp_b,
        detail="; ".join(details) if details else None,
    )


def _verify_case_identities(
    case: AblationCase,
    requested_a: Mapping[str, Any],
    requested_b: Mapping[str, Any],
    actual_a: Mapping[str, Any],
    actual_b: Mapping[str, Any],
    *,
    expected_fixed_fp: str,
) -> tuple[bool, Optional[str], Optional[str], Optional[str]]:
    req_a = requested_a.get("case", {}).get("requested", {})
    req_b = requested_b.get("case", {}).get("requested", {})
    if not isinstance(req_a, Mapping) or not isinstance(req_b, Mapping):
        return False, None, None, "malformed requested.json payload"

    exec_fp_req_a = req_a.get("execution_fingerprint")
    exec_fp_req_b = req_b.get("execution_fingerprint")
    exec_fp_act_a = actual_a.get("execution_fingerprint")
    exec_fp_act_b = actual_b.get("execution_fingerprint")
    exec_fp_a = exec_fp_act_a if isinstance(exec_fp_act_a, str) and exec_fp_act_a else None
    exec_fp_b = exec_fp_act_b if isinstance(exec_fp_act_b, str) and exec_fp_act_b else None

    if req_a.get("fixed_input_fingerprint") != expected_fixed_fp:
        return False, exec_fp_a, exec_fp_b, "store_a requested fixed_input_fingerprint mismatch"
    if req_b.get("fixed_input_fingerprint") != expected_fixed_fp:
        return False, exec_fp_a, exec_fp_b, "store_b requested fixed_input_fingerprint mismatch"

    raw_case_a = req_a.get("ablation_case")
    raw_case_b = req_b.get("ablation_case")
    if not isinstance(raw_case_a, Mapping) or not isinstance(raw_case_b, Mapping):
        return (
            False,
            exec_fp_a,
            exec_fp_b,
            "malformed recorded ablation_case: ablation case must be a JSON object",
        )
    try:
        case_a = ablation_case_from_dict(raw_case_a)
        case_b = ablation_case_from_dict(raw_case_b)
    except (GroupSelectionError, TypeError, ValueError) as exc:
        return False, exec_fp_a, exec_fp_b, f"malformed recorded ablation_case: {exc}"

    expected_case_fp = ablation_case_fingerprint(case)
    if ablation_case_fingerprint(case_a) != expected_case_fp:
        return False, exec_fp_a, exec_fp_b, "store_a ablation_case selection differs from expected"
    if ablation_case_fingerprint(case_b) != expected_case_fp:
        return False, exec_fp_a, exec_fp_b, "store_b ablation_case selection differs from expected"

    if (
        not isinstance(exec_fp_req_a, str)
        or not exec_fp_req_a
        or exec_fp_a is None
        or exec_fp_req_a != exec_fp_a
    ):
        return False, exec_fp_a, exec_fp_b, "store_a execution_fingerprint missing or inconsistent"
    if (
        not isinstance(exec_fp_req_b, str)
        or not exec_fp_req_b
        or exec_fp_b is None
        or exec_fp_req_b != exec_fp_b
    ):
        return False, exec_fp_a, exec_fp_b, "store_b execution_fingerprint missing or inconsistent"
    if exec_fp_a != exec_fp_b:
        return (
            False,
            exec_fp_a,
            exec_fp_b,
            "execution_fingerprint differs between store_a and store_b",
        )

    return True, exec_fp_a, exec_fp_b, None


def _tensors_bitwise_identical(
    bundle_a: Mapping[str, Any],
    bundle_b: Mapping[str, Any],
) -> tuple[bool, Optional[str]]:
    tensors_a = bundle_a.get("tensors", {})
    tensors_b = bundle_b.get("tensors", {})
    lp_a = tensors_a.get("selected_logprobs")
    lp_b = tensors_b.get("selected_logprobs")
    mask_a = tensors_a.get("active_mask")
    mask_b = tensors_b.get("active_mask")
    if not isinstance(lp_a, torch.Tensor) or not isinstance(lp_b, torch.Tensor):
        return False, "missing selected_logprobs tensor"
    if not isinstance(mask_a, torch.Tensor) or not isinstance(mask_b, torch.Tensor):
        return False, "missing active_mask tensor"
    if lp_a.dtype != lp_b.dtype:
        return False, f"dtype mismatch ({lp_a.dtype} != {lp_b.dtype})"
    if lp_a.shape != lp_b.shape:
        return False, f"shape mismatch ({tuple(lp_a.shape)} != {tuple(lp_b.shape)})"
    if mask_a.dtype != mask_b.dtype or mask_a.shape != lp_a.shape or mask_b.shape != lp_b.shape:
        return False, "active_mask shape or dtype mismatch"
    active_a = mask_a.to(dtype=torch.bool)
    active_b = mask_b.to(dtype=torch.bool)
    if not torch.equal(active_a, active_b):
        return False, "active_mask values differ"

    int_dtype = _BITWISE_INT_DTYPE.get(lp_a.dtype)
    if int_dtype is None:
        return False, f"unsupported score dtype {lp_a.dtype}"

    act_a = lp_a[active_a].contiguous()
    act_b = lp_b[active_b].contiguous()
    if not bool(torch.isfinite(act_a).all().item()) or not bool(torch.isfinite(act_b).all().item()):
        return False, "non-finite values in active positions"
    if not torch.equal(act_a.view(int_dtype), act_b.view(int_dtype)):
        return False, "bitwise pattern mismatch on active positions"
    return True, None


def _case_row(
    store: ArtifactStore,
    experiment_id: str,
    case: AblationCase,
    *,
    clip_epsilon: float,
    tis_cap: float,
    manifest: Optional[FixedInputManifest] = None,
) -> CaseReportRow:
    attempt_dir = store.completed_attempt(experiment_id, case.case_id)
    if attempt_dir is None:
        return CaseReportRow(
            case_id=case.case_id,
            category=case.category,
            units=dict(case.selection.units),
            granularity=case.selection.granularity,
            present=False,
            status="missing",
            attempt_id="",
            active_token_count=0,
            mismatch_count=0,
            mismatch_bits=None,
            fixed_threshold=None,
        )

    comparison = _read_json(attempt_dir / COMPARISON_ARTIFACT)
    marker = _read_json(attempt_dir / COMPLETE_ARTIFACT)
    actual = _read_json(attempt_dir / ACTUAL_ARTIFACT)
    recorded_selection = _recorded_selection(attempt_dir, case)

    rollout, training, active, recorded_active_count = _load_row_tensors(
        store, attempt_dir, comparison
    )
    active_count = int(active.sum().item()) if active.numel() > 0 else recorded_active_count

    metrics: dict[str, Any] = {}
    mismatch_bits: Optional[int] = None
    mismatch_rate: Optional[float] = None
    ratio_overflow_count: Optional[int] = None
    invalid_metrics = False
    failure_reason: Optional[str] = None

    if active_count == 0:
        invalid_metrics = True
        failure_reason = "zero active tokens"
    elif active.numel() == 0 or rollout.shape != active.shape or training.shape != active.shape:
        invalid_metrics = True
        failure_reason = _comparison_failure_reason(comparison)
    else:
        active_rollout_raw = rollout[active]
        active_training_raw = training[active]
        rollout_finite = bool(torch.isfinite(active_rollout_raw).all().item())
        training_finite = bool(torch.isfinite(active_training_raw).all().item())
        if not rollout_finite or not training_finite:
            invalid_metrics = True
            bad_sides = []
            if not rollout_finite:
                bad_sides.append("rollout")
            if not training_finite:
                bad_sides.append("training")
            failure_reason = f"non-finite active logprobs ({' and '.join(bad_sides)})"
        else:
            active_rollout = active_rollout_raw.to(dtype=torch.float64)
            active_training = active_training_raw.to(dtype=torch.float64)
            delta = active_training - active_rollout
            abs_diff = delta.abs()
            ratio = torch.exp(delta)

            low_log = math.log(1.0 - clip_epsilon)
            high_log = math.log(1.0 + clip_epsilon)
            tis_log = math.log(tis_cap)

            finite_ratio_mask = torch.isfinite(ratio)
            ratio_overflow_count = int((~finite_ratio_mask).sum().item())
            finite_ratios = ratio[finite_ratio_mask]
            if finite_ratios.numel() > 0:
                finite_ratio_abs = (finite_ratios - 1.0).abs()
                ratio_stats = {
                    "importance_ratio_mean": _finite(finite_ratios.mean()),
                    "importance_ratio_p50": _finite(torch.quantile(finite_ratios, 0.50)),
                    "importance_ratio_p99": _finite(torch.quantile(finite_ratios, 0.99)),
                    "importance_ratio_min": _finite(finite_ratios.min()),
                    "importance_ratio_max": _finite(finite_ratios.max()),
                    "importance_ratio_abs_p50": _finite(torch.quantile(finite_ratio_abs, 0.50)),
                    "importance_ratio_abs_p99": _finite(torch.quantile(finite_ratio_abs, 0.99)),
                    "importance_ratio_abs_max": _finite(finite_ratio_abs.max()),
                }
            else:
                ratio_stats = {
                    "importance_ratio_mean": None,
                    "importance_ratio_p50": None,
                    "importance_ratio_p99": None,
                    "importance_ratio_min": None,
                    "importance_ratio_max": None,
                    "importance_ratio_abs_p50": None,
                    "importance_ratio_abs_p99": None,
                    "importance_ratio_abs_max": None,
                }

            metrics = {
                "logp_abs_mean": _finite(abs_diff.mean()),
                "logp_abs_p50": _finite(torch.quantile(abs_diff, 0.50)),
                "logp_abs_p99": _finite(torch.quantile(abs_diff, 0.99)),
                "logp_abs_max": _finite(abs_diff.max()),
                "log_ratio_mean": _finite(delta.mean()),
                "log_ratio_p50": _finite(torch.quantile(delta, 0.50)),
                "log_ratio_p99": _finite(torch.quantile(delta, 0.99)),
                "log_ratio_min": _finite(delta.min()),
                "log_ratio_max": _finite(delta.max()),
                **ratio_stats,
                "clip_rate": _finite(
                    ((delta < low_log) | (delta > high_log)).to(dtype=torch.float64).mean()
                ),
                "tis_trunc_rate": _finite((delta > tis_log).to(dtype=torch.float64).mean()),
            }
            mismatch_bits = _bitwise_mismatch_count(
                active_rollout_raw.contiguous(), active_training_raw.contiguous()
            )
            if mismatch_bits is not None:
                mismatch_rate = float(mismatch_bits) / float(active_count)

    readback_ev = actual.get("readback_evidence")
    readback_map = readback_ev if isinstance(readback_ev, Mapping) else {}
    rollout_ev = readback_map.get("rollout")
    training_ev = readback_map.get("training")
    rollout_backends = _extract_side_backends(rollout_ev)
    training_backends = _extract_side_backends(training_ev)
    fallback_detected = (
        bool(actual.get("fallback_detected", False))
        or _side_fallback(rollout_ev)
        or _side_fallback(training_ev)
    )
    readback_valid = _resolve_readback_valid(readback_map)
    group_readback_degraded = _side_degraded(rollout_ev) or _side_degraded(training_ev)
    strict_requested = bool(recorded_selection.enabled_groups())
    missing_readback = not isinstance(rollout_ev, Mapping) or not isinstance(training_ev, Mapping)
    unverified_strict = (
        bool(actual.get("unverified_strict", False))
        or bool(marker.get("unverified_strict", False))
        or _side_unverified_strict(rollout_ev)
        or _side_unverified_strict(training_ev)
        or (strict_requested and (missing_readback or readback_valid is False))
    )
    runtime_granularity = str(actual.get("runtime_granularity") or "none")
    prompt_logp_route = _extract_prompt_logp_route(readback_map)
    synthetic_model = _is_synthetic_model(store, attempt_dir, actual=actual, manifest=manifest)

    environment = actual.get("environment")
    selection_match = marker.get("selection_match")
    if selection_match is None and isinstance(environment, Mapping):
        selection_match = environment.get("selection_match")

    raw_cost = actual.get("cost")
    cost = raw_cost if isinstance(raw_cost, Mapping) else None
    threshold = comparison.get("fixed_threshold")
    status = str(comparison.get("status", ""))
    if not invalid_metrics and status not in VALID_COMPARISON_STATUSES:
        invalid_metrics = True
        failure_reason = _comparison_failure_reason(comparison)

    return CaseReportRow(
        case_id=case.case_id,
        category=case.category,
        units=dict(recorded_selection.units),
        granularity=recorded_selection.granularity,
        runtime_granularity=runtime_granularity,
        present=True,
        status=status,
        attempt_id=attempt_dir.name,
        active_token_count=active_count,
        mismatch_count=int(comparison.get("mismatch_count", 0)),
        mismatch_bits=mismatch_bits,
        mismatch_rate=mismatch_rate,
        fixed_threshold=float(threshold) if threshold is not None else None,
        ratio_overflow_count=ratio_overflow_count,
        invalid_metrics=invalid_metrics,
        failure_reason=failure_reason,
        selection_match=bool(selection_match) if selection_match is not None else None,
        rollout_backends=rollout_backends,
        training_backends=training_backends,
        fallback_detected=fallback_detected,
        readback_valid=readback_valid,
        unverified_strict=unverified_strict,
        group_readback_degraded=group_readback_degraded,
        synthetic_model=synthetic_model,
        prompt_logp_route=prompt_logp_route,
        cost=cost,
        **metrics,
    )


def _load_row_tensors(
    store: ArtifactStore,
    attempt_dir: Path,
    comparison: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    diff_tensors = store.load_tensor_bundle(attempt_dir / TOKEN_DIFFS_ARTIFACT)["tensors"]
    active = diff_tensors["active_mask"].to(dtype=torch.bool)
    if active.numel() > 0:
        return (
            diff_tensors["rollout_logprobs"],
            diff_tensors["training_logprobs"],
            active,
            int(active.sum().item()),
        )

    rollout_bundle = store.load_tensor_bundle(attempt_dir / SCORE_ROLLOUT_ARTIFACT)["tensors"]
    training_bundle = store.load_tensor_bundle(attempt_dir / SCORE_TRAINING_ARTIFACT)["tensors"]
    rollout_lp = rollout_bundle["selected_logprobs"]
    training_lp = training_bundle["selected_logprobs"]
    rollout_mask = rollout_bundle["active_mask"].to(dtype=torch.bool)
    training_mask = training_bundle["active_mask"].to(dtype=torch.bool)
    recorded_active = int(comparison.get("active_token_count", 0) or 0)
    if (
        rollout_lp.shape == training_lp.shape
        and rollout_mask.shape == rollout_lp.shape
        and torch.equal(rollout_mask, training_mask)
    ):
        return rollout_lp, training_lp, rollout_mask, int(rollout_mask.sum().item())
    return rollout_lp, training_lp, torch.empty((0,), dtype=torch.bool), recorded_active


def _comparison_failure_reason(comparison: Mapping[str, Any]) -> str:
    status = str(comparison.get("status", "unknown"))
    errors: list[str] = []
    for key in ("artifact_errors", "identity_errors"):
        raw = comparison.get(key)
        if isinstance(raw, (list, tuple)):
            errors.extend(str(item) for item in raw if item)
    if errors:
        return f"{status}: {'; '.join(errors)}"
    return f"comparison status={status}"


def _resolve_cases(
    store: ArtifactStore,
    experiment_id: str,
    *,
    cases: Optional[Iterable[AblationCase]],
) -> tuple[AblationCase, ...]:
    if cases is not None:
        return tuple(cases)
    matrix_manifest, err = _try_load_matrix_manifest(store, experiment_id)
    if err is not None:
        raise AblationReportError(err)
    discovered = discover_recorded_cases(store, experiment_id)
    if matrix_manifest is not None:
        return _cases_from_matrix_manifest(matrix_manifest, discovered)
    return _order_discovered_cases(discovered)


def _resolve_repro_cases(
    store_a: ArtifactStore,
    store_b: ArtifactStore,
    experiment_id: str,
    *,
    fixed_fp: str,
    cases: Optional[Iterable[AblationCase]],
) -> tuple[tuple[AblationCase, ...], bool, Optional[str]]:
    if cases is not None:
        resolved = tuple(cases)
        seen: set[str] = set()
        for case in resolved:
            if case.case_id in seen:
                return (), False, f"duplicate case_id {case.case_id!r}"
            seen.add(case.case_id)
        return resolved, bool(resolved), None

    mm_a, err_a = _try_load_matrix_manifest(store_a, experiment_id)
    mm_b, err_b = _try_load_matrix_manifest(store_b, experiment_id)
    if err_a is not None or err_b is not None:
        return (), False, "; ".join(msg for msg in (err_a, err_b) if msg is not None)

    disc_a = discover_recorded_cases(store_a, experiment_id)
    disc_b = discover_recorded_cases(store_b, experiment_id)

    if mm_a is not None and mm_b is not None:
        if mm_a.experiment_id != experiment_id or mm_b.experiment_id != experiment_id:
            return (), False, "matrix.json experiment_id mismatch"
        if mm_a.fixed_input_fingerprint != fixed_fp or mm_b.fixed_input_fingerprint != fixed_fp:
            return (), False, "matrix.json fixed_input_fingerprint mismatch"
        if mm_a.granularity != mm_b.granularity:
            return (
                (),
                False,
                f"matrix granularity mismatch ({mm_a.granularity!r} != {mm_b.granularity!r})",
            )
        if mm_a.include_g5 != mm_b.include_g5:
            return (
                (),
                False,
                f"matrix include_g5 mismatch ({mm_a.include_g5} != {mm_b.include_g5})",
            )
        if mm_a.case_ids != mm_b.case_ids:
            return (), False, "matrix case_ids differ between store_a and store_b"
        if mm_a.matrix_fingerprint != mm_b.matrix_fingerprint:
            return (), False, "matrix_fingerprint differs between store_a and store_b"
        merged = dict(disc_b)
        merged.update(disc_a)
        return _cases_from_matrix_manifest(mm_a, merged), True, None

    if (mm_a is None) != (mm_b is None):
        return (), False, "matrix.json exists in only one store"

    if not disc_a or not disc_b:
        return (), False, "empty case set"
    merged = dict(disc_b)
    merged.update(disc_a)
    ordered = _order_discovered_cases(merged)
    if set(disc_a) != set(disc_b):
        return ordered, False, "recorded case sets differ between store_a and store_b"
    for case_id in disc_a:
        if ablation_case_fingerprint(disc_a[case_id]) != ablation_case_fingerprint(disc_b[case_id]):
            return ordered, False, f"case {case_id!r} selection differs between store_a and store_b"
    return ordered, True, None


def _cases_from_matrix_manifest(
    matrix_manifest: MatrixManifest,
    discovered: Mapping[str, AblationCase],
) -> tuple[AblationCase, ...]:
    default_by_id: dict[str, AblationCase] = {}
    if matrix_manifest.granularity in ("group", "unit"):
        for case in build_default_matrix(
            granularity=matrix_manifest.granularity,
            include_g5=matrix_manifest.include_g5,
        ):
            default_by_id[case.case_id] = case
    else:
        for gran in ("group", "unit"):
            for case in build_default_matrix(granularity=gran, include_g5=True):
                default_by_id.setdefault(case.case_id, case)

    ordered: list[AblationCase] = []
    for case_id in matrix_manifest.case_ids:
        if case_id in discovered:
            ordered.append(discovered[case_id])
        elif case_id in default_by_id:
            ordered.append(default_by_id[case_id])
        else:
            fallback_gran = (
                matrix_manifest.granularity
                if matrix_manifest.granularity in ("group", "unit")
                else "group"
            )
            selection = (
                GroupSelection.from_groups(())
                if fallback_gran == "group"
                else GroupSelection.from_units(dict.fromkeys(UNIT_IDS, "native"))
            )
            ordered.append(
                AblationCase(
                    case_id=case_id,
                    selection=selection,
                    category="custom",
                )
            )
    return tuple(ordered)


def _order_discovered_cases(discovered: Mapping[str, AblationCase]) -> tuple[AblationCase, ...]:
    if not discovered:
        return ()
    granularities = {case.selection.granularity for case in discovered.values()}
    granularity = "unit" if granularities == {"unit"} else "group"
    include_g5 = True
    if granularity == "group":
        has_no_g5_preset = any(
            case.selection.preset == "dense-no-g5" for case in discovered.values()
        )
        has_g5_enabled = any(
            "G5" in case.selection.enabled_groups() for case in discovered.values()
        )
        if has_no_g5_preset and not has_g5_enabled:
            include_g5 = False
    default_order = [
        case.case_id
        for case in build_default_matrix(granularity=granularity, include_g5=include_g5)
    ]
    ordered: list[AblationCase] = []
    seen: set[str] = set()
    for case_id in default_order:
        if case_id in discovered:
            ordered.append(discovered[case_id])
            seen.add(case_id)
    for case_id in sorted(discovered):
        if case_id not in seen:
            ordered.append(discovered[case_id])
    return tuple(ordered)


def _recorded_selection(attempt_dir: Path, case: AblationCase) -> GroupSelection:
    requested = _read_json(attempt_dir / REQUESTED_ARTIFACT)
    recorded_case = requested.get("case", {}).get("requested", {}).get("ablation_case")
    if isinstance(recorded_case, Mapping):
        try:
            return ablation_case_from_dict(dict(recorded_case)).selection
        except (GroupSelectionError, KeyError, TypeError, ValueError):
            pass
    return case.selection


def _extract_side_backends(side_evidence: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(side_evidence, Mapping):
        return {}
    raw = side_evidence.get("per_unit_backends")
    if not isinstance(raw, Mapping):
        return {}
    result: dict[str, tuple[str, ...]] = {}
    for unit, backends in sorted(raw.items()):
        if isinstance(backends, (list, tuple)):
            result[str(unit)] = tuple(str(item) for item in backends)
        elif isinstance(backends, str) and backends:
            result[str(unit)] = (backends,)
    return result


def _side_fallback(side_evidence: Any) -> bool:
    return isinstance(side_evidence, Mapping) and bool(
        side_evidence.get("fallback_detected", False)
    )


def _side_unverified_strict(side_evidence: Any) -> bool:
    return isinstance(side_evidence, Mapping) and bool(
        side_evidence.get("unverified_strict", False)
    )


def _side_degraded(side_evidence: Any) -> bool:
    return isinstance(side_evidence, Mapping) and bool(
        side_evidence.get("group_readback_degraded", False)
    )


def _resolve_readback_valid(readback_map: Mapping[str, Any]) -> Optional[bool]:
    observed = 0
    side_valid_flags: list[bool] = []
    for side_name in (ScoreSide.ROLLOUT.value, ScoreSide.TRAINING.value):
        entry = readback_map.get(side_name)
        if isinstance(entry, Mapping) and "valid" in entry and entry["valid"] is not None:
            observed += 1
            side_valid_flags.append(bool(entry["valid"]))
    if observed == 0:
        return None
    if observed < 2:
        # A lone side can never vouch for both engines: an incomplete
        # readback pair must not resolve to True.
        return False
    return all(side_valid_flags)


def _extract_side_prompt_logp_route(side_evidence: Any) -> Optional[str]:
    if not isinstance(side_evidence, Mapping):
        return None
    prompt_ev = side_evidence.get("prompt_logp_evidence")
    if isinstance(prompt_ev, Mapping):
        route = prompt_ev.get("prompt_logp_route")
        if isinstance(route, str) and route.strip():
            return route.strip()
    return None


def _extract_prompt_logp_route(readback_map: Mapping[str, Any]) -> Optional[str]:
    rollout_route = _extract_side_prompt_logp_route(readback_map.get(ScoreSide.ROLLOUT.value))
    training_route = _extract_side_prompt_logp_route(readback_map.get(ScoreSide.TRAINING.value))
    if rollout_route and training_route and rollout_route != training_route:
        return f"rollout:{rollout_route}/training:{training_route}"
    return rollout_route or training_route


def _is_synthetic_model(
    store: ArtifactStore,
    attempt_dir: Path,
    *,
    actual: Mapping[str, Any],
    manifest: Optional[FixedInputManifest],
) -> bool:
    if bool(actual.get("synthetic_model", False)) or bool(actual.get("synthetic", False)):
        return True
    for side_key in (ScoreSide.ROLLOUT.value, ScoreSide.TRAINING.value):
        side_actual = actual.get(side_key)
        if not isinstance(side_actual, Mapping):
            continue
        if side_actual.get("implementation_fingerprint") == "smoke.divergent.v1":
            return True
        evidence = side_actual.get("evidence")
        if isinstance(evidence, Mapping) and (
            bool(evidence.get("synthetic_model", False)) or bool(evidence.get("synthetic", False))
        ):
            return True
        materialized = side_actual.get("materialized")
        if isinstance(materialized, Mapping):
            worker_meta = materialized.get("worker_metadata")
            if isinstance(worker_meta, Mapping) and bool(worker_meta.get("synthetic_model", False)):
                return True
        bundle_path = attempt_dir / (
            SCORE_ROLLOUT_ARTIFACT
            if side_key == ScoreSide.ROLLOUT.value
            else SCORE_TRAINING_ARTIFACT
        )
        try:
            meta = store.load_tensor_bundle(bundle_path).get("metadata", {})
        except (ArtifactError, OSError):
            continue
        scorer = meta.get("score_artifact", {}).get("scorer", {})
        if not isinstance(scorer, Mapping):
            continue
        options = scorer.get("construction_options", {})
        if isinstance(options, Mapping) and (
            bool(options.get("synthetic_model", False)) or bool(options.get("synthetic", False))
        ):
            return True
        if scorer.get("backend_id") == "reference-torch" and (
            side_actual.get("implementation_fingerprint")
            == REFERENCE_SCORER_IMPLEMENTATION_FINGERPRINT
        ):
            model_id = options.get("model_id") if isinstance(options, Mapping) else None
            if model_id in ("smoke-tiny", "reference-model") or (
                manifest is not None
                and not manifest.model.checkpoint_path
                and manifest.scenario_id == "smoke"
            ):
                return True
    return False


def _extract_repro_readback_signature(actual: Mapping[str, Any]) -> tuple[Any, ...]:
    readback_raw = actual.get("readback_evidence")
    readback_map = readback_raw if isinstance(readback_raw, Mapping) else {}
    side_signatures: list[tuple[Any, ...]] = []
    fallback_owners: list[str] = []
    for side_name in (ScoreSide.ROLLOUT.value, ScoreSide.TRAINING.value):
        side_ev = readback_map.get(side_name)
        side_actual = actual.get(side_name)
        side_valid: Optional[bool] = None
        side_fallback = False
        side_rg = "none"
        side_degraded = False
        side_route: Optional[str] = None
        side_backends: tuple[tuple[str, tuple[str, ...]], ...] = ()
        side_unverified = False
        if isinstance(side_ev, Mapping):
            raw_valid = side_ev.get("valid")
            side_valid = bool(raw_valid) if raw_valid is not None else None
            side_fallback = bool(side_ev.get("fallback_detected", False))
            side_rg = str(side_ev.get("runtime_granularity") or "none")
            side_degraded = bool(side_ev.get("group_readback_degraded", False))
            side_route = _extract_side_prompt_logp_route(side_ev)
            side_backends = tuple(sorted(_extract_side_backends(side_ev).items()))
            side_unverified = bool(side_ev.get("unverified_strict", False))
        if (
            isinstance(side_actual, Mapping)
            and str(side_actual.get("status", "")).lower() == "fallback"
        ):
            side_fallback = True
        if side_fallback:
            fallback_owners.append(side_name)
        side_signatures.append(
            (
                side_name,
                isinstance(side_ev, Mapping),
                side_valid,
                side_fallback,
                side_rg,
                side_degraded,
                side_route,
                side_backends,
                side_unverified,
            )
        )

    top_fallback = bool(actual.get("fallback_detected", False)) or bool(fallback_owners)
    resolved_owners = (
        tuple(fallback_owners) if fallback_owners else (("unknown",) if top_fallback else ())
    )
    return (
        tuple(side_signatures),
        top_fallback,
        resolved_owners,
        str(actual.get("runtime_granularity") or "none"),
        bool(actual.get("unverified_strict", False)),
    )


def _resolve_switch_column_mode(rows: tuple[CaseReportRow, ...]) -> str:
    if not rows:
        return "group"
    granularities = {row.granularity for row in rows}
    if granularities == {"group"}:
        return "group"
    if granularities == {"unit"}:
        return "unit"
    return "mixed"


def _format_switches(row: CaseReportRow, mode: str) -> str:
    if mode == "group":
        return "".join("R" if row.units.get(group) == "rl_kernel" else "N" for group in GROUP_IDS)
    if mode == "unit":
        return "".join("R" if row.units.get(unit) == "rl_kernel" else "N" for unit in UNIT_IDS)
    return ",".join(
        f"{key}={'R' if val == 'rl_kernel' else 'N'}" for key, val in sorted(row.units.items())
    )


def _format_flags(row: CaseReportRow) -> str:
    if not row.present:
        return "[MISSING]"
    tags: list[str] = []
    if row.invalid_metrics:
        tags.append("[INVALID-METRICS]")
    if row.unverified_strict:
        tags.append("[UNVERIFIED-STRICT]")
    if row.readback_valid is False:
        tags.append("[READBACK-INVALID]")
    if row.selection_match is False:
        tags.append("[SELECTION-MISMATCH]")
    if row.fallback_detected:
        tags.append("[FALLBACK]")
    if row.granularity == "group" and (
        "unit" in row.runtime_granularity.split("/") or row.group_readback_degraded
    ):
        tags.append("[UNIT-RUNTIME]")
    if row.synthetic_model:
        tags.append("[SYNTHETIC]")
    status_ok = row.status in VALID_COMPARISON_STATUSES
    degraded = bool(tags) or not status_ok
    if not degraded and row.mismatch_bits == 0:
        tags.append("bitwise-consistent")
    elif degraded and row.mismatch_bits == 0:
        tags.append("degraded-zero-diff")
    elif row.status:
        tags.append(row.status)
    return " ".join(tags) if tags else "-"


def _format_backends(backends: Mapping[str, tuple[str, ...]]) -> str:
    if not backends:
        return "-"
    preferred = [key for key in (*GROUP_IDS, *UNIT_IDS) if key in backends]
    extra = sorted(key for key in backends if key not in preferred)
    ordered_keys = [*preferred, *extra]
    return ", ".join(f"{key}:{'+'.join(backends[key])}" for key in ordered_keys)


def _bitwise_mismatch_count(a: torch.Tensor, b: torch.Tensor) -> Optional[int]:
    if a.dtype != b.dtype:
        return None
    integer_dtype = _BITWISE_INT_DTYPE.get(a.dtype)
    if integer_dtype is None:
        return None
    return int((a.view(integer_dtype) != b.view(integer_dtype)).sum().item())


def _read_json(path: Path) -> dict[str, Any]:
    return read_json_object(path, error_cls=AblationReportError)


def _finite(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _format_int(value: Optional[int]) -> str:
    return str(value) if value is not None else "-"


def _format_float(value: Optional[float]) -> str:
    return f"{value:.3e}" if value is not None else "-"


def _escape_markdown_cell(value: str) -> str:
    """Keep a markdown table cell on one line without breaking the column layout."""
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
