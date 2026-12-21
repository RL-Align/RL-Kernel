# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for the ablation report, reproducibility gate, unified CLI, and smoke."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest
import torch

from rl_engine.validation.ablation import (
    DEFAULT_QUALITY_METRIC,
    MATRIX_CONFIG_SCHEMA_VERSION,
    PARETO_REPORT_JSON_FILENAME,
    PARETO_REPORT_MARKDOWN_FILENAME,
    PARETO_REPORT_SCHEMA_VERSION,
    load_ablation_matrix_config,
)
from rl_engine.validation.ablation.__main__ import main as cli_main
from rl_engine.validation.ablation.fixed_input import (
    FixedInputManifest,
    FixedInputModel,
    FixedInputParallelLayout,
    FixedInputProbability,
    dump_fixed_input,
)
from rl_engine.validation.ablation.report import (
    ABLATION_REPORT_SCHEMA_VERSION,
    REPRODUCIBILITY_SCHEMA_VERSION,
    AblationReport,
    CaseReproducibilityResult,
    ReproducibilityReport,
    build_matrix_report,
    discover_recorded_cases,
    render_markdown,
    verify_matrix_reproducibility,
    write_report,
)
from rl_engine.validation.ablation.runner import run_matrix
from rl_engine.validation.ablation.scoring import BaseCaseScorer, ScoringContext, SideScore
from rl_engine.validation.ablation.selection import (
    UNIT_IDS,
    AblationCase,
    GroupSelection,
    build_default_matrix,
)
from rl_engine.validation.ablation.smoke import SmokeCausalLM, _smoke_input, run_smoke
from rl_engine.validation.cross_config.artifacts import ArtifactStore
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    MaterializationStatus,
    RuntimeProvenance,
    ScorerSpec,
    ScoreSide,
    SemanticIdentitySpec,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MATRIX_CONFIG_PATH = REPO_ROOT / "configs" / "ablations" / "qwen3_8b_dense_matrix.json"


class _StaticReadbackScorer(BaseCaseScorer):
    """Deterministic scorer emitting custom logprobs and readback evidence."""

    def __init__(
        self,
        side: ScoreSide,
        logprobs: torch.Tensor,
        *,
        runtime_granularity: str = "unit",
        per_unit_backends: Optional[Mapping[str, tuple[str, ...]]] = None,
        fallback_detected: bool = False,
        readback_valid: bool = True,
        unverified_strict: bool = False,
        group_readback_degraded: bool = False,
        prompt_logp_route: Optional[str] = None,
        dtype_name: Optional[str] = None,
        exec_tag: str = "default",
        observed_units_override: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.side = side
        self.logprobs = logprobs
        self.runtime_granularity = runtime_granularity
        self.per_unit_backends = dict(per_unit_backends or {})
        self.fallback_detected = fallback_detected
        self.readback_valid = readback_valid
        self.unverified_strict = unverified_strict
        self.group_readback_degraded = group_readback_degraded
        self.prompt_logp_route = prompt_logp_route
        self.dtype_name = dtype_name or str(logprobs.dtype).replace("torch.", "")
        self.exec_tag = exec_tag
        self.observed_units_override = (
            dict(observed_units_override) if observed_units_override is not None else None
        )

    def execution_identity(self) -> dict[str, Any]:
        return {
            "scorer_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "engine": f"mock-{self.side.value}",
            "exec_tag": self.exec_tag,
            "require_strict_readback": not self.unverified_strict,
            "synthetic": False,
        }

    def score(
        self,
        batch: CanonicalScoringBatch,
        selection: GroupSelection,
        *,
        context: Optional[ScoringContext] = None,
    ) -> SideScore:
        del context
        readback_payload: dict[str, Any] = {
            "side": self.side.value,
            "runtime_granularity": self.runtime_granularity,
            "group_readback_degraded": self.group_readback_degraded,
            "per_unit_backends": {k: list(v) for k, v in self.per_unit_backends.items()},
            "fallback_detected": self.fallback_detected,
            "valid": self.readback_valid,
            "unverified_strict": self.unverified_strict,
        }
        if self.prompt_logp_route is not None:
            readback_payload["prompt_logp_evidence"] = {
                "prompt_logp_route": self.prompt_logp_route,
                "prompt_tokens_scored": int(batch.active_mask.sum().item()),
                "prompt_logp_calls": 1,
                "prompt_logp_fallback": False,
            }

        observed = selection.to_dict()
        if self.observed_units_override is not None:
            observed = {**observed, "units": dict(self.observed_units_override)}

        return SideScore(
            selected_logprobs=self.logprobs.clone(),
            active_mask=batch.active_mask.clone(),
            scorer=ScorerSpec(
                side=self.side,
                backend_id=f"mock-{self.side.value}",
                dtype=self.dtype_name,
                device="cpu",
                world_size=1,
            ),
            provenance=RuntimeProvenance(
                requested=selection.to_dict(),
                normalized={},
                materialized={},
                actual={k: list(v) for k, v in self.per_unit_backends.items()},
                status=(
                    MaterializationStatus.FALLBACK
                    if self.fallback_detected
                    else MaterializationStatus.APPLIED
                ),
                implementation_fingerprint=f"test.{self.side.value}.v1",
                rank=0,
                world_size=1,
                evidence={
                    "side": self.side.value,
                    "readback": readback_payload,
                },
            ),
            metadata={"observed_selection": observed},
        )


def _make_fixed_fixture(
    experiment_id: str = "test-exp",
    *,
    score_dtype: str = "float32",
    active_mask: Optional[torch.Tensor] = None,
) -> tuple[FixedInputManifest, CanonicalScoringBatch]:
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    selected = torch.tensor([[2, 3, 4, 5, 6]], dtype=torch.long)
    active = (
        active_mask.clone()
        if active_mask is not None
        else torch.tensor([[False, True, True, True, True]], dtype=torch.bool)
    )
    attention = torch.ones_like(active)
    position_ids = torch.arange(input_ids.shape[1], dtype=torch.long).unsqueeze(0)
    identity = SemanticIdentitySpec(
        checkpoint_id="test-ckpt",
        model_version="v0",
        tokenizer_policy="test",
        token_ids=tuple(tuple(row) for row in input_ids.tolist()),
        selected_token_ids=tuple(tuple(row) for row in selected.tolist()),
        active_mask=tuple(tuple(row) for row in active.tolist()),
        attention_mask=tuple(tuple(row) for row in attention.tolist()),
        position_ids=tuple(tuple(row) for row in position_ids.tolist()),
        pre_update_state="test",
    )
    batch = CanonicalScoringBatch(
        identity=identity,
        input_ids=input_ids,
        selected_token_ids=selected,
        active_mask=active,
        attention_mask=attention,
        position_ids=position_ids,
    )
    manifest = FixedInputManifest(
        identity=identity,
        experiment_id=experiment_id,
        model=FixedInputModel(
            model_id="test-model",
            checkpoint_digest="abc123",
            real_vocab_size=32,
            padded_vocab_size=128,
        ),
        scenario_id="unit-test",
        probability=FixedInputProbability(temperature=1.0, score_dtype=score_dtype),
        parallel=FixedInputParallelLayout(tp=1, cp=1),
    )
    return manifest, batch


def _reseal_attempt(attempt_dir) -> None:
    marker_path = attempt_dir / "COMPLETE"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    for name in list(marker["artifact_sha256"]):
        artifact = attempt_dir / name
        if artifact.is_file():
            marker["artifact_sha256"][name] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    marker_path.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_smoke_reference_pair_zero_rows_and_reproducible(tmp_path):
    result = run_smoke(tmp_path)

    assert result.kind == "synthetic_smoke"
    assert result.strict_row_zero is True
    assert result.reproducible is True
    assert all(row.mismatch_bits == 0 for row in result.report.rows)
    assert all(row.mismatch_count == 0 for row in result.report.rows)
    assert all(row.mismatch_rate == 0.0 for row in result.report.rows)
    assert all(row.present for row in result.report.rows)
    assert all(row.synthetic_model for row in result.report.rows)
    assert result.report.native_row is not None
    assert (result.output_dir / "matrix_report.json").is_file()
    assert (result.output_dir / "matrix_report.md").is_file()
    md = render_markdown(result.report)
    assert "[SYNTHETIC]" in md
    assert "bitwise-consistent" not in md


def test_smoke_forward_causal_shift_and_no_stale_cache_reuse(tmp_path):
    manifest, batch = _smoke_input(seed=7, experiment_id="causal-check")
    # Forward causal alignment: selected[i] must NOT wrap back to input_ids[0] at the end,
    # and position_ids are 0..S-1.
    assert batch.input_ids.shape == (2, 8)
    assert batch.selected_token_ids.shape == (2, 8)
    assert torch.equal(batch.input_ids[:, 1:], batch.selected_token_ids[:, :-1])
    assert batch.position_ids is not None
    assert torch.equal(
        batch.position_ids,
        torch.arange(8, dtype=torch.long).unsqueeze(0).expand(2, 8),
    )

    clean = run_smoke(tmp_path, simulate_divergence=False, granularity="group")
    assert clean.report.native_row is not None
    assert clean.report.native_row.mismatch_bits == 0

    div = run_smoke(tmp_path, simulate_divergence=True, granularity="group")
    assert div.report.strict_row is not None and div.report.strict_row.mismatch_bits == 0
    assert div.report.native_row is not None
    assert (
        div.report.native_row.mismatch_bits is not None and div.report.native_row.mismatch_bits > 0
    )
    assert div.reproducible is True


def test_hand_computed_metrics_and_cost_slot(tmp_path):
    manifest, batch = _make_fixed_fixture("metrics-exp")
    store = ArtifactStore(tmp_path / "store")
    dump_fixed_input(store, manifest, batch)

    rollout_lp = torch.tensor([[-99.0, -1.0, -2.0, -1.5, -3.0]], dtype=torch.float32)
    training_lp = torch.tensor([[99.0, -1.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
    cases = build_default_matrix(granularity="unit")[:1]

    run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(
            ScoreSide.ROLLOUT,
            rollout_lp,
            runtime_granularity="unit",
            per_unit_backends={"attention": ("rlkernel.fa",), "logp": ("rlkernel.logp",)},
            prompt_logp_route="rlkernel.prompt_selected_logp",
        ),
        training_scorer=_StaticReadbackScorer(
            ScoreSide.TRAINING,
            training_lp,
            runtime_granularity="unit",
            per_unit_backends={"attention": ("rlkernel.te",), "logp": ("rlkernel.logp",)},
        ),
        cases=cases,
    )

    attempt_dir = store.completed_attempt("metrics-exp", "native")
    assert attempt_dir is not None
    actual_path = attempt_dir / "actual.json"
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    actual["cost"] = {"rollout_ms": 12.5, "training_ms": 18.0}
    actual_path.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _reseal_attempt(attempt_dir)

    report = build_matrix_report(store, "metrics-exp", clip_epsilon=0.2, tis_cap=2.0)
    assert report.clip_epsilon == pytest.approx(0.2)
    assert report.tis_cap == pytest.approx(2.0)
    assert report.to_dict()["clip_epsilon"] == pytest.approx(0.2)
    assert report.to_dict()["tis_cap"] == pytest.approx(2.0)
    assert len(report.rows) == 1
    row = report.rows[0]
    assert row.schema_version == ABLATION_REPORT_SCHEMA_VERSION
    assert row.granularity == "unit"
    assert row.runtime_granularity == "unit"
    assert row.active_token_count == 4
    assert row.mismatch_bits == 2
    assert row.mismatch_rate == pytest.approx(0.5)
    assert row.ratio_overflow_count == 0
    assert row.invalid_metrics is False
    assert row.logp_abs_mean == pytest.approx((0.0 + 0.0 + 0.5 + 1.0) / 4.0)
    assert row.logp_abs_max == pytest.approx(1.0)
    assert row.log_ratio_mean == pytest.approx((0.0 + 0.0 - 0.5 + 1.0) / 4.0)
    assert row.log_ratio_min == pytest.approx(-0.5)
    assert row.log_ratio_max == pytest.approx(1.0)
    ratios = [1.0, 1.0, math.exp(-0.5), math.exp(1.0)]
    assert row.importance_ratio_mean == pytest.approx(sum(ratios) / 4.0, rel=1e-12)
    assert row.importance_ratio_min == pytest.approx(math.exp(-0.5), rel=1e-12)
    assert row.importance_ratio_max == pytest.approx(math.exp(1.0), rel=1e-12)
    assert row.clip_rate == pytest.approx(0.5)
    assert row.tis_trunc_rate == pytest.approx(0.25)
    assert row.prompt_logp_route == "rlkernel.prompt_selected_logp"
    assert row.readback_valid is True
    assert dict(row.rollout_backends) == {
        "attention": ("rlkernel.fa",),
        "logp": ("rlkernel.logp",),
    }
    assert dict(row.training_backends) == {
        "attention": ("rlkernel.te",),
        "logp": ("rlkernel.logp",),
    }
    assert row.cost == {"rollout_ms": 12.5, "training_ms": 18.0}


def test_fp64_ratio_and_log_domain_overflow_handling(tmp_path):
    active_two = torch.tensor([[False, True, True, False, False]], dtype=torch.bool)
    manifest, batch = _make_fixed_fixture("fp64-exp", active_mask=active_two)
    store = ArtifactStore(tmp_path / "store")
    dump_fixed_input(store, manifest, batch)

    # delta = [0.0, 100.0]; exp(100) overflows float32 but stays finite in float64.
    rollout_100 = torch.tensor([[0.0, -1.0, -101.0, 0.0, 0.0]], dtype=torch.float32)
    training_100 = torch.tensor([[0.0, -1.0, -1.0, 0.0, 0.0]], dtype=torch.float32)
    cases = build_default_matrix(granularity="unit")[:1]
    run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, rollout_100),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, training_100),
        cases=cases,
    )
    rep_100 = build_matrix_report(store, "fp64-exp")
    row_100 = rep_100.rows[0]
    assert row_100.invalid_metrics is False
    assert row_100.ratio_overflow_count == 0
    assert row_100.importance_ratio_max == pytest.approx(math.exp(100.0), rel=1e-12)
    assert row_100.importance_ratio_mean == pytest.approx((1.0 + math.exp(100.0)) / 2.0, rel=1e-12)
    assert row_100.clip_rate == pytest.approx(0.5)
    assert row_100.tis_trunc_rate == pytest.approx(0.5)

    # delta = [1000.0, 1000.0]: exp(1000) overflows FP64, while log-domain rates remain exact.
    manifest2, batch2 = _make_fixed_fixture("overflow-exp", active_mask=active_two)
    store2 = ArtifactStore(tmp_path / "store2")
    dump_fixed_input(store2, manifest2, batch2)
    rollout_1000 = torch.tensor([[0.0, -1001.0, -1001.0, 0.0, 0.0]], dtype=torch.float32)
    training_1000 = torch.tensor([[0.0, -1.0, -1.0, 0.0, 0.0]], dtype=torch.float32)
    run_matrix(
        store2,
        manifest=manifest2,
        batch=batch2,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, rollout_1000),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, training_1000),
        cases=cases,
    )
    rep_1000 = build_matrix_report(store2, "overflow-exp")
    row_1000 = rep_1000.rows[0]
    assert row_1000.invalid_metrics is False
    assert row_1000.ratio_overflow_count == 2
    assert row_1000.importance_ratio_mean is None
    assert row_1000.importance_ratio_p99 is None
    assert row_1000.importance_ratio_max is None
    assert row_1000.clip_rate == pytest.approx(1.0)
    assert row_1000.tis_trunc_rate == pytest.approx(1.0)


def test_report_handles_custom_unit_case_id_without_attempt(tmp_path):
    """A unit-granularity matrix.json case_id with no attempt must not crash."""

    manifest, batch = _make_fixed_fixture("orphan-unit-exp")
    store = ArtifactStore(tmp_path / "store")
    dump_fixed_input(store, manifest, batch)
    cases = build_default_matrix(granularity="unit")[:2]
    zero_lp = torch.zeros_like(batch.input_ids, dtype=torch.float32)
    run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, zero_lp),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, zero_lp),
        cases=cases,
    )

    # Append an unknown custom case_id to the sealed matrix.json; it has no
    # attempt directory on disk, so ordering falls back to a native selection.
    matrix_path = store.experiment_dir("orphan-unit-exp") / "matrix.json"
    payload = json.loads(matrix_path.read_text(encoding="utf-8"))
    payload["case_ids"] = [*payload["case_ids"], "custom-orphan"]
    matrix_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = build_matrix_report(store, "orphan-unit-exp")
    rows_by_id = {row.case_id: row for row in report.rows}
    assert "custom-orphan" in rows_by_id
    orphan = rows_by_id["custom-orphan"]
    assert orphan.present is False
    assert orphan.category == "custom"
    assert dict(orphan.units) == dict.fromkeys(UNIT_IDS, "native")


def test_resolve_readback_valid_requires_both_sides_present():
    from rl_engine.validation.ablation.report import _resolve_readback_valid

    both_valid = {"rollout": {"valid": True}, "training": {"valid": True}}
    both_invalid = {"rollout": {"valid": False}, "training": {"valid": False}}
    mixed = {"rollout": {"valid": True}, "training": {"valid": False}}
    missing_rollout = {"training": {"valid": True}}
    missing_training = {"rollout": {"valid": True}}

    assert _resolve_readback_valid(both_valid) is True
    assert _resolve_readback_valid(both_invalid) is False
    assert _resolve_readback_valid(mixed) is False
    # A lone side can never resolve the pair to True.
    assert _resolve_readback_valid(missing_rollout) is False
    assert _resolve_readback_valid(missing_training) is False
    assert _resolve_readback_valid({}) is None


def test_markdown_surfaces_ratio_overflow_next_to_ratio_p99(tmp_path):
    """Mixed finite/overflowed ratios must not silently understate the p99 tail."""

    active = torch.tensor([[False, True, True, True, True]], dtype=torch.bool)
    manifest, batch = _make_fixed_fixture("mixed-overflow-exp", active_mask=active)
    store = ArtifactStore(tmp_path / "store")
    dump_fixed_input(store, manifest, batch)
    # delta on active tokens = [0, 1000, 0, 0]: one exp() overflow, three finite.
    rollout = torch.tensor([[0.0, -1.0, -1001.0, -1.0, -1.0]], dtype=torch.float32)
    training = torch.tensor([[0.0, -1.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    cases = build_default_matrix(granularity="unit")[:1]
    run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, rollout),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, training),
        cases=cases,
    )

    report = build_matrix_report(store, "mixed-overflow-exp")
    row = report.rows[0]
    assert row.ratio_overflow_count == 1
    assert row.importance_ratio_p99 is not None

    md = render_markdown(report)
    header_line = next(line for line in md.splitlines() if line.startswith("| case_id |"))
    assert "ratio_overflow" in header_line
    row_line = next(line for line in md.splitlines() if line.startswith("| native |"))
    header_cells = [cell.strip() for cell in header_line.split("|")]
    row_cells = [cell.strip() for cell in row_line.split("|")]
    assert row_cells[header_cells.index("ratio_overflow")] == "1"


def test_markdown_escapes_pipes_and_newlines_in_notes(tmp_path):
    """Pipes and newlines in failure_reason must not break the markdown table."""

    active = torch.tensor([[False, True, True, True, True]], dtype=torch.bool)
    manifest, batch = _make_fixed_fixture("escape-exp", active_mask=active)
    store = ArtifactStore(tmp_path / "store")
    dump_fixed_input(store, manifest, batch)
    zero_lp = torch.zeros_like(batch.input_ids, dtype=torch.float32)
    run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, zero_lp),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, zero_lp),
        cases=build_default_matrix(granularity="unit")[:1],
    )
    report = build_matrix_report(store, "escape-exp")
    hostile_row = dataclasses.replace(
        report.rows[0],
        failure_reason="boom | inject | extra\nnewline",
    )
    hostile_report = dataclasses.replace(report, rows=(hostile_row,))

    md = render_markdown(hostile_report)
    assert "boom \\| inject \\| extra newline" in md
    assert "boom | inject" not in md


@pytest.mark.parametrize(
    "clip_eps,tis_cap",
    [
        (float("nan"), 2.0),
        (float("inf"), 2.0),
        (0.0, 2.0),
        (1.0, 2.0),
        (-0.1, 2.0),
        (0.2, float("nan")),
        (0.2, float("inf")),
        (0.2, 1.0),
        (0.2, 0.5),
    ],
)
def test_report_rejects_invalid_thresholds(tmp_path, clip_eps, tis_cap):
    store = ArtifactStore(tmp_path / "empty")
    with pytest.raises(ValueError):
        build_matrix_report(
            store,
            "missing",
            cases=build_default_matrix(granularity="unit")[:1],
            clip_epsilon=clip_eps,
            tis_cap=tis_cap,
        )
    with pytest.raises(ValueError):
        AblationReport(experiment_id="x", rows=(), clip_epsilon=clip_eps, tis_cap=tis_cap)


def test_report_flags_active_nan_inf_and_zero_active_tokens_as_invalid_metrics(tmp_path):
    manifest, batch = _make_fixed_fixture("nan-exp")
    store = ArtifactStore(tmp_path / "store")
    dump_fixed_input(store, manifest, batch)
    nan_lp = torch.tensor([[0.0, float("nan"), -1.0, -1.0, -1.0]], dtype=torch.float32)
    clean_lp = torch.tensor([[0.0, -1.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    cases = build_default_matrix(granularity="unit")[:1]
    run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, nan_lp),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, clean_lp),
        cases=cases,
    )
    report = build_matrix_report(store, "nan-exp")
    row = report.rows[0]
    assert row.present is True
    assert row.active_token_count == 4
    assert row.invalid_metrics is True
    assert row.failure_reason is not None and "non-finite" in row.failure_reason
    assert row.logp_abs_mean is None
    assert "[INVALID-METRICS]" in render_markdown(report)

    zero_mask = torch.zeros((1, 5), dtype=torch.bool)
    manifest_z, batch_z = _make_fixed_fixture("zero-exp", active_mask=zero_mask)
    store_z = ArtifactStore(tmp_path / "store-z")
    dump_fixed_input(store_z, manifest_z, batch_z)
    run_matrix(
        store_z,
        manifest=manifest_z,
        batch=batch_z,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, clean_lp),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, clean_lp),
        cases=cases,
    )
    rep_z = build_matrix_report(store_z, "zero-exp")
    row_z = rep_z.rows[0]
    assert row_z.active_token_count == 0
    assert row_z.invalid_metrics is True
    assert row_z.failure_reason == "zero active tokens"
    assert "[INVALID-METRICS]" in render_markdown(rep_z)


def test_markdown_flags_honest_unverified_strict_and_all_degraded_states(tmp_path):
    manifest, batch = _make_fixed_fixture("honesty-exp")
    store = ArtifactStore(tmp_path / "store")
    dump_fixed_input(store, manifest, batch)

    zero_lp = torch.tensor([[0.0, -1.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    group_cases = (
        AblationCase(
            case_id="strict",
            selection=GroupSelection.from_groups(("G1", "G2", "G3", "G4", "G5")),
            category="strict",
        ),
        AblationCase(
            case_id="only-G2",
            selection=GroupSelection.from_groups(("G2",)),
            category="single-group",
        ),
        AblationCase(
            case_id="only-G3",
            selection=GroupSelection.from_groups(("G3",)),
            category="single-group",
        ),
    )
    run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(
            ScoreSide.ROLLOUT,
            zero_lp,
            runtime_granularity="unit",
            per_unit_backends={"attention": ("rlkernel.fa",)},
            fallback_detected=True,
            readback_valid=False,
            unverified_strict=True,
            group_readback_degraded=True,
            prompt_logp_route="rlkernel.prompt_selected_logp",
            observed_units_override={
                "G1": "native",
                "G2": "native",
                "G3": "native",
                "G4": "native",
                "G5": "native",
            },
        ),
        training_scorer=_StaticReadbackScorer(
            ScoreSide.TRAINING,
            zero_lp,
            runtime_granularity="unit",
            per_unit_backends={"attention": ("rlkernel.te",)},
            fallback_detected=False,
            readback_valid=True,
            unverified_strict=False,
        ),
        cases=group_cases[:2],
    )

    report = build_matrix_report(store, "honesty-exp", cases=group_cases)
    md = render_markdown(report)
    assert "G1..G5" in md
    assert "## Backend & Readback Evidence" in md
    assert "[FALLBACK]" in md
    assert "[UNIT-RUNTIME]" in md
    assert "[UNVERIFIED-STRICT]" in md
    assert "[READBACK-INVALID]" in md
    assert "[SELECTION-MISMATCH]" in md
    assert "[MISSING]" in md
    assert "degraded-zero-diff" in md
    assert "bitwise-consistent" not in md
    assert "rlkernel.prompt_selected_logp" in md


def test_report_uses_persisted_matrix_manifest_and_is_deterministic(tmp_path):
    run_smoke(tmp_path, repeat=False, granularity="unit")
    store = ArtifactStore(tmp_path / "run-a")
    discovered = discover_recorded_cases(store, "fixed-input-smoke")
    assert len(discovered) == 8

    first = build_matrix_report(store, "fixed-input-smoke")
    second = build_matrix_report(store, "fixed-input-smoke")

    assert len(first.rows) == 8
    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(
        second.to_dict(), sort_keys=True
    )
    md1 = render_markdown(first)
    md2 = render_markdown(second)
    assert md1 == md2
    assert "attention/ffn/logp" in md1
    assert "|strict|" not in md1
    assert "mismatch_bits" in md1


def test_write_report_outputs_json_and_markdown(tmp_path):
    run_smoke(tmp_path, repeat=False, granularity="unit")
    store = ArtifactStore(tmp_path / "run-a")
    report = build_matrix_report(store, "fixed-input-smoke")

    paths = write_report(report, tmp_path / "out")
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["experiment_id"] == "fixed-input-smoke"
    assert len(payload["rows"]) == 8
    assert paths["markdown"].read_text(encoding="utf-8").startswith("# Fixed-input ablation report")


def test_reproducibility_rejects_empty_cases_fingerprint_mismatch_and_missing_item(tmp_path):
    run_smoke(tmp_path / "s7", seed=7)
    run_smoke(tmp_path / "s8", seed=8)

    store_a = ArtifactStore(tmp_path / "s7" / "run-a")
    store_b = ArtifactStore(tmp_path / "s7" / "run-b")
    store_other = ArtifactStore(tmp_path / "s8" / "run-a")

    empty_rep = verify_matrix_reproducibility(store_a, store_b, "fixed-input-smoke", cases=())
    assert isinstance(empty_rep, ReproducibilityReport)
    assert empty_rep.schema_version == REPRODUCIBILITY_SCHEMA_VERSION
    assert empty_rep.reproducible is False
    assert empty_rep.detail == "empty case set"

    fp_mismatch = verify_matrix_reproducibility(store_a, store_other, "fixed-input-smoke")
    assert fp_mismatch.reproducible is False
    assert fp_mismatch.fixed_input_match is False
    assert fp_mismatch.cases == ()

    # Missing case in matrix.json / explicit subset must fail reproducibility.
    cases_two = build_default_matrix(granularity="unit")[:2]
    manifest, batch = _make_fixed_fixture("subset-exp")
    sub_a = ArtifactStore(tmp_path / "sub-a")
    sub_b = ArtifactStore(tmp_path / "sub-b")
    dump_fixed_input(sub_a, manifest, batch)
    dump_fixed_input(sub_b, manifest, batch)
    lp = torch.tensor([[0.0, -1.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    run_matrix(
        sub_a,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, lp),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, lp),
        cases=cases_two,
    )
    run_matrix(
        sub_b,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, lp),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, lp),
        cases=cases_two[:1],
    )
    matrix_mismatch = verify_matrix_reproducibility(sub_a, sub_b, "subset-exp")
    assert matrix_mismatch.reproducible is False
    assert matrix_mismatch.matrix_match is False

    explicit_missing = verify_matrix_reproducibility(sub_a, sub_b, "subset-exp", cases=cases_two)
    assert explicit_missing.reproducible is False
    assert explicit_missing.matrix_match is False


def test_reproducibility_rejects_bit_patterns_dtypes_exec_fp_and_invalid_status(tmp_path):
    cases = build_default_matrix(granularity="unit")[:1]

    # 1. -0.0 vs +0.0 bitwise check
    manifest, batch = _make_fixed_fixture("negzero-exp")
    sa = ArtifactStore(tmp_path / "nz-a")
    sb = ArtifactStore(tmp_path / "nz-b")
    dump_fixed_input(sa, manifest, batch)
    dump_fixed_input(sb, manifest, batch)
    lp_pos = torch.tensor([[0.0, 0.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    lp_neg = torch.tensor([[0.0, -0.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    run_matrix(
        sa,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, lp_pos),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, lp_pos),
        cases=cases,
    )
    run_matrix(
        sb,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, lp_neg),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, lp_pos),
        cases=cases,
    )
    nz_res = verify_matrix_reproducibility(sa, sb, "negzero-exp")
    assert nz_res.reproducible is False
    assert nz_res.cases[0].rollout_identical is False

    # 2. fp16 vs fp32 dtype mismatch (even with identical numerical values)
    m_fp16, b_fp16 = _make_fixed_fixture("dtype-exp")
    da = ArtifactStore(tmp_path / "dt-a")
    db = ArtifactStore(tmp_path / "dt-b")
    dump_fixed_input(da, m_fp16, b_fp16)
    dump_fixed_input(db, m_fp16, b_fp16)
    lp_f32 = torch.tensor([[0.0, -1.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    lp_f16 = lp_f32.to(dtype=torch.float16)
    run_matrix(
        da,
        manifest=m_fp16,
        batch=b_fp16,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, lp_f32, dtype_name="float32"),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, lp_f32, dtype_name="float32"),
        cases=cases,
    )
    run_matrix(
        db,
        manifest=m_fp16,
        batch=b_fp16,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, lp_f16, dtype_name="float16"),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, lp_f16, dtype_name="float16"),
        cases=cases,
    )
    dt_res = verify_matrix_reproducibility(da, db, "dtype-exp")
    assert dt_res.reproducible is False
    assert dt_res.cases[0].rollout_identical is False

    # 3. Different execution_fingerprint across runs
    m_ef, b_ef = _make_fixed_fixture("ef-exp")
    ea = ArtifactStore(tmp_path / "ef-a")
    eb = ArtifactStore(tmp_path / "ef-b")
    dump_fixed_input(ea, m_ef, b_ef)
    dump_fixed_input(eb, m_ef, b_ef)
    run_matrix(
        ea,
        manifest=m_ef,
        batch=b_ef,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, lp_f32, exec_tag="v1"),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, lp_f32, exec_tag="v1"),
        cases=cases,
    )
    run_matrix(
        eb,
        manifest=m_ef,
        batch=b_ef,
        rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, lp_f32, exec_tag="v2"),
        training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, lp_f32, exec_tag="v1"),
        cases=cases,
    )
    ef_res = verify_matrix_reproducibility(ea, eb, "ef-exp")
    assert ef_res.reproducible is False
    assert ef_res.cases[0].identity_identical is False

    # 4. Both sides invalid_identity must never pass reproducibility
    m_inv, b_inv = _make_fixed_fixture("inv-exp")
    ia = ArtifactStore(tmp_path / "inv-a")
    ib = ArtifactStore(tmp_path / "inv-b")
    dump_fixed_input(ia, m_inv, b_inv)
    dump_fixed_input(ib, m_inv, b_inv)
    for store in (ia, ib):
        run_matrix(
            store,
            manifest=m_inv,
            batch=b_inv,
            rollout_scorer=_StaticReadbackScorer(ScoreSide.ROLLOUT, lp_f32),
            training_scorer=_StaticReadbackScorer(ScoreSide.TRAINING, lp_f32),
            cases=cases,
        )
        attempt_dir = store.completed_attempt("inv-exp", "native")
        assert attempt_dir is not None
        comp_path = attempt_dir / "comparison.json"
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        comp["status"] = "invalid_identity"
        comp["comparable"] = False
        comp["passed"] = False
        comp_path.write_text(json.dumps(comp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _reseal_attempt(attempt_dir)
    inv_res = verify_matrix_reproducibility(ia, ib, "inv-exp")
    assert inv_res.reproducible is False
    assert inv_res.cases[0].comparable is False


def test_reproducibility_detects_backend_and_fallback_owner_drift(tmp_path):
    manifest, batch = _make_fixed_fixture("drift-exp")
    store_a = ArtifactStore(tmp_path / "a")
    store_b = ArtifactStore(tmp_path / "b")
    dump_fixed_input(store_a, manifest, batch)
    dump_fixed_input(store_b, manifest, batch)
    lp = torch.tensor([[0.0, -1.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    cases = build_default_matrix(granularity="unit")[:1]

    run_matrix(
        store_a,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(
            ScoreSide.ROLLOUT,
            lp,
            per_unit_backends={"attention": ("rlkernel.fa",)},
            fallback_detected=True,
        ),
        training_scorer=_StaticReadbackScorer(
            ScoreSide.TRAINING,
            lp,
            per_unit_backends={"attention": ("rlkernel.te",)},
            fallback_detected=False,
        ),
        cases=cases,
    )
    run_matrix(
        store_b,
        manifest=manifest,
        batch=batch,
        rollout_scorer=_StaticReadbackScorer(
            ScoreSide.ROLLOUT,
            lp,
            per_unit_backends={"attention": ("rlkernel.fa",)},
            fallback_detected=False,
        ),
        training_scorer=_StaticReadbackScorer(
            ScoreSide.TRAINING,
            lp,
            per_unit_backends={"attention": ("rlkernel.te",)},
            fallback_detected=True,
        ),
        cases=cases,
    )

    drift = verify_matrix_reproducibility(store_a, store_b, "drift-exp")
    assert isinstance(drift.cases[0], CaseReproducibilityResult)
    assert drift.reproducible is False
    assert drift.cases[0].rollout_identical is True
    assert drift.cases[0].readback_identical is False

    ignored = verify_matrix_reproducibility(store_a, store_b, "drift-exp", check_readback=False)
    assert ignored.reproducible is True


def test_reproducibility_flags_tampered_attempt_as_missing(tmp_path):
    run_smoke(tmp_path, repeat=False)
    tampered = tmp_path / "tampered"
    tampered.mkdir()
    shutil.copytree(tmp_path / "run-a", tampered / "run-b")
    store = ArtifactStore(tampered / "run-b")
    case_dir = store.experiment_dir("fixed-input-smoke") / "cases" / "strict"
    attempt = sorted(case_dir.iterdir())[0]
    payload = store.load_tensor_bundle(attempt / "score_training.pt")
    payload["tensors"]["selected_logprobs"] = payload["tensors"]["selected_logprobs"] + 1e-3
    torch.save(payload, attempt / "score_training.pt")

    result = verify_matrix_reproducibility(
        ArtifactStore(tmp_path / "run-a"), store, "fixed-input-smoke"
    )
    assert result.reproducible is False
    strict_entry = next(entry for entry in result.cases if entry.case_id == "strict")
    assert strict_entry.comparable is False
    assert strict_entry.detail is not None and "missing" in strict_entry.detail


def test_report_treats_unreadable_attempt_as_missing(tmp_path):
    run_smoke(tmp_path, repeat=False)
    store = ArtifactStore(tmp_path / "run-a")
    case_dir = store.experiment_dir("fixed-input-smoke") / "cases" / "strict"
    attempt = sorted(case_dir.iterdir())[0]
    (attempt / "comparison.json").write_text("{not json", encoding="utf-8")

    report = build_matrix_report(store, "fixed-input-smoke")
    strict_row = report.strict_row
    assert strict_row is not None
    assert strict_row.present is False
    assert strict_row.status == "missing"


def test_cli_all_six_subcommands(tmp_path, monkeypatch, capsys):
    ckpt = tmp_path / "dummy-ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"vocab_size": 64}), encoding="utf-8")
    (ckpt / "model.safetensors").write_bytes(b"stub-weights")
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "prompt_token_ids": [1, 2, 3],
                "response_token_ids": [4, 5, 6],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    root_a = tmp_path / "cli-a"
    root_b = tmp_path / "cli-b"
    for root in (root_a, root_b):
        assert (
            cli_main(
                [
                    "dump",
                    "--root",
                    str(root),
                    "--experiment-id",
                    "cli-exp",
                    "--checkpoint",
                    str(ckpt),
                    "--samples",
                    str(samples_path),
                    "--digest-mode",
                    "fast_manifest",
                ]
            )
            == 0
        )
        capsys.readouterr()

    import transformers

    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda *args, **kwargs: SmokeCausalLM(vocab=64, dim=16, seed=7).eval(),
    )

    for root in (root_a, root_b):
        assert (
            cli_main(
                [
                    "run",
                    "--root",
                    str(root),
                    "--experiment-id",
                    "cli-exp",
                    "--engine",
                    "reference",
                    "--checkpoint",
                    str(ckpt),
                    "--dtype",
                    "float32",
                    "--granularity",
                    "unit",
                    "--cases",
                    "native,strict",
                ]
            )
            == 0
        )
        run_out = json.loads(capsys.readouterr().out)
        assert [c["case_id"] for c in run_out["cases"]] == ["native", "strict"]

    out_dir = tmp_path / "rep-out"
    assert (
        cli_main(
            [
                "report",
                str(root_a),
                "cli-exp",
                "--cases",
                "native,strict",
                "--output-dir",
                str(out_dir),
                "--clip-epsilon",
                "0.2",
                "--tis-cap",
                "2.0",
            ]
        )
        == 0
    )
    rep_out = capsys.readouterr().out
    assert "Fixed-input ablation report: cli-exp" in rep_out
    assert (out_dir / "matrix_report.json").is_file()
    assert (out_dir / "matrix_report.md").is_file()

    pareto_out_dir = tmp_path / "pareto-out"
    assert (
        cli_main(
            [
                "pareto",
                str(root_a),
                "cli-exp",
                "--output-dir",
                str(pareto_out_dir),
            ]
        )
        == 0
    )
    pareto_stdout = capsys.readouterr().out
    assert "# Pareto cost-quality report: cli-exp" in pareto_stdout
    assert "| case_id | category | present |" in pareto_stdout
    pareto_json_path = pareto_out_dir / PARETO_REPORT_JSON_FILENAME
    pareto_markdown_path = pareto_out_dir / PARETO_REPORT_MARKDOWN_FILENAME
    assert pareto_json_path.is_file()
    assert pareto_markdown_path.is_file()
    pareto_payload = json.loads(pareto_json_path.read_text(encoding="utf-8"))
    assert pareto_payload["schema_version"] == PARETO_REPORT_SCHEMA_VERSION
    assert pareto_payload["experiment_id"] == "cli-exp"
    assert pareto_payload["quality_metric"] == DEFAULT_QUALITY_METRIC
    pareto_rows = pareto_payload["rows"]
    assert [row["case_id"] for row in pareto_rows] == ["native", "strict"]
    assert pareto_rows[0]["excluded_reason"] is None
    assert pareto_rows[0]["pareto_eligible"] is True
    assert pareto_rows[0]["pareto_optimal"] is True
    # The reference engine emits no strict readback evidence, so the strict row
    # is unverified and must be excluded from the frontier while staying visible.
    assert pareto_rows[1]["unverified_strict"] is True
    assert pareto_rows[1]["pareto_eligible"] is False
    assert pareto_rows[1]["pareto_optimal"] is None
    assert pareto_rows[1]["excluded_reason"] == "unverified_strict"
    assert any(row["pareto_optimal"] is True for row in pareto_rows)
    assert "| case_id | category | present |" in pareto_markdown_path.read_text(encoding="utf-8")

    assert (
        cli_main(
            [
                "reproducibility",
                str(root_a),
                str(root_b),
                "cli-exp",
            ]
        )
        == 0
    )
    repro_out = json.loads(capsys.readouterr().out)
    assert repro_out["reproducible"] is True

    assert (
        cli_main(
            [
                "reproducibility",
                str(root_a),
                str(tmp_path / "missing-root"),
                "cli-exp",
            ]
        )
        == 1
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "smoke",
                "--root",
                str(tmp_path / "cli-smoke"),
                "--no-repeat",
            ]
        )
        == 0
    )
    smoke_out = capsys.readouterr().out
    assert "Fixed-input ablation report" in smoke_out
    assert '"kind": "synthetic_smoke"' in smoke_out

    smoke_store_root = tmp_path / "cli-smoke" / "run-a"
    smoke_store = ArtifactStore(smoke_store_root)
    smoke_attempts = sorted(
        path
        for path in (smoke_store.experiment_dir("fixed-input-smoke") / "cases").glob("*/*")
        if (path / "actual.json").is_file()
    )
    assert smoke_attempts
    for attempt in smoke_attempts:
        actual_path = attempt / "actual.json"
        actual_payload = json.loads(actual_path.read_text(encoding="utf-8"))
        actual_payload.pop("cost", None)
        actual_path.write_text(
            json.dumps(actual_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _reseal_attempt(attempt)
    assert cli_main(["pareto", str(smoke_store_root), "fixed-input-smoke"]) == 1
    no_cost_pareto_out = capsys.readouterr().out
    assert "# Pareto cost-quality report: fixed-input-smoke" in no_cost_pareto_out
    assert "cost_missing" in no_cost_pareto_out

    matrix_root = tmp_path / "cli-matrix"
    assert (
        cli_main(
            [
                "dump",
                "--root",
                str(matrix_root),
                "--experiment-id",
                "cli-matrix-exp",
                "--checkpoint",
                str(ckpt),
                "--samples",
                str(samples_path),
                "--digest-mode",
                "fast_manifest",
            ]
        )
        == 0
    )
    capsys.readouterr()
    matrix_config_payload = json.loads(MATRIX_CONFIG_PATH.read_text(encoding="utf-8"))
    assert matrix_config_payload["schema_version"] == MATRIX_CONFIG_SCHEMA_VERSION
    expected_matrix_cases = load_ablation_matrix_config(MATRIX_CONFIG_PATH)
    assert len(expected_matrix_cases) == 10
    assert (
        cli_main(
            [
                "run",
                "--root",
                str(matrix_root),
                "--experiment-id",
                "cli-matrix-exp",
                "--engine",
                "reference",
                "--checkpoint",
                str(ckpt),
                "--dtype",
                "float32",
                "--matrix-config",
                str(MATRIX_CONFIG_PATH),
            ]
        )
        == 0
    )
    matrix_run_out = json.loads(capsys.readouterr().out)
    assert [entry["case_id"] for entry in matrix_run_out["cases"]] == [
        case.case_id for case in expected_matrix_cases
    ]
    matrix_store = ArtifactStore(matrix_root)
    native_attempt = matrix_store.completed_attempt("cli-matrix-exp", "native")
    assert native_attempt is not None
    native_actual = json.loads((native_attempt / "actual.json").read_text(encoding="utf-8"))
    cost = native_actual["cost"]
    assert cost["schema_version"] == "ablation.cost.v1"
    assert cost["measurement"] == "runner_wall_clock"
    for key in ("rollout_ms", "training_ms"):
        assert isinstance(cost[key], float)
        assert math.isfinite(cost[key])
        assert cost[key] >= 0.0

    matrix_pareto_out_dir = tmp_path / "matrix-pareto-out"
    assert (
        cli_main(
            [
                "pareto",
                str(matrix_root),
                "cli-matrix-exp",
                "--output-dir",
                str(matrix_pareto_out_dir),
            ]
        )
        == 0
    )
    matrix_pareto_stdout = capsys.readouterr().out
    assert "| case_id | category | present |" in matrix_pareto_stdout
    matrix_pareto_json = json.loads(
        (matrix_pareto_out_dir / PARETO_REPORT_JSON_FILENAME).read_text(encoding="utf-8")
    )
    assert matrix_pareto_json["schema_version"] == PARETO_REPORT_SCHEMA_VERSION
    assert matrix_pareto_json["experiment_id"] == "cli-matrix-exp"
    assert len(matrix_pareto_json["rows"]) == 10
    matrix_pareto_rows = matrix_pareto_json["rows"]
    assert matrix_pareto_rows[0]["case_id"] == "native"
    assert matrix_pareto_rows[0]["pareto_eligible"] is True
    assert matrix_pareto_rows[0]["excluded_reason"] is None
    assert matrix_pareto_rows[0]["pareto_optimal"] is True
    for row in matrix_pareto_rows[1:]:
        assert row["unverified_strict"] is True
        assert row["pareto_eligible"] is False
        assert row["pareto_optimal"] is None
        assert row["excluded_reason"] == "unverified_strict"
    assert any(row["pareto_optimal"] is True for row in matrix_pareto_rows)
    assert (matrix_pareto_out_dir / PARETO_REPORT_MARKDOWN_FILENAME).is_file()

    for extra_flags in (
        ["--granularity", "group"],
        ["--no-g5"],
        ["--cases", "native"],
    ):
        with pytest.raises(SystemExit) as excinfo:
            cli_main(
                [
                    "run",
                    "--root",
                    str(matrix_root),
                    "--experiment-id",
                    "cli-matrix-exp",
                    "--engine",
                    "reference",
                    "--checkpoint",
                    str(ckpt),
                    "--dtype",
                    "float32",
                    "--matrix-config",
                    str(MATRIX_CONFIG_PATH),
                    *extra_flags,
                ]
            )
        assert excinfo.value.code == 2
        assert "--matrix-config cannot be combined with" in capsys.readouterr().err


def test_cli_rejects_invalid_flags_and_missing_reference_checkpoint(tmp_path):
    ckpt = tmp_path / "dummy-ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"vocab_size": 64}), encoding="utf-8")
    (ckpt / "model.safetensors").write_bytes(b"stub-weights")
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps({"sample_id": "s1", "prompt_token_ids": [1, 2], "response_token_ids": [3]})
        + "\n",
        encoding="utf-8",
    )
    root = tmp_path / "store"
    assert (
        cli_main(
            [
                "dump",
                "--root",
                str(root),
                "--experiment-id",
                "neg-exp",
                "--checkpoint",
                str(ckpt),
                "--samples",
                str(samples_path),
            ]
        )
        == 0
    )

    with pytest.raises(SystemExit):
        cli_main(
            [
                "dump",
                "--root",
                str(root),
                "--experiment-id",
                "neg-exp-2",
                "--checkpoint",
                str(ckpt),
                "--samples",
                str(samples_path),
                "--score-dtype",
                "float64",
            ]
        )

    with pytest.raises(SystemExit):
        cli_main(
            [
                "run",
                "--root",
                str(root),
                "--experiment-id",
                "neg-exp",
                "--engine",
                "reference",
                "--granularity",
                "unit",
            ]
        )

    with pytest.raises(SystemExit):
        cli_main(
            [
                "report",
                str(root),
                "neg-exp",
                "--granularity",
                "unit",
                "--no-g5",
            ]
        )

    with pytest.raises(SystemExit):
        cli_main(
            [
                "report",
                str(root),
                "neg-exp",
                "--clip-epsilon",
                "nan",
            ]
        )

    with pytest.raises(SystemExit):
        cli_main(
            [
                "report",
                str(root),
                "neg-exp",
                "--cases",
                "native,strict",
            ]
        )

    with pytest.raises(SystemExit):
        cli_main(
            [
                "pareto",
                str(root),
                "neg-exp",
                "--quality-metric",
                "accuracy",
            ]
        )


def test_cli_reference_run_rejects_tampered_checkpoint_weights(tmp_path, monkeypatch, capsys):
    ckpt = tmp_path / "tamper-ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"vocab_size": 64}), encoding="utf-8")
    (ckpt / "model.safetensors").write_bytes(b"stub-weights")
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps({"sample_id": "s1", "prompt_token_ids": [1, 2], "response_token_ids": [3]})
        + "\n",
        encoding="utf-8",
    )
    root = tmp_path / "store"
    assert (
        cli_main(
            [
                "dump",
                "--root",
                str(root),
                "--experiment-id",
                "tamper-run-exp",
                "--checkpoint",
                str(ckpt),
                "--samples",
                str(samples_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    (ckpt / "model.safetensors").write_bytes(b"tampered-weights")

    import transformers

    def _must_not_load(*args, **kwargs):
        raise AssertionError("AutoModelForCausalLM must not load unverified checkpoint weights")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", _must_not_load)
    with pytest.raises(SystemExit):
        cli_main(
            [
                "run",
                "--root",
                str(root),
                "--experiment-id",
                "tamper-run-exp",
                "--engine",
                "reference",
                "--checkpoint",
                str(ckpt),
                "--dtype",
                "float32",
                "--granularity",
                "unit",
                "--cases",
                "native",
            ]
        )
    assert "weight verification" in capsys.readouterr().err


def test_cli_run_forwards_trust_remote_code_to_engine_scorers(tmp_path, monkeypatch, capsys):
    manifest, batch = _make_fixed_fixture("trust-remote-exp")
    store = ArtifactStore(tmp_path / "store")
    dump_fixed_input(store, manifest, batch)

    captured: dict[str, dict[str, Any]] = {}

    class _RecordingVllmScorer:
        def __init__(self, **kwargs):
            captured["vllm"] = kwargs

    class _RecordingMegatronScorer:
        def __init__(self, **kwargs):
            captured["megatron"] = kwargs

    monkeypatch.setattr(
        "rl_engine.validation.ablation.engines.VllmRolloutScorer", _RecordingVllmScorer
    )
    monkeypatch.setattr(
        "rl_engine.validation.ablation.engines.MegatronTrainingScorer", _RecordingMegatronScorer
    )
    monkeypatch.setattr("rl_engine.validation.ablation.__main__.run_matrix", lambda *a, **k: [])

    for extra_flags, expected in ((["--trust-remote-code"], True), ([], False)):
        assert (
            cli_main(
                [
                    "run",
                    "--root",
                    str(tmp_path / "store"),
                    "--experiment-id",
                    "trust-remote-exp",
                    "--engine",
                    "vllm-megatron",
                    "--granularity",
                    "unit",
                    "--cases",
                    "native",
                    *extra_flags,
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert captured["vllm"]["trust_remote_code"] is expected
        assert captured["megatron"]["trust_remote_code"] is expected
