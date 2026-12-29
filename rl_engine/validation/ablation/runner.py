# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run the fixed-input ablation matrix into sealed attempts."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import torch

from rl_engine.validation.ablation._common import (
    BATCH_TENSOR_KEYS,
    complete_summary,
    read_json_object,
    thaw_json_value,
)
from rl_engine.validation.ablation.fixed_input import (
    FIXED_INPUT_CASE_ID,
    FIXED_INPUT_REQUIRED_ARTIFACTS,
    FixedInputError,
    FixedInputManifest,
    fixed_input_fingerprint,
    load_fixed_input,
)
from rl_engine.validation.ablation.readback import ReadbackCollector
from rl_engine.validation.ablation.scoring import (
    BaseCaseScorer,
    ReferenceScorerError,
    ScoringContext,
    SideScore,
)
from rl_engine.validation.ablation.selection import (
    AblationCase,
    GroupSelection,
    GroupSelectionError,
    ablation_case_fingerprint,
    ablation_case_from_dict,
    ablation_matrix_fingerprint,
    build_default_matrix,
    selection_case_env,
    selection_runtime_env,
)
from rl_engine.validation.cross_config.artifacts import ArtifactStore
from rl_engine.validation.cross_config.comparison import compare_score_artifacts
from rl_engine.validation.cross_config.schema import (
    AlignmentResult,
    CanonicalScoringBatch,
    ExperimentCase,
    IsolationScope,
    MaterializationStatus,
    MaterializedCase,
    RuntimeProvenance,
    ScoreArtifact,
    ScoreSide,
    SerializableModel,
)

__all__ = [
    "ABLATION_RUNNER_IMPLEMENTATION_FINGERPRINT",
    "AblationRunnerError",
    "CaseAttempt",
    "CaseRunResult",
    "MATRIX_MANIFEST_FILENAME",
    "MATRIX_MANIFEST_SCHEMA_VERSION",
    "MatrixManifest",
    "build_side_environment",
    "load_matrix_manifest",
    "run_ablation_case",
    "run_matrix",
]

ABLATION_RUNNER_IMPLEMENTATION_FINGERPRINT = "ablation.fixed_input_runner.v4"
MATRIX_MANIFEST_SCHEMA_VERSION = "ablation.matrix_manifest.v1"
MATRIX_MANIFEST_FILENAME = "matrix.json"


class AblationRunnerError(RuntimeError):
    """The matrix cannot run or a recorded case conflicts with the request."""


@dataclass(frozen=True)
class MatrixManifest(SerializableModel):
    """Frozen manifest describing the ablation matrix executed for an experiment."""

    experiment_id: str
    fixed_input_fingerprint: str
    granularity: str
    include_g5: bool
    case_ids: tuple[str, ...]
    matrix_fingerprint: str
    schema_version: str = MATRIX_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MATRIX_MANIFEST_SCHEMA_VERSION:
            raise AblationRunnerError("unsupported MatrixManifest schema_version")
        if not self.experiment_id:
            raise AblationRunnerError("experiment_id must not be empty")
        if not self.fixed_input_fingerprint:
            raise AblationRunnerError("fixed_input_fingerprint must not be empty")
        if self.granularity not in ("group", "unit", "mixed", "custom"):
            raise AblationRunnerError(f"unsupported matrix granularity {self.granularity!r}")
        object.__setattr__(self, "include_g5", bool(self.include_g5))
        object.__setattr__(self, "case_ids", tuple(str(cid) for cid in self.case_ids))
        if not self.case_ids:
            raise AblationRunnerError("MatrixManifest case_ids must not be empty")
        if not self.matrix_fingerprint:
            raise AblationRunnerError("matrix_fingerprint must not be empty")


@dataclass(frozen=True)
class CaseRunResult:
    """One finished matrix case: freshly computed or resumed from disk."""

    case: AblationCase
    attempt_id: str
    attempt_dir: Path
    resumed: bool
    alignment: Optional[AlignmentResult]
    summary: Mapping[str, Any]


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _extract_observed_selection_dict(score: SideScore) -> Optional[dict[str, Any]]:
    raw = score.metadata.get("observed_selection")
    if not isinstance(raw, Mapping):
        return None
    if "selection" in raw and isinstance(raw["selection"], Mapping):
        return thaw_json_value(raw["selection"])
    if "units" in raw:
        return thaw_json_value(raw)
    return None


def _extract_prompt_logp_evidence(side_actual: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    evidence_block = side_actual.get("evidence")
    if isinstance(evidence_block, Mapping):
        prompt_ev = evidence_block.get("prompt_logp_evidence")
        if isinstance(prompt_ev, Mapping):
            return thaw_json_value(prompt_ev)
        readback = evidence_block.get("readback")
        if isinstance(readback, Mapping) and isinstance(
            readback.get("prompt_logp_evidence"), Mapping
        ):
            return thaw_json_value(readback["prompt_logp_evidence"])
    materialized = side_actual.get("materialized")
    if isinstance(materialized, Mapping):
        worker_meta = materialized.get("worker_metadata")
        if isinstance(worker_meta, Mapping):
            if isinstance(worker_meta.get("prompt_logp_evidence"), Mapping):
                return thaw_json_value(worker_meta["prompt_logp_evidence"])
            assembled = {
                key: worker_meta[key]
                for key in (
                    "prompt_logp_route",
                    "prompt_tokens_scored",
                    "prompt_logp_calls",
                    "prompt_logp_fallback",
                )
                if key in worker_meta
            }
            if assembled:
                return thaw_json_value(assembled)
    return None


def _compute_preflight_environment_fingerprint(
    manifest: FixedInputManifest,
    case: AblationCase,
    *,
    observe_when_native: bool,
) -> str:
    payload = {
        "selection": case.selection.to_dict(),
        "case_env": selection_case_env(case.selection),
        "runtime_env": selection_runtime_env(
            case.selection, observe_when_native=observe_when_native
        ),
        "parallel": manifest.parallel.to_dict(),
        "real_vocab_size": manifest.model.real_vocab_size,
        "padded_vocab_size": manifest.model.padded_vocab_size,
        "observe_when_native": bool(observe_when_native),
    }
    return _canonical_json_sha256(payload)


def _compute_execution_fingerprint(
    manifest: FixedInputManifest,
    case: AblationCase,
    *,
    rollout_scorer: BaseCaseScorer,
    training_scorer: BaseCaseScorer,
    preflight_env_fingerprint: str,
) -> str:
    rollout_identity = rollout_scorer.execution_identity()
    training_identity = training_scorer.execution_identity()
    rollout_strict = bool(rollout_identity.get("require_strict_readback", False))
    training_strict = bool(training_identity.get("require_strict_readback", False))
    return _canonical_json_sha256(
        {
            "runner_implementation_fingerprint": ABLATION_RUNNER_IMPLEMENTATION_FINGERPRINT,
            "fixed_input_fingerprint": fixed_input_fingerprint(manifest),
            "case": case.to_dict(),
            "rollout_execution_identity": rollout_identity,
            "training_execution_identity": training_identity,
            "environment_fingerprint": preflight_env_fingerprint,
            "require_strict_readback": bool(rollout_strict and training_strict),
            "rollout_require_strict_readback": rollout_strict,
            "training_require_strict_readback": training_strict,
        }
    )


def build_side_environment(
    manifest: FixedInputManifest,
    selection: GroupSelection,
    *,
    side: ScoreSide,
    readback_dir: str | Path,
    observe_when_native: bool = True,
) -> dict[str, str]:
    """Build the isolated runtime environment dictionary for one scoring side."""

    resolved_side = ScoreSide(side)
    env = selection_runtime_env(selection, observe_when_native=observe_when_native)
    env["RL_KERNEL_READBACK_DIR"] = str(readback_dir)
    tp_size = manifest.parallel.tp_size
    env["RL_KERNEL_STRICT_CANONICAL_TP"] = str(tp_size)

    try:
        vocab_contract = manifest.model.vocab_contract
    except FixedInputError as exc:
        raise AblationRunnerError(f"invalid vocab_contract in manifest: {exc}") from exc

    summary_selection = selection.summary_unit_selection()
    logp_uses_rl_kernel = summary_selection.implementation_for("logp") == "rl_kernel"
    if resolved_side is ScoreSide.ROLLOUT and logp_uses_rl_kernel:
        if vocab_contract is None:
            raise AblationRunnerError(
                "rollout rl_kernel logp/G4 requires manifest.model.vocab_contract"
            )
        if not vocab_contract.is_strict_rollout_compatible(tp_size):
            raise AblationRunnerError(
                "manifest.model.vocab_contract "
                f"(real={vocab_contract.real_vocab_size}, "
                f"padded={vocab_contract.padded_vocab_size}) "
                f"is not strict-rollout compatible with tp_size={tp_size}"
            )

    if vocab_contract is not None:
        env["RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE"] = str(vocab_contract.padded_vocab_size)
        if resolved_side is ScoreSide.ROLLOUT:
            env["RL_KERNEL_VLLM_INTEGRATION"] = "1"
            env["RL_KERNEL_VLLM_REAL_VOCAB_SIZE"] = str(vocab_contract.real_vocab_size)
            env["RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"] = str(vocab_contract.padded_vocab_size)
    elif resolved_side is ScoreSide.ROLLOUT:
        env["RL_KERNEL_VLLM_INTEGRATION"] = "1"

    return env


@dataclass(frozen=True)
class CaseAttempt:
    """Lifecycle controller for one append-only ablation case attempt."""

    store: ArtifactStore
    manifest: FixedInputManifest
    case: AblationCase
    attempt_id: str
    attempt_dir: Path
    rollout_readback_dir: Path
    training_readback_dir: Path

    @classmethod
    def allocate(
        cls,
        store: ArtifactStore,
        manifest: FixedInputManifest,
        case: AblationCase,
    ) -> CaseAttempt:
        attempt_dir = store.create_attempt(manifest.experiment_id, case.case_id)
        rollout_readback_dir = attempt_dir / "readbacks" / ScoreSide.ROLLOUT.value
        training_readback_dir = attempt_dir / "readbacks" / ScoreSide.TRAINING.value
        rollout_readback_dir.mkdir(parents=True, exist_ok=True)
        training_readback_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            store=store,
            manifest=manifest,
            case=case,
            attempt_id=attempt_dir.name,
            attempt_dir=attempt_dir,
            rollout_readback_dir=rollout_readback_dir,
            training_readback_dir=training_readback_dir,
        )

    @classmethod
    def recorded_case(
        cls,
        attempt_dir: Path,
        manifest: FixedInputManifest,
        case: AblationCase,
    ) -> AblationCase:
        requested = read_json_object(attempt_dir / "requested.json", error_cls=AblationRunnerError)
        recorded = requested.get("case")
        if not isinstance(recorded, Mapping):
            raise AblationRunnerError(f"recorded case payload is malformed: {attempt_dir}")
        recorded_requested = recorded.get("requested")
        if not isinstance(recorded_requested, Mapping):
            raise AblationRunnerError(f"recorded case payload is malformed: {attempt_dir}")
        if recorded_requested.get("fixed_input_fingerprint") != fixed_input_fingerprint(manifest):
            raise AblationRunnerError(
                f"case {case.case_id!r} was recorded against a different fixed input; "
                "refusing to reinterpret it"
            )
        try:
            recorded_case = ablation_case_from_dict(recorded_requested["ablation_case"])
        except (GroupSelectionError, KeyError, TypeError) as exc:
            raise AblationRunnerError(f"recorded case payload is malformed: {attempt_dir}") from exc
        if ablation_case_fingerprint(recorded_case) != ablation_case_fingerprint(case):
            raise AblationRunnerError(
                f"case id {case.case_id!r} is already recorded with a different "
                "configuration; refusing to reinterpret it"
            )
        return recorded_case

    @classmethod
    def build_summary(
        cls,
        *,
        case: AblationCase,
        manifest: FixedInputManifest,
        attempt_id: str,
        status: str,
        runtime_granularity: str,
        fallback_detected: bool,
        unverified_strict: bool,
        selection_match: bool,
        execution_fingerprint: str,
        resumed: bool,
    ) -> dict[str, Any]:
        return complete_summary(
            case.case_id,
            attempt_id,
            status,
            category=case.category,
            granularity=case.selection.granularity,
            runtime_granularity=runtime_granularity,
            fallback_detected=bool(fallback_detected),
            unverified_strict=bool(unverified_strict),
            ablation_case_fingerprint=ablation_case_fingerprint(case),
            fixed_input_fingerprint=fixed_input_fingerprint(manifest),
            execution_fingerprint=execution_fingerprint,
            selection_match=bool(selection_match),
            resumed=bool(resumed),
        )

    @classmethod
    def resume(
        cls,
        store: ArtifactStore,
        manifest: FixedInputManifest,
        case: AblationCase,
        *,
        expected_execution_fingerprint: str,
        rollout_scorer: BaseCaseScorer,
        training_scorer: BaseCaseScorer,
        expected_active_tokens: int,
    ) -> Optional[CaseRunResult]:
        attempt_dir = store.completed_attempt(manifest.experiment_id, case.case_id)
        if attempt_dir is None:
            return None

        cls.recorded_case(attempt_dir, manifest, case)

        actual = read_json_object(attempt_dir / "actual.json", error_cls=AblationRunnerError)
        comparison = read_json_object(
            attempt_dir / "comparison.json", error_cls=AblationRunnerError
        )
        marker = read_json_object(attempt_dir / "COMPLETE", error_cls=AblationRunnerError)

        if actual.get("execution_fingerprint") != expected_execution_fingerprint:
            return None
        if bool(actual.get("unverified_strict", False)) or bool(
            marker.get("unverified_strict", False)
        ):
            return None

        environment = actual.get("environment")
        selection_match = (
            bool(environment.get("selection_match", False))
            if isinstance(environment, Mapping)
            else False
        )
        if not selection_match:
            return None

        rollout_strict = bool(
            rollout_scorer.execution_identity().get("require_strict_readback", False)
        )
        training_strict = bool(
            training_scorer.execution_identity().get("require_strict_readback", False)
        )
        if case.selection.enabled_groups() and (rollout_strict or training_strict):
            collector = ReadbackCollector()
            if rollout_strict:
                rollout_actual = actual.get("rollout")
                prompt_logp_ev = (
                    _extract_prompt_logp_evidence(rollout_actual)
                    if isinstance(rollout_actual, Mapping)
                    else None
                )
                rollout_ev = collector.collect(
                    attempt_dir / "readbacks" / ScoreSide.ROLLOUT.value,
                    side=ScoreSide.ROLLOUT,
                    selection=case.selection,
                    enforce=False,
                    prompt_logp_evidence=prompt_logp_ev,
                    expected_active_tokens=expected_active_tokens,
                    tp_world=manifest.parallel.tp,
                    cp_world=manifest.parallel.cp,
                )
                if not rollout_ev.valid or rollout_ev.unverified_strict:
                    return None
            if training_strict:
                training_ev = collector.collect(
                    attempt_dir / "readbacks" / ScoreSide.TRAINING.value,
                    side=ScoreSide.TRAINING,
                    selection=case.selection,
                    enforce=False,
                    expected_active_tokens=expected_active_tokens,
                    tp_world=manifest.parallel.tp,
                    cp_world=manifest.parallel.cp,
                )
                if not training_ev.valid or training_ev.unverified_strict:
                    return None

        runtime_granularity = str(actual.get("runtime_granularity") or "none")
        fallback_detected = bool(actual.get("fallback_detected", False))
        summary = cls.build_summary(
            case=case,
            manifest=manifest,
            attempt_id=attempt_dir.name,
            status=str(comparison.get("status", "")),
            runtime_granularity=runtime_granularity,
            fallback_detected=fallback_detected,
            unverified_strict=False,
            selection_match=selection_match,
            execution_fingerprint=expected_execution_fingerprint,
            resumed=True,
        )
        return CaseRunResult(
            case=case,
            attempt_id=attempt_dir.name,
            attempt_dir=attempt_dir,
            resumed=True,
            alignment=None,
            summary=summary,
        )

    def write_inputs(
        self,
        rollout_env: Mapping[str, str],
        training_env: Mapping[str, str],
        *,
        execution_fingerprint: str,
    ) -> None:
        envelope = {"case_id": self.case.case_id, "attempt_id": self.attempt_id}
        experiment_case = ExperimentCase(
            case_id=self.case.case_id,
            experiment_id=self.manifest.experiment_id,
            scenario_id=self.manifest.scenario_id or "fixed-input-ablation",
            identity=self.manifest.identity,
            requested={
                "ablation_case": self.case.to_dict(),
                "fixed_input_fingerprint": fixed_input_fingerprint(self.manifest),
                "execution_fingerprint": execution_fingerprint,
            },
            execution_binding={"parallel": self.manifest.parallel.to_dict()},
            changed_paths=tuple(
                f"ablation.{self.case.selection.granularity}.{key}"
                for key in self.case.selection.enabled_groups()
            ),
            contract_fingerprint=fixed_input_fingerprint(self.manifest),
            scenario_fingerprint=ablation_case_fingerprint(self.case),
        )
        materialized_case = MaterializedCase(
            case=experiment_case,
            normalized={
                "case_env": selection_case_env(self.case.selection),
                "rollout_env": dict(rollout_env),
                "training_env": dict(training_env),
            },
            materialized={"units": dict(self.case.selection.units)},
            isolation_scope=IsolationScope.PROCESS,
            status=MaterializationStatus.APPLIED,
        )
        self.store.write_json(
            self.attempt_dir,
            "requested",
            {
                **envelope,
                "schema_version": "cross_config.requested.v1",
                "case": experiment_case.to_dict(),
            },
        )
        self.store.write_json(
            self.attempt_dir,
            "materialized",
            {
                **envelope,
                "schema_version": "cross_config.materialized_envelope.v1",
                "materialized_case": materialized_case.to_dict(),
            },
        )
        self.store.write_json(
            self.attempt_dir,
            "identity",
            {
                **envelope,
                "schema_version": "cross_config.identity_envelope.v1",
                "identity": self.manifest.identity.to_dict(),
            },
        )

    def write_results(
        self,
        *,
        rollout_artifact: ScoreArtifact,
        training_artifact: ScoreArtifact,
        alignment: AlignmentResult,
        environment: Mapping[str, Any],
        readback_evidence: Mapping[str, Any],
        runtime_granularity: str,
        fallback_detected: bool,
        unverified_strict: bool,
        execution_fingerprint: str,
        cost: Optional[Mapping[str, Any]] = None,
    ) -> None:
        actual_payload: dict[str, Any] = {
            "case_id": self.case.case_id,
            "attempt_id": self.attempt_id,
            "schema_version": "cross_config.actual.v1",
            "execution_fingerprint": execution_fingerprint,
            "environment": dict(environment),
            "environment_fingerprint": _canonical_json_sha256(environment),
            "runner_implementation_fingerprint": ABLATION_RUNNER_IMPLEMENTATION_FINGERPRINT,
            "operator_source": "case_scorer_pair",
            "runtime_granularity": runtime_granularity,
            "fallback_detected": fallback_detected,
            "unverified_strict": unverified_strict,
            "readback_evidence": dict(readback_evidence),
            "rollout": rollout_artifact.provenance.to_dict(),
            "training": training_artifact.provenance.to_dict(),
        }
        if cost is not None:
            actual_payload["cost"] = dict(cost)
        self.store.write_json(self.attempt_dir, "actual", actual_payload)
        self.store.write_tensor_bundle(
            self.attempt_dir,
            "score_rollout",
            {
                "selected_logprobs": rollout_artifact.selected_logprobs,
                "active_mask": rollout_artifact.active_mask,
            },
            metadata=_score_metadata(rollout_artifact),
        )
        self.store.write_tensor_bundle(
            self.attempt_dir,
            "score_training",
            {
                "selected_logprobs": training_artifact.selected_logprobs,
                "active_mask": training_artifact.active_mask,
            },
            metadata=_score_metadata(training_artifact),
        )
        self.store.write_json(self.attempt_dir, "comparison", alignment.to_dict())
        token_artifact = alignment.token_artifact
        if token_artifact is None:
            empty = torch.empty((0,), dtype=torch.float32)
            token_tensors: dict[str, torch.Tensor] = {
                "rollout_logprobs": empty,
                "training_logprobs": empty,
                "absolute_diff": empty,
                "active_mask": torch.empty((0,), dtype=torch.bool),
                "mismatch_mask": torch.empty((0,), dtype=torch.bool),
            }
        else:
            token_tensors = {
                "rollout_logprobs": token_artifact.rollout_logprobs,
                "training_logprobs": token_artifact.training_logprobs,
                "active_mask": token_artifact.active_mask,
                "absolute_diff": token_artifact.absolute_diff,
                "mismatch_mask": token_artifact.mismatch_mask,
            }
        self.store.write_tensor_bundle(
            self.attempt_dir,
            "token_diffs",
            token_tensors,
            metadata={
                "case_id": alignment.case_id,
                "attempt_id": alignment.attempt_id,
                "status": alignment.status.value,
                "fixed_threshold": alignment.fixed_threshold,
            },
        )

    def complete(self, summary: Mapping[str, Any]) -> Path:
        return self.store.complete_attempt(self.attempt_dir, summary=summary)


def _write_matrix_manifest(
    store: ArtifactStore,
    manifest: FixedInputManifest,
    cases: tuple[AblationCase, ...],
) -> MatrixManifest:
    granularities = tuple(dict.fromkeys(case.selection.granularity for case in cases))
    granularity = granularities[0] if len(granularities) == 1 else "mixed"
    include_g5 = any("G5" in case.selection.enabled_groups() for case in cases)
    matrix_manifest = MatrixManifest(
        experiment_id=manifest.experiment_id,
        fixed_input_fingerprint=fixed_input_fingerprint(manifest),
        granularity=granularity,
        include_g5=include_g5,
        case_ids=tuple(case.case_id for case in cases),
        matrix_fingerprint=ablation_matrix_fingerprint(cases),
    )
    target = store.experiment_dir(manifest.experiment_id) / MATRIX_MANIFEST_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp")
    tmp_path.write_text(
        json.dumps(matrix_manifest.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(target)
    return matrix_manifest


def load_matrix_manifest(store: ArtifactStore, experiment_id: str) -> MatrixManifest:
    """Load the persisted MatrixManifest for an experiment."""

    path = store.experiment_dir(experiment_id) / MATRIX_MANIFEST_FILENAME
    payload = read_json_object(path, error_cls=AblationRunnerError)
    if payload.get("schema_version") != MATRIX_MANIFEST_SCHEMA_VERSION:
        raise AblationRunnerError("unsupported matrix.json schema_version")
    try:
        return MatrixManifest(
            experiment_id=payload["experiment_id"],
            fixed_input_fingerprint=payload["fixed_input_fingerprint"],
            granularity=payload["granularity"],
            include_g5=payload["include_g5"],
            case_ids=tuple(payload["case_ids"]),
            matrix_fingerprint=payload["matrix_fingerprint"],
            schema_version=payload["schema_version"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AblationRunnerError(f"matrix.json is malformed: {exc}") from exc


def run_matrix(
    store: ArtifactStore,
    *,
    manifest: FixedInputManifest,
    batch: CanonicalScoringBatch,
    rollout_scorer: BaseCaseScorer,
    training_scorer: BaseCaseScorer,
    cases: Optional[Iterable[AblationCase]] = None,
    observe_when_native: bool = True,
) -> list[CaseRunResult]:
    """Run every case against the frozen input, resuming completed attempts."""

    resolved = tuple(build_default_matrix() if cases is None else cases)
    if not resolved:
        raise AblationRunnerError("matrix cases must not be empty")
    seen: set[str] = set()
    for case in resolved:
        if case.case_id in seen:
            raise AblationRunnerError(f"duplicate case_id {case.case_id!r} in the matrix")
        seen.add(case.case_id)

    _validate_case_inputs(store, manifest, batch)
    _write_matrix_manifest(store, manifest, resolved)

    return [
        run_ablation_case(
            store,
            case=case,
            manifest=manifest,
            batch=batch,
            rollout_scorer=rollout_scorer,
            training_scorer=training_scorer,
            observe_when_native=observe_when_native,
        )
        for case in resolved
    ]


def run_ablation_case(
    store: ArtifactStore,
    *,
    case: AblationCase,
    manifest: FixedInputManifest,
    batch: CanonicalScoringBatch,
    rollout_scorer: BaseCaseScorer,
    training_scorer: BaseCaseScorer,
    observe_when_native: bool = True,
) -> CaseRunResult:
    """Score one case on both sides and seal it as one append-only attempt."""

    _validate_case_inputs(store, manifest, batch)
    preflight_env_fp = _compute_preflight_environment_fingerprint(
        manifest,
        case,
        observe_when_native=observe_when_native,
    )
    execution_fingerprint = _compute_execution_fingerprint(
        manifest,
        case,
        rollout_scorer=rollout_scorer,
        training_scorer=training_scorer,
        preflight_env_fingerprint=preflight_env_fp,
    )
    expected_active_tokens = int(batch.active_mask.bool().sum().item())
    resumed = CaseAttempt.resume(
        store,
        manifest,
        case,
        expected_execution_fingerprint=execution_fingerprint,
        rollout_scorer=rollout_scorer,
        training_scorer=training_scorer,
        expected_active_tokens=expected_active_tokens,
    )
    if resumed is not None:
        return resumed

    attempt = CaseAttempt.allocate(store, manifest, case)
    rollout_env = build_side_environment(
        manifest,
        case.selection,
        side=ScoreSide.ROLLOUT,
        readback_dir=attempt.rollout_readback_dir,
        observe_when_native=observe_when_native,
    )
    training_env = build_side_environment(
        manifest,
        case.selection,
        side=ScoreSide.TRAINING,
        readback_dir=attempt.training_readback_dir,
        observe_when_native=observe_when_native,
    )
    attempt.write_inputs(
        rollout_env,
        training_env,
        execution_fingerprint=execution_fingerprint,
    )

    rollout_ctx = ScoringContext(
        manifest=manifest,
        case=case,
        attempt_dir=attempt.attempt_dir,
        readback_dir=attempt.rollout_readback_dir,
        runtime_env=rollout_env,
    )
    training_ctx = ScoringContext(
        manifest=manifest,
        case=case,
        attempt_dir=attempt.attempt_dir,
        readback_dir=attempt.training_readback_dir,
        runtime_env=training_env,
    )

    try:
        rollout_start = time.perf_counter()
        rollout_score = _invoke_scorer(rollout_scorer, batch, case.selection, context=rollout_ctx)
        rollout_end = time.perf_counter()
        training_start = time.perf_counter()
        training_score = _invoke_scorer(
            training_scorer, batch, case.selection, context=training_ctx
        )
        training_end = time.perf_counter()
    except ReferenceScorerError as exc:
        raise AblationRunnerError(f"case {case.case_id!r} cannot be scored: {exc}") from exc

    cost = {
        "schema_version": "ablation.cost.v1",
        "measurement": "runner_wall_clock",
        "rollout_ms": _elapsed_ms(rollout_start, rollout_end),
        "training_ms": _elapsed_ms(training_start, training_end),
    }

    rollout_artifact = _score_artifact(
        case.case_id, attempt.attempt_id, ScoreSide.ROLLOUT, batch, rollout_score, case.selection
    )
    training_artifact = _score_artifact(
        case.case_id, attempt.attempt_id, ScoreSide.TRAINING, batch, training_score, case.selection
    )
    alignment = compare_score_artifacts(rollout_artifact, training_artifact)

    expected_selection_dict = case.selection.to_dict()
    rollout_observed = _extract_observed_selection_dict(rollout_score)
    training_observed = _extract_observed_selection_dict(training_score)
    selection_match = (
        rollout_observed == expected_selection_dict and training_observed == expected_selection_dict
    )
    observed_units = (
        dict(rollout_observed["units"])
        if isinstance(rollout_observed, Mapping)
        and isinstance(rollout_observed.get("units"), Mapping)
        else {}
    )
    environment = {
        "requested_units": dict(case.selection.units),
        "granularity": case.selection.granularity,
        "case_env": selection_case_env(case.selection),
        "runtime_env": selection_runtime_env(
            case.selection, observe_when_native=observe_when_native
        ),
        "observed_units": observed_units,
        "observed_selection_rollout": rollout_observed,
        "observed_selection_training": training_observed,
        "rollout_env": rollout_env,
        "training_env": training_env,
        "selection_match": selection_match,
    }

    rollout_provenance = rollout_artifact.provenance.to_dict()
    training_provenance = training_artifact.provenance.to_dict()
    readback_evidence = {
        "rollout": rollout_provenance.get("evidence", {}).get("readback"),
        "training": training_provenance.get("evidence", {}).get("readback"),
    }
    runtime_granularity = _resolve_runtime_granularity(readback_evidence)
    fallback_detected = _resolve_fallback_detected(
        readback_evidence, rollout_artifact, training_artifact
    )
    unverified_strict = any(
        isinstance(entry, Mapping) and bool(entry.get("unverified_strict", False))
        for entry in readback_evidence.values()
    )

    attempt.write_results(
        rollout_artifact=rollout_artifact,
        training_artifact=training_artifact,
        alignment=alignment,
        environment=environment,
        readback_evidence=readback_evidence,
        runtime_granularity=runtime_granularity,
        fallback_detected=fallback_detected,
        unverified_strict=unverified_strict,
        execution_fingerprint=execution_fingerprint,
        cost=cost,
    )
    summary = CaseAttempt.build_summary(
        case=case,
        manifest=manifest,
        attempt_id=attempt.attempt_id,
        status=alignment.status.value,
        runtime_granularity=runtime_granularity,
        fallback_detected=fallback_detected,
        unverified_strict=unverified_strict,
        selection_match=selection_match,
        execution_fingerprint=execution_fingerprint,
        resumed=False,
    )
    attempt.complete(summary)
    return CaseRunResult(
        case=case,
        attempt_id=attempt.attempt_id,
        attempt_dir=attempt.attempt_dir,
        resumed=False,
        alignment=alignment,
        summary=summary,
    )


def _elapsed_ms(start: float, end: float) -> float:
    elapsed_ms = (end - start) * 1000.0
    if not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
        return 0.0
    return elapsed_ms


def _invoke_scorer(
    scorer: BaseCaseScorer,
    batch: CanonicalScoringBatch,
    selection: GroupSelection,
    *,
    context: ScoringContext,
) -> SideScore:
    with scorer.apply_runtime_env(context.runtime_env):
        return scorer.score(batch, selection, context=context)


def _resolve_runtime_granularity(readback_evidence: Mapping[str, Any]) -> str:
    values: list[str] = []
    for side_key in ("rollout", "training"):
        entry = readback_evidence.get(side_key)
        if isinstance(entry, Mapping):
            rg = entry.get("runtime_granularity")
            if isinstance(rg, str) and rg and rg != "none":
                values.append(rg)
    if not values:
        return "none"
    unique = tuple(dict.fromkeys(values))
    if len(unique) == 1:
        return unique[0]
    return "/".join(unique)


def _resolve_fallback_detected(
    readback_evidence: Mapping[str, Any],
    rollout: ScoreArtifact,
    training: ScoreArtifact,
) -> bool:
    for side_key in ("rollout", "training"):
        entry = readback_evidence.get(side_key)
        if isinstance(entry, Mapping) and bool(entry.get("fallback_detected", False)):
            return True
    return (
        rollout.provenance.status is MaterializationStatus.FALLBACK
        or training.provenance.status is MaterializationStatus.FALLBACK
    )


def _validate_case_inputs(
    store: ArtifactStore,
    manifest: FixedInputManifest,
    batch: CanonicalScoringBatch,
) -> None:
    if manifest.identity.to_json() != batch.identity.to_json():
        raise AblationRunnerError(
            "the batch identity does not match the manifest identity; refusing to score"
        )
    if batch.input_ids.shape[0] < 1:
        raise AblationRunnerError("the batch must contain at least one sequence")
    if (
        store.completed_attempt(
            manifest.experiment_id,
            FIXED_INPUT_CASE_ID,
            required=FIXED_INPUT_REQUIRED_ARTIFACTS,
        )
        is None
    ):
        raise AblationRunnerError(
            f"experiment {manifest.experiment_id!r} has no sealed fixed input; "
            "dump it before running the matrix"
        )
    try:
        sealed = load_fixed_input(store, manifest.experiment_id)
    except FixedInputError as exc:
        raise AblationRunnerError(f"sealed fixed input failed verification: {exc}") from exc

    if fixed_input_fingerprint(sealed.manifest) != fixed_input_fingerprint(manifest):
        raise AblationRunnerError(
            "manifest corresponds to a different fixed input than the sealed input; "
            "refusing to score"
        )

    sealed_tensors = sealed.batch.to_tensor_dict()
    caller_tensors = batch.to_tensor_dict()
    if set(sealed_tensors) != set(caller_tensors):
        raise AblationRunnerError(
            "batch tensor keys belong to a different fixed input than the sealed input"
        )
    for key in BATCH_TENSOR_KEYS:
        if key not in sealed_tensors:
            continue
        lhs = sealed_tensors[key]
        rhs = caller_tensors[key]
        if lhs.dtype != rhs.dtype or lhs.shape != rhs.shape or not torch.equal(lhs, rhs):
            raise AblationRunnerError(
                f"batch tensor {key!r} differs from the sealed fixed input; refusing to score"
            )


def _score_artifact(
    case_id: str,
    attempt_id: str,
    side: ScoreSide,
    batch: CanonicalScoringBatch,
    score: SideScore,
    selection: GroupSelection,
) -> ScoreArtifact:
    if score.scorer.side is not side:
        raise AblationRunnerError(
            f"the {side.value} slot received a scorer that reports side "
            f"{score.scorer.side.value}"
        )
    return ScoreArtifact(
        case_id=case_id,
        attempt_id=attempt_id,
        side=side,
        identity=batch.identity,
        scorer=score.scorer,
        selected_logprobs=score.selected_logprobs,
        active_mask=score.active_mask,
        provenance=_comparison_provenance(score.provenance, selection),
    )


def _comparison_provenance(
    provenance: RuntimeProvenance, selection: GroupSelection
) -> RuntimeProvenance:
    """Record the logp backends in the mapping form the comparison requires.

    Scorers report ``actual["logp"]`` as a backend name, and a backend that was not
    observed stays ``None`` so that the artifact never claims an unseen route.
    """

    requested = dict(provenance.requested)
    if not isinstance(requested.get("logp"), Mapping):
        requested["logp"] = {"backend": selection.unit_case("logp")}
    actual = dict(provenance.actual)
    if not isinstance(actual.get("logp"), Mapping):
        actual["logp"] = {"backend": actual.get("logp")}
    return replace(provenance, requested=requested, actual=actual)


def _score_metadata(artifact: ScoreArtifact) -> dict[str, Any]:
    payload = artifact.to_dict()
    payload.pop("selected_logprobs", None)
    payload.pop("active_mask", None)
    return {
        "case_id": artifact.case_id,
        "attempt_id": artifact.attempt_id,
        "side": artifact.side.value,
        "score_artifact": payload,
    }
