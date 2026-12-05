# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-input scoring identity for the AReaL ablation harness (roadmap #872, task 11).

A fixed input freezes everything a train/rollout selected-token logp comparison
depends on: the checkpoint, the tokens, the masks, the positions, the
probability definition and the parallel layout. One frozen input can then be
scored under many operator-group configurations without rerunning generation
or training, and every later comparison can trace back to the exact same bytes.

This module owns only the input. Scoring, the configuration matrix and the
reports live in the follow-up modules of the same package.

The sealed layout reuses the cross-config ``ArtifactStore``: one experiment
directory, one ``input`` case, append-only attempts, an atomic ``COMPLETE``
marker with per-artifact sha256 hashes. Mutating any sealed byte makes the
load fail closed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import torch

from rl_engine.validation.cross_config._json import strict_json_loads
from rl_engine.validation.cross_config.artifacts import ArtifactStore, ArtifactError
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    SemanticIdentitySpec,
    SerializableModel,
)

__all__ = [
    "FIXED_INPUT_BATCH_ARTIFACT",
    "FIXED_INPUT_CASE_ID",
    "FIXED_INPUT_MANIFEST_ARTIFACT",
    "FIXED_INPUT_REQUIRED_ARTIFACTS",
    "FIXED_INPUT_SCHEMA_VERSION",
    "FixedInputError",
    "FixedInputManifest",
    "FixedInputModel",
    "FixedInputParallelLayout",
    "FixedInputProbability",
    "FixedInputRecord",
    "dump_fixed_input",
    "fixed_input_fingerprint",
    "fixed_input_manifest_from_dict",
    "load_fixed_input",
]

FIXED_INPUT_SCHEMA_VERSION = "ablation.fixed_input.v1"
FIXED_INPUT_MODEL_SCHEMA_VERSION = "ablation.fixed_input_model.v1"
FIXED_INPUT_PROBABILITY_SCHEMA_VERSION = "ablation.fixed_input_probability.v1"
FIXED_INPUT_PARALLEL_SCHEMA_VERSION = "ablation.fixed_input_parallel.v1"
FIXED_INPUT_PLAN_SCHEMA_VERSION = "ablation.fixed_input_plan.v1"
FIXED_INPUT_COMPLETE_STATUS = "FIXED_INPUT"

#: One experiment holds one fixed input. The input is its own case so later
#: scoring attempts for configurations can grow beside it under ``cases/``.
FIXED_INPUT_CASE_ID = "input"
FIXED_INPUT_MANIFEST_ARTIFACT = "manifest.json"
FIXED_INPUT_BATCH_ARTIFACT = "batch.pt"
FIXED_INPUT_REQUIRED_ARTIFACTS = frozenset(
    {FIXED_INPUT_MANIFEST_ARTIFACT, FIXED_INPUT_BATCH_ARTIFACT}
)

_SUPPORTED_SCORE_DTYPES = ("float32", "float64", "float16", "bfloat16")
_BATCH_TENSOR_KEYS = ("input_ids", "selected_token_ids", "active_mask", "attention_mask")


class FixedInputError(RuntimeError):
    """A fixed input is missing, tampered with, or internally inconsistent."""


@dataclass(frozen=True)
class FixedInputModel(SerializableModel):
    """Where the frozen weights come from."""

    model_id: str
    checkpoint_digest: str
    checkpoint_path: str = ""
    revision: str = ""
    schema_version: str = FIXED_INPUT_MODEL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FIXED_INPUT_MODEL_SCHEMA_VERSION:
            raise ValueError("unsupported FixedInputModel schema_version")
        if not self.model_id:
            raise ValueError("model_id must not be empty")
        if not self.checkpoint_digest:
            raise ValueError("checkpoint_digest must not be empty")


@dataclass(frozen=True)
class FixedInputProbability(SerializableModel):
    """The probability definition every scorer of this input must agree on."""

    definition: str = "log_softmax_selected_token"
    temperature: float = 1.0
    score_dtype: str = "float32"
    schema_version: str = FIXED_INPUT_PROBABILITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FIXED_INPUT_PROBABILITY_SCHEMA_VERSION:
            raise ValueError("unsupported FixedInputProbability schema_version")
        if not self.definition:
            raise ValueError("definition must not be empty")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be finite and greater than zero")
        if self.score_dtype not in _SUPPORTED_SCORE_DTYPES:
            raise ValueError(
                "score_dtype must be one of " + ", ".join(_SUPPORTED_SCORE_DTYPES)
            )


@dataclass(frozen=True)
class FixedInputParallelLayout(SerializableModel):
    """The parallel layout both scorers must be configured for."""

    tp: int = 1
    cp: int = 1
    sequence_parallel: bool = False
    schema_version: str = FIXED_INPUT_PARALLEL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FIXED_INPUT_PARALLEL_SCHEMA_VERSION:
            raise ValueError("unsupported FixedInputParallelLayout schema_version")
        if self.tp < 1:
            raise ValueError("tp must be >= 1")
        if self.cp < 1:
            raise ValueError("cp must be >= 1")

    @property
    def world_size(self) -> int:
        return self.tp * self.cp


@dataclass(frozen=True)
class FixedInputManifest(SerializableModel):
    """One sealed scoring identity plus the envelope the ablation adds to it."""

    identity: SemanticIdentitySpec
    experiment_id: str
    model: FixedInputModel
    scenario_id: str = ""
    probability: FixedInputProbability = field(default_factory=FixedInputProbability)
    parallel: FixedInputParallelLayout = field(default_factory=FixedInputParallelLayout)
    notes: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = FIXED_INPUT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FIXED_INPUT_SCHEMA_VERSION:
            raise ValueError("unsupported FixedInputManifest schema_version")
        if not self.experiment_id:
            raise ValueError("experiment_id must not be empty")
        if Path(self.experiment_id).name != self.experiment_id:
            raise ValueError("experiment_id must be a single path component")
        object.__setattr__(self, "notes", _freeze_mapping(self.notes))


@dataclass(frozen=True)
class FixedInputRecord:
    """A loaded fixed input together with the attempt that sealed it."""

    manifest: FixedInputManifest
    batch: CanonicalScoringBatch
    attempt_dir: Path


def fixed_input_fingerprint(manifest: FixedInputManifest) -> str:
    """Content digest of the manifest, independent of the attempt layout.

    Two manifests with the same frozen input produce the same fingerprint even
    when dumped into different attempt directories.
    """

    payload = json.dumps(manifest.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fixed_input_manifest_from_dict(payload: Mapping[str, Any]) -> FixedInputManifest:
    """Rebuild a manifest from its serialized form, rejecting unknown shapes."""

    if not isinstance(payload, Mapping):
        raise FixedInputError("fixed input manifest must be a JSON object")
    if payload.get("schema_version") != FIXED_INPUT_SCHEMA_VERSION:
        raise FixedInputError("fixed input manifest has an unsupported schema_version")
    try:
        identity = SemanticIdentitySpec(**dict(payload["identity"]))
        model = FixedInputModel(**dict(payload["model"]))
        probability = FixedInputProbability(**dict(payload.get("probability") or {}))
        parallel = FixedInputParallelLayout(**dict(payload.get("parallel") or {}))
        manifest = FixedInputManifest(
            identity=identity,
            experiment_id=payload["experiment_id"],
            model=model,
            scenario_id=payload.get("scenario_id", ""),
            probability=probability,
            parallel=parallel,
            notes=dict(payload.get("notes") or {}),
            schema_version=payload.get("schema_version", ""),
        )
    except KeyError as exc:
        raise FixedInputError(f"fixed input manifest is missing key {exc.args[0]!r}") from exc
    except (TypeError, ValueError) as exc:
        raise FixedInputError(f"fixed input manifest is malformed: {exc}") from exc
    return manifest


def dump_fixed_input(
    store: ArtifactStore,
    manifest: FixedInputManifest,
    batch: CanonicalScoringBatch,
    *,
    input_case_id: str = FIXED_INPUT_CASE_ID,
) -> Path:
    """Persist one immutable fixed input and seal it with a ``COMPLETE`` marker.

    The experiment directory is initialized from the manifest itself, so a
    second dump under the same ``experiment_id`` is accepted only when the
    manifest is byte-identical (the store verifies the resume metadata).
    """

    if manifest.identity.to_json() != batch.identity.to_json():
        raise FixedInputError(
            "the batch identity does not match the manifest identity; refusing to seal"
        )

    fingerprint = fixed_input_fingerprint(manifest)
    store.initialize_experiment(
        manifest.experiment_id,
        experiment=manifest.to_dict(),
        plan=(
            {
                "schema_version": FIXED_INPUT_PLAN_SCHEMA_VERSION,
                "fixed_input_fingerprint": fingerprint,
                "input_case_id": input_case_id,
            },
        ),
    )
    attempt_dir = store.create_attempt(manifest.experiment_id, input_case_id)
    store.write_json(attempt_dir, "manifest", manifest.to_dict())

    tensors: dict[str, torch.Tensor] = {
        "input_ids": batch.input_ids,
        "selected_token_ids": batch.selected_token_ids,
        "active_mask": batch.active_mask,
        "attention_mask": batch.attention_mask,
    }
    if batch.position_ids is not None:
        tensors["position_ids"] = batch.position_ids
    store.write_tensor_bundle(
        attempt_dir,
        "batch",
        tensors,
        metadata={
            "case_id": input_case_id,
            "attempt_id": attempt_dir.name,
            "fixed_input_fingerprint": fingerprint,
        },
    )
    store.complete_attempt(
        attempt_dir,
        summary={
            "schema_version": "cross_config.complete.v1",
            "case_id": input_case_id,
            "attempt_id": attempt_dir.name,
            "status": FIXED_INPUT_COMPLETE_STATUS,
            "experiment_id": manifest.experiment_id,
            "fixed_input_fingerprint": fingerprint,
        },
        required=FIXED_INPUT_REQUIRED_ARTIFACTS,
    )
    return attempt_dir


def load_fixed_input(
    store: ArtifactStore,
    experiment_id: str,
    *,
    input_case_id: str = FIXED_INPUT_CASE_ID,
) -> FixedInputRecord:
    """Load the newest completed fixed input, failing closed on any mutation."""

    attempt_dir = store.completed_attempt(
        experiment_id,
        input_case_id,
        required=FIXED_INPUT_REQUIRED_ARTIFACTS,
    )
    if attempt_dir is None:
        raise _missing_input_error(store, experiment_id, input_case_id)

    manifest_path = attempt_dir / FIXED_INPUT_MANIFEST_ARTIFACT
    try:
        manifest_payload = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise FixedInputError(f"fixed input manifest is unreadable: {manifest_path}") from exc
    manifest = fixed_input_manifest_from_dict(manifest_payload)

    marker = _read_complete_marker(attempt_dir)
    fingerprint = fixed_input_fingerprint(manifest)
    if marker.get("fixed_input_fingerprint") != fingerprint:
        raise FixedInputError(
            "the sealed manifest does not match the COMPLETE marker fingerprint; "
            f"refusing to load {attempt_dir}"
        )

    batch = _load_batch(store, attempt_dir, manifest, input_case_id, fingerprint)
    return FixedInputRecord(manifest=manifest, batch=batch, attempt_dir=attempt_dir)


def _load_batch(
    store: ArtifactStore,
    attempt_dir: Path,
    manifest: FixedInputManifest,
    input_case_id: str,
    fingerprint: str,
) -> CanonicalScoringBatch:
    payload = store.load_tensor_bundle(attempt_dir / FIXED_INPUT_BATCH_ARTIFACT)
    tensors = payload["tensors"]
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise FixedInputError("fixed input batch metadata must be an object")
    if metadata.get("fixed_input_fingerprint") != fingerprint:
        raise FixedInputError(
            "the sealed batch does not match the manifest fingerprint; refusing to load"
        )
    missing = [key for key in _BATCH_TENSOR_KEYS if key not in tensors]
    if missing:
        raise FixedInputError(f"fixed input batch is missing tensors: {sorted(missing)}")
    if metadata.get("case_id") != input_case_id:
        raise FixedInputError("fixed input batch case_id does not match the input case")
    try:
        return CanonicalScoringBatch(
            identity=manifest.identity,
            input_ids=tensors["input_ids"],
            selected_token_ids=tensors["selected_token_ids"],
            active_mask=tensors["active_mask"],
            attention_mask=tensors["attention_mask"],
            position_ids=tensors.get("position_ids"),
        )
    except ValueError as exc:
        raise FixedInputError(
            "the sealed batch does not match the manifest identity; refusing to load"
        ) from exc


def _missing_input_error(
    store: ArtifactStore,
    experiment_id: str,
    input_case_id: str,
) -> FixedInputError:
    """Distinguish "never dumped" from "dumped but failed validation"."""

    case_dir = store.experiment_dir(experiment_id) / "cases" / input_case_id
    if not case_dir.is_dir():
        return FixedInputError(f"no fixed input recorded for experiment {experiment_id!r}")
    failures: list[str] = []
    for attempt_dir in sorted(path for path in case_dir.iterdir() if path.is_dir()):
        try:
            store.validate_completed_attempt(
                attempt_dir,
                required=FIXED_INPUT_REQUIRED_ARTIFACTS,
                expected_case_id=input_case_id,
            )
        except ArtifactError as exc:
            failures.append(f"{attempt_dir.name}: {exc}")
    detail = "; ".join(failures) if failures else "no completed attempt"
    return FixedInputError(
        f"fixed input for experiment {experiment_id!r} failed validation: {detail}"
    )


def _read_complete_marker(attempt_dir: Path) -> dict[str, Any]:
    try:
        marker = strict_json_loads((attempt_dir / "COMPLETE").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise FixedInputError(f"COMPLETE marker is unreadable: {attempt_dir}") from exc
    if not isinstance(marker, dict):
        raise FixedInputError(f"COMPLETE marker must contain a JSON object: {attempt_dir}")
    return marker


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({str(key): _freeze_value(item) for key, item in value.items()})


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value
