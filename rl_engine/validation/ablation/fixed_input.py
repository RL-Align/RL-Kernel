# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-input scoring identity for the AReaL ablation harness.

A fixed input freezes everything a train/rollout selected-token logp comparison
depends on: the checkpoint, the tokens, the masks, the positions, the
probability definition and the parallel layout. One frozen input can then be
scored under many operator-group configurations without rerunning generation
or training, and every later comparison can trace back to the exact same bytes.

The sealed layout reuses the cross-config ``ArtifactStore``: one experiment
directory, one ``input`` case, append-only attempts, an atomic ``COMPLETE``
marker with per-artifact sha256 hashes. Mutating any sealed byte makes the
load fail closed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from rl_engine.validation.ablation._common import (
    BATCH_TENSOR_KEYS,
    SUPPORTED_SCORE_DTYPES,
    canonical_model_sha256,
    complete_summary,
    freeze_json_value,
    read_json_object,
)
from rl_engine.validation.cross_config.artifacts import ArtifactError, ArtifactStore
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
    "SUPPORTED_PROBABILITY_DEFINITIONS",
    "VocabContract",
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

FIXED_INPUT_CASE_ID = "input"
FIXED_INPUT_MANIFEST_ARTIFACT = "manifest.json"
FIXED_INPUT_BATCH_ARTIFACT = "batch.pt"
FIXED_INPUT_REQUIRED_ARTIFACTS = frozenset(
    {FIXED_INPUT_MANIFEST_ARTIFACT, FIXED_INPUT_BATCH_ARTIFACT}
)

SUPPORTED_PROBABILITY_DEFINITIONS = ("log_softmax_selected_token",)
_REQUIRED_BATCH_TENSOR_KEYS = tuple(key for key in BATCH_TENSOR_KEYS if key != "position_ids")


class FixedInputError(ValueError):
    """A fixed input is missing, tampered with, or internally inconsistent."""


def _require_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise FixedInputError(f"{name} must be a positive integer")
    return value


def _validate_optional_positive_int(name: str, value: Optional[int]) -> None:
    if value is None:
        return
    _require_positive_int(name, value)


@dataclass(frozen=True)
class VocabContract:
    """Real and padded vocabulary sizes shared across training and rollout."""

    real_vocab_size: int
    padded_vocab_size: int

    def __post_init__(self) -> None:
        _require_positive_int("real_vocab_size", self.real_vocab_size)
        _require_positive_int("padded_vocab_size", self.padded_vocab_size)
        if self.padded_vocab_size < self.real_vocab_size:
            raise FixedInputError("padded_vocab_size must be >= real_vocab_size")

    @classmethod
    def resolve(
        cls,
        real_vocab_size: int,
        *,
        tp_size: int = 1,
        divisible_by: int = 128,
        require_strict_padding: bool = True,
    ) -> VocabContract:
        real = _require_positive_int("real_vocab_size", real_vocab_size)
        tp = _require_positive_int("tp_size", tp_size)
        div = _require_positive_int("divisible_by", divisible_by)
        step = math.lcm(tp * div, 2)
        if require_strict_padding:
            padded = (real // step + 1) * step
        else:
            padded = ((real + step - 1) // step) * step
        return cls(real_vocab_size=real, padded_vocab_size=padded)

    def is_strict_rollout_compatible(self, tp_size: int) -> bool:
        tp = _require_positive_int("tp_size", tp_size)
        return (
            self.padded_vocab_size > self.real_vocab_size
            and self.padded_vocab_size % 2 == 0
            and self.padded_vocab_size % max(1, tp) == 0
        )


@dataclass(frozen=True)
class FixedInputModel(SerializableModel):
    """Where the frozen weights come from."""

    model_id: str
    checkpoint_digest: str
    checkpoint_path: str = ""
    revision: str = ""
    real_vocab_size: Optional[int] = None
    padded_vocab_size: Optional[int] = None
    schema_version: str = FIXED_INPUT_MODEL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FIXED_INPUT_MODEL_SCHEMA_VERSION:
            raise FixedInputError("unsupported FixedInputModel schema_version")
        if not self.model_id:
            raise FixedInputError("model_id must not be empty")
        if not self.checkpoint_digest:
            raise FixedInputError("checkpoint_digest must not be empty")
        _validate_optional_positive_int("real_vocab_size", self.real_vocab_size)
        _validate_optional_positive_int("padded_vocab_size", self.padded_vocab_size)
        if (self.real_vocab_size is None) != (self.padded_vocab_size is None):
            raise FixedInputError(
                "real_vocab_size and padded_vocab_size must both be set or both be None"
            )
        if (
            self.real_vocab_size is not None
            and self.padded_vocab_size is not None
            and self.padded_vocab_size < self.real_vocab_size
        ):
            raise FixedInputError("padded_vocab_size must be >= real_vocab_size")

    @property
    def vocab_contract(self) -> Optional[VocabContract]:
        if self.real_vocab_size is None and self.padded_vocab_size is None:
            return None
        if self.real_vocab_size is None or self.padded_vocab_size is None:
            raise FixedInputError(
                "real_vocab_size and padded_vocab_size must both be set or both be None"
            )
        return VocabContract(
            real_vocab_size=self.real_vocab_size,
            padded_vocab_size=self.padded_vocab_size,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        # Omit unset optional fields so legacy manifests keep byte-identical fingerprints.
        if self.real_vocab_size is None and self.padded_vocab_size is None:
            payload.pop("real_vocab_size", None)
            payload.pop("padded_vocab_size", None)
        return payload


@dataclass(frozen=True)
class FixedInputProbability(SerializableModel):
    """The probability definition every scorer of this input must agree on."""

    definition: str = "log_softmax_selected_token"
    temperature: float = 1.0
    score_dtype: str = "float32"
    schema_version: str = FIXED_INPUT_PROBABILITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FIXED_INPUT_PROBABILITY_SCHEMA_VERSION:
            raise FixedInputError("unsupported FixedInputProbability schema_version")
        if self.definition not in SUPPORTED_PROBABILITY_DEFINITIONS:
            raise FixedInputError(
                "definition must be one of " + ", ".join(SUPPORTED_PROBABILITY_DEFINITIONS)
            )
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature <= 0.0
        ):
            raise FixedInputError("temperature must be finite and greater than zero")
        if self.score_dtype not in SUPPORTED_SCORE_DTYPES:
            raise FixedInputError("score_dtype must be one of " + ", ".join(SUPPORTED_SCORE_DTYPES))


@dataclass(frozen=True)
class FixedInputParallelLayout(SerializableModel):
    """The parallel layout both scorers must be configured for."""

    tp: int = 1
    cp: int = 1
    sequence_parallel: bool = False
    schema_version: str = FIXED_INPUT_PARALLEL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FIXED_INPUT_PARALLEL_SCHEMA_VERSION:
            raise FixedInputError("unsupported FixedInputParallelLayout schema_version")
        if isinstance(self.tp, bool) or not isinstance(self.tp, int) or self.tp < 1:
            raise FixedInputError("tp must be >= 1")
        if isinstance(self.cp, bool) or not isinstance(self.cp, int) or self.cp < 1:
            raise FixedInputError("cp must be >= 1")

    @property
    def tp_size(self) -> int:
        return self.tp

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
    extra: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = FIXED_INPUT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FIXED_INPUT_SCHEMA_VERSION:
            raise FixedInputError("unsupported FixedInputManifest schema_version")
        if not self.experiment_id:
            raise FixedInputError("experiment_id must not be empty")
        if self.experiment_id in {".", ".."}:
            raise FixedInputError("experiment_id must not be '.' or '..'")
        if "/" in self.experiment_id or "\\" in self.experiment_id:
            raise FixedInputError("experiment_id must not contain path separators")
        if Path(self.experiment_id).name != self.experiment_id:
            raise FixedInputError("experiment_id must be a single path component")
        if not isinstance(self.notes, Mapping):
            raise FixedInputError("notes must be a mapping")
        if not isinstance(self.extra, Mapping):
            raise FixedInputError("extra must be a mapping")
        object.__setattr__(self, "notes", freeze_json_value(dict(self.notes)))
        object.__setattr__(self, "extra", freeze_json_value(dict(self.extra)))

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        # Omit empty extra so legacy manifests keep byte-identical fingerprints.
        if not self.extra:
            payload.pop("extra", None)
        return payload


@dataclass(frozen=True)
class FixedInputRecord:
    """A loaded fixed input together with the attempt that sealed it."""

    manifest: FixedInputManifest
    batch: CanonicalScoringBatch
    attempt_dir: Path


def fixed_input_fingerprint(manifest: FixedInputManifest) -> str:
    """Content digest of the manifest, independent of the attempt layout."""

    return canonical_model_sha256(manifest)


def fixed_input_manifest_from_dict(payload: Mapping[str, Any]) -> FixedInputManifest:
    """Rebuild a manifest from its serialized form, rejecting unknown shapes."""

    if not isinstance(payload, Mapping):
        raise FixedInputError("fixed input manifest must be a JSON object")
    if payload.get("schema_version") != FIXED_INPUT_SCHEMA_VERSION:
        raise FixedInputError("fixed input manifest has an unsupported schema_version")
    try:
        identity = SemanticIdentitySpec(**dict(payload["identity"]))
        raw_model = payload["model"]
        if not isinstance(raw_model, Mapping):
            raise TypeError("model must be a mapping")
        model = FixedInputModel(**dict(raw_model))
        probability = FixedInputProbability(**dict(payload.get("probability") or {}))
        parallel = FixedInputParallelLayout(**dict(payload.get("parallel") or {}))
        raw_notes = payload.get("notes")
        if raw_notes is not None and not isinstance(raw_notes, Mapping):
            raise TypeError("notes must be a mapping")
        raw_extra = payload.get("extra")
        if raw_extra is not None and not isinstance(raw_extra, Mapping):
            raise TypeError("extra must be a mapping")
        manifest = FixedInputManifest(
            identity=identity,
            experiment_id=payload["experiment_id"],
            model=model,
            scenario_id=payload.get("scenario_id", ""),
            probability=probability,
            parallel=parallel,
            notes=dict(raw_notes or {}),
            extra=dict(raw_extra or {}),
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
    """Persist one immutable fixed input and seal it with a ``COMPLETE`` marker."""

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
    store.write_tensor_bundle(
        attempt_dir,
        "batch",
        batch.to_tensor_dict(),
        metadata={
            "case_id": input_case_id,
            "attempt_id": attempt_dir.name,
            "fixed_input_fingerprint": fingerprint,
        },
    )
    store.complete_attempt(
        attempt_dir,
        summary=complete_summary(
            input_case_id,
            attempt_dir.name,
            FIXED_INPUT_COMPLETE_STATUS,
            experiment_id=manifest.experiment_id,
            fixed_input_fingerprint=fingerprint,
        ),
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
    manifest_payload = read_json_object(manifest_path, error_cls=FixedInputError)
    manifest = fixed_input_manifest_from_dict(manifest_payload)

    marker = read_json_object(attempt_dir / "COMPLETE", error_cls=FixedInputError)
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
    missing = [key for key in _REQUIRED_BATCH_TENSOR_KEYS if key not in tensors]
    if missing:
        raise FixedInputError(f"fixed input batch is missing tensors: {sorted(missing)}")
    if metadata.get("case_id") != input_case_id:
        raise FixedInputError("fixed input batch case_id does not match the input case")
    try:
        return CanonicalScoringBatch.from_tensor_dict(manifest.identity, tensors)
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
