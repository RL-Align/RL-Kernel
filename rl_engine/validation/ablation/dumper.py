# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Materialize and seal fixed-input ablation artifacts from real checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Optional, Sequence

import torch

from rl_engine.validation.ablation._common import (
    SUPPORTED_SCORE_DTYPES,
    read_json_object,
)
from rl_engine.validation.ablation.fixed_input import (
    SUPPORTED_PROBABILITY_DEFINITIONS,
    FixedInputError,
    FixedInputManifest,
    FixedInputModel,
    FixedInputParallelLayout,
    FixedInputProbability,
    VocabContract,
    dump_fixed_input,
    fixed_input_fingerprint,
)
from rl_engine.validation.cross_config._json import strict_json_loads
from rl_engine.validation.cross_config.artifacts import ArtifactStore
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    SemanticIdentitySpec,
)

__all__ = [
    "CAUSAL_ALIGNMENT_CONVENTION",
    "CheckpointInputDumper",
    "DumpSpec",
    "FIXED_INPUT_SAMPLE_SCHEMA_VERSION",
    "FixedInputDumpResult",
    "FixedInputSample",
    "SUPPORTED_DIGEST_MODES",
    "load_samples_jsonl",
    "verify_checkpoint_weights",
]

FIXED_INPUT_SAMPLE_SCHEMA_VERSION = "ablation.fixed_input_sample.v1"
SUPPORTED_DIGEST_MODES = ("full_sha256", "fast_manifest")
CAUSAL_ALIGNMENT_CONVENTION = "causal_next_token_shift"

_CONFIG_FILENAMES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt")
_RESPONSE_KEYS = ("response", "answer", "completion")
_FAST_FULL_THRESHOLD_BYTES = 128 * 1024
_FAST_EDGE_BYTES = 64 * 1024
_STREAM_CHUNK_BYTES = 1024 * 1024


def _require_int(name: str, value: Any, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FixedInputError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise FixedInputError(f"{name} must be >= {minimum}, got {value}")
    return value


def _normalize_token_tuple(name: str, tokens: Any) -> tuple[int, ...]:
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise FixedInputError(f"{name} must be a sequence of non-negative integers")
    return tuple(_require_int(f"{name}[{idx}]", tok, minimum=0) for idx, tok in enumerate(tokens))


@dataclass(frozen=True)
class DumpSpec:
    """Immutable configuration controlling checkpoint sealing and batch construction."""

    max_seq_len: int = 2048
    digest_mode: str = "full_sha256"
    vocab_divisible_by: int = 128
    padded_vocab_size: Optional[int] = None
    require_strict_vocab_padding: bool = True
    pre_update_state: bool = True
    revision: Optional[str] = None
    allow_missing_weights: bool = False
    temperature: float = 1.0
    score_dtype: str = "float32"
    definition: str = "log_softmax_selected_token"
    pad_multiple: int = 1

    def __post_init__(self) -> None:
        _require_int("max_seq_len", self.max_seq_len, minimum=2)
        if self.digest_mode not in SUPPORTED_DIGEST_MODES:
            raise FixedInputError(
                f"unsupported digest_mode {self.digest_mode!r}; "
                f"expected one of {SUPPORTED_DIGEST_MODES}"
            )
        _require_int("vocab_divisible_by", self.vocab_divisible_by, minimum=1)
        if self.padded_vocab_size is not None:
            _require_int("padded_vocab_size", self.padded_vocab_size, minimum=1)
        if not isinstance(self.require_strict_vocab_padding, bool):
            raise FixedInputError("require_strict_vocab_padding must be a bool")
        if not isinstance(self.pre_update_state, bool):
            raise FixedInputError("pre_update_state must be a bool")
        if self.revision is not None and not isinstance(self.revision, str):
            raise FixedInputError("revision must be a string or None")
        if not isinstance(self.allow_missing_weights, bool):
            raise FixedInputError("allow_missing_weights must be a bool")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature <= 0.0
        ):
            raise FixedInputError("temperature must be finite and greater than zero")
        if self.score_dtype not in SUPPORTED_SCORE_DTYPES:
            raise FixedInputError(
                f"score_dtype must be one of {SUPPORTED_SCORE_DTYPES}, got {self.score_dtype!r}"
            )
        if self.definition not in SUPPORTED_PROBABILITY_DEFINITIONS:
            raise FixedInputError(
                f"definition must be one of {SUPPORTED_PROBABILITY_DEFINITIONS}, "
                f"got {self.definition!r}"
            )
        _require_int("pad_multiple", self.pad_multiple, minimum=1)


@dataclass(frozen=True)
class FixedInputSample:
    """One prompt/response pair in either raw text mode or explicit token-id mode."""

    sample_id: str
    prompt: str = ""
    response: str = ""
    prompt_token_ids: tuple[int, ...] = ()
    response_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise FixedInputError("sample_id must be a non-empty string")
        if not isinstance(self.prompt, str) or not isinstance(self.response, str):
            raise FixedInputError("prompt and response must be strings")

        prompt_ids = _normalize_token_tuple("prompt_token_ids", self.prompt_token_ids)
        response_ids = _normalize_token_tuple("response_token_ids", self.response_token_ids)
        object.__setattr__(self, "prompt_token_ids", prompt_ids)
        object.__setattr__(self, "response_token_ids", response_ids)

        has_text = bool(self.prompt) or bool(self.response)
        has_tokens = bool(prompt_ids) or bool(response_ids)
        if has_text and has_tokens:
            raise FixedInputError("FixedInputSample cannot mix text and token_ids")
        if has_text:
            if not (self.prompt and self.response):
                raise FixedInputError("text-mode sample requires non-empty prompt and response")
        elif has_tokens:
            if not (prompt_ids and response_ids):
                raise FixedInputError(
                    "token-mode sample requires non-empty prompt_token_ids and response_token_ids"
                )
        else:
            raise FixedInputError("FixedInputSample requires either text or token_ids")

    @property
    def is_token_mode(self) -> bool:
        return bool(self.prompt_token_ids)


@dataclass(frozen=True)
class FixedInputDumpResult:
    """Sealed fixed-input artifact bundle produced by CheckpointInputDumper."""

    manifest: FixedInputManifest
    batch: CanonicalScoringBatch
    attempt_dir: Path
    fixed_input_fingerprint: str

    @property
    def experiment_id(self) -> str:
        return self.manifest.experiment_id

    @property
    def attempt_id(self) -> str:
        return self.attempt_dir.name

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.manifest.experiment_id,
            "attempt_id": self.attempt_dir.name,
            "attempt_dir": str(self.attempt_dir),
            "fixed_input_fingerprint": self.fixed_input_fingerprint,
            "model_id": self.manifest.model.model_id,
            "checkpoint_digest": self.manifest.model.checkpoint_digest,
            "real_vocab_size": self.manifest.model.real_vocab_size,
            "padded_vocab_size": self.manifest.model.padded_vocab_size,
            "num_samples": int(self.batch.input_ids.shape[0]),
            "seq_len": int(self.batch.input_ids.shape[1]),
            "active_tokens": int(self.batch.active_mask.sum().item()),
        }


@dataclass(frozen=True)
class _EncodedSequence:
    seq_in: tuple[int, ...]
    seq_target: tuple[int, ...]
    seq_active: tuple[bool, ...]


def load_samples_jsonl(
    path: str | Path, *, limit: Optional[int] = None
) -> tuple[FixedInputSample, ...]:
    """Load fixed-input samples from a JSONL file."""

    if limit is not None:
        _require_int("limit", limit, minimum=1)

    source = Path(path)
    try:
        raw_text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise FixedInputError(f"failed to read samples file: {source}") from exc

    samples: list[FixedInputSample] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = strict_json_loads(stripped)
        except (json.JSONDecodeError, ValueError) as exc:
            raise FixedInputError(f"invalid JSON at {source}:{line_no}: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise FixedInputError(f"expected JSON object at {source}:{line_no}")

        raw_id = payload.get("sample_id")
        if raw_id is None:
            raw_id = payload.get("id")
        sample_id = f"sample-{len(samples):04d}" if raw_id is None else str(raw_id)

        raw_prompt = payload.get("prompt")
        prompt = "" if raw_prompt is None else raw_prompt
        if not isinstance(prompt, str):
            raise FixedInputError(f"prompt must be a string at {source}:{line_no}")

        response = _extract_response_text(payload, source, line_no)
        raw_prompt_ids = payload.get("prompt_token_ids")
        raw_response_ids = payload.get("response_token_ids")

        samples.append(
            FixedInputSample(
                sample_id=sample_id,
                prompt=prompt,
                response=response,
                prompt_token_ids=() if raw_prompt_ids is None else raw_prompt_ids,
                response_token_ids=() if raw_response_ids is None else raw_response_ids,
            )
        )
        if limit is not None and len(samples) >= limit:
            break

    if not samples:
        raise FixedInputError(f"no samples found in {source}")
    return tuple(samples)


def _extract_response_text(payload: Mapping[str, Any], source: Path, line_no: int) -> str:
    for key in _RESPONSE_KEYS:
        if key in payload and payload[key] is not None:
            value = payload[key]
            if not isinstance(value, str):
                raise FixedInputError(f"{key} must be a string at {source}:{line_no}")
            return value
    return ""


def _discover_checkpoint_files(ckpt: Path, *, allow_missing_weights: bool) -> list[Path]:
    if not ckpt.is_dir():
        raise FixedInputError(f"checkpoint directory does not exist: {ckpt}")
    if not (ckpt / "config.json").is_file():
        raise FixedInputError(f"checkpoint directory is missing config.json: {ckpt}")

    config_files = [ckpt / name for name in _CONFIG_FILENAMES if (ckpt / name).is_file()]
    weight_files = [
        path for path in ckpt.iterdir() if path.is_file() and path.suffix in _WEIGHT_SUFFIXES
    ]
    if not weight_files and not allow_missing_weights:
        raise FixedInputError(f"checkpoint directory contains no weight files: {ckpt}")

    return sorted(
        {*config_files, *weight_files},
        key=lambda path: path.relative_to(ckpt).as_posix(),
    )


def _is_unsafe_checkpoint_relpath(relpath: str) -> bool:
    """Reject absolute paths and ``..`` traversal before any symlink resolution.

    HF Hub checkpoints store weights as symlinks (``snapshots/<hash>/*.safetensors``
    pointing at ``../../blobs/<sha256>``) that legitimately resolve outside the
    snapshot directory, so traversal has to be enforced lexically on the recorded
    relpath instead of by checking containment of the fully resolved path.
    """

    normalized = PurePosixPath(relpath.replace("\\", "/"))
    return normalized.is_absolute() or ".." in normalized.parts


def _hash_checkpoint_file(
    overall_hasher: Any,
    path: Path,
    *,
    size: int,
    mode: str,
) -> Optional[str]:
    if mode == "fast_manifest":
        if size <= _FAST_FULL_THRESHOLD_BYTES:
            overall_hasher.update(path.read_bytes())
        else:
            with path.open("rb") as handle:
                overall_hasher.update(handle.read(_FAST_EDGE_BYTES))
                handle.seek(size - _FAST_EDGE_BYTES)
                overall_hasher.update(handle.read(_FAST_EDGE_BYTES))
        return None

    file_hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_STREAM_CHUNK_BYTES):
            overall_hasher.update(chunk)
            file_hasher.update(chunk)
    return file_hasher.hexdigest()


def _inspect_checkpoint_files(
    ckpt: Path,
    *,
    mode: str,
    allow_missing_weights: bool,
) -> tuple[str, dict[str, Any]]:
    if mode not in SUPPORTED_DIGEST_MODES:
        raise FixedInputError(
            f"unsupported digest mode {mode!r}; expected one of {SUPPORTED_DIGEST_MODES}"
        )
    resolved_ckpt = ckpt.resolve()
    targets = _discover_checkpoint_files(resolved_ckpt, allow_missing_weights=allow_missing_weights)

    overall_hasher = hashlib.sha256()
    files_meta: list[dict[str, Any]] = []
    for path in targets:
        rel_path = path.relative_to(resolved_ckpt).as_posix()
        size = path.stat().st_size
        overall_hasher.update(rel_path.encode("utf-8"))
        overall_hasher.update(b"\x00")
        overall_hasher.update(str(size).encode("ascii"))
        overall_hasher.update(b"\x00")
        file_sha256 = _hash_checkpoint_file(overall_hasher, path, size=size, mode=mode)
        files_meta.append(
            {
                "relpath": rel_path,
                "size": size,
                "sha256": file_sha256,
            }
        )

    digest = f"{mode}:sha256:{overall_hasher.hexdigest()}"
    verification = {
        "digest_mode": mode,
        "resolved_checkpoint_path": str(resolved_ckpt),
        "allow_missing_weights": allow_missing_weights,
        "files": files_meta,
    }
    return digest, verification


def verify_checkpoint_weights(manifest: FixedInputManifest) -> dict[str, Any]:
    """Verify checkpoint files on disk still match the sealed manifest before loading weights."""

    raw_checkpoint_path = manifest.model.checkpoint_path
    if not raw_checkpoint_path:
        raise FixedInputError("manifest.model.checkpoint_path is empty; cannot verify weights")
    ckpt = Path(raw_checkpoint_path).resolve()
    if not ckpt.is_dir():
        raise FixedInputError(f"checkpoint directory does not exist: {ckpt}")

    verification = manifest.extra.get("checkpoint_verification") if manifest.extra else None
    if verification is not None:
        if not isinstance(verification, Mapping):
            raise FixedInputError("manifest.extra['checkpoint_verification'] must be a mapping")
        recorded_path = verification.get("resolved_checkpoint_path")
        if recorded_path is not None and Path(str(recorded_path)).resolve() != ckpt:
            raise FixedInputError(
                f"resolved_checkpoint_path ({recorded_path}) disagrees with "
                f"checkpoint_path ({ckpt})"
            )
        mode = verification.get("digest_mode")
        if mode not in SUPPORTED_DIGEST_MODES:
            raise FixedInputError(f"unsupported checkpoint verification digest_mode {mode!r}")
        allow_missing_weights = bool(verification.get("allow_missing_weights", False))
        recorded_files = verification.get("files")
        if not isinstance(recorded_files, (list, tuple)):
            raise FixedInputError("checkpoint_verification.files must be a sequence")

        recorded_by_relpath: dict[str, Mapping[str, Any]] = {}
        for entry in recorded_files:
            if not isinstance(entry, Mapping):
                raise FixedInputError("checkpoint_verification.files entries must be mappings")
            relpath = entry.get("relpath")
            if not isinstance(relpath, str) or not relpath:
                raise FixedInputError("checkpoint_verification file entry is missing relpath")
            if _is_unsafe_checkpoint_relpath(relpath):
                raise FixedInputError(
                    f"checkpoint file relpath escapes the checkpoint directory: {relpath!r}"
                )
            candidate = ckpt / relpath
            if not candidate.is_file():
                raise FixedInputError(f"checkpoint file is missing: {candidate}")
            expected_size = entry.get("size")
            if isinstance(expected_size, bool) or not isinstance(expected_size, int):
                raise FixedInputError(f"invalid recorded size for {relpath!r}")
            actual_size = candidate.stat().st_size
            if actual_size != expected_size:
                raise FixedInputError(
                    f"checkpoint file {relpath!r} size changed ({actual_size} != {expected_size})"
                )
            if mode == "full_sha256":
                expected_sha = entry.get("sha256")
                if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                    raise FixedInputError(
                        f"checkpoint file {relpath!r} is missing a full sha256 digest"
                    )
            recorded_by_relpath[relpath] = entry

        recomputed_digest, current_verification = _inspect_checkpoint_files(
            ckpt,
            mode=mode,
            allow_missing_weights=allow_missing_weights,
        )
        current_by_relpath = {item["relpath"]: item for item in current_verification["files"]}
        if set(current_by_relpath) != set(recorded_by_relpath):
            raise FixedInputError(
                "checkpoint file set drifted from sealed manifest: "
                f"expected {sorted(recorded_by_relpath)}, found {sorted(current_by_relpath)}"
            )
        if mode == "full_sha256":
            for relpath, recorded in recorded_by_relpath.items():
                actual_sha = current_by_relpath[relpath]["sha256"]
                if actual_sha != recorded["sha256"]:
                    raise FixedInputError(
                        f"checkpoint file {relpath!r} sha256 mismatch "
                        f"({actual_sha} != {recorded['sha256']})"
                    )
        if recomputed_digest != manifest.model.checkpoint_digest:
            raise FixedInputError(
                "recomputed checkpoint digest does not match manifest.model.checkpoint_digest"
            )
        return {
            "verified": True,
            "checkpoint_path": str(ckpt),
            "digest_mode": mode,
            "checkpoint_digest": manifest.model.checkpoint_digest,
            "files": current_verification["files"],
        }

    prefix = manifest.model.checkpoint_digest.split(":", 1)[0]
    if prefix not in SUPPORTED_DIGEST_MODES:
        raise FixedInputError(
            "manifest lacks checkpoint_verification metadata and unrecognized digest prefix"
        )
    recomputed_digest, current_verification = _inspect_checkpoint_files(
        ckpt,
        mode=prefix,
        allow_missing_weights=False,
    )
    if recomputed_digest != manifest.model.checkpoint_digest:
        raise FixedInputError(
            "recomputed checkpoint digest does not match manifest.model.checkpoint_digest"
        )
    return {
        "verified": True,
        "checkpoint_path": str(ckpt),
        "digest_mode": prefix,
        "checkpoint_digest": manifest.model.checkpoint_digest,
        "files": current_verification["files"],
    }


class CheckpointInputDumper:
    """Build and seal a CanonicalScoringBatch + FixedInputManifest from a checkpoint."""

    def __init__(self, spec: Optional[DumpSpec] = None) -> None:
        if spec is not None and not isinstance(spec, DumpSpec):
            raise FixedInputError(f"spec must be DumpSpec or None, got {type(spec).__name__}")
        self.spec = spec if spec is not None else DumpSpec()

    @staticmethod
    def compute_checkpoint_digest(
        checkpoint_dir: str | Path,
        *,
        mode: str = "full_sha256",
        allow_missing_weights: bool = False,
    ) -> str:
        digest, _ = _inspect_checkpoint_files(
            Path(checkpoint_dir).resolve(),
            mode=mode,
            allow_missing_weights=allow_missing_weights,
        )
        return digest

    @staticmethod
    def read_vocab_contract(
        checkpoint_dir: str | Path,
        *,
        tp_size: int = 1,
        divisible_by: int = 128,
        padded_vocab_size: Optional[int] = None,
        require_strict_padding: bool = True,
    ) -> VocabContract:
        ckpt = Path(checkpoint_dir).resolve()
        config = read_json_object(ckpt / "config.json", error_cls=FixedInputError)
        real_vocab_size = _require_int("vocab_size", config.get("vocab_size"), minimum=1)
        if padded_vocab_size is None:
            return VocabContract.resolve(
                real_vocab_size,
                tp_size=tp_size,
                divisible_by=divisible_by,
                require_strict_padding=require_strict_padding,
            )
        contract = VocabContract(
            real_vocab_size=real_vocab_size,
            padded_vocab_size=_require_int("padded_vocab_size", padded_vocab_size, minimum=1),
        )
        tp = _require_int("tp_size", tp_size, minimum=1)
        if contract.padded_vocab_size % tp != 0:
            raise FixedInputError(
                f"padded_vocab_size ({contract.padded_vocab_size}) "
                f"must be divisible by tp_size ({tp})"
            )
        if require_strict_padding and not contract.is_strict_rollout_compatible(tp):
            raise FixedInputError(
                f"padded_vocab_size ({contract.padded_vocab_size}) is not strict rollout "
                "compatible "
                f"for real_vocab_size={real_vocab_size}, tp_size={tp}"
            )
        return contract

    verify_checkpoint_weights = staticmethod(verify_checkpoint_weights)

    def build(
        self,
        *,
        experiment_id: str,
        checkpoint_dir: str | Path,
        samples: Sequence[FixedInputSample],
        model_name: Optional[str] = None,
        scenario_id: str = "",
        tokenizer: Optional[Any] = None,
        tokenizer_id: Optional[str] = None,
        parallel: Optional[FixedInputParallelLayout] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> tuple[FixedInputManifest, CanonicalScoringBatch]:
        if not samples:
            raise FixedInputError("samples must not be empty")

        ckpt = Path(checkpoint_dir).resolve()
        resolved_parallel = parallel if parallel is not None else FixedInputParallelLayout()
        resolved_probability = FixedInputProbability(
            definition=self.spec.definition,
            temperature=self.spec.temperature,
            score_dtype=self.spec.score_dtype,
        )
        resolved_model_id = model_name or ckpt.name or "checkpoint"
        resolved_revision = self.spec.revision or ""

        digest, checkpoint_verification = _inspect_checkpoint_files(
            ckpt,
            mode=self.spec.digest_mode,
            allow_missing_weights=self.spec.allow_missing_weights,
        )
        vocab_contract = self.read_vocab_contract(
            ckpt,
            tp_size=resolved_parallel.tp_size,
            divisible_by=self.spec.vocab_divisible_by,
            padded_vocab_size=self.spec.padded_vocab_size,
            require_strict_padding=self.spec.require_strict_vocab_padding,
        )

        needs_tokenizer = any(not sample.is_token_mode for sample in samples)
        active_tokenizer = tokenizer
        if active_tokenizer is None and needs_tokenizer:
            active_tokenizer = _load_local_tokenizer(ckpt)

        encoded = [
            _encode_sample(
                sample,
                tokenizer=active_tokenizer,
                max_seq_len=self.spec.max_seq_len,
                real_vocab_size=vocab_contract.real_vocab_size,
            )
            for sample in samples
        ]

        pad_token_id = _resolve_pad_token_id(active_tokenizer, vocab_contract.real_vocab_size)
        padded = _pad_encoded_batch(
            encoded,
            pad_token_id=pad_token_id,
            pad_multiple=self.spec.pad_multiple,
        )

        resolved_tokenizer_id = tokenizer_id or ""
        if not resolved_tokenizer_id and active_tokenizer is not None:
            resolved_tokenizer_id = str(getattr(active_tokenizer, "name_or_path", "") or ckpt)
        tokenizer_policy = CAUSAL_ALIGNMENT_CONVENTION if needs_tokenizer else "explicit_token_ids"

        merged_extra: dict[str, Any] = dict(extra or {})
        if "checkpoint_verification" in merged_extra:
            raise FixedInputError("extra must not override reserved key 'checkpoint_verification'")
        merged_extra["checkpoint_verification"] = checkpoint_verification

        identity = SemanticIdentitySpec(
            checkpoint_id=resolved_model_id,
            model_version=resolved_revision or digest,
            tokenizer_policy=tokenizer_policy,
            tokenizer_id=resolved_tokenizer_id,
            token_ids=padded["input_ids"],
            selected_token_ids=padded["selected_token_ids"],
            active_mask=padded["active_mask"],
            attention_mask=padded["attention_mask"],
            position_ids=padded["position_ids"],
            pre_update_state="frozen-checkpoint" if self.spec.pre_update_state else "post-update",
            cache_metadata={
                "pad_token_id": pad_token_id,
                "max_seq_len": self.spec.max_seq_len,
                "pad_multiple": self.spec.pad_multiple,
            },
        )
        model = FixedInputModel(
            model_id=resolved_model_id,
            checkpoint_digest=digest,
            checkpoint_path=str(ckpt),
            revision=resolved_revision,
            real_vocab_size=vocab_contract.real_vocab_size,
            padded_vocab_size=vocab_contract.padded_vocab_size,
        )
        manifest = FixedInputManifest(
            identity=identity,
            experiment_id=experiment_id,
            model=model,
            scenario_id=scenario_id,
            probability=resolved_probability,
            parallel=resolved_parallel,
            notes={
                "alignment_convention": CAUSAL_ALIGNMENT_CONVENTION,
                "checkpoint_digest_mode": self.spec.digest_mode,
                "sample_ids": [sample.sample_id for sample in samples],
                "sample_schema_version": FIXED_INPUT_SAMPLE_SCHEMA_VERSION,
            },
            extra=merged_extra,
        )
        batch = CanonicalScoringBatch(
            identity=identity,
            input_ids=torch.tensor(padded["input_ids"], dtype=torch.long),
            selected_token_ids=torch.tensor(padded["selected_token_ids"], dtype=torch.long),
            active_mask=torch.tensor(padded["active_mask"], dtype=torch.bool),
            attention_mask=torch.tensor(padded["attention_mask"], dtype=torch.bool),
            position_ids=torch.tensor(padded["position_ids"], dtype=torch.long),
        )
        return manifest, batch

    def dump(
        self,
        *,
        root: str | Path,
        experiment_id: str,
        checkpoint_dir: str | Path,
        samples: Sequence[FixedInputSample],
        model_name: Optional[str] = None,
        scenario_id: str = "",
        tokenizer: Optional[Any] = None,
        tokenizer_id: Optional[str] = None,
        parallel: Optional[FixedInputParallelLayout] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> FixedInputDumpResult:
        manifest, batch = self.build(
            experiment_id=experiment_id,
            checkpoint_dir=checkpoint_dir,
            samples=samples,
            model_name=model_name,
            scenario_id=scenario_id,
            tokenizer=tokenizer,
            tokenizer_id=tokenizer_id,
            parallel=parallel,
            extra=extra,
        )
        store = ArtifactStore(root)
        attempt_dir = dump_fixed_input(store, manifest, batch)
        return FixedInputDumpResult(
            manifest=manifest,
            batch=batch,
            attempt_dir=attempt_dir,
            fixed_input_fingerprint=fixed_input_fingerprint(manifest),
        )


def _load_local_tokenizer(checkpoint_dir: Path) -> Any:
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(checkpoint_dir), local_files_only=True)
    except Exception as exc:
        raise FixedInputError(
            f"failed to load local tokenizer from {checkpoint_dir}: {exc}"
        ) from exc


def _encode_sample(
    sample: FixedInputSample,
    *,
    tokenizer: Optional[Any],
    max_seq_len: int,
    real_vocab_size: int,
) -> _EncodedSequence:
    if sample.is_token_mode:
        prompt_ids = sample.prompt_token_ids
        response_ids = sample.response_token_ids
    else:
        assert tokenizer is not None
        prompt_ids = _tokenize_text(
            tokenizer, sample.prompt, label="prompt", sample_id=sample.sample_id
        )
        response_ids = _tokenize_text(
            tokenizer, sample.response, label="response", sample_id=sample.sample_id
        )

    if len(prompt_ids) + len(response_ids) > max_seq_len:
        keep_response = max_seq_len - len(prompt_ids)
        if keep_response < 1:
            raise FixedInputError(
                f"sample {sample.sample_id!r} prompt length ({len(prompt_ids)}) "
                f"leaves no room for >= 1 response token within max_seq_len={max_seq_len}"
            )
        response_ids = response_ids[:keep_response]

    full_ids = prompt_ids + response_ids
    for tok in full_ids:
        if tok < 0 or tok >= real_vocab_size:
            raise FixedInputError(
                f"sample {sample.sample_id!r} token id {tok} out of range [0, {real_vocab_size})"
            )

    # Next-token shift: i predicts full_ids[i + 1]; response targets start at len(prompt_ids) - 1.
    seq_in = full_ids[:-1]
    seq_target = full_ids[1:]
    prompt_boundary = len(prompt_ids) - 1
    seq_active = tuple(idx >= prompt_boundary for idx in range(len(seq_in)))
    return _EncodedSequence(seq_in=seq_in, seq_target=seq_target, seq_active=seq_active)


def _tokenize_text(
    tokenizer: Any,
    text: str,
    *,
    label: str,
    sample_id: str,
) -> tuple[int, ...]:
    raw_ids = tokenizer.encode(text, add_special_tokens=False)
    token_ids = tuple(_require_int(f"{sample_id}.{label}", tok, minimum=0) for tok in raw_ids)
    if not token_ids:
        raise FixedInputError(f"sample {sample_id!r} {label} tokenized to empty sequence")
    return token_ids


def _resolve_pad_token_id(tokenizer: Optional[Any], real_vocab_size: int) -> int:
    if tokenizer is None:
        return 0
    candidate = getattr(tokenizer, "pad_token_id", None)
    if candidate is None:
        candidate = getattr(tokenizer, "eos_token_id", None)
    if candidate is None:
        return 0
    pad_id = _require_int("pad_token_id", int(candidate), minimum=0)
    if pad_id >= real_vocab_size:
        raise FixedInputError(
            f"pad_token_id ({pad_id}) must be < real_vocab_size ({real_vocab_size})"
        )
    return pad_id


def _pad_encoded_batch(
    encoded: Sequence[_EncodedSequence],
    *,
    pad_token_id: int,
    pad_multiple: int = 1,
) -> dict[str, tuple[tuple[Any, ...], ...]]:
    raw_max_len = max(len(item.seq_in) for item in encoded)
    max_len = ((raw_max_len + pad_multiple - 1) // pad_multiple) * pad_multiple
    input_rows: list[tuple[int, ...]] = []
    target_rows: list[tuple[int, ...]] = []
    active_rows: list[tuple[bool, ...]] = []
    attn_rows: list[tuple[bool, ...]] = []
    pos_rows: list[tuple[int, ...]] = []

    for item in encoded:
        valid_len = len(item.seq_in)
        pad_len = max_len - valid_len
        input_rows.append(item.seq_in + (pad_token_id,) * pad_len)
        target_rows.append(item.seq_target + (0,) * pad_len)
        active_rows.append(item.seq_active + (False,) * pad_len)
        attn_rows.append((True,) * valid_len + (False,) * pad_len)
        pos_rows.append(tuple(range(valid_len)) + (0,) * pad_len)

    return {
        "input_ids": tuple(input_rows),
        "selected_token_ids": tuple(target_rows),
        "active_mask": tuple(active_rows),
        "attention_mask": tuple(attn_rows),
        "position_ids": tuple(pos_rows),
    }
