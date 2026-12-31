# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Versioned evidence schema for SANA-Video 2.5."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

import torch

from rl_engine.validation.cross_config._json import strict_json_loads

SCHEMA_VERSION = "sana_video25.evidence.v1"
# How a row 07 threshold judges a comparison; see ThresholdRef.
THRESHOLD_KINDS = ("measured", "ws1_tier")
STREAMS = ("video", "audio")
SPLITS = ("synthetic", "calibration", "validation", "heldout")
EVIDENCE_SCOPES = ("trajectory", "operator")
DEVICE_KINDS = ("cpu", "cuda", "rocm")
SUPPORTED_MERGE_MODES = ("none", "unmerged", "merged")
TEXT_MASK_INPUT = "text_mask"
TEXT_FEATURES_INPUT = "text_features"
INITIAL_LATENT_INPUTS = {stream: f"{stream}_latent_init" for stream in STREAMS}
TRAJECTORY_INPUTS = (*INITIAL_LATENT_INPUTS.values(), TEXT_FEATURES_INPUT, TEXT_MASK_INPUT)
# Ledger fields a trajectory_replay comparison may name, as ``<field>.<stream>``.
REPLAY_TENSOR_FIELDS = ("cond_velocity", "null_velocity", "guided_velocity", "latent_after")

DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.float64: "float64",
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.complex128: "complex128",
    torch.complex64: "complex64",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.bool: "bool",
}
DTYPES_BY_NAME: dict[str, torch.dtype] = {name: dtype for dtype, name in DTYPE_NAMES.items()}
ITEMSIZE: dict[str, int] = {
    name: torch.empty((), dtype=dtype).element_size() for name, dtype in DTYPES_BY_NAME.items()
}
FLOATING_DTYPES = frozenset(
    {"float64", "float32", "float16", "bfloat16", "complex128", "complex64"}
)

REQUIRED_PROFILE_FIELDS: dict[str, tuple[str, ...]] = {
    "": ("profile_id", "profile_digest", "device", "software"),
    "device": ("kind", "name", "count"),
    "software": ("torch", "rl_kernel_revision"),
}
REQUIRED_CUDA_DEVICE_FIELDS = ("capability", "sm_count", "driver", "total_memory_mib")
REQUIRED_CUDA_SOFTWARE_FIELDS = ("cuda_runtime",)
# ``runtime`` holds per-run records (traces, device UUIDs), so runs with the same device
# model, software and settings share a profile digest.
PROFILE_DIGEST_EXCLUDED_KEYS = ("profile_digest", "runtime")

WS1_ROLES = (
    "bf16_candidate",
    "fp32_reference",
    "canonical_config",
    "transformed_config",
    "training_style_teacher_forcing",
    "inference_style_rollout_decode",
)
RFC_ROLES = (
    "official_reference",
    "official_reference_repeat",
    "native_candidate",
    "native_free_run",
    "native_free_run_repeat",
    "native_replay",
    "training_style_raw_call",
    "rollout_style_raw_call",
)
ALL_ROLES = WS1_ROLES + RFC_ROLES
REPORT_KIND_ROLES: dict[str, tuple[tuple[str, str], ...]] = {
    "forward_accuracy": (("bf16_candidate", "fp32_reference"),),
    "gradient_accuracy": (("bf16_candidate", "fp32_reference"),),
    "forward_invariance": (
        ("transformed_config", "canonical_config"),
        ("native_free_run_repeat", "native_free_run"),
    ),
    "gradient_invariance": (
        ("transformed_config", "canonical_config"),
        ("native_free_run_repeat", "native_free_run"),
    ),
    "official_drift": (("native_candidate", "official_reference"),),
    "reference_repeatability": (("official_reference_repeat", "official_reference"),),
    "train_rollout_forward_consistency": (("training_style_raw_call", "rollout_style_raw_call"),),
    "trajectory_replay": (
        ("native_replay", "native_free_run"),
        ("native_free_run_repeat", "native_free_run"),
    ),
}
BITWISE_REPORT_KINDS = frozenset(
    {
        "forward_invariance",
        "gradient_invariance",
        "train_rollout_forward_consistency",
        "trajectory_replay",
    }
)
VERDICTS = ("pass", "fail")
REL_L2_EPS = 1e-12
REL_L2_EPS_VERSION = "rel_l2_eps.v1"

_DIGEST_DOMAIN = b"rlk.tensor.v1\x00"
_ZERO_DIGEST = "0" * 64
_HEX_DIGITS = frozenset("0123456789abcdef")
_MAX_LISTED = 6
_SAMPLER_SETTINGS = ("video_cfg_rescale", "eta")


class EvidenceError(ValueError):
    """Raised when a SANA-Video 2.5 evidence document is malformed or corrupted."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in _HEX_DIGITS for c in value)


def _require_sha256(value: Any, name: str) -> str:
    _require(_is_sha256(value), f"{name} must be a 64-character lowercase hex sha256")
    return value


def _require_nonempty_str(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{name} must be a non-empty string")
    return value


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
        f"{name} must be an integer >= {minimum}",
    )
    return value


def _require_bool(value: Any, name: str) -> bool:
    _require(isinstance(value, bool), f"{name} must be a boolean")
    return value


def _require_finite_float(value: Any, name: str, *, positive: bool = False) -> float:
    message = f"{name} must be a finite{' positive' if positive else ''} number"
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), message)
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise EvidenceError(message) from exc
    _require(math.isfinite(normalized) and (not positive or normalized > 0.0), message)
    return normalized


def _optional_float(value: Any, name: str) -> float | None:
    return None if value is None else _require_finite_float(value, name)


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(v) for v in value]
    return value


def _validate_json_mapping(value: Any, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a mapping")

    def _walk(node: Any) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                _require(isinstance(k, str), f"{name} keys must be strings")
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(value)
    try:
        json.dumps(_plain_json(value), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EvidenceError(f"{name} must be strictly JSON-serializable: {exc}") from exc
    return value


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_json(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(v) for v in value)
    return value


def _freeze_mapping(value: Any, name: str) -> Mapping[str, Any]:
    _validate_json_mapping(value, name)
    return _freeze_json(value)


def _freeze_records(value: Any, record_type: type, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a mapping")
    for key, record in value.items():
        _require(isinstance(key, str) and bool(key), f"{name} keys must be non-empty strings")
        _require(
            isinstance(record, record_type),
            f"{name}[{key!r}] must be a {record_type.__name__}",
        )
    return MappingProxyType(dict(value))


def _check_fields(data: Any, *, fields: tuple[str, ...], context: str) -> None:
    _require(isinstance(data, Mapping), f"{context} must be a mapping")
    missing = sorted(set(fields) - set(data))
    if missing:
        raise EvidenceError(f"{context} missing required field(s): {', '.join(missing)}")
    extra = sorted(set(data) - set(fields), key=str)
    if extra:
        raise EvidenceError(f"{context} has unknown field(s): {', '.join(map(str, extra))}")


def _check_document(data: Any, *, kind: str, fields: tuple[str, ...], context: str) -> None:
    _require(isinstance(data, Mapping), f"{context} must be a mapping")
    version = data.get("schema_version")
    _require(
        version == SCHEMA_VERSION,
        f"{context}.schema_version: unsupported schema version {version!r}, "
        f"expected {SCHEMA_VERSION!r}",
    )
    _require(data.get("kind") == kind, f"{context}.kind must be {kind!r}")
    _check_fields(data, fields=fields, context=context)


def _build(cls: type, context: str, **kwargs: Any) -> Any:
    try:
        return cls(**kwargs)
    except EvidenceError as exc:
        raise EvidenceError(f"{context}: {exc}") from exc


def _require_list(value: Any, name: str) -> list:
    _require(isinstance(value, list), f"{name} must be a list")
    return value


def _canonical_json(payload: Any) -> str:
    return json.dumps(_plain_json(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _listed(values: Sequence[Any], total: int) -> str:
    return f"{list(values)}{'...' if total > len(values) else ''}"


def dtype_name(dtype: torch.dtype) -> str:
    _require(dtype in DTYPE_NAMES, f"dtype {dtype} is not admitted by the evidence policy")
    return DTYPE_NAMES[dtype]


def canonical_bytes(tensor: torch.Tensor) -> bytes:
    """Contiguous little-endian element bytes of ``tensor`` (complex as real/imag pairs)."""
    _require(isinstance(tensor, torch.Tensor), "canonical_bytes expects a torch.Tensor")
    _require(sys.byteorder == "little", "canonical tensor bytes need a little-endian host")
    dtype_name(tensor.dtype)
    # A copy can change the bytes of a bool, so view them first. ``view`` to a smaller dtype needs a
    # last stride of 1.
    return tensor.detach().unsqueeze(-1).view(torch.uint8).cpu().numpy().tobytes()


def _digest_hasher(*, dtype: str, shape: Sequence[int]) -> Any:
    shape_text = ",".join(str(int(d)) for d in shape)
    hasher = hashlib.sha256(_DIGEST_DOMAIN)
    hasher.update(f"{dtype}\x00{shape_text}\x00".encode("ascii"))
    return hasher


def digest_bytes(payload: bytes, *, dtype: str, shape: Sequence[int]) -> str:
    """SHA256 over a dtype/shape header and the canonical bytes of one tensor."""
    hasher = _digest_hasher(dtype=dtype, shape=shape)
    hasher.update(payload)
    return hasher.hexdigest()


def tensor_digest(tensor: torch.Tensor) -> str:
    """Digest of ``tensor`` binding its dtype, shape and canonical bytes."""
    return digest_bytes(
        canonical_bytes(tensor), dtype=dtype_name(tensor.dtype), shape=tuple(tensor.shape)
    )


def _nonfinite_counts(tensor: torch.Tensor) -> tuple[int, int, int]:
    if DTYPE_NAMES.get(tensor.dtype) not in FLOATING_DTYPES:
        return 0, 0, 0
    values = (torch.view_as_real(tensor) if tensor.is_complex() else tensor).detach()
    return (
        int(torch.isnan(values).sum().item()),
        int(torch.isposinf(values).sum().item()),
        int(torch.isneginf(values).sum().item()),
    )


@dataclass(frozen=True)
class TensorRecord:
    """Identity of one captured tensor: dtype, shape, canonical-byte digest and finiteness."""

    dtype: str
    shape: tuple[int, ...]
    sha256: str
    nan_count: int = 0
    posinf_count: int = 0
    neginf_count: int = 0
    uri: str | None = None
    # Optional positive assertion for cosine. Older records make no such claim.
    all_zero: bool = False

    def __post_init__(self) -> None:
        _require(
            isinstance(self.dtype, str) and self.dtype in DTYPES_BY_NAME,
            f"dtype {self.dtype!r} is not admitted by the evidence policy",
        )
        _require(
            isinstance(self.shape, tuple)
            and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in self.shape),
            "shape must contain non-negative integers",
        )
        _require_sha256(self.sha256, "sha256")
        for name in ("nan_count", "posinf_count", "neginf_count"):
            _require_int(getattr(self, name), name)
        _require_bool(self.all_zero, "all_zero")
        _require(not self.all_zero or (self.finite and self.numel > 0), "invalid all_zero claim")
        _require(
            self.dtype in FLOATING_DTYPES or self.finite,
            f"a {self.dtype} tensor cannot hold non-finite values",
        )
        if self.uri is not None:
            _require_nonempty_str(self.uri, "uri")

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * ITEMSIZE[self.dtype]

    @property
    def finite(self) -> bool:
        return self.nan_count == 0 and self.posinf_count == 0 and self.neginf_count == 0

    def same_tensor(self, other: "TensorRecord") -> bool:
        return (self.dtype, self.shape, self.sha256) == (other.dtype, other.shape, other.sha256)

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor, *, uri: str | None = None) -> "TensorRecord":
        return cls._from_payload(tensor, canonical_bytes(tensor), uri=uri)

    @classmethod
    def _from_payload(
        cls, tensor: torch.Tensor, payload: bytes, *, uri: str | None = None
    ) -> "TensorRecord":
        name = dtype_name(tensor.dtype)
        shape = tuple(int(d) for d in tensor.shape)
        nan, posinf, neginf = _nonfinite_counts(tensor)
        return cls(
            dtype=name,
            shape=shape,
            sha256=digest_bytes(payload, dtype=name, shape=shape),
            nan_count=nan,
            posinf_count=posinf,
            neginf_count=neginf,
            all_zero=tensor.numel() > 0 and not bool(torch.count_nonzero(tensor).item()),
            uri=uri,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "shape": list(self.shape),
            "sha256": self.sha256,
            "nan_count": self.nan_count,
            "posinf_count": self.posinf_count,
            "neginf_count": self.neginf_count,
            "uri": self.uri,
            **({"all_zero": True} if self.all_zero else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str = "tensor") -> "TensorRecord":
        fields: tuple[str, ...] = (
            "dtype",
            "shape",
            "sha256",
            "nan_count",
            "posinf_count",
            "neginf_count",
            "uri",
        )
        if isinstance(data, Mapping) and "all_zero" in data:
            fields = (*fields, "all_zero")
        _check_fields(data, fields=fields, context=context)
        values = {name: data[name] for name in fields}
        values["shape"] = tuple(_require_list(data["shape"], f"{context}.shape"))
        return _build(cls, context, **values)


class TensorStore:
    """Content-addressed directory of raw tensor bytes named ``<sha256>.bin``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path_for(self, sha256: str) -> Path:
        return self.root / f"{_require_sha256(sha256, 'sha256')}.bin"

    def put(self, tensor: torch.Tensor, *, uri: str | None = None) -> TensorRecord:
        payload = canonical_bytes(tensor)
        record = TensorRecord._from_payload(tensor, payload, uri=uri)
        path = self.path_for(record.sha256)
        if not path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(payload)
            tmp.replace(path)
        return record

    def load(self, record: TensorRecord) -> torch.Tensor:
        path = self.path_for(record.sha256)
        _require(path.exists(), f"{record.sha256}: no stored bytes")
        payload = path.read_bytes()
        _require(
            len(payload) == record.nbytes,
            f"{record.sha256}: file holds {len(payload)} bytes, record declares {record.nbytes}",
        )
        return _tensor_from_bytes(payload, record)

    def verify(self, record: TensorRecord) -> str | None:
        """Return ``None`` when the stored bytes match ``record``, else the reason."""
        return self._read_verified(record)[0]

    def _read_verified(self, record: TensorRecord) -> tuple[str | None, bytes]:
        path = self.path_for(record.sha256)
        if not path.exists():
            return "missing", b""
        payload = path.read_bytes()
        if len(payload) != record.nbytes:
            return f"size {len(payload)} != declared {record.nbytes}", payload
        actual = digest_bytes(payload, dtype=record.dtype, shape=record.shape)
        if actual != record.sha256:
            return f"recomputed sha256 {actual}", payload
        if record.all_zero and torch.count_nonzero(_tensor_from_bytes(payload, record)).item():
            return "all_zero claim contradicts stored bytes", payload
        return None, payload


def _tensor_from_bytes(payload: bytes, record: TensorRecord) -> torch.Tensor:
    dtype = DTYPES_BY_NAME[record.dtype]
    shape: tuple[int, ...] = record.shape
    if dtype.is_complex:
        dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        shape = (*record.shape, 2)
    flat = (
        torch.frombuffer(bytearray(payload), dtype=dtype)
        if payload
        else torch.empty(0, dtype=dtype)
    )
    tensor = flat.reshape(shape)
    return torch.view_as_complex(tensor) if len(shape) > len(record.shape) else tensor


@dataclass(frozen=True)
class SourceRevision:
    """Repository and commit of the reference or candidate implementation."""

    repo: str
    commit: str

    def __post_init__(self) -> None:
        _require_nonempty_str(self.repo, "repo")
        _require_nonempty_str(self.commit, "commit")

    def to_dict(self) -> dict[str, Any]:
        return {"repo": self.repo, "commit": self.commit}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "SourceRevision":
        _check_fields(data, fields=("repo", "commit"), context=context)
        return _build(cls, context, repo=data["repo"], commit=data["commit"])


@dataclass(frozen=True)
class ArtifactRef:
    """Identity of one weight or adapter artifact."""

    id: str
    revision: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _require_nonempty_str(self.id, "id")
        _require_nonempty_str(self.revision, "revision")
        _require_int(self.size, "size")
        _require_sha256(self.sha256, "sha256")

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "revision": self.revision, "size": self.size, "sha256": self.sha256}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "ArtifactRef":
        fields = ("id", "revision", "size", "sha256")
        _check_fields(data, fields=fields, context=context)
        return _build(cls, context, **{name: data[name] for name in fields})


@dataclass(frozen=True)
class AdapterProvenance:
    """Base or LoRA identity; ``*_artifact`` name entries of ``EvidenceManifest.artifacts``."""

    kind: str
    merge_mode: str
    base_artifact: str
    adapter_artifact: str | None = None
    rank: int | None = None
    alpha: float | None = None

    def __post_init__(self) -> None:
        _require(self.kind in ("base", "lora"), f"kind must be 'base' or 'lora', got {self.kind!r}")
        _require(
            self.merge_mode in SUPPORTED_MERGE_MODES,
            f"merge_mode must be one of {SUPPORTED_MERGE_MODES}, got {self.merge_mode!r}",
        )
        _require_nonempty_str(self.base_artifact, "base_artifact")
        if self.kind == "base":
            _require(self.merge_mode == "none", "a base run has merge_mode 'none'")
            _require(self.adapter_artifact is None, "a base run must not set adapter_artifact")
            _require(self.rank is None, "a base run must not set rank")
            _require(self.alpha is None, "a base run must not set alpha")
            return
        _require(self.merge_mode != "none", "a LoRA run is 'unmerged' or 'merged'")
        _require_nonempty_str(self.adapter_artifact, "adapter_artifact")
        _require(
            self.adapter_artifact != self.base_artifact,
            "adapter_artifact must differ from base_artifact",
        )
        _require_int(self.rank, "rank", minimum=1)
        alpha = _require_finite_float(self.alpha, "alpha", positive=True)
        object.__setattr__(self, "alpha", alpha)

    @classmethod
    def base(cls, base_artifact: str) -> "AdapterProvenance":
        return cls(kind="base", merge_mode="none", base_artifact=base_artifact)

    @classmethod
    def lora(
        cls,
        *,
        base_artifact: str,
        adapter_artifact: str,
        rank: int,
        alpha: float,
        merge_mode: str,
    ) -> "AdapterProvenance":
        return cls(
            kind="lora",
            merge_mode=merge_mode,
            base_artifact=base_artifact,
            adapter_artifact=adapter_artifact,
            rank=rank,
            alpha=alpha,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "merge_mode": self.merge_mode,
            "base_artifact": self.base_artifact,
            "adapter_artifact": self.adapter_artifact,
            "rank": self.rank,
            "alpha": self.alpha,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str = "adapter") -> "AdapterProvenance":
        fields = ("kind", "merge_mode", "base_artifact", "adapter_artifact", "rank", "alpha")
        _check_fields(data, fields=fields, context=context)
        return _build(cls, context, **{name: data[name] for name in fields})


@dataclass(frozen=True)
class StreamGuidance:
    """Classifier-free guidance scale of each stream at one update, 1.0 where it is off."""

    video: float
    audio: float

    def __post_init__(self) -> None:
        for stream in STREAMS:
            object.__setattr__(self, stream, _require_finite_float(getattr(self, stream), stream))

    def to_dict(self) -> dict[str, Any]:
        return {"video": self.video, "audio": self.audio}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "StreamGuidance":
        _check_fields(data, fields=STREAMS, context=context)
        return _build(cls, context, video=data["video"], audio=data["audio"])


@dataclass(frozen=True)
class Schedule:
    """Both sigma tables, the guidance scales of every update, the video rescale and ``eta``."""

    num_steps: int
    video_sigmas: tuple[float, ...]
    audio_sigmas: tuple[float, ...]
    guidance: tuple[StreamGuidance, ...]
    video_cfg_rescale: float
    eta: float

    def __post_init__(self) -> None:
        _require_int(self.num_steps, "num_steps", minimum=1)
        for stream in STREAMS:
            name = f"{stream}_sigmas"
            table = getattr(self, name)
            _require(
                isinstance(table, (list, tuple)) and len(table) == self.num_steps + 1,
                f"{name} must hold num_steps + 1 = {self.num_steps + 1} values",
            )
            values = tuple(_require_finite_float(v, f"{name}[{i}]") for i, v in enumerate(table))
            _require(
                all(later <= earlier for earlier, later in zip(values, values[1:], strict=False)),
                f"{name} must be non-increasing",
            )
            object.__setattr__(self, name, values)
        _require(
            isinstance(self.guidance, tuple)
            and len(self.guidance) == self.num_steps
            and all(isinstance(g, StreamGuidance) for g in self.guidance),
            f"guidance must hold {self.num_steps} StreamGuidance entries",
        )
        for name in _SAMPLER_SETTINGS:
            object.__setattr__(self, name, _require_finite_float(getattr(self, name), name))

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_steps": self.num_steps,
            "video_sigmas": list(self.video_sigmas),
            "audio_sigmas": list(self.audio_sigmas),
            "guidance": [g.to_dict() for g in self.guidance],
            "video_cfg_rescale": self.video_cfg_rescale,
            "eta": self.eta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str = "schedule") -> "Schedule":
        fields = ("num_steps", "video_sigmas", "audio_sigmas", "guidance", *_SAMPLER_SETTINGS)
        _check_fields(data, fields=fields, context=context)
        guidance = _require_list(data["guidance"], f"{context}.guidance")
        return _build(
            cls,
            context,
            num_steps=data["num_steps"],
            video_sigmas=_require_list(data["video_sigmas"], f"{context}.video_sigmas"),
            audio_sigmas=_require_list(data["audio_sigmas"], f"{context}.audio_sigmas"),
            guidance=tuple(
                StreamGuidance.from_dict(entry, context=f"{context}.guidance[{i}]")
                for i, entry in enumerate(guidance)
            ),
            video_cfg_rescale=data["video_cfg_rescale"],
            eta=data["eta"],
        )


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, (str, tuple, Mapping)) and len(value) == 0)


def compute_profile_digest(profile: Mapping[str, Any]) -> str:
    """``sha256:`` digest of the canonical JSON of ``profile`` without digest/runtime keys."""
    body = {k: v for k, v in profile.items() if k not in PROFILE_DIGEST_EXCLUDED_KEYS}
    return "sha256:" + _sha256_text(_canonical_json(body))


def _check_profile(profile: Mapping[str, Any]) -> None:
    for section, keys in REQUIRED_PROFILE_FIELDS.items():
        node = profile.get(section) if section else profile
        prefix = f"profile.{section}" if section else "profile"
        _require(isinstance(node, Mapping), f"{prefix} must be a mapping")
        for key in keys:
            _require(not _is_blank(node.get(key)), f"{prefix}.{key} is missing")
    digest = profile["profile_digest"]
    _require(
        isinstance(digest, str) and digest.startswith("sha256:") and _is_sha256(digest[7:]),
        "profile.profile_digest must be 'sha256:<64 hex>'",
    )
    device = profile["device"]
    _require(
        device["kind"] in DEVICE_KINDS,
        f"profile.device.kind must be one of {DEVICE_KINDS}, got {device['kind']!r}",
    )
    _require_int(device["count"], "profile.device.count", minimum=1)
    if device["kind"] == "cuda":
        for key in REQUIRED_CUDA_DEVICE_FIELDS:
            _require(not _is_blank(device.get(key)), f"profile.device.{key} is missing")
        for key in REQUIRED_CUDA_SOFTWARE_FIELDS:
            _require(
                not _is_blank(profile["software"].get(key)), f"profile.software.{key} is missing"
            )
    expected = compute_profile_digest(profile)
    _require(
        digest == expected,
        f"profile.profile_digest: corrupted, expected {expected}, got {digest}",
    )


@dataclass(frozen=True)
class EvidenceManifest:
    """Case identity, execution profile, revisions, artifacts, adapter, inputs and schedule."""

    schema_version: str
    case_id: str
    evidence_scope: str
    split: str
    profile: Mapping[str, Any]
    reference: SourceRevision
    candidate: SourceRevision
    artifacts: Mapping[str, ArtifactRef]
    adapter: AdapterProvenance
    inputs: Mapping[str, TensorRecord]
    fps: float | None
    prompt_id: str | None
    schedule: Schedule | None
    tool: str
    tool_version: str
    manifest_digest: str = _ZERO_DIGEST

    def __post_init__(self) -> None:
        _require(
            self.schema_version == SCHEMA_VERSION,
            f"unsupported schema version {self.schema_version!r}, expected {SCHEMA_VERSION!r}",
        )
        _require_nonempty_str(self.case_id, "case_id")
        _require(
            self.evidence_scope in EVIDENCE_SCOPES,
            f"evidence_scope must be one of {EVIDENCE_SCOPES}, got {self.evidence_scope!r}",
        )
        _require(self.split in SPLITS, f"split must be one of {SPLITS}, got {self.split!r}")
        profile = _freeze_mapping(self.profile, "profile")
        _check_profile(profile)
        object.__setattr__(self, "profile", profile)
        for name in ("reference", "candidate"):
            _require(
                isinstance(getattr(self, name), SourceRevision), f"{name} must be a SourceRevision"
            )
        artifacts = _freeze_records(self.artifacts, ArtifactRef, "artifacts")
        object.__setattr__(self, "artifacts", artifacts)
        _require(isinstance(self.adapter, AdapterProvenance), "adapter must be AdapterProvenance")
        for name in ("base_artifact", "adapter_artifact"):
            entry = getattr(self.adapter, name)
            _require(
                entry is None or entry in artifacts,
                f"adapter.{name} {entry!r} is not an entry of artifacts",
            )
        object.__setattr__(self, "inputs", _freeze_records(self.inputs, TensorRecord, "inputs"))
        if self.evidence_scope == "trajectory":
            for name in TRAJECTORY_INPUTS:
                _require(name in self.inputs, f"inputs.{name} is missing")
            mask = self.inputs[TEXT_MASK_INPUT]
            _require(
                mask.dtype == "bool", f"inputs.{TEXT_MASK_INPUT} must be bool, got {mask.dtype!r}"
            )
            features = self.inputs[TEXT_FEATURES_INPUT]
            _require(
                features.dtype in FLOATING_DTYPES,
                f"inputs.{TEXT_FEATURES_INPUT} must be floating, got {features.dtype!r}",
            )
            _require(
                len(features.shape) >= 1 and mask.shape == features.shape[:-1],
                f"inputs.{TEXT_MASK_INPUT}: shape {list(mask.shape)} != "
                f"{TEXT_FEATURES_INPUT} shape without its last dim {list(features.shape[:-1])}",
            )
            _require(self.fps is not None, "fps is missing")
            _require_nonempty_str(self.prompt_id, "prompt_id")
            if not isinstance(self.schedule, Schedule):
                raise EvidenceError("schedule must be a Schedule")
            if any(scales != StreamGuidance(1.0, 1.0) for scales in self.schedule.guidance):
                # Upstream encodes both texts alike and expands the null text to the prompt's shape.
                for name in (TEXT_FEATURES_INPUT, TEXT_MASK_INPUT):
                    _require(f"null_{name}" in self.inputs, f"inputs.null_{name} is missing")
                    null, text = self.inputs[f"null_{name}"], self.inputs[name]
                    _require(
                        (null.dtype, null.shape) == (text.dtype, text.shape),
                        f"inputs.null_{name}: {null.dtype} {list(null.shape)} != "
                        f"{name} {text.dtype} {list(text.shape)}",
                    )
        else:
            _require(self.schedule is None, "operator-scope evidence carries no sampler schedule")
            if self.prompt_id is not None:
                _require_nonempty_str(self.prompt_id, "prompt_id")
        if self.fps is not None:
            object.__setattr__(self, "fps", _require_finite_float(self.fps, "fps", positive=True))
        _require_nonempty_str(self.tool, "tool")
        _require_nonempty_str(self.tool_version, "tool_version")
        _require_sha256(self.manifest_digest, "manifest_digest")

    def _payload_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": "manifest",
            "case_id": self.case_id,
            "evidence_scope": self.evidence_scope,
            "split": self.split,
            "profile": _plain_json(self.profile),
            "reference": self.reference.to_dict(),
            "candidate": self.candidate.to_dict(),
            "artifacts": {name: entry.to_dict() for name, entry in self.artifacts.items()},
            "adapter": self.adapter.to_dict(),
            "inputs": {name: record.to_dict() for name, record in self.inputs.items()},
            "fps": self.fps,
            "prompt_id": self.prompt_id,
            "schedule": None if self.schedule is None else self.schedule.to_dict(),
            "tool": self.tool,
            "tool_version": self.tool_version,
        }

    def compute_digest(self) -> str:
        return _sha256_text(_canonical_json(self._payload_dict()))

    def validate(self) -> None:
        expected = self.compute_digest()
        _require(
            self.manifest_digest == expected,
            f"manifest.manifest_digest: corrupted, expected {expected}, got {self.manifest_digest}",
        )

    @classmethod
    def create(
        cls,
        *,
        case_id: str,
        split: str,
        profile: Mapping[str, Any],
        reference: SourceRevision,
        candidate: SourceRevision,
        artifacts: Mapping[str, ArtifactRef],
        adapter: AdapterProvenance,
        inputs: Mapping[str, TensorRecord],
        tool: str,
        tool_version: str,
        schedule: Schedule | None = None,
        fps: float | None = None,
        prompt_id: str | None = None,
        evidence_scope: str = "trajectory",
    ) -> "EvidenceManifest":
        manifest = cls(
            schema_version=SCHEMA_VERSION,
            case_id=case_id,
            evidence_scope=evidence_scope,
            split=split,
            profile=profile,
            reference=reference,
            candidate=candidate,
            artifacts=artifacts,
            adapter=adapter,
            inputs=inputs,
            fps=fps,
            prompt_id=prompt_id,
            schedule=schedule,
            tool=tool,
            tool_version=tool_version,
        )
        return replace(manifest, manifest_digest=manifest.compute_digest())

    def tensor_records(self, prefix: str = "") -> Iterator[tuple[str, TensorRecord]]:
        for name, record in self.inputs.items():
            yield _join(prefix, f"inputs.{name}"), record

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_dict()
        payload["manifest_digest"] = self.manifest_digest
        return payload

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, validate: bool = True, context: str = "manifest"
    ) -> "EvidenceManifest":
        _check_document(data, kind="manifest", fields=_MANIFEST_FIELDS, context=context)
        for name in ("artifacts", "inputs"):
            _require(isinstance(data[name], Mapping), f"{context}.{name} must be a mapping")
        schedule = data["schedule"]
        manifest = _build(
            cls,
            context,
            schema_version=data["schema_version"],
            case_id=data["case_id"],
            evidence_scope=data["evidence_scope"],
            split=data["split"],
            profile=data["profile"],
            reference=SourceRevision.from_dict(data["reference"], context=f"{context}.reference"),
            candidate=SourceRevision.from_dict(data["candidate"], context=f"{context}.candidate"),
            artifacts={
                name: ArtifactRef.from_dict(entry, context=f"{context}.artifacts.{name}")
                for name, entry in data["artifacts"].items()
            },
            adapter=AdapterProvenance.from_dict(data["adapter"], context=f"{context}.adapter"),
            inputs={
                name: TensorRecord.from_dict(entry, context=f"{context}.inputs.{name}")
                for name, entry in data["inputs"].items()
            },
            fps=data["fps"],
            prompt_id=data["prompt_id"],
            schedule=(
                None
                if schedule is None
                else Schedule.from_dict(schedule, context=f"{context}.schedule")
            ),
            tool=data["tool"],
            tool_version=data["tool_version"],
            manifest_digest=data["manifest_digest"],
        )
        if validate:
            manifest.validate()
        return manifest


_MANIFEST_FIELDS = (
    "schema_version",
    "kind",
    "case_id",
    "evidence_scope",
    "split",
    "profile",
    "reference",
    "candidate",
    "artifacts",
    "adapter",
    "inputs",
    "fps",
    "prompt_id",
    "schedule",
    "tool",
    "tool_version",
    "manifest_digest",
)


@dataclass(frozen=True)
class StreamPair:
    """One tensor record per stream."""

    video: TensorRecord
    audio: TensorRecord

    def __post_init__(self) -> None:
        for stream in STREAMS:
            _require(
                isinstance(getattr(self, stream), TensorRecord), f"{stream} must be a TensorRecord"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"video": self.video.to_dict(), "audio": self.audio.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "StreamPair":
        _check_fields(data, fields=STREAMS, context=context)
        return cls(
            video=TensorRecord.from_dict(data["video"], context=f"{context}.video"),
            audio=TensorRecord.from_dict(data["audio"], context=f"{context}.audio"),
        )


@dataclass(frozen=True)
class StepGuidance:
    """Guidance scales of one update and whether the null denoiser call ran."""

    video: float
    audio: float
    null_call_executed: bool

    def __post_init__(self) -> None:
        for stream in STREAMS:
            object.__setattr__(self, stream, _require_finite_float(getattr(self, stream), stream))
        _require_bool(self.null_call_executed, "null_call_executed")
        active = self.video != 1 or self.audio != 1
        _require(
            self.null_call_executed == active,
            f"null_call_executed is {self.null_call_executed} but guidance active={active}",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "video": self.video,
            "audio": self.audio,
            "null_call_executed": self.null_call_executed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "StepGuidance":
        fields = ("video", "audio", "null_call_executed")
        _check_fields(data, fields=fields, context=context)
        return _build(cls, context, **{name: data[name] for name in fields})


@dataclass(frozen=True)
class NoiseDraw:
    """One re-noise draw of a nonterminal update."""

    stream: str
    noise: TensorRecord

    def __post_init__(self) -> None:
        _require(self.stream in STREAMS, f"stream must be one of {STREAMS}, got {self.stream!r}")
        _require(isinstance(self.noise, TensorRecord), "noise must be a TensorRecord")

    def to_dict(self) -> dict[str, Any]:
        return {"stream": self.stream, "noise": self.noise.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "NoiseDraw":
        _check_fields(data, fields=("stream", "noise"), context=context)
        noise = TensorRecord.from_dict(data["noise"], context=f"{context}.noise")
        return _build(cls, context, stream=data["stream"], noise=noise)


_STEP_PAIRS = ("cond_velocity", "guided_velocity", "latent_before", "latent_after")


@dataclass(frozen=True)
class StepRecord:
    """Metadata of one sampler update; ``step_digest`` chains it to the previous record."""

    step: int
    sigma_video: tuple[float, float]
    sigma_audio: tuple[float, float]
    guidance: StepGuidance
    cond_velocity: StreamPair
    null_velocity: StreamPair | None
    guided_velocity: StreamPair
    latent_before: StreamPair
    latent_after: StreamPair
    renoise_draws: tuple[NoiseDraw, ...]
    step_digest: str = _ZERO_DIGEST

    def __post_init__(self) -> None:
        _require_int(self.step, "step")
        for stream in STREAMS:
            name = f"sigma_{stream}"
            pair = getattr(self, name)
            _require(
                isinstance(pair, (list, tuple)) and len(pair) == 2,
                f"{name} must be [sigma_t, sigma_next]",
            )
            values = tuple(_require_finite_float(v, f"{name}[{i}]") for i, v in enumerate(pair))
            object.__setattr__(self, name, values)
        _require(isinstance(self.guidance, StepGuidance), "guidance must be a StepGuidance")
        for name in _STEP_PAIRS:
            _require(isinstance(getattr(self, name), StreamPair), f"{name} must be a StreamPair")
        if self.guidance.null_call_executed:
            _require(
                isinstance(self.null_velocity, StreamPair),
                "null_velocity: null call executed but no null velocity recorded",
            )
        else:
            _require(
                self.null_velocity is None,
                "null_velocity: recorded for a step without a null call",
            )
        _require(
            isinstance(self.renoise_draws, tuple)
            and all(isinstance(draw, NoiseDraw) for draw in self.renoise_draws),
            "renoise_draws must be a tuple of NoiseDraw",
        )
        order = tuple(draw.stream for draw in self.renoise_draws)
        _require(
            order in ((), STREAMS),
            f"renoise_draws: draw order {list(order)} != {list(STREAMS)}",
        )
        _require_sha256(self.step_digest, "step_digest")

    def _payload_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "sigma_video": list(self.sigma_video),
            "sigma_audio": list(self.sigma_audio),
            "guidance": self.guidance.to_dict(),
            "cond_velocity": self.cond_velocity.to_dict(),
            "null_velocity": None if self.null_velocity is None else self.null_velocity.to_dict(),
            "guided_velocity": self.guided_velocity.to_dict(),
            "latent_before": self.latent_before.to_dict(),
            "latent_after": self.latent_after.to_dict(),
            "renoise_draws": [draw.to_dict() for draw in self.renoise_draws],
        }

    def compute_chained_digest(self, previous_digest: str) -> str:
        return _sha256_text(f"{previous_digest}\n{_canonical_json(self._payload_dict())}")

    def tensor_records(self, prefix: str = "") -> Iterator[tuple[str, TensorRecord]]:
        names = _STEP_PAIRS + (("null_velocity",) if self.null_velocity is not None else ())
        for name in names:
            pair = getattr(self, name)
            for stream in STREAMS:
                yield _join(prefix, f"{name}.{stream}"), getattr(pair, stream)
        for index, draw in enumerate(self.renoise_draws):
            yield _join(prefix, f"renoise_draws[{index}].noise"), draw.noise

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_dict()
        payload["step_digest"] = self.step_digest
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str = "step") -> "StepRecord":
        _check_fields(data, fields=_STEP_FIELDS, context=context)
        null = data["null_velocity"]
        draws = _require_list(data["renoise_draws"], f"{context}.renoise_draws")
        pairs = {
            name: StreamPair.from_dict(data[name], context=f"{context}.{name}")
            for name in _STEP_PAIRS
        }
        return _build(
            cls,
            context,
            step=data["step"],
            sigma_video=_require_list(data["sigma_video"], f"{context}.sigma_video"),
            sigma_audio=_require_list(data["sigma_audio"], f"{context}.sigma_audio"),
            guidance=StepGuidance.from_dict(data["guidance"], context=f"{context}.guidance"),
            null_velocity=(
                None
                if null is None
                else StreamPair.from_dict(null, context=f"{context}.null_velocity")
            ),
            renoise_draws=tuple(
                NoiseDraw.from_dict(draw, context=f"{context}.renoise_draws[{i}]")
                for i, draw in enumerate(draws)
            ),
            step_digest=data["step_digest"],
            **pairs,
        )


_STEP_FIELDS = (
    "step",
    "sigma_video",
    "sigma_audio",
    "guidance",
    "cond_velocity",
    "null_velocity",
    "guided_velocity",
    "latent_before",
    "latent_after",
    "renoise_draws",
    "step_digest",
)


@dataclass(frozen=True)
class StepLedger:
    """Every sampler update of one case, chained from its manifest digest."""

    schema_version: str
    case_id: str
    manifest_digest: str
    num_steps: int
    steps: tuple[StepRecord, ...]

    def __post_init__(self) -> None:
        _require(
            self.schema_version == SCHEMA_VERSION,
            f"unsupported schema version {self.schema_version!r}, expected {SCHEMA_VERSION!r}",
        )
        _require_nonempty_str(self.case_id, "case_id")
        _require_sha256(self.manifest_digest, "manifest_digest")
        _require_int(self.num_steps, "num_steps", minimum=1)
        _require(
            isinstance(self.steps, tuple) and all(isinstance(s, StepRecord) for s in self.steps),
            "steps must be a tuple of StepRecord",
        )

    def chain_seed(self) -> str:
        return f"{SCHEMA_VERSION}:{self.manifest_digest}"

    def validate(self, manifest: EvidenceManifest | None = None) -> None:
        """Check step order, completeness, draw placement, the digest chain and tensor flow.

        Each ``latent_before`` must be the previous ``latent_after``, and velocities and
        noise must have the shape of their stream's latent. Latents, each velocity and noise
        keep one floating dtype over all steps and streams. With ``manifest``, also check
        that the ledger was sealed for it, follows its schedule and starts from its
        initial latents.
        """
        previous_step = None
        for index, record in enumerate(self.steps):
            path = f"ledger.steps[{index}].step"
            _require(
                record.step < self.num_steps,
                f"{path}: step {record.step} outside [0, {self.num_steps})",
            )
            _require(previous_step != record.step, f"{path}: duplicate step {record.step}")
            _require(
                previous_step is None or record.step > previous_step,
                f"{path}: step {record.step} follows step {previous_step}",
            )
            previous_step = record.step
        if len(self.steps) != self.num_steps:
            missing: list[int] = []
            expected = 0
            for step in [record.step for record in self.steps] + [self.num_steps]:
                while expected < step and len(missing) < _MAX_LISTED:
                    missing.append(expected)
                    expected += 1
                expected = step + 1
            listed = _listed(missing, self.num_steps - len(self.steps))
            raise EvidenceError(f"ledger.steps: missing step(s) {listed} of {self.num_steps}")
        previous = self.chain_seed()
        for record in self.steps:
            path = f"ledger.steps[{record.step}]"
            draws = len(record.renoise_draws)
            if record.step == self.num_steps - 1:
                _require(draws == 0, f"{path}.renoise_draws: the last update must not draw noise")
            else:
                _require(
                    draws == len(STREAMS),
                    f"{path}.renoise_draws: a nonterminal update needs {len(STREAMS)} draws, "
                    f"found {draws}",
                )
            expected_digest = record.compute_chained_digest(previous)
            _require(
                record.step_digest == expected_digest,
                f"{path}.step_digest: corrupted, expected {expected_digest}, "
                f"got {record.step_digest}",
            )
            previous = record.step_digest
        self._validate_tensor_flow()
        if manifest is not None:
            self._validate_against(manifest)

    def _validate_tensor_flow(self) -> None:
        # Each kind keeps one floating dtype over all steps and streams; kinds may differ
        # (upstream feeds a BF16 denoiser velocity into an FP32 latent update).
        dtypes: dict[str, tuple[str, str]] = {}

        def check_dtype(kind: str, where: str, tensor: TensorRecord) -> None:
            _require(
                tensor.dtype in FLOATING_DTYPES, f"{where}: dtype {tensor.dtype} is not floating"
            )
            dtype, first = dtypes.setdefault(kind, (tensor.dtype, where))
            _require(tensor.dtype == dtype, f"{where}: dtype {tensor.dtype} != {dtype} of {first}")

        previous: StepRecord | None = None
        for record in self.steps:
            path = f"ledger.steps[{record.step}]"
            for stream in STREAMS:
                latent = getattr(record.latent_before, stream)
                check_dtype("latent", f"{path}.latent_before.{stream}", latent)
                if previous is not None:
                    after = getattr(previous.latent_after, stream)
                    _require(
                        latent.same_tensor(after),
                        f"{path}.latent_before.{stream}: is not latent_after of step "
                        f"{previous.step} ({after.sha256})",
                    )
                for name in ("cond_velocity", "null_velocity", "guided_velocity", "latent_after"):
                    pair = getattr(record, name)
                    if pair is None:
                        continue
                    tensor = getattr(pair, stream)
                    _require(
                        tensor.shape == latent.shape,
                        f"{path}.{name}.{stream}: shape {list(tensor.shape)} != {stream} latent "
                        f"shape {list(latent.shape)}",
                    )
                    kind = "latent" if name == "latent_after" else name
                    check_dtype(kind, f"{path}.{name}.{stream}", tensor)
            for index, draw in enumerate(record.renoise_draws):
                shape = getattr(record.latent_before, draw.stream).shape
                _require(
                    draw.noise.shape == shape,
                    f"{path}.renoise_draws[{index}].noise: shape {list(draw.noise.shape)} != "
                    f"{draw.stream} latent shape {list(shape)}",
                )
                check_dtype("noise", f"{path}.renoise_draws[{index}].noise", draw.noise)
            previous = record

    def _validate_against(self, manifest: EvidenceManifest) -> None:
        _require(
            self.case_id == manifest.case_id,
            f"ledger.case_id: {self.case_id!r} != manifest {manifest.case_id!r}",
        )
        _require(
            self.manifest_digest == manifest.manifest_digest,
            f"ledger.manifest_digest: ledger names {self.manifest_digest}, "
            f"manifest is {manifest.manifest_digest}",
        )
        schedule = manifest.schedule
        _require(schedule is not None, "ledger: a step ledger needs a trajectory-scope manifest")
        _require(
            self.num_steps == schedule.num_steps,
            f"ledger.num_steps: {self.num_steps} != manifest {schedule.num_steps}",
        )
        for stream, name in INITIAL_LATENT_INPUTS.items():
            initial = manifest.inputs[name]
            _require(
                getattr(self.steps[0].latent_before, stream).same_tensor(initial),
                f"ledger.steps[0].latent_before.{stream}: is not manifest inputs.{name} "
                f"({initial.sha256})",
            )
        for record in self.steps:
            path = f"ledger.steps[{record.step}]"
            for stream in STREAMS:
                table = getattr(schedule, f"{stream}_sigmas")
                _require(
                    getattr(record, f"sigma_{stream}") == table[record.step : record.step + 2],
                    f"{path}.sigma_{stream}: does not match the manifest sigma table",
                )
            for stream in STREAMS:
                _require(
                    getattr(record.guidance, stream)
                    == getattr(schedule.guidance[record.step], stream),
                    f"{path}.guidance.{stream}: does not match the manifest",
                )

    @classmethod
    def create(cls, *, manifest: EvidenceManifest, steps: Sequence[StepRecord]) -> "StepLedger":
        _require(manifest.schedule is not None, "a step ledger needs a trajectory-scope manifest")
        ledger = cls(
            schema_version=SCHEMA_VERSION,
            case_id=manifest.case_id,
            manifest_digest=manifest.manifest_digest,
            num_steps=manifest.schedule.num_steps,
            steps=tuple(steps),
        )
        sealed: list[StepRecord] = []
        previous = ledger.chain_seed()
        for step in ledger.steps:
            sealed.append(replace(step, step_digest=step.compute_chained_digest(previous)))
            previous = sealed[-1].step_digest
        ledger = replace(ledger, steps=tuple(sealed))
        ledger.validate(manifest)
        return ledger

    def tensor_records(self, prefix: str = "") -> Iterator[tuple[str, TensorRecord]]:
        for index, record in enumerate(self.steps):
            yield from record.tensor_records(_join(prefix, f"steps[{index}]"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": "step_ledger",
            "case_id": self.case_id,
            "manifest_digest": self.manifest_digest,
            "num_steps": self.num_steps,
            "steps": [record.to_dict() for record in self.steps],
        }

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, validate: bool = True, context: str = "ledger"
    ) -> "StepLedger":
        fields = ("schema_version", "kind", "case_id", "manifest_digest", "num_steps", "steps")
        _check_document(data, kind="step_ledger", fields=fields, context=context)
        steps = _require_list(data["steps"], f"{context}.steps")
        ledger = _build(
            cls,
            context,
            schema_version=data["schema_version"],
            case_id=data["case_id"],
            manifest_digest=data["manifest_digest"],
            num_steps=data["num_steps"],
            steps=tuple(
                StepRecord.from_dict(entry, context=f"{context}.steps[{i}]")
                for i, entry in enumerate(steps)
            ),
        )
        if validate:
            ledger.validate()
        return ledger


@dataclass(frozen=True)
class ComparisonMetrics:
    """Observed error between two tensors; ``rel_l2`` divides by ``max(||rhs||_2, eps)``."""

    numel: int
    max_abs: float | None
    rel_l2: float | None
    cosine: float | None
    finite_lhs: int
    finite_rhs: int
    bitwise_equal: bool
    violations: int | None = None
    rel_l2_eps: float = REL_L2_EPS
    rel_l2_eps_version: str = REL_L2_EPS_VERSION

    def __post_init__(self) -> None:
        _require_int(self.numel, "numel", minimum=1)
        for name in ("max_abs", "rel_l2", "cosine"):
            object.__setattr__(self, name, _optional_float(getattr(self, name), name))
        for error in (self.max_abs, self.rel_l2):
            _require(error is None or error >= 0, "error metrics must be nonnegative")
        for name in ("finite_lhs", "finite_rhs"):
            _require(
                _require_int(getattr(self, name), name) <= self.numel,
                f"{name} must not exceed numel {self.numel}",
            )
        _require_bool(self.bitwise_equal, "bitwise_equal")
        if self.violations is not None:
            _require_int(self.violations, "violations")
        _require(
            self.rel_l2_eps_version == REL_L2_EPS_VERSION and self.rel_l2_eps == REL_L2_EPS,
            f"rel_l2_eps must be {REL_L2_EPS} under {REL_L2_EPS_VERSION!r}",
        )

    @classmethod
    def identical(cls, numel: int) -> "ComparisonMetrics":
        """Metrics of two sides holding the same finite, nonzero bytes."""
        return cls(
            numel=numel,
            max_abs=0.0,
            rel_l2=0.0,
            cosine=1.0,
            finite_lhs=numel,
            finite_rhs=numel,
            bitwise_equal=True,
            violations=0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _METRIC_FIELDS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "ComparisonMetrics":
        _check_fields(data, fields=_METRIC_FIELDS, context=context)
        return _build(cls, context, **{name: data[name] for name in _METRIC_FIELDS})


_METRIC_FIELDS = (
    "numel",
    "max_abs",
    "rel_l2",
    "cosine",
    "finite_lhs",
    "finite_rhs",
    "bitwise_equal",
    "violations",
    "rel_l2_eps",
    "rel_l2_eps_version",
)


@dataclass(frozen=True)
class ThresholdRef:
    """Reference to an approved bound in the row 07 threshold registry.

    ``kind`` says how the bound judges: a ``ws1_tier`` counts elements outside atol/rtol,
    a ``measured`` rule 2 limit does not. The registry refuses a reference whose kind
    differs from the entry it names.
    """

    threshold_id: str
    registry_version: int
    kind: str

    def __post_init__(self) -> None:
        _require_nonempty_str(self.threshold_id, "threshold_id")
        _require_int(self.registry_version, "registry_version", minimum=1)
        _require(
            self.kind in THRESHOLD_KINDS,
            f"kind {self.kind!r} is not one of {list(THRESHOLD_KINDS)}",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold_id": self.threshold_id,
            "registry_version": self.registry_version,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "ThresholdRef":
        fields = ("threshold_id", "registry_version", "kind")
        _check_fields(data, fields=fields, context=context)
        return _build(cls, context, **{name: data[name] for name in fields})


@dataclass(frozen=True)
class Comparison:
    """One per-stream, per-boundary comparison; the reference side is ``rhs``."""

    boundary: str
    stream: str
    tensor: str
    step: int | None
    lhs_role: str
    rhs_role: str
    lhs: TensorRecord
    rhs: TensorRecord
    metrics: ComparisonMetrics
    verdict: str
    threshold: ThresholdRef | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.boundary, "boundary")
        _require_nonempty_str(self.tensor, "tensor")
        streams = STREAMS + ("shared",)
        _require(self.stream in streams, f"stream must be one of {streams}, got {self.stream!r}")
        if self.step is not None:
            _require_int(self.step, "step")
        _require(
            self.lhs_role in ALL_ROLES and self.rhs_role in ALL_ROLES,
            f"unknown role(s) lhs={self.lhs_role!r} rhs={self.rhs_role!r}",
        )
        for name in ("lhs", "rhs"):
            _require(
                isinstance(getattr(self, name), TensorRecord), f"{name} must be a TensorRecord"
            )
        _require(isinstance(self.metrics, ComparisonMetrics), "metrics must be ComparisonMetrics")
        _require(self.verdict in VERDICTS, f"verdict must be one of {VERDICTS}")
        _require(
            self.threshold is None or isinstance(self.threshold, ThresholdRef),
            "threshold must be a ThresholdRef or null",
        )
        metrics = self.metrics
        for name in ("lhs", "rhs"):
            numel = getattr(self, name).numel
            _require(
                metrics.numel == numel, f"metrics.numel {metrics.numel} != {name} numel {numel}"
            )
        same = self.lhs.same_tensor(self.rhs)
        _require(
            metrics.bitwise_equal or not same,
            "metrics.bitwise_equal claims different bytes but lhs/rhs digests match",
        )
        _require(
            same or not metrics.bitwise_equal,
            "metrics.bitwise_equal claims equal bytes but lhs/rhs digests differ",
        )
        if self.verdict != "pass":
            return
        _require(
            metrics.finite_lhs == metrics.numel and metrics.finite_rhs == metrics.numel,
            "verdict: a comparison with non-finite values cannot pass",
        )
        for name in ("lhs", "rhs"):
            _require(
                getattr(self, name).finite,
                f"{name}: records non-finite values; a comparison with them cannot pass",
            )
        _require(
            not metrics.violations, f"verdict: {metrics.violations} element(s) violate the bound"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "boundary": self.boundary,
            "stream": self.stream,
            "tensor": self.tensor,
            "step": self.step,
            "lhs_role": self.lhs_role,
            "rhs_role": self.rhs_role,
            "lhs": self.lhs.to_dict(),
            "rhs": self.rhs.to_dict(),
            "metrics": self.metrics.to_dict(),
            "verdict": self.verdict,
            "threshold": None if self.threshold is None else self.threshold.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "Comparison":
        _check_fields(data, fields=_COMPARISON_FIELDS, context=context)
        threshold = data["threshold"]
        return _build(
            cls,
            context,
            boundary=data["boundary"],
            stream=data["stream"],
            tensor=data["tensor"],
            step=data["step"],
            lhs_role=data["lhs_role"],
            rhs_role=data["rhs_role"],
            lhs=TensorRecord.from_dict(data["lhs"], context=f"{context}.lhs"),
            rhs=TensorRecord.from_dict(data["rhs"], context=f"{context}.rhs"),
            metrics=ComparisonMetrics.from_dict(data["metrics"], context=f"{context}.metrics"),
            verdict=data["verdict"],
            threshold=(
                None
                if threshold is None
                else ThresholdRef.from_dict(threshold, context=f"{context}.threshold")
            ),
        )


_COMPARISON_FIELDS = (
    "boundary",
    "stream",
    "tensor",
    "step",
    "lhs_role",
    "rhs_role",
    "lhs",
    "rhs",
    "metrics",
    "verdict",
    "threshold",
)


@dataclass(frozen=True)
class EvidenceReport:
    """Comparisons and verdicts over one manifest and, for trajectories, its step ledger.

    Comparisons that name a step are ordered by step, so ``first_failure`` (the index of
    the first failing comparison) is also the earliest failing step.
    """

    schema_version: str
    report_kind: str
    manifest: EvidenceManifest
    ledger: StepLedger | None
    comparisons: tuple[Comparison, ...]
    verdict: str
    first_failure: int | None
    notes: str | None = None

    def __post_init__(self) -> None:
        _require(
            self.schema_version == SCHEMA_VERSION,
            f"unsupported schema version {self.schema_version!r}, expected {SCHEMA_VERSION!r}",
        )
        _require(
            isinstance(self.report_kind, str) and self.report_kind in REPORT_KIND_ROLES,
            f"report_kind must be one of {tuple(REPORT_KIND_ROLES)}, got {self.report_kind!r}",
        )
        _require(isinstance(self.manifest, EvidenceManifest), "manifest must be EvidenceManifest")
        _require(
            self.ledger is None or isinstance(self.ledger, StepLedger),
            "ledger must be a StepLedger or null",
        )
        _require(
            isinstance(self.comparisons, tuple)
            and all(isinstance(entry, Comparison) for entry in self.comparisons),
            "comparisons must be a tuple of Comparison",
        )
        _require(self.verdict in VERDICTS, f"verdict must be one of {VERDICTS}")
        if self.first_failure is not None:
            _require_int(self.first_failure, "first_failure")
        if self.notes is not None:
            _require_nonempty_str(self.notes, "notes")

    def validate(self) -> None:
        """Check the manifest, the ledger binding, every comparison and the verdict."""
        self.manifest.validate()
        if self.report_kind == "trajectory_replay":
            _require(self.ledger is not None, "ledger: trajectory_replay needs the step ledger")
        if self.ledger is not None:
            self.ledger.validate(self.manifest)
        schedule = self.manifest.schedule
        allowed = REPORT_KIND_ROLES[self.report_kind]
        previous_step = None
        for index, entry in enumerate(self.comparisons):
            path = f"comparisons[{index}]"
            if entry.step is not None:
                _require(
                    previous_step is None or entry.step >= previous_step,
                    f"{path}.step: step {entry.step} follows step {previous_step}; "
                    "comparisons must be ordered by step",
                )
                previous_step = entry.step
            _require(
                (entry.lhs_role, entry.rhs_role) in allowed,
                f"{path}: ({entry.lhs_role}, {entry.rhs_role}) not allowed for "
                f"{self.report_kind}; allowed {allowed}",
            )
            if entry.step is not None and schedule is not None:
                _require(
                    entry.step < schedule.num_steps,
                    f"{path}.step: step {entry.step} outside [0, {schedule.num_steps})",
                )
            if entry.verdict != "pass":
                continue
            if self.report_kind in BITWISE_REPORT_KINDS:
                _require(
                    entry.metrics.bitwise_equal,
                    f"{path}.verdict: {self.report_kind} passes only on byte equality",
                )
            else:
                _require(
                    entry.threshold is not None,
                    f"{path}.threshold: {self.report_kind} needs a threshold reference to pass",
                )
                metrics = entry.metrics
                # A WS1 tier counts violations, a rule 2 limit does not, whatever the
                # report kind; a count, when present, must be 0 (Comparison). Cosine is
                # recorded where defined (§3): only a side with no nonzero element leaves
                # it undefined. Equal sides (max_abs == 0) are not enough, their cosine is 1.
                unmeasured = [
                    name for name in ("max_abs", "rel_l2") if getattr(metrics, name) is None
                ]
                if metrics.cosine is None and not (entry.lhs.all_zero or entry.rhs.all_zero):
                    unmeasured.append("cosine")
                tier = entry.threshold is not None and entry.threshold.kind == "ws1_tier"
                if tier and metrics.violations is None:
                    unmeasured.append("violations")
                _require(
                    not unmeasured,
                    f"{path}.metrics: {self.report_kind} needs measured "
                    f"{', '.join(unmeasured)} to pass",
                )
        failing = [i for i, entry in enumerate(self.comparisons) if entry.verdict != "pass"]
        if self.verdict == "pass":
            _require(
                bool(self.comparisons), "report.verdict: a report without comparisons cannot pass"
            )
            _require(
                not failing, f"report.verdict: pass while comparison(s) {failing} did not pass"
            )
        else:
            _require(
                bool(failing) or not self.comparisons,
                "report.verdict: fail while every comparison passed",
            )
        expected = failing[0] if failing else None
        _require(
            self.first_failure == expected,
            f"report.first_failure: expected {expected}, got {self.first_failure}",
        )
        if self.report_kind == "trajectory_replay":
            self._validate_replay()

    def _validate_replay(self) -> None:
        steps = {record.step: record for record in self.ledger.steps}
        covered = set()
        for index, entry in enumerate(self.comparisons):
            path = f"comparisons[{index}]"
            _require(
                entry.step is not None and entry.stream in STREAMS,
                f"{path}: a trajectory_replay comparison names its step and video/audio stream",
            )
            field, _, stream = entry.tensor.partition(".")
            _require(
                field in REPLAY_TENSOR_FIELDS and stream == entry.stream,
                f"{path}.tensor: {entry.tensor!r} is not '<field>.{entry.stream}' with field "
                f"in {REPLAY_TENSOR_FIELDS}",
            )
            record = steps[entry.step]
            pair = getattr(record, field)
            _require(pair is not None, f"{path}.tensor: step {entry.step} has no {field}")
            expected = getattr(pair, stream)
            _require(
                entry.rhs.same_tensor(expected),
                f"{path}.rhs: is not the ledger {entry.tensor} of step {entry.step} "
                f"({expected.sha256})",
            )
            if entry.verdict == "pass":
                for name, tensor in record.tensor_records(f"ledger.steps[{entry.step}]"):
                    _require(
                        tensor.finite,
                        f"{path}.verdict: {name} records non-finite values; "
                        f"a comparison at step {entry.step} cannot pass",
                    )
            if field == "latent_after":
                covered.add((entry.step, entry.stream))
        gaps = [
            (step, stream)
            for step in range(self.ledger.num_steps)
            for stream in STREAMS
            if (step, stream) not in covered
        ]
        _require(
            not gaps,
            f"comparisons: no latent_after comparison for (step, stream) "
            f"{_listed(gaps[:_MAX_LISTED], len(gaps))}",
        )

    @classmethod
    def create(
        cls,
        *,
        report_kind: str,
        manifest: EvidenceManifest,
        comparisons: Sequence[Comparison],
        ledger: StepLedger | None = None,
        notes: str | None = None,
    ) -> "EvidenceReport":
        comparisons = tuple(comparisons)
        failing = [i for i, entry in enumerate(comparisons) if entry.verdict != "pass"]
        report = cls(
            schema_version=SCHEMA_VERSION,
            report_kind=report_kind,
            manifest=manifest,
            ledger=ledger,
            comparisons=comparisons,
            verdict="pass" if comparisons and not failing else "fail",
            first_failure=failing[0] if failing else None,
            notes=notes,
        )
        report.validate()
        return report

    def tensor_records(self, prefix: str = "") -> Iterator[tuple[str, TensorRecord]]:
        yield from self.manifest.tensor_records(_join(prefix, "manifest"))
        if self.ledger is not None:
            yield from self.ledger.tensor_records(_join(prefix, "ledger"))
        for index, entry in enumerate(self.comparisons):
            yield _join(prefix, f"comparisons[{index}].lhs"), entry.lhs
            yield _join(prefix, f"comparisons[{index}].rhs"), entry.rhs

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": "report",
            "report_kind": self.report_kind,
            "manifest": self.manifest.to_dict(),
            "ledger": None if self.ledger is None else self.ledger.to_dict(),
            "comparisons": [entry.to_dict() for entry in self.comparisons],
            "verdict": self.verdict,
            "first_failure": self.first_failure,
            "notes": self.notes,
        }

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, validate: bool = True) -> "EvidenceReport":
        _check_document(data, kind="report", fields=_REPORT_FIELDS, context="report")
        ledger = data["ledger"]
        comparisons = _require_list(data["comparisons"], "comparisons")
        report = _build(
            cls,
            "report",
            schema_version=data["schema_version"],
            report_kind=data["report_kind"],
            manifest=EvidenceManifest.from_dict(data["manifest"], validate=False),
            ledger=None if ledger is None else StepLedger.from_dict(ledger, validate=False),
            comparisons=tuple(
                Comparison.from_dict(entry, context=f"comparisons[{i}]")
                for i, entry in enumerate(comparisons)
            ),
            verdict=data["verdict"],
            first_failure=data["first_failure"],
            notes=data["notes"],
        )
        if validate:
            report.validate()
        return report


_REPORT_FIELDS = (
    "schema_version",
    "kind",
    "report_kind",
    "manifest",
    "ledger",
    "comparisons",
    "verdict",
    "first_failure",
    "notes",
)

EvidenceDocument = EvidenceManifest | StepLedger | EvidenceReport
_DOCUMENT_TYPES: dict[str, Any] = {
    "manifest": EvidenceManifest,
    "step_ledger": StepLedger,
    "report": EvidenceReport,
}


def parse_evidence(data: Any) -> EvidenceDocument:
    """Validate a decoded evidence document and return its manifest, ledger or report."""
    _require(isinstance(data, Mapping), "evidence document must be a JSON object")
    version = data.get("schema_version")
    _require(
        version == SCHEMA_VERSION,
        f"schema_version: unsupported schema version {version!r}, expected {SCHEMA_VERSION!r}",
    )
    kind = data.get("kind")
    _require(
        isinstance(kind, str) and kind in _DOCUMENT_TYPES,
        f"kind must be one of {tuple(_DOCUMENT_TYPES)}, got {kind!r}",
    )
    return _DOCUMENT_TYPES[kind].from_dict(data)


def load_evidence(path: str | Path) -> EvidenceDocument:
    """Load and validate an evidence JSON file (UTF-8, no duplicate keys, no NaN)."""
    payload = Path(path).read_bytes()
    try:
        data = strict_json_loads(payload.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise EvidenceError(f"evidence JSON is not UTF-8 text: {exc}") from exc
    except ValueError as exc:
        raise EvidenceError(f"invalid evidence JSON: {exc}") from exc
    return parse_evidence(data)


def verify_tensors(document: EvidenceDocument, store: TensorStore | str | Path) -> None:
    """Check every recorded tensor against the bytes held in ``store``."""
    store = store if isinstance(store, TensorStore) else TensorStore(store)
    checked: dict[tuple, tuple[str | None, tuple[int, int, int] | None]] = {}
    for path, record in document.tensor_records():
        key = (record.sha256, record.dtype, record.shape, record.all_zero)
        if key not in checked:
            reason, payload = store._read_verified(record)
            counts = None if reason else _nonfinite_counts(_tensor_from_bytes(payload, record))
            checked[key] = (reason, counts)
        reason, counts = checked[key]
        _require(reason != "missing", f"{path}: no stored bytes for sha256 {record.sha256}")
        _require(
            reason is None or not reason.startswith("size"),
            f"{path}: stored tensor {reason} ({record.dtype}{list(record.shape)})",
        )
        _require(reason is None, f"{path}: recorded {record.sha256}, {reason}")
        for field, value in zip(("nan_count", "posinf_count", "neginf_count"), counts, strict=True):
            _require(
                getattr(record, field) == value,
                f"{path}.{field}: records {getattr(record, field)}, stored bytes hold {value}",
            )
