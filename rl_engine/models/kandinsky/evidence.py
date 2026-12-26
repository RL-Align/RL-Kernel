# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Versioned evidence trace schema for Kandinsky 6.0 joint AV runs."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch

TRACE_SCHEMA_VERSION = "kandinsky6-trace-v1"
TRACE_CHAIN_SEED = TRACE_SCHEMA_VERSION
BRANCH_NAMES = ("positive", "negative")
SUPPORTED_DTYPES = frozenset(
    {
        "bool",
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    }
)
SUPPORTED_MERGE_MODES = frozenset({"base", "fused", "unmerged"})
_ZERO_DIGEST = "0" * 64
_HEX_DIGITS = frozenset("0123456789abcdef")


class EvidenceError(ValueError):
    """Raised when a Kandinsky evidence trace is malformed or corrupted."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in _HEX_DIGITS for character in value)
    )


def _require_sha(value: Any, name: str) -> str:
    _require(_is_sha256(value), f"{name} must be a 64-character lowercase sha256")
    return value


def _require_str(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{name} must be a non-empty string")
    return value


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
        f"{name} must be an integer >= {minimum}",
    )
    return value


def _require_number(value: Any, name: str, *, positive: bool = False) -> float:
    message = f"{name} must be a finite{' positive' if positive else ''} number"
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), message)
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as exc:
        raise EvidenceError(message) from exc
    _require(math.isfinite(normalized) and (not positive or normalized > 0.0), message)
    return normalized


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


def _validate_json_keys(value: Any, name: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _require(isinstance(key, str), f"{name} keys must be strings")
            _validate_json_keys(item, name)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_json_keys(item, name)


def _validate_json_mapping(value: Any, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a mapping")
    _validate_json_keys(value, name)
    try:
        json.dumps(_plain_json(value), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EvidenceError(f"{name} must be JSON-serializable: {exc}") from exc
    return value


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _freeze_json_mapping(value: Any, name: str) -> Mapping[str, Any]:
    _validate_json_mapping(value, name)
    return _freeze_json(value)


def _check_fields(
    data: Mapping[str, Any],
    *,
    fields: tuple[str, ...],
    context: str,
) -> None:
    _require(isinstance(data, Mapping), f"{context} must be a mapping")
    missing = sorted(set(fields) - set(data))
    if missing:
        raise EvidenceError(f"{context} missing field(s): {', '.join(missing)}")
    extra = sorted(set(data) - set(fields))
    if extra:
        raise EvidenceError(f"{context} has unknown field(s): {', '.join(extra)}")


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(_plain_json(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dense_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return a CPU tensor with a dense last stride, safe for byte views.

    ``Tensor.contiguous()`` is a no-op on size-1 dimensions regardless of stride,
    so ``t.expand(1)`` or a one-element slice can keep a stride of 0 or N and
    fail ``.view(torch.uint8)``. Cloning with ``contiguous_format`` materializes
    the same bytes densely; digests of ordinary tensors are unchanged.
    """
    cpu = tensor.detach().to("cpu").contiguous()
    if cpu.dim() > 0 and cpu.stride(-1) != 1:
        cpu = cpu.clone(memory_format=torch.contiguous_format)
    return cpu


def tensor_digest(tensor: torch.Tensor, *, layout: str) -> str:
    """Digest a CPU tensor including its dtype, shape and layout metadata."""
    _require(isinstance(tensor, torch.Tensor), "tensor_digest expects a torch.Tensor")
    _validate_layout(layout)
    cpu = dense_cpu_tensor(tensor)
    dtype = str(cpu.dtype).replace("torch.", "")
    shape = tuple(int(dim) for dim in cpu.shape)
    raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    header = f"{dtype}|{shape}|{layout}|".encode("utf-8")
    return hashlib.sha256(header + raw).hexdigest()


def _validate_layout(layout: Any) -> str:
    _require(isinstance(layout, str) and bool(layout), "layout must be a non-empty string")
    return layout


@dataclass(frozen=True)
class TensorRecord:
    """Identity and metadata for one traced tensor (no tensor payload)."""

    name: str
    role: str
    dtype: str
    shape: tuple[int, ...]
    layout: str
    digest: str
    device: str
    mask: Mapping[str, Any] | None = None
    nonfinite_count: int = 0

    def __post_init__(self) -> None:
        _require_str(self.name, "tensor name")
        _require_str(self.role, "tensor role")
        _require(
            isinstance(self.dtype, str) and self.dtype in SUPPORTED_DTYPES,
            f"unsupported tensor dtype {self.dtype!r}",
        )
        _require(
            isinstance(self.shape, tuple)
            and all(
                isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0
                for dim in self.shape
            ),
            f"tensor {self.name!r} shape must contain non-negative integers",
        )
        _validate_layout(self.layout)
        _require_sha(self.digest, f"tensor {self.name!r} digest")
        _require_str(self.device, f"tensor {self.name!r} device")
        _require(
            isinstance(self.nonfinite_count, int)
            and not isinstance(self.nonfinite_count, bool)
            and self.nonfinite_count >= 0,
            f"tensor {self.name!r} nonfinite_count must be a non-negative integer",
        )
        _require(
            self.nonfinite_count == 0,
            f"tensor {self.name!r} contains {self.nonfinite_count} non-finite value(s)",
        )
        if self.mask is not None:
            object.__setattr__(
                self, "mask", _freeze_json_mapping(self.mask, f"tensor {self.name!r} mask")
            )

    @classmethod
    def from_tensor(
        cls,
        tensor: torch.Tensor,
        *,
        name: str,
        role: str,
        layout: str,
        mask: Mapping[str, Any] | None = None,
        device: str | None = None,
    ) -> "TensorRecord":
        _require(isinstance(tensor, torch.Tensor), "from_tensor expects a torch.Tensor")
        cpu = dense_cpu_tensor(tensor)
        if cpu.is_floating_point() or cpu.is_complex():
            nonfinite_count = int((~torch.isfinite(cpu)).sum().item())
        else:
            nonfinite_count = 0
        return cls(
            name=name,
            role=role,
            dtype=str(cpu.dtype).replace("torch.", ""),
            shape=tuple(int(dim) for dim in cpu.shape),
            layout=layout,
            digest=tensor_digest(cpu, layout=layout),
            device=device if device is not None else str(tensor.device),
            mask=mask,
            nonfinite_count=nonfinite_count,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "layout": self.layout,
            "digest": self.digest,
            "device": self.device,
            "mask": _plain_json(self.mask) if self.mask is not None else None,
            "nonfinite_count": self.nonfinite_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str = "tensor") -> "TensorRecord":
        _check_fields(
            data,
            fields=(
                "name",
                "role",
                "dtype",
                "shape",
                "layout",
                "digest",
                "device",
                "mask",
                "nonfinite_count",
            ),
            context=context,
        )
        shape = data["shape"]
        _require(
            isinstance(shape, (list, tuple))
            and all(
                isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
            ),
            f"{context}.shape must contain non-negative integers",
        )
        mask = data["mask"]
        _require(
            mask is None or isinstance(mask, Mapping), f"{context}.mask must be a mapping or null"
        )
        return cls(
            name=data["name"],
            role=data["role"],
            dtype=data["dtype"],
            shape=tuple(shape),
            layout=data["layout"],
            digest=data["digest"],
            device=data["device"],
            mask=mask,
            nonfinite_count=data["nonfinite_count"],
        )


@dataclass(frozen=True)
class StreamSchedulerState:
    """Per-stream scheduler cursor and timestep state."""

    stream: str
    cursor: int
    timestep: float
    sigma: float

    def __post_init__(self) -> None:
        _require(
            isinstance(self.stream, str) and self.stream in {"video", "audio"},
            f"invalid scheduler stream {self.stream!r}",
        )
        _require_int(self.cursor, f"{self.stream} scheduler cursor")
        timestep = _require_number(self.timestep, f"{self.stream} scheduler timestep")
        sigma = _require_number(self.sigma, f"{self.stream} scheduler sigma")
        object.__setattr__(self, "timestep", timestep)
        object.__setattr__(self, "sigma", sigma)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream": self.stream,
            "cursor": self.cursor,
            "timestep": self.timestep,
            "sigma": self.sigma,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "StreamSchedulerState":
        _check_fields(data, fields=("stream", "cursor", "timestep", "sigma"), context=context)
        return cls(
            stream=data["stream"],
            cursor=data["cursor"],
            timestep=data["timestep"],
            sigma=data["sigma"],
        )


@dataclass(frozen=True)
class BranchTrace:
    """Raw velocity outputs for one CFG branch."""

    name: str
    video_velocity: TensorRecord
    audio_velocity: TensorRecord

    def __post_init__(self) -> None:
        _require(self.name in BRANCH_NAMES, f"invalid branch name {self.name!r}")
        for field_name in ("video_velocity", "audio_velocity"):
            tensor = getattr(self, field_name)
            _require(
                isinstance(tensor, TensorRecord),
                f"branch {self.name!r} {field_name} must be a TensorRecord",
            )
            _require(
                tensor.role == field_name,
                f"branch {self.name!r} {field_name} role must be {field_name!r}, "
                f"got {tensor.role!r}",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "video_velocity": self.video_velocity.to_dict(),
            "audio_velocity": self.audio_velocity.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "BranchTrace":
        _check_fields(
            data,
            fields=("name", "video_velocity", "audio_velocity"),
            context=context,
        )
        _require(
            isinstance(data["video_velocity"], Mapping),
            f"{context}.video_velocity must be a mapping",
        )
        _require(
            isinstance(data["audio_velocity"], Mapping),
            f"{context}.audio_velocity must be a mapping",
        )
        return cls(
            name=data["name"],
            video_velocity=TensorRecord.from_dict(
                data["video_velocity"], context=f"{context}.video_velocity"
            ),
            audio_velocity=TensorRecord.from_dict(
                data["audio_velocity"], context=f"{context}.audio_velocity"
            ),
        )


@dataclass(frozen=True)
class StepTrace:
    """One denoising step over both streams and CFG branches."""

    step: int
    video_scheduler: StreamSchedulerState
    audio_scheduler: StreamSchedulerState
    video_latent: TensorRecord
    audio_latent: TensorRecord
    branches: Mapping[str, BranchTrace]
    guided_video_velocity: TensorRecord
    guided_audio_velocity: TensorRecord
    next_video_latent: TensorRecord
    next_audio_latent: TensorRecord
    digest: str = _ZERO_DIGEST

    def __post_init__(self) -> None:
        _require_int(self.step, "step index")
        _require(
            isinstance(self.video_scheduler, StreamSchedulerState)
            and self.video_scheduler.stream == "video",
            "video_scheduler must be a 'video' StreamSchedulerState",
        )
        _require(
            isinstance(self.audio_scheduler, StreamSchedulerState)
            and self.audio_scheduler.stream == "audio",
            "audio_scheduler must be an 'audio' StreamSchedulerState",
        )
        for name in (
            "video_latent",
            "audio_latent",
            "guided_video_velocity",
            "guided_audio_velocity",
            "next_video_latent",
            "next_audio_latent",
        ):
            tensor = getattr(self, name)
            _require(
                isinstance(tensor, TensorRecord),
                f"{name} must be a TensorRecord",
            )
            _require(
                tensor.role == name,
                f"{name} role must be {name!r}, got {tensor.role!r}",
            )
        _require(isinstance(self.branches, Mapping), "branches must be a mapping")
        _require(bool(self.branches), "branches must not be empty")
        unknown_branches = sorted(set(self.branches) - set(BRANCH_NAMES))
        _require(
            not unknown_branches,
            f"branches must be a non-empty subset of {list(BRANCH_NAMES)}, "
            f"got {sorted(self.branches)}",
        )
        for name, branch in self.branches.items():
            _require(
                isinstance(branch, BranchTrace) and branch.name == name,
                f"branch {name!r} does not match its key",
            )
        object.__setattr__(self, "branches", MappingProxyType(dict(self.branches)))
        _require_sha(self.digest, f"step {self.step} digest")

    def _payload_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "video_scheduler": self.video_scheduler.to_dict(),
            "audio_scheduler": self.audio_scheduler.to_dict(),
            "video_latent": self.video_latent.to_dict(),
            "audio_latent": self.audio_latent.to_dict(),
            "branches": {name: self.branches[name].to_dict() for name in sorted(self.branches)},
            "guided_video_velocity": self.guided_video_velocity.to_dict(),
            "guided_audio_velocity": self.guided_audio_velocity.to_dict(),
            "next_video_latent": self.next_video_latent.to_dict(),
            "next_audio_latent": self.next_audio_latent.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_dict()
        payload["digest"] = self.digest
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str) -> "StepTrace":
        _check_fields(
            data,
            fields=(
                "step",
                "video_scheduler",
                "audio_scheduler",
                "video_latent",
                "audio_latent",
                "branches",
                "guided_video_velocity",
                "guided_audio_velocity",
                "next_video_latent",
                "next_audio_latent",
                "digest",
            ),
            context=context,
        )
        _require(isinstance(data["branches"], Mapping), f"{context}.branches must be a mapping")
        branches = {}
        for name, branch_data in data["branches"].items():
            _require(
                isinstance(branch_data, Mapping), f"{context}.branches[{name!r}] must be a mapping"
            )
            branches[str(name)] = BranchTrace.from_dict(
                branch_data, context=f"{context}.branches[{name!r}]"
            )
        for field_name in (
            "video_scheduler",
            "audio_scheduler",
            "video_latent",
            "audio_latent",
            "guided_video_velocity",
            "guided_audio_velocity",
            "next_video_latent",
            "next_audio_latent",
        ):
            _require(
                isinstance(data[field_name], Mapping), f"{context}.{field_name} must be a mapping"
            )
        return cls(
            step=data["step"],
            video_scheduler=StreamSchedulerState.from_dict(
                data["video_scheduler"], context=f"{context}.video_scheduler"
            ),
            audio_scheduler=StreamSchedulerState.from_dict(
                data["audio_scheduler"], context=f"{context}.audio_scheduler"
            ),
            video_latent=TensorRecord.from_dict(
                data["video_latent"], context=f"{context}.video_latent"
            ),
            audio_latent=TensorRecord.from_dict(
                data["audio_latent"], context=f"{context}.audio_latent"
            ),
            branches=MappingProxyType(branches),
            guided_video_velocity=TensorRecord.from_dict(
                data["guided_video_velocity"], context=f"{context}.guided_video_velocity"
            ),
            guided_audio_velocity=TensorRecord.from_dict(
                data["guided_audio_velocity"], context=f"{context}.guided_audio_velocity"
            ),
            next_video_latent=TensorRecord.from_dict(
                data["next_video_latent"], context=f"{context}.next_video_latent"
            ),
            next_audio_latent=TensorRecord.from_dict(
                data["next_audio_latent"], context=f"{context}.next_audio_latent"
            ),
            digest=data["digest"],
        )


@dataclass(frozen=True)
class AdapterProvenance:
    """Adapter identity and merge mode attached to a run trace."""

    kind: str
    base_digest: str
    adapter_digest: str | None
    rank: int | None
    alpha: float | None
    scale: float | None
    merge_mode: str
    target_modules: tuple[str, ...]

    def __post_init__(self) -> None:
        _require(
            isinstance(self.kind, str) and self.kind in {"base", "lora"},
            f"invalid adapter kind {self.kind!r}",
        )
        _require_sha(self.base_digest, "adapter base_digest")
        _require(
            isinstance(self.merge_mode, str) and self.merge_mode in SUPPORTED_MERGE_MODES,
            f"invalid adapter merge_mode {self.merge_mode!r}",
        )
        _require(
            isinstance(self.target_modules, tuple)
            and all(isinstance(item, str) and bool(item) for item in self.target_modules),
            "adapter target_modules must be a tuple of non-empty strings",
        )
        if self.kind == "base":
            _require(self.merge_mode == "base", "base adapter requires merge_mode='base'")
            _require(self.adapter_digest is None, "base adapter must not set adapter_digest")
            _require(self.rank is None, "base adapter must not set rank")
            _require(self.alpha is None, "base adapter must not set alpha")
            _require(self.scale is None, "base adapter must not set scale")
            _require(not self.target_modules, "base adapter must not set target_modules")
            return
        _require(
            self.merge_mode in {"fused", "unmerged"},
            "LoRA adapter merge_mode must be 'fused' or 'unmerged'",
        )
        _require_sha(self.adapter_digest, "adapter adapter_digest")
        _require_int(self.rank, "adapter rank", minimum=1)
        alpha = _require_number(self.alpha, "adapter alpha", positive=True)
        scale = _require_number(self.scale, "adapter scale", positive=True)
        _require(bool(self.target_modules), "LoRA adapter must list target_modules")
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "scale", scale)

    @classmethod
    def base(cls, base_digest: str) -> "AdapterProvenance":
        return cls(
            kind="base",
            base_digest=base_digest,
            adapter_digest=None,
            rank=None,
            alpha=None,
            scale=None,
            merge_mode="base",
            target_modules=(),
        )

    @classmethod
    def lora(
        cls,
        *,
        base_digest: str,
        adapter_digest: str,
        rank: int,
        alpha: float,
        scale: float,
        merge_mode: str,
        target_modules: Sequence[str],
    ) -> "AdapterProvenance":
        _require(
            not isinstance(target_modules, str),
            "adapter target_modules must be a sequence of module names, not a string",
        )
        return cls(
            kind="lora",
            base_digest=base_digest,
            adapter_digest=adapter_digest,
            rank=rank,
            alpha=alpha,
            scale=scale,
            merge_mode=merge_mode,
            target_modules=tuple(target_modules),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "base_digest": self.base_digest,
            "adapter_digest": self.adapter_digest,
            "rank": self.rank,
            "alpha": self.alpha,
            "scale": self.scale,
            "merge_mode": self.merge_mode,
            "target_modules": list(self.target_modules),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str = "adapter") -> "AdapterProvenance":
        _check_fields(
            data,
            fields=(
                "kind",
                "base_digest",
                "adapter_digest",
                "rank",
                "alpha",
                "scale",
                "merge_mode",
                "target_modules",
            ),
            context=context,
        )
        target_modules = data["target_modules"]
        _require(
            isinstance(target_modules, (list, tuple)),
            f"{context}.target_modules must be a list",
        )
        return cls(
            kind=data["kind"],
            base_digest=data["base_digest"],
            adapter_digest=data["adapter_digest"],
            rank=data["rank"],
            alpha=data["alpha"],
            scale=data["scale"],
            merge_mode=data["merge_mode"],
            target_modules=tuple(target_modules),
        )


@dataclass(frozen=True)
class EvidenceTrace:
    """A full traced run with chained per-step and trace digests."""

    run_id: str
    profile: str
    checkpoint_digest: str
    component_digests: Mapping[str, str]
    code_revision: str
    device: str
    driver: str
    dtype: str
    attention_route: str
    deterministic_flags: Mapping[str, bool]
    scheduler_config: Mapping[str, Any]
    initial_rng_state: Mapping[str, Any]
    inputs: tuple[TensorRecord, ...]
    adapter: AdapterProvenance
    steps: tuple[StepTrace, ...]
    schema_version: str = TRACE_SCHEMA_VERSION
    digest: str = _ZERO_DIGEST

    def __post_init__(self) -> None:
        _require(
            self.schema_version == TRACE_SCHEMA_VERSION,
            f"unsupported trace schema_version {self.schema_version!r}, "
            f"expected {TRACE_SCHEMA_VERSION!r}",
        )
        for field_name in (
            "component_digests",
            "deterministic_flags",
            "scheduler_config",
            "initial_rng_state",
        ):
            frozen = _freeze_json_mapping(getattr(self, field_name), field_name)
            object.__setattr__(self, field_name, frozen)
        _require_str(self.run_id, "run_id")
        _require_str(self.profile, "profile")
        _require_sha(self.checkpoint_digest, "checkpoint_digest")
        _require(bool(self.component_digests), "component_digests must not be empty")
        _require(bool(self.deterministic_flags), "deterministic_flags must not be empty")
        _require(bool(self.scheduler_config), "scheduler_config must not be empty")
        _require(bool(self.initial_rng_state), "initial_rng_state must not be empty")
        for name, digest in self.component_digests.items():
            _require_sha(digest, f"component_digests[{name!r}]")
        _require_str(self.code_revision, "code_revision")
        _require_str(self.device, "device")
        _require_str(self.driver, "driver")
        _require(
            isinstance(self.dtype, str) and self.dtype in SUPPORTED_DTYPES,
            f"unsupported run dtype {self.dtype!r}",
        )
        _require_str(self.attention_route, "attention_route")
        _require(
            all(isinstance(value, bool) for value in self.deterministic_flags.values()),
            "deterministic_flags values must be booleans",
        )
        _require(isinstance(self.inputs, tuple), "inputs must be a tuple of TensorRecord")
        _require(bool(self.inputs), "inputs must not be empty")
        for tensor in self.inputs:
            _require(isinstance(tensor, TensorRecord), "inputs entries must be TensorRecord")
        _require(isinstance(self.adapter, AdapterProvenance), "adapter must be AdapterProvenance")
        _require(
            isinstance(self.steps, tuple) and bool(self.steps),
            "steps must be a non-empty tuple of StepTrace",
        )
        for step in self.steps:
            _require(isinstance(step, StepTrace), "steps entries must be StepTrace")
        indices = tuple(step.step for step in self.steps)
        expected = tuple(range(len(self.steps)))
        _require(
            indices == expected,
            f"steps must be ordered with contiguous indices {expected}, got {indices}",
        )
        for stream in ("video", "audio"):
            cursors = tuple(getattr(step, f"{stream}_scheduler").cursor for step in self.steps)
            _require(
                cursors == expected,
                f"{stream} scheduler cursors must match step indices {expected}, got {cursors}",
            )
        branch_sets = {frozenset(step.branches) for step in self.steps}
        _require(
            len(branch_sets) == 1,
            f"all steps must contain the same branch set, "
            f"got {sorted(tuple(sorted(names)) for names in branch_sets)}",
        )
        _require_sha(self.digest, "trace digest")

    def _header_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "profile": self.profile,
            "checkpoint_digest": self.checkpoint_digest,
            "component_digests": dict(sorted(self.component_digests.items())),
            "code_revision": self.code_revision,
            "device": self.device,
            "driver": self.driver,
            "dtype": self.dtype,
            "attention_route": self.attention_route,
            "deterministic_flags": dict(sorted(self.deterministic_flags.items())),
            "scheduler_config": _plain_json(self.scheduler_config),
            "initial_rng_state": _plain_json(self.initial_rng_state),
            "inputs": [tensor.to_dict() for tensor in self.inputs],
            "adapter": self.adapter.to_dict(),
        }

    def _payload_dict(self) -> dict[str, Any]:
        payload = self._header_dict()
        payload["steps"] = [step.to_dict() for step in self.steps]
        return payload

    def _compute_digest(self) -> str:
        return _sha256_text(_canonical_json(self._payload_dict()))

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_dict()
        payload["digest"] = self.digest
        return payload

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def validate(self) -> None:
        previous = TRACE_CHAIN_SEED
        for step in self.steps:
            expected_step = _sha256_text(f"{previous}\n{_canonical_json(step._payload_dict())}")
            if step.digest != expected_step:
                raise EvidenceError(
                    f"corrupted digest for step {step.step}: expected {expected_step}, "
                    f"got {step.digest}"
                )
            previous = expected_step
        expected_trace = self._compute_digest()
        if self.digest != expected_trace:
            raise EvidenceError(
                f"corrupted trace digest: expected {expected_trace}, got {self.digest}"
            )

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        profile: str,
        checkpoint_digest: str,
        component_digests: Mapping[str, str],
        code_revision: str,
        device: str,
        driver: str,
        dtype: str,
        attention_route: str,
        deterministic_flags: Mapping[str, bool],
        scheduler_config: Mapping[str, Any],
        initial_rng_state: Mapping[str, Any],
        inputs: Sequence[TensorRecord],
        adapter: AdapterProvenance,
        steps: Sequence[StepTrace],
    ) -> "EvidenceTrace":
        sealed_steps: list[StepTrace] = []
        previous = TRACE_CHAIN_SEED
        for step in steps:
            _require(isinstance(step, StepTrace), "create steps must be StepTrace instances")
            digest = _sha256_text(f"{previous}\n{_canonical_json(step._payload_dict())}")
            sealed = replace(step, digest=digest)
            sealed_steps.append(sealed)
            previous = digest
        trace = cls(
            run_id=run_id,
            profile=profile,
            checkpoint_digest=checkpoint_digest,
            component_digests=component_digests,
            code_revision=code_revision,
            device=device,
            driver=driver,
            dtype=dtype,
            attention_route=attention_route,
            deterministic_flags=deterministic_flags,
            scheduler_config=scheduler_config,
            initial_rng_state=initial_rng_state,
            inputs=tuple(inputs),
            adapter=adapter,
            steps=tuple(sealed_steps),
            digest=_ZERO_DIGEST,
        )
        trace = replace(trace, digest=trace._compute_digest())
        trace.validate()
        return trace

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, validate: bool = True) -> "EvidenceTrace":
        trace_fields = (
            "schema_version",
            "run_id",
            "profile",
            "checkpoint_digest",
            "component_digests",
            "code_revision",
            "device",
            "driver",
            "dtype",
            "attention_route",
            "deterministic_flags",
            "scheduler_config",
            "initial_rng_state",
            "inputs",
            "adapter",
            "steps",
            "digest",
        )
        _check_fields(data, fields=trace_fields, context="trace")
        for field_name in (
            "component_digests",
            "deterministic_flags",
            "scheduler_config",
            "initial_rng_state",
            "adapter",
        ):
            _require(isinstance(data[field_name], Mapping), f"trace.{field_name} must be a mapping")
        _require(isinstance(data["inputs"], list), "trace.inputs must be a list")
        _require(isinstance(data["steps"], list), "trace.steps must be a list")
        inputs = tuple(
            TensorRecord.from_dict(entry, context=f"trace.inputs[{index}]")
            for index, entry in enumerate(data["inputs"])
        )
        steps = tuple(
            StepTrace.from_dict(entry, context=f"trace.steps[{index}]")
            for index, entry in enumerate(data["steps"])
        )
        trace = cls(
            schema_version=data["schema_version"],
            run_id=data["run_id"],
            profile=data["profile"],
            checkpoint_digest=data["checkpoint_digest"],
            component_digests=data["component_digests"],
            code_revision=data["code_revision"],
            device=data["device"],
            driver=data["driver"],
            dtype=data["dtype"],
            attention_route=data["attention_route"],
            deterministic_flags=data["deterministic_flags"],
            scheduler_config=data["scheduler_config"],
            initial_rng_state=data["initial_rng_state"],
            inputs=inputs,
            adapter=AdapterProvenance.from_dict(data["adapter"]),
            steps=steps,
            digest=data["digest"],
        )
        if validate:
            trace.validate()
        return trace

    @classmethod
    def from_json_text(cls, text: str, *, validate: bool = True) -> "EvidenceTrace":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise EvidenceError(f"invalid trace JSON: {exc}") from exc
        return cls.from_dict(data, validate=validate)
