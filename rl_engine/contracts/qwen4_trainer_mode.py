# SPDX-License-Identifier: Apache-2.0
"""QW4-38: WS2 trainer mode and per-token policy version contract for Qwen4-35B-A3B."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from rl_engine.contracts.numerical import ContractResolveError

_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class TrainerMode(str, Enum):
    SYNC_COLOCATE = "sync_colocate"
    COLOCATE_ASYNC = "colocate_async"
    OFF_POLICY = "off_policy"


@dataclass(frozen=True)
class TrainerModePolicy:
    strict_gate_eligible: bool
    requires_single_version_per_sample: bool
    requires_per_token_policy_version: bool


POLICIES: dict[TrainerMode, TrainerModePolicy] = {
    TrainerMode.SYNC_COLOCATE: TrainerModePolicy(
        strict_gate_eligible=True,
        requires_single_version_per_sample=True,
        requires_per_token_policy_version=False,
    ),
    TrainerMode.COLOCATE_ASYNC: TrainerModePolicy(
        strict_gate_eligible=False,
        requires_single_version_per_sample=False,
        requires_per_token_policy_version=True,
    ),
    TrainerMode.OFF_POLICY: TrainerModePolicy(
        strict_gate_eligible=False,
        requires_single_version_per_sample=False,
        requires_per_token_policy_version=True,
    ),
}


def _require_non_neg_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ContractResolveError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ContractResolveError(f"{name} must be a boolean, got {value!r}")
    return value


def _require_sequence(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray, memoryview)):
        raise ContractResolveError(f"{name} must be a sequence, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class SamplePolicyVersions:
    """Per-token policy version provenance aligned with a sample's active token mask."""

    sample_id: str
    token_policy_versions: tuple[int | None, ...]
    active_mask: tuple[bool, ...]
    _unique_active_versions: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ContractResolveError("sample_id must be a non-empty string")
        versions = tuple(_require_sequence(self.token_policy_versions, "token_policy_versions"))
        mask = tuple(_require_sequence(self.active_mask, "active_mask"))
        object.__setattr__(self, "token_policy_versions", versions)
        object.__setattr__(self, "active_mask", mask)

        if not versions or len(versions) != len(mask):
            raise ContractResolveError(
                f"sample {self.sample_id!r}: token_policy_versions ({len(versions)}) "
                f"and active_mask ({len(mask)}) must be non-empty and equal length"
            )
        unique_versions: list[int] = []
        for idx, (ver, active) in enumerate(zip(versions, mask, strict=True)):
            _require_bool(active, f"sample {self.sample_id!r} active_mask[{idx}]")
            if active:
                version = _require_non_neg_int(
                    ver, f"sample {self.sample_id!r} token_policy_versions[{idx}]"
                )
                if unique_versions and version < unique_versions[-1]:
                    raise ContractResolveError(
                        f"sample {self.sample_id!r} active policy versions must be non-decreasing "
                        f"at token {idx}: {unique_versions[-1]} -> {version}"
                    )
                if not unique_versions or version != unique_versions[-1]:
                    unique_versions.append(version)
            elif ver is not None and (type(ver) is not int or ver != -1):
                raise ContractResolveError(
                    f"sample {self.sample_id!r} inactive token_policy_versions[{idx}] "
                    f"must be None or -1, got {ver!r}"
                )
        if not unique_versions:
            raise ContractResolveError(
                f"sample {self.sample_id!r}: active_mask must contain at least one active token"
            )
        object.__setattr__(self, "_unique_active_versions", tuple(unique_versions))

    @classmethod
    def uniform(
        cls,
        sample_id: str,
        num_tokens: int,
        weight_version: int,
        active_mask: Sequence[bool] | None = None,
    ) -> SamplePolicyVersions:
        _require_non_neg_int(weight_version, "weight_version")
        if type(num_tokens) is not int or num_tokens <= 0:
            raise ContractResolveError(f"num_tokens must be a positive integer, got {num_tokens!r}")
        if active_mask is None:
            mask = (True,) * num_tokens
        else:
            mask = tuple(_require_sequence(active_mask, "active_mask"))
            if len(mask) != num_tokens:
                raise ContractResolveError(
                    f"active_mask length ({len(mask)}) must match num_tokens ({num_tokens})"
                )
        # __post_init__ validates every mask element without invoking its truth operator.
        versions = tuple(weight_version if active is True else None for active in mask)
        return cls(sample_id=sample_id, token_policy_versions=versions, active_mask=mask)

    @property
    def active_versions(self) -> tuple[int, ...]:
        return tuple(
            v
            for v, active in zip(self.token_policy_versions, self.active_mask, strict=True)
            if active and v is not None
        )

    @property
    def unique_active_versions(self) -> tuple[int, ...]:
        return self._unique_active_versions

    @property
    def is_single_version(self) -> bool:
        return len(self._unique_active_versions) == 1

    @property
    def single_version(self) -> int:
        versions = self._unique_active_versions
        if len(versions) != 1:
            raise ContractResolveError(
                f"sample {self.sample_id!r} has multiple active policy versions: {versions}"
            )
        return versions[0]

    def max_staleness(self, actor_weight_version: int) -> int:
        _require_non_neg_int(actor_weight_version, "actor_weight_version")
        if actor_weight_version < self._unique_active_versions[-1]:
            raise ContractResolveError(
                f"sample {self.sample_id!r} has active policy versions newer than "
                f"actor_weight_version {actor_weight_version}: {self._unique_active_versions}"
            )
        return actor_weight_version - self._unique_active_versions[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "token_policy_versions": list(self.token_policy_versions),
            "active_mask": list(self.active_mask),
            "unique_active_versions": list(self.unique_active_versions),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SamplePolicyVersions:
        if not isinstance(data, Mapping):
            raise ContractResolveError("sample policy version entry must be a mapping")
        for key in ("sample_id", "token_policy_versions", "active_mask"):
            if key not in data:
                raise ContractResolveError(f"sample entry missing required key {key!r}")
        sample = cls(
            sample_id=data["sample_id"],
            token_policy_versions=data["token_policy_versions"],
            active_mask=data["active_mask"],
        )
        if "unique_active_versions" in data:
            claimed = _require_sequence(data["unique_active_versions"], "unique_active_versions")
            resolved = list(sample.unique_active_versions)
            if list(claimed) != resolved or any(type(v) is not int for v in claimed):
                raise ContractResolveError(
                    f"sample {sample.sample_id!r}: claimed unique_active_versions "
                    f"{claimed!r} != resolved {resolved!r}"
                )
        return sample


@dataclass(frozen=True)
class TrainerModeBatchContract:
    """WS2 trainer mode and weight-version provenance for one rollout/actor batch."""

    mode: TrainerMode
    actor_weight_version: int
    rollout_weight_version: int
    refit_acked: bool
    samples: tuple[SamplePolicyVersions, ...]
    backend: str = "cuda"
    actor_weight_sha256: str | None = None
    rollout_weight_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, TrainerMode):
            if not isinstance(self.mode, str):
                raise ContractResolveError(f"unknown trainer mode: {self.mode!r}")
            try:
                object.__setattr__(self, "mode", TrainerMode(self.mode))
            except ValueError as exc:
                raise ContractResolveError(f"unknown trainer mode: {self.mode!r}") from exc
        _require_non_neg_int(self.actor_weight_version, "actor_weight_version")
        _require_non_neg_int(self.rollout_weight_version, "rollout_weight_version")
        _require_bool(self.refit_acked, "refit_acked")
        if self.backend not in ("cuda", "rocm"):
            raise ContractResolveError(f"backend must be 'cuda' or 'rocm', got {self.backend!r}")
        for field_name, digest in (
            ("actor_weight_sha256", self.actor_weight_sha256),
            ("rollout_weight_sha256", self.rollout_weight_sha256),
        ):
            if digest is not None and (
                not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest)
            ):
                raise ContractResolveError(
                    f"{field_name} must be a 64-character lowercase hex digest"
                )

        samples = tuple(_require_sequence(self.samples, "samples"))
        object.__setattr__(self, "samples", samples)
        if not samples:
            raise ContractResolveError("samples must be non-empty")
        seen_ids: set[str] = set()
        for sample in samples:
            if not isinstance(sample, SamplePolicyVersions):
                raise ContractResolveError("all entries in samples must be SamplePolicyVersions")
            if sample.sample_id in seen_ids:
                raise ContractResolveError(f"duplicate sample_id: {sample.sample_id!r}")
            seen_ids.add(sample.sample_id)

        if self.mode is TrainerMode.SYNC_COLOCATE:
            self._validate_sync_colocate()
        else:
            self._validate_async_versions()

    def _validate_sync_colocate(self) -> None:
        if not self.refit_acked:
            raise ContractResolveError("sync_colocate requires refit_acked=True")
        if self.actor_weight_sha256 is None or self.rollout_weight_sha256 is None:
            raise ContractResolveError(
                "sync_colocate requires actor_weight_sha256 and rollout_weight_sha256"
            )
        if self.actor_weight_sha256 != self.rollout_weight_sha256:
            raise ContractResolveError("sync_colocate actor and rollout weight digests differ")
        if self.actor_weight_version != self.rollout_weight_version:
            raise ContractResolveError(
                f"sync_colocate requires actor_weight_version ({self.actor_weight_version}) == "
                f"rollout_weight_version ({self.rollout_weight_version})"
            )
        for sample in self.samples:
            ver = sample.single_version
            if ver != self.actor_weight_version:
                raise ContractResolveError(
                    f"sync_colocate sample {sample.sample_id!r} version {ver} != "
                    f"actor_weight_version {self.actor_weight_version}"
                )

    def _validate_async_versions(self) -> None:
        if self.rollout_weight_version > self.actor_weight_version:
            raise ContractResolveError(
                f"{self.mode.value} requires rollout_weight_version "
                f"({self.rollout_weight_version}) <= actor_weight_version "
                f"({self.actor_weight_version})"
            )
        for sample in self.samples:
            if sample.unique_active_versions[-1] > self.rollout_weight_version:
                future = [
                    v for v in sample.unique_active_versions if v > self.rollout_weight_version
                ]
                raise ContractResolveError(
                    f"{self.mode.value} sample {sample.sample_id!r} has token policy versions "
                    f"{future} newer than rollout_weight_version {self.rollout_weight_version}"
                )

    @property
    def policy(self) -> TrainerModePolicy:
        return POLICIES[self.mode]

    @property
    def max_token_staleness(self) -> int:
        return max(s.max_staleness(self.actor_weight_version) for s in self.samples)

    @property
    def unique_batch_versions(self) -> tuple[int, ...]:
        return tuple(sorted({v for s in self.samples for v in s.unique_active_versions}))

    def check_gate(self, *, strict: bool = False, max_staleness: int | None = None) -> None:
        """Apply caller policy. The optional limit is inclusive and never read from the batch."""
        _require_bool(strict, "strict")
        if max_staleness is not None:
            _require_non_neg_int(max_staleness, "max_staleness")
            observed = self.max_token_staleness
            if observed > max_staleness:
                raise ContractResolveError(
                    f"token staleness {observed} exceeds max_staleness {max_staleness}"
                )
        if strict and not self.policy.strict_gate_eligible:
            raise ContractResolveError(
                f"trainer mode {self.mode.value!r} is ineligible for strict zero-mismatch gates; "
                f"strict gates require {TrainerMode.SYNC_COLOCATE.value!r} "
                f"(batch versions={list(self.unique_batch_versions)}, "
                f"max_staleness={self.max_token_staleness})"
            )
        if strict:
            self._validate_sync_colocate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "actor_weight_version": self.actor_weight_version,
            "rollout_weight_version": self.rollout_weight_version,
            "refit_acked": self.refit_acked,
            "backend": self.backend,
            "actor_weight_sha256": self.actor_weight_sha256,
            "rollout_weight_sha256": self.rollout_weight_sha256,
            "strict_gate_eligible": self.policy.strict_gate_eligible,
            "unique_batch_versions": list(self.unique_batch_versions),
            "max_token_staleness": self.max_token_staleness,
            "samples": [s.to_dict() for s in self.samples],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainerModeBatchContract:
        if not isinstance(data, Mapping):
            raise ContractResolveError("trainer mode contract must be a mapping")
        if "weight_sha256" in data:
            raise ContractResolveError(
                "legacy weight_sha256 is ambiguous. Provide actor_weight_sha256 "
                "and rollout_weight_sha256"
            )
        required = (
            "mode",
            "actor_weight_version",
            "rollout_weight_version",
            "refit_acked",
            "backend",
            "samples",
        )
        for key in required:
            if key not in data:
                raise ContractResolveError(f"trainer mode contract missing required key {key!r}")
        if "trainer_mode" in data and (
            not isinstance(data["trainer_mode"], str)
            or not isinstance(data["mode"], str)
            or data["trainer_mode"] != data["mode"]
        ):
            raise ContractResolveError("trainer_mode and mode disagree")
        raw_samples = _require_sequence(data["samples"], "samples")
        contract = cls(
            mode=data["mode"],
            actor_weight_version=data["actor_weight_version"],
            rollout_weight_version=data["rollout_weight_version"],
            refit_acked=data["refit_acked"],
            samples=tuple(SamplePolicyVersions.from_dict(s) for s in raw_samples),
            backend=data["backend"],
            actor_weight_sha256=data.get("actor_weight_sha256"),
            rollout_weight_sha256=data.get("rollout_weight_sha256"),
        )
        resolved = contract.to_dict()
        for label in ("strict_gate_eligible", "unique_batch_versions", "max_token_staleness"):
            if label not in data:
                continue
            claimed, expected = data[label], resolved[label]
            if isinstance(expected, list):
                ok = (
                    isinstance(claimed, list)
                    and len(claimed) == len(expected)
                    and all(
                        type(c) is type(e) and c == e
                        for c, e in zip(claimed, expected, strict=True)
                    )
                )
            else:
                ok = type(claimed) is type(expected) and claimed == expected
            if not ok:
                raise ContractResolveError(f"{label}: claimed {claimed!r}, resolved {expected!r}")
        return contract


def validate_strict_trainer_mode(
    payload: TrainerModeBatchContract | Mapping[str, Any],
) -> TrainerModeBatchContract:
    """Parse (if needed) and enforce the strict synchronous colocate trainer contract."""
    contract = (
        payload
        if isinstance(payload, TrainerModeBatchContract)
        else TrainerModeBatchContract.from_dict(payload)
    )
    contract.check_gate(strict=True)
    return contract
