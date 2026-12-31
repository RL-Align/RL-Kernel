# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Wan dispatch evidence shared by CUDA and ROCm (RFC #1352, row 27)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import InitVar, dataclass, field, fields
from types import MappingProxyType
from typing import Literal

from rl_engine.models.wan.trajectory import TrajectoryMismatch, WanTrajectory, compare_trajectories
from rl_engine.runtime.semantic_registry import (
    JsonRecord,
    canonical_fingerprint,
    freeze_json,
    normalize_dtype,
)


def _identity(label: str, value: str | None) -> str:
    text = str(value).strip() if isinstance(value, str) else ""
    if text.lower() in ("", "unknown", "auto"):
        raise ValueError(f"{label} is required")
    return text


@dataclass(frozen=True)
class WanEnvironment(JsonRecord):
    """Pin the runtime, GPU architecture (sm*/gfx*) and BF16 forward weights."""

    platform: Literal["cuda", "rocm"]
    gpu_arch: str
    software_versions: Mapping[str, str]
    parameter_dtype: str

    def __post_init__(self) -> None:
        arch = _identity("GPU architecture", self.gpu_arch).lower()
        prefix = {"cuda": "sm", "rocm": "gfx"}.get(self.platform)
        if not prefix or not arch.startswith(prefix):
            raise ValueError(f"GPU architecture {arch!r} does not match {self.platform!r}")
        if normalize_dtype(self.parameter_dtype) != "bfloat16":
            raise ValueError("strict Wan forward parameters must be BF16")

        # TorchVersion compares versions semantically. Pin the same text that we fingerprint.
        versions = {"torch": None, self.platform: None, **self.software_versions}
        pinned = {k: _identity(f"{k} version", v) for k, v in versions.items()}
        object.__setattr__(self, "gpu_arch", arch)
        object.__setattr__(self, "parameter_dtype", "bfloat16")
        object.__setattr__(self, "software_versions", MappingProxyType(pinned))


@dataclass(frozen=True)
class WanKernel(JsonRecord):
    """Pin the feature dimensions of one row and the parallel degrees (TP, SP, CFG)."""

    kernel_id: str
    feature_shape: tuple[int, ...]
    dtype: str
    topology: Mapping[str, int]
    compiled: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_shape", tuple(self.feature_shape or ()))
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        object.__setattr__(self, "topology", freeze_json(self.topology))

    def validate(self, name: str) -> None:
        kernel = _identity(f"{name}: kernel ID", self.kernel_id)
        if kernel.lower().rpartition(".")[-1] == "unidentified":
            raise ValueError(f"{name}: unresolved kernel ID")
        if not self.feature_shape or any(type(d) is not int or d <= 0 for d in self.feature_shape):
            raise ValueError(f"{name}: unknown feature shape {self.feature_shape}")
        if self.dtype not in ("bfloat16", "float32"):
            raise ValueError(f"{name}: unsupported dtype {self.dtype}")
        if not self.topology or any(type(n) is not int or n <= 0 for n in self.topology.values()):
            raise ValueError(f"{name}: invalid topology {self.topology}")
        if not isinstance(self.compiled, bool):
            raise ValueError(f"{name}: missing compile state")


@dataclass(frozen=True)
class WanKernelReadback(WanKernel):
    """The kernel selected at the actual launch, after any layout-dependent routing."""

    fallback: bool


# Each launch reports (site, kernel, rows). Batching and CFG packing can change rows.
Launches = Iterator[tuple[str, WanKernelReadback, int]]
RunProvider = Callable[[], tuple[WanEnvironment, Launches]]


@dataclass(frozen=True)
class WanBackendProfile(WanEnvironment):
    """A pinned execution environment with one exact kernel per module path."""

    operators: Mapping[str, WanKernel]

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.operators:
            raise ValueError("a strict Wan profile needs at least one operator")
        for name, op in self.operators.items():
            _identity("Wan operator name", name)
            op.validate(name)
        object.__setattr__(self, "operators", MappingProxyType(dict(self.operators)))

    def compare(
        self, recorded: WanTrajectory, replay: WanTrajectory, provider: RunProvider
    ) -> TrajectoryMismatch | None:
        """Drain the completed replay before trusting even a matching trajectory ID.

        The provider must return this run's environment and every actual launch,
        including repeated sites. A previous readback is only a record of that run.
        """
        current = WanBackendReadback(self, provider)
        if replay.profile_id != current.profile_id:
            return TrajectoryMismatch("profile_id")
        return compare_trajectories(recorded, replay)


@dataclass(frozen=True)
class WanBackendReadback(JsonRecord):
    """Validate every launch and retain per-site row counts outside the profile ID."""

    requested: WanBackendProfile
    provider: InitVar[RunProvider]
    actual: WanBackendProfile = field(init=False)
    call_counts: Mapping[str, int] = field(init=False)
    row_counts: Mapping[str, tuple[int, ...]] = field(init=False)
    profile_id: str = field(init=False)

    def __post_init__(self, provider: RunProvider) -> None:
        environment, launches = provider()
        runtime = {}
        for item in fields(WanEnvironment):
            key = item.name
            wanted, got = getattr(self.requested, key), getattr(environment, key)
            if got != wanted:
                raise ValueError(f"Wan {key} mismatch, requested {wanted!r}, got {got!r}")
            runtime[key] = got

        expected = self.requested.operators
        observed = {}
        row_counts: dict[str, list[int]] = defaultdict(list)
        kernel_fields = fields(WanKernel)
        for name, launch, rows in launches:
            request = expected.get(name)
            if request is None:
                raise ValueError(f"{name}: unexpected Wan operator")
            if isinstance(request, WanKernelReadback):
                raise ValueError(f"{name}: a runtime readback cannot serve as a request")
            if not isinstance(launch, WanKernelReadback):
                raise ValueError(f"{name}: missing runtime kernel readback")
            if launch.fallback is not False:
                raise ValueError(f"{name}: strict execution forbids fallback")
            if type(rows) is not int or rows <= 0:
                raise ValueError(f"{name}: invalid row count {rows!r}")
            launch.validate(name)
            for item in kernel_fields:
                key = item.name
                wanted, got = getattr(request, key), getattr(launch, key)
                if got != wanted:
                    raise ValueError(f"{name}: {key} mismatch, requested {wanted!r}, got {got!r}")
            observed[name] = launch
            row_counts[name].append(rows)

        missing = expected.keys() - observed.keys()
        if missing:
            raise ValueError(f"missing runtime kernel readback for {sorted(missing)}")

        # Keep provider diagnostics in the readback, outside the stable profile ID.
        actual = WanBackendProfile(**runtime, operators=observed)
        identity_fields = fields(WanKernelReadback)
        kernels = {
            name: {item.name: getattr(launch, item.name) for item in identity_fields}
            for name, launch in observed.items()
        }
        digest = canonical_fingerprint({**runtime, "operators": kernels})
        call_counts = {name: len(counts) for name, counts in row_counts.items()}
        object.__setattr__(self, "actual", actual)
        object.__setattr__(self, "call_counts", MappingProxyType(call_counts))
        object.__setattr__(self, "row_counts", freeze_json(row_counts))
        object.__setattr__(self, "profile_id", f"wan-strict-v1:{digest}")
