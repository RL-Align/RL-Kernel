# SPDX-License-Identifier: Apache-2.0
"""QW4-05: classify effective VeOmni/vLLM precision settings before a parity run."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from enum import Enum

from rl_engine.contracts.numerical import ContractResolveError


class Profile(str, Enum):
    BF16_KV_FP4 = "BF16_KV_FP4"
    BF16_KV_FP4_OFF = "BF16_KV_FP4_OFF"
    LOWBIT_ROLLOUT = "LOWBIT_ROLLOUT"
    FP8_INDEXER = "FP8_INDEXER"
    FP8_PLE = "FP8_PLE"
    FP8_CHECKPOINT = "FP8_CHECKPOINT"
    MIXED_APPROX = "MIXED_APPROX"


@dataclass(frozen=True)
class GatePolicy:
    strict_zero_mismatch: bool
    diagnostic_only: bool
    release_gate: bool
    comparison_only: bool


COMPARISON = GatePolicy(False, False, False, True)
POLICIES = {
    Profile.BF16_KV_FP4: GatePolicy(True, False, True, False),
    Profile.BF16_KV_FP4_OFF: GatePolicy(True, True, False, False),
    Profile.LOWBIT_ROLLOUT: COMPARISON,
    Profile.FP8_INDEXER: COMPARISON,
    Profile.FP8_PLE: COMPARISON,
    Profile.FP8_CHECKPOINT: COMPARISON,
    Profile.MIXED_APPROX: COMPARISON,
}

# Native KV-FP4 is an independent on/off setting. These are optional deviations
# from the native weight/indexer/PLE/expert dtypes; two deviations are MIXED_APPROX.
LOW_PRECISION = {
    "qsa_indexer_dtype": (Profile.FP8_INDEXER, ("fp8",)),
    "ple_storage_dtype": (Profile.FP8_PLE, ("fp8",)),
    "checkpoint_format": (Profile.FP8_CHECKPOINT, ("fp8",)),
    "rollout_expert_dtype": (Profile.LOWBIT_ROLLOUT, ("mxfp8", "mxfp4")),
}
AXES = {
    "gdn_state_dtype": ("float32", "bfloat16"),
    "qsa_indexer_dtype": ("bfloat16", *LOW_PRECISION["qsa_indexer_dtype"][1]),
    "ple_storage_dtype": ("bfloat16", *LOW_PRECISION["ple_storage_dtype"][1]),
    "checkpoint_format": ("bf16", *LOW_PRECISION["checkpoint_format"][1]),
}


@dataclass(frozen=True)
class Endpoint:
    """Effective settings; kv_recipe_id identifies clamp/rounding within E4M3 per-16."""

    kv_fp4: bool
    kv_recipe_id: str | None
    gdn_state_dtype: str
    qsa_indexer_dtype: str
    ple_storage_dtype: str
    ple_frozen: bool
    checkpoint_format: str
    weight_sha256: str

    def __post_init__(self) -> None:
        for axis, choices in AXES.items():
            value = getattr(self, axis)
            if value not in choices:
                raise ContractResolveError(f"{axis}: expected one of {choices}, got {value!r}")
        if type(self.kv_fp4) is not bool:
            raise ContractResolveError("kv_fp4 must be a boolean")
        if self.kv_fp4:
            if not isinstance(self.kv_recipe_id, str) or not re.fullmatch(
                r"e4m3-per16/[A-Za-z0-9_.-]+", self.kv_recipe_id
            ):
                raise ContractResolveError("kv_recipe_id must specify e4m3-per16/<arithmetic-id>")
        elif self.kv_recipe_id is not None:
            raise ContractResolveError("kv_recipe_id must be null with kv_fp4 off")
        if self.ple_frozen is not True:
            raise ContractResolveError("ple_frozen must be true")
        if not isinstance(self.weight_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.weight_sha256
        ):
            raise ContractResolveError("weight_sha256 must identify the effective weight snapshot")


@dataclass(frozen=True)
class PrecisionPair:
    train: Endpoint
    rollout: Endpoint
    rollout_expert_dtype: str
    backend: str
    monokernel: str

    def __post_init__(self) -> None:
        if not isinstance(self.train, Endpoint) or not isinstance(self.rollout, Endpoint):
            raise ContractResolveError("train and rollout must be effective endpoint settings")
        if self.backend not in ("cuda", "rocm"):
            raise ContractResolveError(f"backend: {self.backend!r}")
        if self.rollout_expert_dtype not in ("bfloat16", *LOW_PRECISION["rollout_expert_dtype"][1]):
            raise ContractResolveError(f"rollout_expert_dtype: {self.rollout_expert_dtype!r}")
        if self.monokernel not in ("disabled", "verified", "unverified"):
            raise ContractResolveError(f"monokernel: {self.monokernel!r}")
        if self.backend == "cuda" and self.monokernel != "disabled":
            raise ContractResolveError("monokernel is a ROCm rollout setting")

    def differences(self) -> list[str]:
        """Report each mismatched axis with its actual values for first-drift diagnosis."""
        differences = []
        for key in ("kv_fp4", "kv_recipe_id", *AXES, "weight_sha256"):
            train = getattr(self.train, key)
            rollout = getattr(self.rollout, key)
            if train != rollout:
                differences.append(f"{key}: train={train}, rollout={rollout}")
        return differences

    def low_precision_axes(self) -> list[str]:
        axes = []
        for axis, (_, low_dtypes) in LOW_PRECISION.items():
            values: tuple[str, ...]
            if axis == "rollout_expert_dtype":
                values = (self.rollout_expert_dtype,)
            else:
                values = (getattr(self.train, axis), getattr(self.rollout, axis))
            if any(value in low_dtypes for value in values):
                axes.append(axis)
        return axes

    @property
    def profile(self) -> Profile:
        low = self.low_precision_axes()
        if self.differences() or len(low) > 1 or self.monokernel == "unverified":
            return Profile.MIXED_APPROX
        if low:
            return LOW_PRECISION[low[0]][0]
        if self.train.kv_fp4:
            return Profile.BF16_KV_FP4
        return Profile.BF16_KV_FP4_OFF

    @property
    def profile_id(self) -> str:
        """Name low-bit expert, KV-FP4 and GDN state modes; group MIXED_APPROX by to_dict()."""
        state = self.train.gdn_state_dtype
        if state != self.rollout.gdn_state_dtype:
            state = f"{state}_TO_{self.rollout.gdn_state_dtype}"
        name = self.profile.value
        if self.rollout_expert_dtype != "bfloat16":
            name += f"_{self.rollout_expert_dtype.upper()}"
        if self.policy.comparison_only:
            kv = "ON" if self.train.kv_fp4 else "OFF"
            if self.train.kv_fp4 != self.rollout.kv_fp4:
                kv += "_TO_OFF" if self.train.kv_fp4 else "_TO_ON"
            name += f"_KV_FP4_{kv}"
        return f"{name}_GDN_{state.upper()}"

    @property
    def policy(self) -> GatePolicy:
        return POLICIES[self.profile]

    def check_gate(self, *, strict: bool = False, release: bool = False) -> None:
        """Release implies strict; eligibility is not proof of measured bitwise parity."""
        if type(strict) is not bool or type(release) is not bool:
            raise ContractResolveError("strict and release must be boolean gate requests")
        if (strict or release) and self.policy.comparison_only:
            reasons = self.differences() + self.low_precision_axes()
            if self.monokernel == "unverified":
                reasons.append("monokernel: unverified")
            raise ContractResolveError(
                f"{self.profile.value} comparison_only: {', '.join(reasons)}"
            )
        if release and not self.policy.release_gate:
            raise ContractResolveError("kv_fp4 off: diagnostic_only, ineligible for release_gate")

    def to_dict(self) -> dict:
        """Include derived labels so the report can be read without the resolver."""
        return {
            **asdict(self),
            "profile": self.profile.value,
            "profile_id": self.profile_id,
            **asdict(self.policy),
        }

    @classmethod
    def from_dict(cls, data: dict) -> PrecisionPair:
        """Resolve raw settings or revalidate a serialized report, including every claimed gate."""
        if not isinstance(data, dict):
            raise ContractResolveError("precision profile must be an object")
        settings = dict(data)
        labels = {
            key: settings.pop(key)
            for key in (
                "profile",
                "profile_id",
                "strict_zero_mismatch",
                "release_gate",
                "diagnostic_only",
                "comparison_only",
            )
            if key in settings
        }
        try:
            pair = cls(
                train=Endpoint(**settings.pop("train")),
                rollout=Endpoint(**settings.pop("rollout")),
                **settings,
            )
        except (TypeError, KeyError) as exc:
            raise ContractResolveError(f"invalid precision settings: {exc}") from exc
        pair.check_gate(
            strict=labels.get("strict_zero_mismatch", False),
            release=labels.get("release_gate", False),
        )
        resolved = pair.to_dict()
        for key, value in labels.items():
            if type(value) is not type(resolved[key]) or value != resolved[key]:
                reasons = pair.differences() + pair.low_precision_axes()
                raise ContractResolveError(
                    f"{key}: claimed {value!r}, resolved {resolved[key]!r} "
                    f"(kv_fp4={pair.train.kv_fp4}, "
                    f"monokernel={pair.monokernel}, {', '.join(reasons)})"
                )
        return pair
