# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict profile of pi0.5 and the readback of a run (RFC #1538 row 03).

CUDA and ROCm, the engine and the trainer use the same records. A profile approves one kernel for
each operator, and a provider reports for every call what the run requested and what ran.
"""

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

from rl_engine.models.pi05.trajectory import Mismatch, TrajectoryRecord, first_mismatch

# Approved shapes and RLinf's precision map: the dtype of the weights, or of the inputs of an
# operator without weights. Token and image counts are not listed.
OPERATORS: dict[str, tuple[str, set[tuple[int, ...]]]] = {
    # Vision tower, projector, prefix model and action expert. Q, K and V can share one matrix.
    "token_linear": (
        "bfloat16",
        {(1152, 1152), (1152, 3456), (1152, 4304), (4304, 1152), (1152, 2048)}
        | {(2048, 2048), (2048, 256), (2048, 2560), (2048, 16384), (16384, 2048)}
        | {(1024, 2048), (1024, 256), (1024, 2560), (2048, 1024), (1024, 4096), (4096, 1024)},
    ),
    "time_features": ("float32", {(1024,)}),
    # Patch projection, time MLP, action projections, modulation layer and value head.
    "fp32_linear": (
        "float32",
        {(588, 1152), (1024, 1024), (32, 1024), (1024, 32), (1024, 3072)}
        | {(2048, 1024), (1024, 512), (512, 256), (256, 1)},
    ),
    # With the position table.
    "patch_embed": ("float32", {(588, 1152)}),
    "layer_norm": ("bfloat16", {(1152,)}),
    "gelu": ("bfloat16", {(4304,)}),
    "vision_attention": ("bfloat16", {(16, 16, 72)}),
    "rope_table": ("float32", {(256,)}),
    "rope": ("bfloat16", {(256,)}),
    "rms_norm": ("float32", {(2048,)}),
    "adaptive_rms_norm": ("float32", {(1024,)}),
    "gated_gelu": ("bfloat16", {(16384,), (4096,)}),
    "gated_residual": ("bfloat16", {(1024,)}),
    "prefix_attention": ("bfloat16", {(8, 1, 256)}),
    "action_attention": ("bfloat16", {(8, 1, 256)}),
    "flow_sde_step": ("float32", {(10, 32)}),
    "value_pool": ("bfloat16", {(2048,)}),
}


@dataclass(frozen=True)
class OperatorState:
    """``kernel`` is an import path, plus a variant for a shared path, or None if missing.

    ``tf32`` is the setting of the kernel itself, not PyTorch's global one.
    """

    kernel: str | None
    dtype: str
    shape: tuple[int, ...]
    architecture: str
    topology: str
    compiled: bool
    tf32: bool
    prefix_cache: bool


@dataclass(frozen=True)
class OperatorReadback:
    operator: str
    requested: OperatorState
    actual: OperatorState
    fallback: bool


@dataclass(frozen=True)
class StrictProfile:
    """``prefix_cache`` holds the approved states: stored in the rollout, recomputed for scoring."""

    profile_id: str
    kernels: Mapping[str, str]
    architecture: str
    topology: str
    compiled: bool = False
    tf32: bool = False
    prefix_cache: tuple[bool, ...] = (False, True)


def check_run(
    profile: StrictProfile,
    readbacks: Iterable[OperatorReadback],
    operators: Collection[str] = OPERATORS,
) -> None:
    """Reject a state that is not approved or not what was requested, and a missing readback.

    One readback of each operator is enough, so a call that the provider leaves out goes unnoticed.
    A run of a part of the model, or without the value head, names its ``operators``.
    """
    missing = set(operators)
    for readback in readbacks:
        operator = readback.operator
        dtype, shapes = OPERATORS[operator]
        if not profile.kernels[operator]:
            raise ValueError(f"{operator}.kernel: the profile approves none")
        for name, values in (
            ("kernel", {profile.kernels[operator]}),
            ("dtype", {dtype}),
            ("shape", shapes),
            ("architecture", {profile.architecture}),
            ("topology", {profile.topology}),
            ("compiled", {profile.compiled}),
            ("tf32", {profile.tf32}),
            ("prefix_cache", profile.prefix_cache),
        ):
            requested, actual = getattr(readback.requested, name), getattr(readback.actual, name)
            if requested not in values:
                raise ValueError(f"{operator}.{name}: {requested!r} requested, approved {values}")
            if actual != requested:
                raise ValueError(f"{operator}.{name}: {actual!r} ran, {requested!r} requested")
        if readback.fallback:
            raise ValueError(f"{operator}: {readback.requested.kernel} reports a fallback")
        missing.discard(operator)
    if missing:
        raise ValueError(f"no readback of {sorted(missing)}")


class Run(NamedTuple):
    """The record of one side, the provider of its readbacks, and the operators it runs."""

    record: TrajectoryRecord
    provider: Callable[[], Iterable[OperatorReadback]]
    operators: Collection[str] = OPERATORS


def compare_runs(profile: StrictProfile, expected: Run, actual: Run) -> Mismatch | None:
    """Compare two records, but only after both providers have shown a strict run."""
    for run in (expected, actual):
        if run.record.profile_id != profile.profile_id:
            raise ValueError(f"profile {run.record.profile_id!r}, expected {profile.profile_id!r}")
        check_run(profile, run.provider(), run.operators)
    return first_mismatch(expected.record, actual.record)
