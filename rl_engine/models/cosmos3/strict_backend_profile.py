# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict profile of Cosmos3-Edge and the readback of a run (RFC #1476 row 03).

CUDA and ROCm use the same records. A profile approves one kernel for each operator, and a provider
reports for every call what the run requested and what ran.
"""

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass

from rl_engine.models.cosmos3.trajectory import (
    Cosmos3Trajectory,
    TrajectoryMismatch,
    compare_trajectories,
)

# Compute dtype and approved shapes of each operator. Row counts are not listed. The rank of LoRA
# is that of the recipe, and the shape of the latents is that of the fixture ``edge-t2i``.
EDGE_OPERATORS: dict[str, tuple[str, set[tuple[int, ...]]]] = {
    "time_proj": ("float32", {(256,)}),
    "time_embedder": ("float32", {(256, 2048), (2048, 2048)}),
    # Packs latents into patches, and unpacks them.
    "patch_packing": ("bfloat16", {(192,)}),
    "patch_projection": ("bfloat16", {(192, 2048), (2048, 192)}),
    "noisy_add": ("bfloat16", {(2048,)}),
    "rope_table": ("float32", {(128,)}),
    "rope": ("bfloat16", {(128,)}),
    "rms_norm": ("float32", {(128,), (2048,)}),
    # Q, K and V can share one matrix, 2,048 to 4,096.
    "linear": (
        "bfloat16",
        {(2048, 2048), (2048, 1024), (2048, 4096), (2048, 9216), (9216, 2048)},
    ),
    "squared_relu": ("bfloat16", {(9216,)}),
    "text_attention": ("bfloat16", {(16, 8, 128)}),
    "joint_attention": ("bfloat16", {(16, 8, 128)}),
    "lora": ("float32", {(2048, 64, 2048), (2048, 64, 1024)}),
    "guidance": ("float32", {(48, 1, 32, 32)}),
    "sde_step": ("float32", {(48, 1, 32, 32)}),
}


@dataclass(frozen=True)
class OperatorState:
    """``kernel`` is an import path, plus a variant for a shared path, or None if missing."""

    kernel: str | None
    dtype: str
    shape: tuple[int, ...]
    architecture: str
    topology: str
    compiled: bool
    text_cache: bool


@dataclass(frozen=True)
class OperatorReadback:
    operator: str
    requested: OperatorState
    actual: OperatorState
    fallback: bool


@dataclass(frozen=True)
class StrictProfile:
    """``text_cache`` holds the approved states, both once row 16 has shown that the bits agree."""

    profile_id: str
    kernels: Mapping[str, str]
    architecture: str
    topology: str
    text_cache: tuple[bool, ...]
    compiled: bool = False


def check_run(
    profile: StrictProfile,
    readbacks: Iterable[OperatorReadback],
    operators: Collection[str] = EDGE_OPERATORS,
) -> None:
    """Reject a state that is not approved or not what was requested, and a missing readback.

    One readback of each operator is enough, so a call that the provider leaves out goes unnoticed.
    A run of a part of the model, or without an adapter, names its ``operators``.
    """
    missing = set(operators)
    for readback in readbacks:
        operator = readback.operator
        dtype, shapes = EDGE_OPERATORS[operator]
        if not profile.kernels[operator]:
            raise ValueError(f"{operator}.kernel: the profile approves none")
        for name, values in (
            ("kernel", {profile.kernels[operator]}),
            ("dtype", {dtype}),
            ("shape", shapes),
            ("architecture", {profile.architecture}),
            ("topology", {profile.topology}),
            ("compiled", {profile.compiled}),
            ("text_cache", profile.text_cache),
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


def compare_runs(
    profile: StrictProfile,
    expected: tuple[Cosmos3Trajectory, Callable[[], Iterable[OperatorReadback]]],
    actual: tuple[Cosmos3Trajectory, Callable[[], Iterable[OperatorReadback]]],
    operators: Collection[str] = EDGE_OPERATORS,
) -> TrajectoryMismatch | None:
    """Compare two trajectories, but only after both providers have shown a strict run."""
    for trajectory, provider in (expected, actual):
        if trajectory.profile_id != profile.profile_id:
            raise ValueError(f"profile {trajectory.profile_id!r}, expected {profile.profile_id!r}")
        check_run(profile, provider(), operators)
    return compare_trajectories(expected[0], actual[0])
