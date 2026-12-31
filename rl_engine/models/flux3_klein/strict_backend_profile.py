# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict profile of FLUX.3 Image Klein and the readback of a run (RFC #1477 row 03).

CUDA and ROCm use the same records. A profile approves one kernel for each operator, and a provider
reports for every call what the run requested and what ran.
"""

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from rl_engine.models.flux3_klein.trajectory import (
    Flux3Trajectory,
    TrajectoryMismatch,
    compare_trajectories,
)

# Compute dtype and approved shapes of each operator. Row counts are not listed.
_OPERATORS: dict[str, tuple[str, set[tuple[int, ...]]]] = {
    "timestep_features": ("float32", {(256,)}),
    # In the timestep MLP and before each modulation layer.
    "silu": ("bfloat16", {(3072,)}),
    # Q, K and V can share one matrix, 3,072 to 9,216. The gate and value of the FFN always do.
    # Shift and scale of the final norm are two calls.
    "token_linear": (
        "bfloat16",
        {
            (128, 3072),
            (20480, 3072),
            (256, 3072),
            (3072, 3072),
            (3072, 9216),
            (3072, 18432),
            (9216, 3072),
            (3072, 128),
        },
    ),
    "modulated_norm": ("float32", {(3072,)}),
    # Unlike the norm in the blocks, it rounds ``1 + scale`` first.
    "final_norm": ("float32", {(3072,)}),
    "rope_table": ("float64", {(128,)}),
    "qk_norm_rope": ("float32", {(128,)}),
    "swiglu": ("float32", {(9216,)}),
    "image_attention": ("bfloat16", {(24, 128)}),
    "text_attention": ("bfloat16", {(24, 128)}),
    "joint_attention": ("bfloat16", {(24, 128)}),
    "branch_sum": ("bfloat16", {(3072,)}),
    "gated_residual": ("float32", {(3072,)}),
    "guidance": ("bfloat16", {(128,)}),
    # Its product rounds to BF16 before the sum.
    "flow_ode_step": ("float32", {(128,)}),
    "flow_sde_step": ("float32", {(128,)}),
}
# Read-only, so that no caller can approve another shape.
KLEIN_OPERATORS = MappingProxyType(
    {operator: (dtype, frozenset(shapes)) for operator, (dtype, shapes) in _OPERATORS.items()}
)


@dataclass(frozen=True)
class OperatorState:
    """``kernel`` is an import path, plus a variant for a shared path, or None if missing."""

    kernel: str | None
    dtype: str
    shape: tuple[int, ...]
    architecture: str
    topology: str
    compiled: bool
    text_stream_cached: bool


@dataclass(frozen=True)
class OperatorReadback:
    operator: str
    requested: OperatorState
    actual: OperatorState
    fallback: bool


@dataclass(frozen=True)
class StrictProfile:
    profile_id: str
    kernels: Mapping[str, str] = field(hash=False)
    architecture: str
    topology: str
    compiled: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "kernels", MappingProxyType(dict(self.kernels)))


def check_run(
    profile: StrictProfile,
    readbacks: Iterable[OperatorReadback],
    text_stream_cached: bool,
    operators: Collection[str] = KLEIN_OPERATORS,
) -> None:
    """Reject a state that is not approved or not what was requested, and a missing readback.

    One readback of each operator is enough, so a call that the provider leaves out goes unnoticed.
    ``text_stream_cached`` is the state in the record of the run. A run of a part of the model, or
    without an SDE step, names its ``operators``.
    """
    missing = set(operators)
    if unknown := missing - KLEIN_OPERATORS.keys():
        raise ValueError(f"{sorted(unknown)} are not approved operators")
    for readback in readbacks:
        operator = readback.operator
        if operator not in KLEIN_OPERATORS:
            raise ValueError(f"{operator!r} is not an approved operator")
        dtype, shapes = KLEIN_OPERATORS[operator]
        for name, values in (
            ("kernel", {profile.kernels.get(operator)} - {None, ""}),
            ("dtype", {dtype}),
            ("shape", shapes),
            ("architecture", {profile.architecture}),
            ("topology", {profile.topology}),
            ("compiled", {profile.compiled}),
            ("text_stream_cached", {text_stream_cached}),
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
    expected: tuple[Flux3Trajectory, Callable[[], Iterable[OperatorReadback]]],
    actual: tuple[Flux3Trajectory, Callable[[], Iterable[OperatorReadback]]],
    operators: Collection[str] = KLEIN_OPERATORS,
    compare_execution: bool = True,
) -> TrajectoryMismatch | None:
    """Compare two trajectories, but only after both providers have shown a strict run."""
    for trajectory, provider in (expected, actual):
        if trajectory.profile_id != profile.profile_id:
            raise ValueError(f"profile {trajectory.profile_id!r}, expected {profile.profile_id!r}")
        check_run(profile, provider(), trajectory.text_stream_cached, operators)
    return compare_trajectories(expected[0], actual[0], compare_execution=compare_execution)
