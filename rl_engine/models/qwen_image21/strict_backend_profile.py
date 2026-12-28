# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict profile of Qwen-Image 2.1 and the check of a run's readbacks (RFC #1475 row 03).

Adapted from rl_engine/models/cosmos3/strict_backend_profile.py of PR #1518 at bf28b38fc, by
abinzzz. CUDA and ROCm use the same records. TF32 and software versions are not checked: a binding
must name a setting that changes a kernel's bits in the kernel ID, and versions in the profile ID.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from rl_engine.models.qwen_image21.trajectory import (
    QwenImage21Trajectory,
    TrajectoryMismatch,
    compare_trajectories,
)

# FP8 changes the cached values, so no profile can approve it.
_PREFIX_CACHES = {"off", "bfloat16"}
_LATENTS: set[tuple[int, ...]] = {(1024, 64), (4096, 64)}
_ATTENTION: set[tuple[int, ...]] = {(32, 32, 128)}

# Working dtype and approved shapes of each operator, without batch or token counts. The SDE step
# keeps the token count, because its log-probability covers the whole sample; the ODE step has its
# shapes too.
QWEN_IMAGE21_OPERATORS: dict[str, tuple[str, set[tuple[int, ...]]]] = {
    "timestep_features": ("float32", {(256,)}),
    # (4096, 12288) also covers Q, K and V in one matrix, (4096, 24576) the FFN gate and up;
    # the same holds for lora_linear.
    "token_linear": (
        "bfloat16",
        {
            (256, 4096),
            (64, 4096),
            (4096, 64),
            (4096, 4096),
            (4096, 12288),
            (4096, 16384),
            (4096, 24576),
            (12288, 4096),
        },
    ),
    "rope_table": ("float32", {(128,)}),
    "rope": ("float32", {(128,)}),
    "qk_rmsnorm": ("float32", {(128,)}),
    "text_rmsnorm": ("float32", {(4096,)}),
    "gelu_tanh": ("bfloat16", {(4096,)}),
    "swiglu": ("bfloat16", {(12288,)}),
    # SiLU and the modulation factors round on their own, so neither is part of a linear layer.
    "silu": ("bfloat16", {(4096,)}),
    "block_modulation": ("bfloat16", {(4096,)}),
    "modulated_norm": ("bfloat16", {(4096,)}),
    "gated_residual": ("bfloat16", {(4096,)}),
    # One name for each kind of segment, because only text uses a causal mask.
    "block_causal_attention_text": ("bfloat16", _ATTENTION),
    "block_causal_attention_condition": ("bfloat16", _ATTENTION),
    "block_causal_attention_target": ("bfloat16", _ATTENTION),
    "lora_linear": (
        "bfloat16",
        {(4096, 64, 4096), (4096, 64, 12288), (4096, 64, 24576), (12288, 64, 4096)},
    ),
    "sde_step": ("float32", _LATENTS),
    "ode_step": ("bfloat16", _LATENTS),
}


@dataclass(frozen=True)
class OperatorState:
    """``kernel`` is an import path, plus a variant for a shared path, or None if missing.
    ``architecture`` is where the call ran. ``compiled`` is the setting of the run: the kernel ID
    names a call that stays eager in a compiled run.
    ``prefix_cache`` is "off", the dtype of keys and values, or "fp8_e4m3_v" for V alone in FP8."""

    kernel: str | None
    dtype: str
    shape: tuple[int, ...]
    architecture: str
    topology: str
    compiled: bool
    prefix_cache: str


@dataclass(frozen=True)
class OperatorReadback:
    """One operator call; ``fallback`` is None if unknown."""

    operator: str
    requested: OperatorState
    actual: OperatorState
    fallback: bool | None


@dataclass(frozen=True)
class StrictProfile:
    profile_id: str
    kernels: Mapping[str, str]
    architecture: str
    topology: str
    compiled: bool = False
    prefix_cache: tuple[str, ...] = ("off", "bfloat16")


@dataclass(frozen=True)
class Run:
    """One side of a comparison.

    ``prefix_calls`` build the prefix of every prompt of the run once; ``step_calls`` hold the other
    calls, one mapping for each step that runs.
    """

    records: Sequence[QwenImage21Trajectory]
    provider: Callable[[], Iterable[OperatorReadback]]
    prefix_cache: str
    prefix_calls: Mapping[str, int]
    step_calls: Sequence[Mapping[str, int]]


def _expected_calls(
    prefix_cache: str,
    prefix_calls: Mapping[str, int],
    step_calls: Sequence[Mapping[str, int]],
) -> Counter[str]:
    for name, calls in (("prefix_calls", prefix_calls), ("step_calls", step_calls)):
        if not calls:
            raise ValueError(f"{name} must not be empty")
    if not all(step_calls):
        raise ValueError("a step declares no calls")
    for calls in (prefix_calls, *step_calls):
        if wrong := {operator: count for operator, count in calls.items() if count <= 0}:
            raise ValueError(f"declared calls must be positive: {wrong}")
    prefix_passes = len(step_calls) if prefix_cache == "off" else 1
    expected = Counter({operator: n * prefix_passes for operator, n in prefix_calls.items()})
    for calls in step_calls:
        expected.update(calls)
    if unknown := expected.keys() - QWEN_IMAGE21_OPERATORS.keys():
        raise ValueError(f"not in the operator table: {sorted(unknown)}")
    return expected


def _check_call(profile: StrictProfile, prefix_cache: str, readback: OperatorReadback) -> None:
    operator = readback.operator
    dtype, shapes = QWEN_IMAGE21_OPERATORS[operator]
    kernel = profile.kernels.get(operator)
    if kernel is None:
        raise ValueError(f"{operator}: the profile approves no kernel")
    # RFC #1475 section 3 and row 06: the table is built on the CPU; a GPU can change the last bit
    # of its frequencies.
    architecture = "cpu" if operator == "rope_table" else profile.architecture
    for name, approved in (
        ("kernel", {kernel}),
        ("dtype", {dtype}),
        ("shape", shapes),
        ("architecture", {architecture}),
        ("topology", {profile.topology}),
        ("compiled", {profile.compiled}),
        ("prefix_cache", {prefix_cache}),
    ):
        requested, actual = getattr(readback.requested, name), getattr(readback.actual, name)
        if requested not in approved:
            raise ValueError(f"{operator}.{name}: {requested!r} requested, approved {approved}")
        if actual != requested:
            raise ValueError(f"{operator}.{name}: {actual!r} ran, {requested!r} requested")
    if readback.fallback is not False:
        raise ValueError(f"{operator}: fallback is {readback.fallback!r}, not False")


def check_run(
    profile: StrictProfile,
    readbacks: Iterable[OperatorReadback],
    *,
    prefix_cache: str,
    prefix_calls: Mapping[str, int],
    step_calls: Sequence[Mapping[str, int]],
) -> None:
    """Reject an unapproved or changed call state, and any operator total other than declared.

    Not checked: that the declared calls are right, and that a provider reports the launch.
    """
    if prefix_cache not in _PREFIX_CACHES.intersection(profile.prefix_cache):
        raise ValueError(f"declared prefix_cache {prefix_cache!r} is not approved")
    expected = _expected_calls(prefix_cache, prefix_calls, step_calls)
    reported: Counter[str] = Counter()
    for readback in readbacks:
        if readback.operator not in expected:
            raise ValueError(f"{readback.operator}: not an operator of this run")
        _check_call(profile, prefix_cache, readback)
        reported[readback.operator] += 1
    if reported != expected:
        raise ValueError(
            "calls differ from the declared ones: "
            f"missing {dict(expected - reported)}, extra {dict(reported - expected)}"
        )


def compare_runs(profile: StrictProfile, expected: Run, actual: Run) -> TrajectoryMismatch | None:
    """Compare the records of two runs, but only after both have passed ``check_run``."""
    for run in (expected, actual):
        if not run.records:
            raise ValueError("a run has no records")
        for record in run.records:
            if record.profile_id != profile.profile_id:
                raise ValueError(f"profile {record.profile_id!r}, expected {profile.profile_id!r}")
        check_run(
            profile,
            run.provider(),
            prefix_cache=run.prefix_cache,
            prefix_calls=run.prefix_calls,
            step_calls=run.step_calls,
        )
    return compare_trajectories(expected.records, actual.records)
