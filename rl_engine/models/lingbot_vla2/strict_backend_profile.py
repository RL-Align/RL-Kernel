# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict profile of LingBot-VLA 2.0 and the readback of a run (RFC #1539 row 03).

CUDA and ROCm, the rollout and the trainer use the same records. A profile approves one kernel for
each operator, and a provider reports for every call what the run requested and what ran.
"""

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, fields
from typing import Generic, Protocol, TypeVar

# Dtype of the input tensors and approved shapes. Token, image and expert row counts are not listed.
# Neither are exact operations such as ReLU and the text embedding, which have only one result.
OPERATORS: dict[str, tuple[str, set[tuple[int, ...]]]] = {
    "patch_position_embed": ("bfloat16", {(1536, 1024)}),
    # Vision tower and mergers, prefix model with its queries, action expert, action projections and
    # value head. Q, K and V can share one matrix.
    "token_linear": (
        "bfloat16",
        {(1536, 1024), (1024, 1024), (1024, 3072), (1024, 4096), (4096, 1024)}
        | {(4096, 4096), (4096, 2560), (5120, 2560)}
        | {(2560, 4096), (2560, 1024), (2560, 6144), (2560, 9728), (9728, 2560)}
        | {(768, 4096), (768, 1024), (768, 6144), (4096, 768), (768, 768), (768, 704), (704, 768)}
        | {(55, 768), (1536, 768), (768, 55), (2615, 512), (512, 128), (128, 1)},
    ),
    "time_features": ("float32", {(768,)}),
    # The input of both tables is the frequency table.
    "vision_rope_table": ("bfloat16", {(64,)}),
    "vision_rope": ("bfloat16", {(64,)}),
    "layer_norm": ("bfloat16", {(1024,), (4096,)}),
    # The tanh form in the layers, the exact form in the mergers.
    "tanh_gelu": ("bfloat16", {(4096,)}),
    "exact_gelu": ("bfloat16", {(4096,)}),
    "vision_attention": ("bfloat16", {(16, 16, 64)}),
    "query_mean": ("bfloat16", {(2560,)}),
    "mrope_table": ("bfloat16", {(128,)}),
    "mrope": ("float32", {(128,)}),
    "rms_norm": ("bfloat16", {(2560,), (128,), (768,)}),
    "adaptive_rms_norm": ("bfloat16", {(768,)}),
    "silu": ("bfloat16", {(768,)}),
    "swiglu": ("bfloat16", {(9728,), (704,)}),
    "expert_router": ("bfloat16", {(768, 32, 4)}),
    "routed_experts": ("bfloat16", {(32, 768, 512)}),
    "prefix_attention": ("float32", {(32, 8, 128)}),
    "action_attention": ("float32", {(32, 8, 128)}),
    "flow_sde_step": ("float32", {(50, 55)}),
    "value_pool": ("bfloat16", {(2560,)}),
}


@dataclass(frozen=True)
class OperatorState:
    """``kernel`` is an import path, plus a variant for a shared path, or None if missing.

    ``moe_backend`` is the argument of ``set_moe_forward_backend``, where ``auto`` allows the
    inference kernel. ``chunk_size`` is the setting, and the last chunk can be smaller. ``tf32`` is
    the setting of the kernel itself, not PyTorch's global one.
    """

    kernel: str | None
    dtype: str
    shape: tuple[int, ...]
    architecture: str
    topology: str
    moe_backend: str
    chunk_size: int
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
    """``chunk_size`` and ``prefix_cache`` hold every approved value, so the sides can differ."""

    profile_id: str
    kernels: Mapping[str, str]
    architecture: str
    topology: str
    chunk_size: tuple[int, ...]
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
    if unknown := missing - OPERATORS.keys():
        raise ValueError(f"{sorted(unknown)} are not approved operators")
    for readback in readbacks:
        operator = readback.operator
        if operator not in OPERATORS:
            raise ValueError(f"{operator!r} is not an approved operator")
        dtype, shapes = OPERATORS[operator]
        for name, values in (
            ("kernel", {profile.kernels.get(operator)} - {None, ""}),
            ("dtype", {dtype}),
            ("shape", shapes),
            ("architecture", {profile.architecture}),
            ("topology", {profile.topology}),
            ("moe_backend", {"differentiable"}),
            ("chunk_size", profile.chunk_size),
            ("tf32", {False}),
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


class ProfiledRecord(Protocol):
    """The part of a record that is needed here. It names the profile of its run."""

    @property
    def profile_id(self) -> str: ...


Record = TypeVar("Record", bound=ProfiledRecord)
Difference = TypeVar("Difference")


@dataclass(frozen=True)
class Run(Generic[Record]):
    """What one side sends: its profile, its record, its readbacks and the operators it runs."""

    profile: StrictProfile
    record: Record
    provider: Callable[[], Iterable[OperatorReadback]]
    operators: Collection[str] = tuple(OPERATORS)


def compare_runs(
    rollout: Run[Record], trainer: Run[Record], compare: Callable[[Record, Record], Difference]
) -> Difference:
    """Compare two records, but only after both sides have shown a strict run of one profile."""
    for field in fields(StrictProfile):
        sent, own = (getattr(run.profile, field.name) for run in (rollout, trainer))
        if sent != own:
            raise ValueError(f"profile.{field.name}: {sent!r} in the rollout, {own!r} in training")
    for run in (rollout, trainer):
        if run.record.profile_id != run.profile.profile_id:
            raise ValueError(
                f"the record names profile {run.record.profile_id!r}, "
                f"the run {run.profile.profile_id!r}"
            )
        check_run(run.profile, run.provider(), run.operators)
    return compare(rollout.record, trainer.record)
