# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-68: compare asynchronous Qwen4 batches at the point of actor consumption."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.contracts.profiles.precision.qwen4 import COMPARISON


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray, memoryview)
    )


def active_mask(response_mask: Sequence[bool | int]) -> tuple[bool, ...]:
    """Normalize a response mask from a trainer row without coercing arbitrary values."""
    if not _is_sequence(response_mask):
        raise ContractResolveError("expected a sequence of response mask values")
    for pos, active in enumerate(response_mask):
        if type(active) not in (int, bool) or active not in (0, 1):
            raise ContractResolveError(f"response_mask[{pos}] must be binary")
    return tuple(map(bool, response_mask))


def profile_async_batch(
    payload: Mapping[str, Any],
    *,
    actor_weight_version: int,
    sample_ids: Sequence[str],
    response_mask: Sequence[Sequence[bool | int]],
    max_staleness: int | None = None,
    strict: bool = False,
    release: bool = False,
) -> dict[str, Any]:
    """Bind a QW4-38 batch to the actor snapshot and ordered rows actually being scored.

    Supply trainer-side IDs and masks independently of the rollout records.
    The optional staleness limit is inclusive and comes only from the caller.
    """
    if strict is not False or release is not False:
        raise ContractResolveError("async profiles are comparison_only, no strict/release gates")

    # QW4-38 is staged separately. Never substitute a scalar rollout version
    # or silently weaken validation when the contract is unavailable.
    try:
        from rl_engine.contracts.qwen4_trainer_mode import TrainerMode, TrainerModeBatchContract
    except ModuleNotFoundError as exc:
        if exc.name != "rl_engine.contracts.qwen4_trainer_mode":
            raise
        raise ContractResolveError("async profiling requires the QW4-38 trainer contract") from exc

    batch = TrainerModeBatchContract.from_dict(payload)
    if batch.mode not in (TrainerMode.COLOCATE_ASYNC, TrainerMode.OFF_POLICY):
        raise ContractResolveError("expected colocate_async or off_policy")
    if type(actor_weight_version) is not int or actor_weight_version != batch.actor_weight_version:
        raise ContractResolveError("batch actor_weight_version differs from the consuming actor")
    batch.check_gate(strict=False, max_staleness=max_staleness)

    if (
        not _is_sequence(sample_ids)
        or not _is_sequence(response_mask)
        or len(sample_ids) != len(batch.samples)
        or len(response_mask) != len(batch.samples)
    ):
        raise ContractResolveError("expected one sample ID and response mask per trainer row")

    counts: Counter[int] = Counter()
    mixed = 0
    for row, sample in enumerate(batch.samples):
        if sample.sample_id != sample_ids[row]:
            raise ContractResolveError(f"sample_id mismatch at trainer row {row}")
        if sample.active_mask != active_mask(response_mask[row]):
            raise ContractResolveError(f"response_mask mismatch at trainer row {row}")
        counts.update(actor_weight_version - version for version in sample.active_versions)
        mixed += int(not sample.is_single_version)

    total = sum(counts.values())
    return {
        "profile": "qwen4_async_trainer_profile",
        **asdict(COMPARISON),
        "trainer": batch.to_dict(),
        "max_staleness": max_staleness,
        "active_tokens": total,
        "stale_tokens": total - counts[0],
        "mixed_version_samples": mixed,
        "tokens_by_staleness": {str(lag): counts[lag] for lag in sorted(counts)},
    }
