# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Policy version provenance, in-flight rollout tracking, and update barrier for Miles."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from threading import RLock, get_ident
from typing import Any


class PolicyLifecycleError(RuntimeError):
    """Base error for policy version provenance and update-barrier violations."""


class StalePolicyVersionError(PolicyLifecycleError):
    """Raised when a rollout or target epoch violates freshness or version bounds."""


class PolicyQuarantinedError(PolicyLifecycleError):
    """Raised when an operation is attempted on a quarantined policy barrier."""


class IncompleteRankAckError(PolicyLifecycleError):
    """Raised when rank acks are missing, duplicate, unknown, or mismatched."""


class LifecycleState(str, Enum):
    """Five-state fail-closed lifecycle state machine for policy version transitions."""

    SERVING = "serving"
    DRAINING = "draining"
    UPDATING = "updating"
    INVALIDATING = "invalidating"
    QUARANTINED = "quarantined"


class RolloutVersionPolicy(str, Enum):
    """Version-consistency policy enforced between rollout generation and trainer updates."""

    STRICT_SYNC = "strict_sync"
    ASYNC_PARTIAL_ROLLOUT = "async_partial_rollout"


def _non_neg_int(value: int, name: str) -> int:
    """Validate that a field is a non-negative plain ``int`` (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_logprob(value: float, index: int) -> float:
    """Validate that a single rollout log-probability is a finite number <= 0.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"rollout_logprobs[{index}] must be numeric")
    try:
        numeric = float(value)
    except OverflowError:
        raise ValueError(f"rollout_logprobs[{index}] overflowed float") from None
    if not math.isfinite(numeric) or numeric > 0.0:
        raise ValueError(f"rollout_logprobs[{index}] must be finite <= 0.0, got {numeric!r}")
    return numeric


def _validate_token_ids(token_ids: Sequence[int], name: str) -> tuple[int, ...]:
    """Validate and freeze a sequence of non-negative integer token IDs."""
    if isinstance(token_ids, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of ints")
    return tuple(
        _non_neg_int(token_id, f"{name}[{index}]") for index, token_id in enumerate(token_ids)
    )


@dataclass(frozen=True)
class PolicyEpoch:
    """Immutable policy checkpoint identity bound to a monotonic version and weight checksum."""

    version: int
    weight_checksum: str

    def __post_init__(self) -> None:
        _non_neg_int(self.version, "version")
        if not self.weight_checksum or self.weight_checksum != self.weight_checksum.strip():
            raise ValueError("weight_checksum must be non-empty stripped")


@dataclass(frozen=True)
class WeightSyncAck:
    """Per-rank acknowledgement proving a worker loaded the exact target ``(version, checksum)``."""

    rank: int
    policy_version: int
    weight_checksum: str

    def __post_init__(self) -> None:
        _non_neg_int(self.rank, "rank")
        PolicyEpoch(self.policy_version, self.weight_checksum)


@dataclass(frozen=True)
class CacheInvalidationAck:
    """Per-rank acknowledgement proving KV and hybrid GDN caches are clean for a target epoch."""

    rank: int
    policy_version: int
    weight_checksum: str

    def __post_init__(self) -> None:
        _non_neg_int(self.rank, "rank")
        PolicyEpoch(self.policy_version, self.weight_checksum)


@dataclass(frozen=True)
class VersionedSegment:
    """Immutable contiguous token span produced under a single policy checkpoint."""

    policy_version: int
    weight_checksum: str
    token_span: tuple[int, int]
    rollout_logprobs: tuple[float, ...]
    raw_logprobs: bool = True
    loss_masked: bool = False

    def __post_init__(self) -> None:
        PolicyEpoch(self.policy_version, self.weight_checksum)
        if len(self.token_span) != 2 or isinstance(self.rollout_logprobs, (str, bytes)):
            raise ValueError(f"Invalid span {self.token_span!r} or logprobs")
        start = _non_neg_int(self.token_span[0], "token_span")
        end = _non_neg_int(self.token_span[1], "token_span")
        logprobs = tuple(
            _validate_logprob(value, index) for index, value in enumerate(self.rollout_logprobs)
        )
        if start >= end or len(logprobs) != end - start:
            raise ValueError(f"Invalid span {self.token_span!r} for {len(logprobs)} logprobs")
        # Freeze both span and logprobs as immutable tuples so caller mutations cannot corrupt them.
        object.__setattr__(self, "token_span", (start, end))
        object.__setattr__(self, "rollout_logprobs", logprobs)


@dataclass(frozen=True)
class FrozenRollout:
    """Immutable checkpoint of an in-flight or paused partial rollout trajectory."""

    request_id: str
    segments: tuple[VersionedSegment, ...] = ()
    prompt_token_ids: tuple[int, ...] = ()
    response_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.request_id or self.request_id != self.request_id.strip():
            raise ValueError("request_id must be non-empty stripped")
        prompt_tokens = _validate_token_ids(self.prompt_token_ids, "prompt")
        response_tokens = _validate_token_ids(self.response_token_ids, "resp")
        frozen_segments = tuple(self.segments)

        checksums_by_version: dict[int, str] = {}
        expected_start = 0
        previous_version = -1
        first_raw_logprobs = frozen_segments[0].raw_logprobs if frozen_segments else True

        # Enforce contiguous spans starting at 0, monotonic versions, and consistent checksums.
        for index, segment in enumerate(frozen_segments):
            start, end = segment.token_span
            if (
                start != expected_start
                or segment.policy_version < previous_version
                or segment.raw_logprobs is not first_raw_logprobs
            ):
                raise ValueError(f"segments[{index}] invalid span, version, or logprob kind")
            existing_checksum = checksums_by_version.setdefault(
                segment.policy_version, segment.weight_checksum
            )
            if existing_checksum != segment.weight_checksum:
                raise ValueError(
                    f"segments[{index}] checksum conflict for v{segment.policy_version}"
                )
            expected_start = end
            previous_version = segment.policy_version

        if response_tokens and len(response_tokens) != expected_start:
            raise ValueError(f"len(response_token_ids)={len(response_tokens)} != {expected_start}")

        object.__setattr__(self, "prompt_token_ids", prompt_tokens)
        object.__setattr__(self, "response_token_ids", response_tokens)
        object.__setattr__(self, "segments", frozen_segments)

    @property
    def prefix_token_ids(self) -> tuple[int, ...]:
        """Full prompt + generated response prefix used to resume a paused partial rollout."""
        # Fail closed when resuming segments without recorded response token IDs.
        if self.segments and not self.response_token_ids:
            raise PolicyLifecycleError(f"Frozen rollout {self.request_id!r} lacks response tokens")
        return self.prompt_token_ids + self.response_token_ids


@dataclass(frozen=True)
class RolloutProvenance(FrozenRollout):
    """Completed rollout provenance carrying per-segment policy versions for trainer admission."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.segments:
            raise ValueError("segments must be non-empty")

    @property
    def oldest_policy_version(self) -> int:
        return self.segments[0].policy_version

    @property
    def newest_policy_version(self) -> int:
        return self.segments[-1].policy_version

    @property
    def is_single_version(self) -> bool:
        return self.oldest_policy_version == self.newest_policy_version

    def requires_tis_for(self, trainer_version: int) -> bool:
        """Return True if any unmasked segment is older than ``trainer_version``."""
        validated_version = _non_neg_int(trainer_version, "trainer_version")
        if validated_version < self.newest_policy_version:
            raise StalePolicyVersionError(
                f"future version {self.newest_policy_version} > {validated_version}"
            )
        return any(
            not segment.loss_masked and segment.policy_version != validated_version
            for segment in self.segments
        )

    def is_whole_trajectory_bitwise_comparable(
        self,
        target: PolicyEpoch | None = None,
        policy: RolloutVersionPolicy = RolloutVersionPolicy.STRICT_SYNC,
    ) -> bool:
        """Return True when the trajectory is eligible for strict bitwise rollout/trainer checks."""
        first_segment = self.segments[0]
        is_strict_raw_single = (
            policy is RolloutVersionPolicy.STRICT_SYNC
            and self.is_single_version
            and first_segment.raw_logprobs
        )
        if not is_strict_raw_single:
            return False
        if target is None:
            return True
        segment_epoch = (first_segment.policy_version, first_segment.weight_checksum)
        return segment_epoch == (target.version, target.weight_checksum)

    def validate_for_training(
        self,
        trainer_version: int,
        *,
        policy: RolloutVersionPolicy,
        max_staleness: int = 0,
        trainer_epoch: PolicyEpoch | None = None,
    ) -> None:
        """Enforce upper future-version, optional checksum, and lower staleness bounds."""
        validated_version = _non_neg_int(trainer_version, "trainer_version")
        validated_staleness = _non_neg_int(max_staleness, "max_staleness")
        if validated_staleness > 0 and policy is RolloutVersionPolicy.STRICT_SYNC:
            raise ValueError(f"STRICT_SYNC requires max_staleness == 0, got {max_staleness}")

        # 1. Upper bound: reject future-policy samples newer than the trainer version.
        if validated_version < self.newest_policy_version:
            raise StalePolicyVersionError(
                f"future version {self.newest_policy_version} > {validated_version}"
            )

        # 2. Optional checksum guard: matching version segments must match trainer_epoch checksum.
        if trainer_epoch is not None:
            expected_checksum = trainer_epoch.weight_checksum
            has_checksum_mismatch = any(
                segment.weight_checksum != expected_checksum
                for segment in self.segments
                if segment.policy_version == validated_version
            )
            if trainer_epoch.version != validated_version or has_checksum_mismatch:
                raise StalePolicyVersionError(f"Epoch/checksum mismatch at v{validated_version}")

        # 3. Lower bound: compute staleness from the oldest unmasked segment.
        unmasked_versions = [
            segment.policy_version for segment in self.segments if not segment.loss_masked
        ]
        if not unmasked_versions:
            raise PolicyLifecycleError(f"Rollout {self.request_id!r} has zero unmasked segments")

        staleness = validated_version - min(unmasked_versions)
        is_exact_match = self.is_single_version and self.oldest_policy_version == validated_version
        if policy is RolloutVersionPolicy.STRICT_SYNC and not is_exact_match:
            raise StalePolicyVersionError(
                f"Rollout rejected for v{validated_version} (staleness={staleness})"
            )
        if staleness > validated_staleness:
            raise StalePolicyVersionError(
                f"Rollout rejected for v{validated_version} (staleness={staleness})"
            )


class PolicyVersionBarrier:
    """Thread-safe 5-state fail-closed barrier with integrated in-flight rollout tracking."""

    def __init__(
        self,
        initial_epoch: PolicyEpoch,
        *,
        expected_ranks: Iterable[int],
        policy: RolloutVersionPolicy = RolloutVersionPolicy.STRICT_SYNC,
    ) -> None:
        ranks = [
            _non_neg_int(rank, f"expected_ranks[{index}]")
            for index, rank in enumerate(expected_ranks)
        ]
        if not ranks or len(ranks) != len(set(ranks)):
            raise ValueError("expected_ranks must be non-empty and unique")

        self._lock = RLock()
        self._state = LifecycleState.SERVING
        self._policy = policy
        self._transition_owner: int | None = None
        self._expected_ranks = frozenset(ranks)
        self._current_epoch = initial_epoch
        self._quarantine_reason: str | None = None
        self._published: dict[int, PolicyEpoch] = {initial_epoch.version: initial_epoch}
        # Map of currently active in-flight rollouts: request_id -> (admitted_epoch, trajectory).
        self._active: dict[str, tuple[PolicyEpoch, FrozenRollout]] = {}
        # Map of paused partial rollouts awaiting async continuation under a newer policy epoch.
        self._frozen: dict[str, FrozenRollout] = {}

    @property
    def state(self) -> LifecycleState:
        with self._lock:
            return self._state

    @property
    def current_epoch(self) -> PolicyEpoch:
        with self._lock:
            return self._current_epoch

    @property
    def quarantine_reason(self) -> str | None:
        with self._lock:
            return self._quarantine_reason

    @property
    def is_drained(self) -> bool:
        with self._lock:
            return not self._active

    def _validate_rank_acks(
        self,
        acks: Iterable[Any],
        target: PolicyEpoch,
        expected_cls: type[WeightSyncAck] | type[CacheInvalidationAck],
        label: str,
    ) -> None:
        if isinstance(acks, (str, bytes)) or not isinstance(acks, Iterable):
            raise IncompleteRankAckError(f"{label} must be iterable")

        seen_ranks: set[int] = set()
        expected_identity = (target.version, target.weight_checksum)
        for ack in acks:
            is_known_rank = isinstance(ack, expected_cls) and ack.rank in self._expected_ranks
            if (
                not is_known_rank
                or ack.rank in seen_ranks
                or (ack.policy_version, ack.weight_checksum) != expected_identity
            ):
                raise IncompleteRankAckError(f"Invalid, duplicate, or mismatched ack: {ack!r}")
            seen_ranks.add(ack.rank)

        missing_ranks = self._expected_ranks - seen_ranks
        if missing_ranks:
            raise IncompleteRankAckError(
                f"Missing {label} for v{target.version}: {sorted(missing_ranks)}"
            )

    def validate_acks(self, acks: Iterable[WeightSyncAck], target: PolicyEpoch) -> None:
        """Verify that every expected rank acked the exact target ``(version, checksum)`` once."""
        self._validate_rank_acks(acks, target, WeightSyncAck, "acks")

    def validate_invalidation_acks(
        self, acks: Iterable[CacheInvalidationAck], target: PolicyEpoch
    ) -> None:
        """Verify that every expected rank confirmed clean caches for ``(version, checksum)``."""
        self._validate_rank_acks(acks, target, CacheInvalidationAck, "invalidation_acks")

    def _require(self, op: str, *allowed: LifecycleState) -> None:
        """Check current FSM state, failing fast with ``PolicyQuarantinedError`` when fenced."""
        if self._state is LifecycleState.QUARANTINED and LifecycleState.QUARANTINED not in allowed:
            raise PolicyQuarantinedError(f"{op}: QUARANTINED ({self._quarantine_reason})")
        if allowed and self._state not in allowed:
            raise PolicyLifecycleError(f"{op}: invalid state {self._state.value!r}")

    def quarantine(self, reason: str) -> None:
        """Enter ``QUARANTINED`` fail-closed state, preserving the first root-cause reason."""
        if not reason or reason != reason.strip():
            raise ValueError("reason must be non-empty stripped")
        with self._lock:
            if self._state is not LifecycleState.QUARANTINED:
                self._state = LifecycleState.QUARANTINED
                self._quarantine_reason = reason

    def _release_owner(self, owner: int, *, interrupted: bool = False) -> None:
        """Release transition ownership; if interrupted before returning to SERVING, quarantine."""
        with self._lock:
            if interrupted and self._state is not LifecycleState.SERVING:
                self.quarantine("KeyboardInterrupt: interrupted during cleanup")
            if self._transition_owner == owner:
                self._transition_owner = None

    def _extend_rollout(
        self,
        req_id: str,
        seg: VersionedSegment | None,
        response_token_ids: Sequence[int],
    ) -> FrozenRollout:
        """Append an optional newly generated segment to an active rollout's frozen history."""
        if req_id not in self._active:
            raise PolicyLifecycleError(f"Rollout {req_id!r} is not active")
        admitted_epoch, current_rollout = self._active[req_id]
        added_response_ids = _validate_token_ids(response_token_ids, "response_token_ids")

        if seg is None:
            if added_response_ids:
                raise ValueError("response_token_ids requires a segment")
            return current_rollout

        segment_identity = (seg.policy_version, seg.weight_checksum)
        admitted_identity = (admitted_epoch.version, admitted_epoch.weight_checksum)
        if segment_identity != admitted_identity:
            raise StalePolicyVersionError(
                f"Segment v{seg.policy_version} != active {admitted_epoch!r}"
            )
        if current_rollout.segments and bool(current_rollout.response_token_ids) != bool(
            added_response_ids
        ):
            raise ValueError("response_token_ids presence must stay consistent")

        updated_response_ids = current_rollout.response_token_ids + added_response_ids
        return FrozenRollout(
            req_id,
            (*current_rollout.segments, seg),
            current_rollout.prompt_token_ids,
            updated_response_ids,
        )

    def admit_rollout(self, req_id: str, *, prompt_token_ids: Sequence[int] = ()) -> PolicyEpoch:
        """Register a new in-flight rollout under the current serving policy epoch."""
        initial_snapshot = FrozenRollout(req_id, prompt_token_ids=tuple(prompt_token_ids))
        with self._lock:
            self._require("admit_rollout", LifecycleState.SERVING)
            if req_id in self._active or req_id in self._frozen:
                raise PolicyLifecycleError(f"Rollout {req_id!r} already tracked")
            self._active[req_id] = (self._current_epoch, initial_snapshot)
            return self._current_epoch

    def freeze_inflight_rollout(
        self,
        req_id: str,
        seg: VersionedSegment | None = None,
        *,
        response_token_ids: Sequence[int] = (),
    ) -> FrozenRollout:
        """Freeze an active rollout during ``DRAINING`` for later async continuation."""
        with self._lock:
            self._require("freeze_inflight_rollout", LifecycleState.DRAINING)
            if self._policy is not RolloutVersionPolicy.ASYNC_PARTIAL_ROLLOUT:
                raise PolicyLifecycleError("Freezing requires ASYNC_PARTIAL_ROLLOUT")
            frozen = self._extend_rollout(req_id, seg, response_token_ids)
            self._frozen[req_id] = frozen
            del self._active[req_id]
            return frozen

    def resume_partial_rollout(self, req_id: str) -> tuple[PolicyEpoch, FrozenRollout]:
        """Re-admit a frozen rollout under the newly published serving epoch."""
        with self._lock:
            self._require("resume_partial_rollout", LifecycleState.SERVING)
            if (
                self._policy is not RolloutVersionPolicy.ASYNC_PARTIAL_ROLLOUT
                or req_id not in self._frozen
            ):
                raise PolicyLifecycleError(f"Cannot resume rollout {req_id!r}")
            epoch = self._current_epoch
            frozen = self._frozen.pop(req_id)
            self._active[req_id] = (epoch, frozen)
            return epoch, frozen

    def complete_rollout(
        self,
        req_id: str,
        seg: VersionedSegment | None = None,
        *,
        response_token_ids: Sequence[int] = (),
    ) -> RolloutProvenance:
        """Finalize an active rollout and return its immutable ``RolloutProvenance``."""
        with self._lock:
            self._require("complete_rollout", LifecycleState.SERVING, LifecycleState.DRAINING)
            completed = self._extend_rollout(req_id, seg, response_token_ids)
            provenance = RolloutProvenance(
                req_id,
                completed.segments,
                completed.prompt_token_ids,
                completed.response_token_ids,
            )
            del self._active[req_id]
            return provenance

    def recover_from_quarantine(
        self,
        epoch: PolicyEpoch,
        *,
        acks: Iterable[WeightSyncAck],
        cache_invalidated: bool,
        invalidation_acks: Iterable[CacheInvalidationAck] | None = None,
    ) -> PolicyEpoch:
        """Cold-recover a ``QUARANTINED`` barrier back to ``SERVING`` after verified reload."""
        with self._lock:
            if self._transition_owner is not None or self._state is not LifecycleState.QUARANTINED:
                raise PolicyLifecycleError(f"Need QUARANTINED, got {self._state.value}")

            # Recovery version cannot roll backwards and must match any previously published epoch.
            known_epoch = self._published.get(epoch.version)
            if epoch.version < self._current_epoch.version or known_epoch not in (None, epoch):
                raise StalePolicyVersionError(f"Invalid recovery epoch {epoch!r}")
            if cache_invalidated is not True:
                raise PolicyLifecycleError("Cold recovery requires cache_invalidated=True")

            self.validate_acks(acks, epoch)
            if invalidation_acks is not None:
                self.validate_invalidation_acks(invalidation_acks, epoch)

            # Cold recovery clears tracked active/frozen tables so no stale context carries over.
            self._active = {}
            self._frozen = {}
            self._current_epoch = epoch
            self._published[epoch.version] = epoch
            self._quarantine_reason = None
            self._state = LifecycleState.SERVING
            return epoch

    def run_update(
        self,
        target: PolicyEpoch,
        *,
        drain_fn: Callable[[PolicyEpoch], Any],
        update_fn: Callable[[PolicyEpoch], Iterable[WeightSyncAck]],
        invalidate_fn: Callable[
            [PolicyEpoch],
            bool | CacheInvalidationAck | Iterable[CacheInvalidationAck],
        ],
    ) -> PolicyEpoch:
        """Run one atomic SERVING -> DRAINING -> UPDATING -> INVALIDATING -> SERVING update."""
        owner = get_ident()
        started = False
        try:
            try:
                # Stage 0 -> 1: Pre-check while SERVING; pre-check failures do not quarantine.
                with self._lock:
                    if self._transition_owner is not None:
                        raise PolicyLifecycleError("Re-entrant or concurrent run_update")
                    self._require("run_update", LifecycleState.SERVING)
                    if target.version <= self._current_epoch.version:
                        raise StalePolicyVersionError("target_epoch.version must strictly increase")
                    started = True
                    self._transition_owner = owner
                    self._state = LifecycleState.DRAINING

                # Stage 1 (DRAINING): Pause and drain active rollouts (or freeze in async mode).
                drain_fn(target)

                # Stage 2 (UPDATING): Verify zero active rollouts remain before applying weights.
                with self._lock:
                    self._require("run_update[updating]")
                    if self._active:
                        raise PolicyLifecycleError(f"Drain incomplete: {sorted(self._active)}")
                    self._state = LifecycleState.UPDATING

                acks = tuple(update_fn(target))

                # Stage 3 (INVALIDATING): Verify all-rank weight acks before cache invalidation.
                with self._lock:
                    self._require("run_update[invalidating]")
                    self.validate_acks(acks, target)
                    self._state = LifecycleState.INVALIDATING

                invalidation_result = invalidate_fn(target)
                invalidation_acks: tuple[CacheInvalidationAck, ...] | None = None
                if isinstance(invalidation_result, bool):
                    if invalidation_result is not True:
                        raise PolicyLifecycleError("Cache invalidation returned False")
                elif isinstance(invalidation_result, CacheInvalidationAck):
                    invalidation_acks = (invalidation_result,)
                elif isinstance(invalidation_result, Iterable) and not isinstance(
                    invalidation_result, (str, bytes, dict)
                ):
                    invalidation_acks = tuple(invalidation_result)
                else:
                    raise PolicyLifecycleError(
                        f"Unsupported invalidate_fn result: {invalidation_result!r}"
                    )

                # Stage 4 (SERVING): Verify per-rank invalidation acks (if supplied) and flip epoch.
                with self._lock:
                    self._require("run_update[serving]")
                    if invalidation_acks is not None:
                        self.validate_invalidation_acks(invalidation_acks, target)
                    if self._active:
                        raise PolicyLifecycleError(f"Leaked rollouts: {sorted(self._active)}")
                    self._current_epoch = target
                    self._published[target.version] = target
                    self._state = LifecycleState.SERVING
                    return target
            except BaseException as exc:
                # Any mid-transition error or interrupt fails closed into QUARANTINED.
                if started:
                    self.quarantine(f"{type(exc).__name__}: {exc}")
                raise
            finally:
                if started:
                    self._release_owner(owner)
        except KeyboardInterrupt:
            # Guarantee ownership release and quarantine even if interrupted during cleanup.
            if started:
                self._release_owner(owner, interrupted=True)
            raise


__all__ = [
    "CacheInvalidationAck",
    "FrozenRollout",
    "IncompleteRankAckError",
    "LifecycleState",
    "PolicyEpoch",
    "PolicyLifecycleError",
    "PolicyQuarantinedError",
    "PolicyVersionBarrier",
    "RolloutProvenance",
    "RolloutVersionPolicy",
    "StalePolicyVersionError",
    "VersionedSegment",
    "WeightSyncAck",
]
