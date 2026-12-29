# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit tests for Miles policy-version lifecycle, GDN invalidation, and SGLang adapter."""

from __future__ import annotations

import asyncio
import importlib.util
import math
import subprocess
import sys
import threading
from collections.abc import Callable
from types import FrameType, ModuleType, SimpleNamespace
from typing import Any

import pytest

from rl_engine.integrations.orchestrators.miles import policy_version as pv
from rl_engine.integrations.orchestrators.miles import sglang_lifecycle as sg

pytestmark = pytest.mark.unit

EPOCH_V1 = pv.PolicyEpoch(1, "sha-v1")
EPOCH_V2 = pv.PolicyEpoch(2, "sha-v2")
EPOCH_V3 = pv.PolicyEpoch(3, "sha-v3")


def _noop_drain(_epoch: pv.PolicyEpoch) -> None:
    return None


def _ok_invalidate(_epoch: pv.PolicyEpoch) -> bool:
    return True


def _make_segment(
    epoch: pv.PolicyEpoch,
    span: tuple[int, int],
    *,
    raw_logprobs: bool = True,
    loss_masked: bool = False,
) -> pv.VersionedSegment:
    logprobs = tuple(-0.25 for _ in range(span[1] - span[0]))
    return pv.VersionedSegment(
        epoch.version,
        epoch.weight_checksum,
        span,
        logprobs,
        raw_logprobs=raw_logprobs,
        loss_masked=loss_masked,
    )


def _make_acks(epoch: pv.PolicyEpoch, ranks: tuple[int, ...] = (0, 1)) -> list[pv.WeightSyncAck]:
    return [pv.WeightSyncAck(rank, epoch.version, epoch.weight_checksum) for rank in ranks]


def _make_inv_acks(
    epoch: pv.PolicyEpoch, ranks: tuple[int, ...] = (0, 1)
) -> list[pv.CacheInvalidationAck]:
    return [pv.CacheInvalidationAck(rank, epoch.version, epoch.weight_checksum) for rank in ranks]


def _fixed_acks(
    acks: list[pv.WeightSyncAck],
) -> Callable[[pv.PolicyEpoch], list[pv.WeightSyncAck]]:
    return lambda _epoch: acks


class _FakeRuntime:
    """In-memory mock SGLang runtime supporting fault injection for negative controls."""

    def __init__(
        self,
        ranks: tuple[int, ...] = (0, 1),
        bug_mode: str | None = None,
        fail: str | None = None,
    ) -> None:
        self.ranks = ranks
        self.bug_mode = bug_mode
        self.fail = fail
        self.idle = True
        self.events: list[str] = []
        self.kv_entries = 4
        self.temporal_dirty = 2
        self.conv_dirty = 2
        self.weight_update_calls = 0
        self.on_flush: Callable[[], None] | None = None

    def _record_and_maybe_fail(self, event_label: str, fail_key: str) -> None:
        self.events.append(event_label)
        if self.fail == fail_key:
            raise RuntimeError(f"{fail_key} boom")

    def pause_generation(self) -> None:
        self._record_and_maybe_fail("pause", "pause")

    def continue_generation(self) -> None:
        self._record_and_maybe_fail("continue", "continue")

    def is_fully_idle(self) -> bool:
        return self.idle

    def result_queue_empty(self) -> bool:
        return self.idle

    def sync_forward_stream(self) -> None:
        self.events.append("sync_stream")

    def release_memory_occupation(self, *, tags: list[str] | None = None) -> None:
        self._record_and_maybe_fail(f"release:{tags}", "release")

    def resume_memory_occupation(self, *, tags: list[str] | None = None) -> None:
        self.events.append(f"resume:{tags}")

    def flush_cache(self) -> bool:
        self.events.append("flush")
        if self.on_flush is not None:
            self.on_flush()
        if self.bug_mode == "flush_false":
            return False
        if self.bug_mode != "leaky_kv":
            self.kv_entries = 0
        return True

    def update_weights(
        self, target: pv.PolicyEpoch, *, flush_cache: bool = False
    ) -> list[pv.WeightSyncAck]:
        assert flush_cache is False
        self.weight_update_calls += 1
        self.events.append(f"update:v{target.version}")
        return _make_acks(target, self.ranks)

    def clear_gdn_states(self, *, slot_indices: Any = None) -> None:
        self.events.append("clear_gdn")
        if self.bug_mode != "leaky_gdn_temporal":
            self.temporal_dirty = 0
        if self.bug_mode != "leaky_gdn_conv":
            self.conv_dirty = 0

    def audit_stale_state(self) -> sg.StaleStateAudit:
        return sg.StaleStateAudit(self.kv_entries, self.temporal_dirty, self.conv_dirty)


def _make_controller(
    runtime: _FakeRuntime,
    policy: pv.RolloutVersionPolicy = pv.RolloutVersionPolicy.STRICT_SYNC,
    kv_backup: bool = False,
) -> sg.MilesSGLangLifecycleController:
    return sg.MilesSGLangLifecycleController(
        engine=runtime,
        initial_epoch=EPOCH_V1,
        expected_ranks=runtime.ranks,
        policy=policy,
        kv_cache_cpu_backup_enabled=kv_backup,
    )


def _make_interrupt_tracer(
    target_path: str, interrupt_step: int, hit_flag: list[bool]
) -> Callable[[FrameType, str, Any], Any]:
    line_count = 0

    def _trace(frame: FrameType, event: str, _arg: Any) -> Any:
        nonlocal line_count
        if event == "line" and frame.f_code.co_filename == target_path:
            line_count += 1
            if line_count == interrupt_step:
                hit_flag[0] = True
                raise KeyboardInterrupt("injected")
        return _trace

    return _trace


@pytest.mark.parametrize(
    "builder,expected_exc",
    [
        (lambda: pv.PolicyEpoch(True, "ok"), TypeError),
        (lambda: pv.PolicyEpoch(-1, "ok"), ValueError),
        (lambda: pv.PolicyEpoch(1, "  "), ValueError),
        (lambda: pv.WeightSyncAck(False, 1, "ok"), TypeError),
        (lambda: pv.CacheInvalidationAck(True, 1, "ok"), TypeError),
        (lambda: pv.VersionedSegment(1, "ok", (0, 2), (-0.1,)), ValueError),
        (lambda: pv.VersionedSegment(1, "ok", (2, 2), ()), ValueError),
        (lambda: pv.VersionedSegment(1, "ok", (0, 1), (0.01,)), ValueError),
        (lambda: pv.VersionedSegment(1, "ok", (0, 1), (math.nan,)), ValueError),
        (lambda: pv.VersionedSegment(1, "ok", (0, 1), (-math.inf,)), ValueError),
        (lambda: pv.VersionedSegment(1, "ok", (0, 1), (-(10**400),)), ValueError),
        (lambda: pv.VersionedSegment(1, "ok", (0, 1), (True,)), TypeError),
        (lambda: sg.StaleStateAudit(True, 0, 0), TypeError),
        (lambda: sg.StaleStateAudit(0, -1, 0), ValueError),
        (lambda: pv.RolloutProvenance("r", ()), ValueError),
        (lambda: pv.RolloutProvenance("r", (_make_segment(EPOCH_V1, (1, 2)),)), ValueError),
        (
            lambda: pv.RolloutProvenance(
                "r", (_make_segment(EPOCH_V1, (0, 2)), _make_segment(EPOCH_V2, (3, 4)))
            ),
            ValueError,
        ),
        (
            lambda: pv.RolloutProvenance(
                "r", (_make_segment(EPOCH_V2, (0, 2)), _make_segment(EPOCH_V1, (2, 4)))
            ),
            ValueError,
        ),
        (
            lambda: pv.RolloutProvenance(
                "r",
                (
                    _make_segment(EPOCH_V1, (0, 1)),
                    _make_segment(pv.PolicyEpoch(1, "x"), (1, 2)),
                ),
            ),
            ValueError,
        ),
        (
            lambda: pv.RolloutProvenance(
                "r",
                (
                    _make_segment(EPOCH_V1, (0, 1), raw_logprobs=True),
                    _make_segment(EPOCH_V2, (1, 2), raw_logprobs=False),
                ),
            ),
            ValueError,
        ),
        (
            lambda: pv.RolloutProvenance(
                "r", (_make_segment(EPOCH_V1, (0, 2)),), response_token_ids=(1,)
            ),
            ValueError,
        ),
    ],
)
def test_value_object_guards_and_immutability(
    builder: Callable[[], Any], expected_exc: type[Exception]
) -> None:
    with pytest.raises(expected_exc):
        builder()

    frozen = pv.FrozenRollout("r1", (_make_segment(EPOCH_V1, (0, 2)),), prompt_token_ids=(7,))
    with pytest.raises(pv.PolicyLifecycleError):
        _ = frozen.prefix_token_ids

    with pytest.raises(AttributeError):
        EPOCH_V1.version = 9  # type: ignore[misc]

    mutable_span: Any = [0, 2]
    segment = pv.VersionedSegment(1, "ok", mutable_span, (-0.1, -0.2))
    mutable_span[0] = 99
    assert segment.token_span == (0, 2)


def test_strict_sync_and_async_partial_rollout_provenance() -> None:
    strict = pv.RolloutVersionPolicy.STRICT_SYNC
    async_pol = pv.RolloutVersionPolicy.ASYNC_PARTIAL_ROLLOUT

    single = pv.RolloutProvenance("s1", (_make_segment(EPOCH_V2, (0, 2)),))
    assert single.is_whole_trajectory_bitwise_comparable(EPOCH_V2)
    assert not single.is_whole_trajectory_bitwise_comparable(EPOCH_V1)
    non_raw = pv.RolloutProvenance("s2", (_make_segment(EPOCH_V2, (0, 2), raw_logprobs=False),))
    assert not non_raw.is_whole_trajectory_bitwise_comparable(EPOCH_V2)

    single.validate_for_training(2, policy=strict, trainer_epoch=EPOCH_V2)
    for policy, staleness in ((strict, 1), (async_pol, -1)):
        with pytest.raises(ValueError):
            single.validate_for_training(2, policy=policy, max_staleness=staleness)
    with pytest.raises(pv.StalePolicyVersionError):
        single.validate_for_training(2, policy=strict, trainer_epoch=pv.PolicyEpoch(2, "wrong"))

    controller = _make_controller(_FakeRuntime(), policy=async_pol)
    assert controller.admit_rollout("req-a", prompt_token_ids=(10, 11)) == EPOCH_V1
    seg_v1 = _make_segment(EPOCH_V1, (0, 2))
    seg_v2 = _make_segment(EPOCH_V2, (2, 4))

    def _freeze_on_drain(
        segment: pv.VersionedSegment, response_ids: tuple[int, ...]
    ) -> Callable[[pv.PolicyEpoch], Any]:
        return lambda _epoch: controller.freeze_inflight_rollout(
            "req-a", segment, response_token_ids=response_ids
        )

    controller.execute_weight_update(EPOCH_V2, on_drain=_freeze_on_drain(seg_v1, (21, 22)))
    resumed_v2, frozen_v1 = controller.resume_partial_rollout("req-a")
    assert resumed_v2 == EPOCH_V2
    assert frozen_v1.prefix_token_ids == (10, 11, 21, 22)

    controller.execute_weight_update(EPOCH_V3, on_drain=_freeze_on_drain(seg_v2, (23, 24)))
    resumed_v3, frozen_v2 = controller.resume_partial_rollout("req-a")
    assert resumed_v3 == EPOCH_V3
    assert frozen_v2.prefix_token_ids == (10, 11, 21, 22, 23, 24)

    provenance = controller.complete_rollout(
        "req-a", _make_segment(EPOCH_V3, (4, 6)), response_token_ids=(25, 26)
    )
    assert (provenance.oldest_policy_version, provenance.newest_policy_version) == (1, 3)
    assert provenance.segments[0].rollout_logprobs == seg_v1.rollout_logprobs
    assert not provenance.is_single_version
    assert provenance.requires_tis_for(3)

    provenance.validate_for_training(3, policy=async_pol, max_staleness=2)
    for trainer_version, policy, staleness in (
        (3, async_pol, 1),
        (2, async_pol, 5),
        (3, strict, 0),
    ):
        with pytest.raises(pv.StalePolicyVersionError):
            provenance.validate_for_training(
                trainer_version, policy=policy, max_staleness=staleness
            )

    masked_stale = pv.RolloutProvenance(
        "m1",
        (
            _make_segment(EPOCH_V1, (0, 2), loss_masked=True),
            _make_segment(EPOCH_V3, (2, 4)),
        ),
    )
    assert not masked_stale.requires_tis_for(3)
    masked_stale.validate_for_training(3, policy=async_pol, max_staleness=0)

    all_masked = pv.RolloutProvenance("m2", (_make_segment(EPOCH_V1, (0, 2), loss_masked=True),))
    with pytest.raises(pv.PolicyLifecycleError):
        all_masked.validate_for_training(3, policy=async_pol, max_staleness=5)


@pytest.mark.parametrize(
    "bug_mode,expected_dirty",
    [
        ("leaky_kv", ("kv_cache",)),
        ("flush_false", None),
        ("leaky_gdn_temporal", ("gdn_temporal",)),
        ("leaky_gdn_conv", ("gdn_conv",)),
        (None, ()),
    ],
)
def test_negative_and_positive_stale_state_controls(
    bug_mode: str | None, expected_dirty: tuple[str, ...] | None
) -> None:
    runtime = _FakeRuntime(bug_mode=bug_mode)
    controller = _make_controller(runtime)

    if bug_mode is None:
        assert controller.execute_weight_update(EPOCH_V2) == EPOCH_V2
        assert controller.state is pv.LifecycleState.SERVING
        assert controller.last_stale_state_audit == sg.StaleStateAudit(0, 0, 0)
        return

    with pytest.raises(pv.PolicyLifecycleError):
        controller.execute_weight_update(EPOCH_V2)
    assert controller.state is pv.LifecycleState.QUARANTINED
    assert controller.current_epoch == EPOCH_V1
    if expected_dirty is not None:
        assert runtime.audit_stale_state().dirty_families == expected_dirty

    with pytest.raises(pv.PolicyQuarantinedError):
        controller.admit_rollout("blocked")

    runtime.bug_mode = None
    assert controller.recover_from_quarantine(EPOCH_V2) == EPOCH_V2
    assert controller.state is pv.LifecycleState.SERVING


def test_barrier_fsm_acks_and_quarantine_recovery() -> None:
    observed_states: list[pv.LifecycleState] = []
    barrier = pv.PolicyVersionBarrier(EPOCH_V1, expected_ranks=(0, 1))

    with pytest.raises(pv.StalePolicyVersionError):
        barrier.run_update(
            EPOCH_V1,
            drain_fn=_noop_drain,
            update_fn=lambda _epoch: (),
            invalidate_fn=_ok_invalidate,
        )
    assert barrier.state is pv.LifecycleState.SERVING

    def _record_drain(_epoch: pv.PolicyEpoch) -> None:
        observed_states.append(barrier.state)

    def _record_update(epoch: pv.PolicyEpoch) -> list[pv.WeightSyncAck]:
        observed_states.append(barrier.state)
        return _make_acks(epoch)

    def _record_invalidate(epoch: pv.PolicyEpoch) -> list[pv.CacheInvalidationAck]:
        observed_states.append(barrier.state)
        return _make_inv_acks(epoch)

    published = barrier.run_update(
        EPOCH_V2,
        drain_fn=_record_drain,
        update_fn=_record_update,
        invalidate_fn=_record_invalidate,
    )
    assert published == EPOCH_V2
    assert observed_states == [
        pv.LifecycleState.DRAINING,
        pv.LifecycleState.UPDATING,
        pv.LifecycleState.INVALIDATING,
    ]
    assert barrier.state is pv.LifecycleState.SERVING

    bad_ack_sets = (
        [pv.WeightSyncAck(0, 3, "sha-v3")],
        [pv.WeightSyncAck(0, 3, "sha-v3"), pv.WeightSyncAck(0, 3, "sha-v3")],
        [pv.WeightSyncAck(0, 3, "sha-v3"), pv.WeightSyncAck(9, 3, "sha-v3")],
        [pv.WeightSyncAck(0, 3, "sha-v3"), pv.WeightSyncAck(1, 3, "wrong")],
    )
    for bad_acks in bad_ack_sets:
        barrier_v2 = pv.PolicyVersionBarrier(EPOCH_V2, expected_ranks=(0, 1))
        with pytest.raises(pv.IncompleteRankAckError):
            barrier_v2.run_update(
                EPOCH_V3,
                drain_fn=_noop_drain,
                update_fn=_fixed_acks(bad_acks),
                invalidate_fn=_ok_invalidate,
            )
        assert barrier_v2.state is pv.LifecycleState.QUARANTINED
        assert barrier_v2.current_epoch == EPOCH_V2

        with pytest.raises(pv.PolicyLifecycleError):
            barrier_v2.recover_from_quarantine(
                EPOCH_V3, acks=_make_acks(EPOCH_V3), cache_invalidated=False
            )
        with pytest.raises(pv.StalePolicyVersionError):
            barrier_v2.recover_from_quarantine(
                EPOCH_V1, acks=_make_acks(EPOCH_V1), cache_invalidated=True
            )

    # Multi-rank CacheInvalidationAck missing or mismatched rank fails closed into QUARANTINED.
    for bad_inv_acks in (
        [pv.CacheInvalidationAck(0, 3, "sha-v3")],
        [pv.CacheInvalidationAck(0, 3, "sha-v3"), pv.CacheInvalidationAck(1, 3, "wrong")],
    ):
        barrier_inv = pv.PolicyVersionBarrier(EPOCH_V2, expected_ranks=(0, 1))
        with pytest.raises(pv.IncompleteRankAckError):
            barrier_inv.run_update(
                EPOCH_V3,
                drain_fn=_noop_drain,
                update_fn=lambda ep: _make_acks(ep),
                invalidate_fn=lambda _ep, ia=bad_inv_acks: ia,  # type: ignore[misc]
            )
        assert barrier_inv.state is pv.LifecycleState.QUARANTINED
        assert barrier_inv.current_epoch == EPOCH_V2

    runtime = _FakeRuntime(fail="continue")
    controller = _make_controller(runtime)
    with pytest.raises(RuntimeError, match="continue boom"):
        controller.execute_weight_update(EPOCH_V2)
    assert controller.state is pv.LifecycleState.QUARANTINED
    assert controller.current_epoch == EPOCH_V2

    with pytest.raises(pv.StalePolicyVersionError):
        controller.recover_from_quarantine(pv.PolicyEpoch(2, "conflict"))

    runtime.fail = None
    assert controller.recover_from_quarantine(EPOCH_V2) == EPOCH_V2
    assert controller.state is pv.LifecycleState.SERVING


def test_colocated_split_sleep_wake_and_subskill4_cases() -> None:
    runtime = _FakeRuntime()
    controller = _make_controller(runtime)
    train_states: list[pv.LifecycleState] = []

    def _on_train_step(epoch: pv.PolicyEpoch) -> None:
        train_states.append(controller.state)
        runtime.events.append(f"train:v{epoch.version}")

    controller.execute_weight_update(EPOCH_V2, on_train_step=_on_train_step)
    assert train_states == [pv.LifecycleState.UPDATING]
    # Pre-sleep runs logical flush only; physical clear_gdn + audit runs after KV_CACHE remap.
    assert "|".join(runtime.events) == (
        "pause|sync_stream|flush|release:['kv_cache', 'weights']|train:v2|"
        "resume:['weights']|update:v2|resume:['kv_cache']|flush|clear_gdn|continue"
    )
    assert controller.residency.can_serve
    assert not controller.residency.generation_paused

    # Case A: reject kv-first/combined resume; weights_valid=False alone must block serving.
    snapshot = controller.release_memory_occupation(
        tags=(sg.MemoryTag.KV_CACHE, sg.MemoryTag.WEIGHTS)
    )
    assert not snapshot.weights_mapped
    assert not snapshot.kv_cache_mapped

    invalid_calls = (
        lambda: controller.release_memory_occupation(tags=(sg.MemoryTag.WEIGHTS,)),
        lambda: controller.resume_memory_occupation(
            tags=(sg.MemoryTag.KV_CACHE, sg.MemoryTag.WEIGHTS)
        ),
        lambda: controller.resume_memory_occupation(tags=(sg.MemoryTag.KV_CACHE,)),
    )
    for bad_call in invalid_calls:
        with pytest.raises(pv.PolicyLifecycleError):
            bad_call()

    assert not controller.resume_memory_occupation(tags=(sg.MemoryTag.WEIGHTS,)).weights_valid
    controller.resume_memory_occupation(tags=(sg.MemoryTag.KV_CACHE,))
    controller.invalidate_all_caches()

    residency = controller.residency
    assert residency.weights_mapped
    assert residency.kv_cache_mapped
    assert residency.cache_invalidated
    assert not residency.weights_valid

    for blocked_call in (controller.continue_serving, lambda: controller.admit_rollout("stale-w")):
        with pytest.raises(pv.PolicyLifecycleError):
            blocked_call()

    # Case B: resumed kv_cache requires explicit invalidation before serving.
    controller_kv = _make_controller(_FakeRuntime())
    controller_kv.release_memory_occupation(tags=(sg.MemoryTag.KV_CACHE,))
    assert not controller_kv.resume_memory_occupation(
        tags=(sg.MemoryTag.KV_CACHE,)
    ).cache_invalidated
    with pytest.raises(pv.PolicyLifecycleError):
        controller_kv.continue_serving()
    assert controller_kv.invalidate_all_caches() == sg.StaleStateAudit(0, 0, 0)
    assert controller_kv.continue_serving().can_serve

    # Forbid kv_cache_cpu_backup; failed pause or release fails closed into QUARANTINED.
    controller_backup = _make_controller(_FakeRuntime(), kv_backup=True)
    with pytest.raises(pv.PolicyLifecycleError):
        controller_backup.execute_weight_update(EPOCH_V2)
    assert controller_backup.state is pv.LifecycleState.SERVING

    for fail_mode, expected_kv_mapped in (("pause", True), ("release", False)):
        failing_ctrl = _make_controller(_FakeRuntime(fail=fail_mode))
        with pytest.raises(RuntimeError, match=f"{fail_mode} boom"):
            failing_ctrl.release_memory_occupation(tags=(sg.MemoryTag.KV_CACHE,))
        assert failing_ctrl.state is pv.LifecycleState.QUARANTINED
        assert failing_ctrl.residency.kv_cache_mapped is expected_kv_mapped


def test_sglang_runtime_adapter_live_shape_and_torch_tensors() -> None:
    use_torch = importlib.util.find_spec("torch") is not None
    if use_torch:
        import torch

        temporal: Any = torch.ones((2, 4, 3), dtype=torch.float32)
        conv0: Any = torch.ones((2, 4, 2), dtype=torch.bfloat16)
    else:
        temporal = [[[1.0] for _ in range(4)] for _ in range(2)]
        conv0 = [[[1.0] for _ in range(4)] for _ in range(2)]

    cleared_calls: list[Any] = []
    stream_sync_count = [0]
    stream_entered = [0]
    evictable_kv = [3]
    leak_conv = [False]

    class _FakeStream:
        def synchronize(self) -> None:
            stream_sync_count[0] += 1

        def __enter__(self) -> _FakeStream:
            stream_entered[0] += 1
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

    def _clear_slots(slot_indices: Any) -> None:
        cleared_calls.append(slot_indices)
        if use_torch:
            temporal[:, slot_indices] = 0
            if not leak_conv[0]:
                conv0[:, slot_indices] = 0
            return
        for layer_idx in range(2):
            for slot_idx in slot_indices:
                temporal[layer_idx][slot_idx] = [0.0]
                if not leak_conv[0]:
                    conv0[layer_idx][slot_idx] = [0.0]

    mamba_pool = SimpleNamespace(
        mamba_cache=SimpleNamespace(temporal=temporal, conv=[conv0]),
        clear_slots=_clear_slots,
    )
    scheduler = SimpleNamespace(
        running_batch=SimpleNamespace(is_empty=lambda: True),
        waiting_queue=[],
        result_queue=[],
        forward_stream=_FakeStream(),
        req_to_token_pool=SimpleNamespace(mamba_pool=mamba_pool),
        tree_cache=SimpleNamespace(
            evictable_size=lambda: evictable_kv[0], protected_size=lambda: 0
        ),
    )

    def _flush_ok() -> dict[str, bool]:
        evictable_kv[0] = 0
        return {"success": True}

    engine = SimpleNamespace(
        scheduler=scheduler,
        pause_generation=lambda: None,
        continue_generation=lambda: None,
        flush_cache=_flush_ok,
        update_weights=lambda epoch, *, flush_cache=False: (True, f"v{epoch.version}"),
    )

    adapter = sg.SGLangRuntimeAdapter(engine, rank=0)
    assert adapter.audit_stale_state() == sg.StaleStateAudit(3, 4, 4)

    controller = sg.MilesSGLangLifecycleController(
        engine=adapter, initial_epoch=EPOCH_V1, expected_ranks=(0,)
    )
    assert controller.execute_weight_update(EPOCH_V2) == EPOCH_V2
    assert stream_sync_count[0] == 2
    assert stream_entered[0] == 1
    assert len(cleared_calls) == 1
    assert controller.last_stale_state_audit == sg.StaleStateAudit(0, 0, 0)

    if use_torch:
        assert sg._dirty_slots(torch.empty((2, 0, 3))) == 0

        # Cover SGLang 0.5.x capability paths: MambaRadixCache split counters + in-place zero_().
        mamba_radix_cache = SimpleNamespace(
            full_evictable_size=lambda: 1,
            mamba_evictable_size=lambda: 1,
            full_protected_size=lambda: 1,
            mamba_protected_size=lambda: 1,
        )
        raw_mamba_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(
                temporal=torch.ones((2, 3, 2)),
                conv=[torch.ones((2, 3, 2))],
            )
        )
        raw_adapter = sg.SGLangRuntimeAdapter(
            SimpleNamespace(req_to_token_pool=raw_mamba_pool, tree_cache=mamba_radix_cache)
        )
        assert raw_adapter.audit_stale_state() == sg.StaleStateAudit(4, 3, 3)
        raw_adapter.clear_gdn_states()
        assert raw_adapter.audit_stale_state() == sg.StaleStateAudit(4, 0, 0)

        conv0[:, :] = 1
    else:
        conv0[0][0][0] = 1.0

    leak_conv[0] = True
    with pytest.raises(pv.PolicyLifecycleError, match="gdn_conv"):
        controller.execute_weight_update(EPOCH_V3)
    assert controller.state is pv.LifecycleState.QUARANTINED


def test_adapter_fail_closed_drain_tree_cache_ima_and_worker_rpc() -> None:
    # 1. Driver-only engine without scheduler or worker callbacks fails closed on drain/GDN/audit.
    driver_only = SimpleNamespace(
        pause_generation=lambda: None,
        continue_generation=lambda: None,
        flush_cache=lambda: True,
        release_memory_occupation=lambda *, tags=None: None,
        resume_memory_occupation=lambda *, tags=None: None,
        update_weights=lambda ep, *, flush_cache=False: _make_acks(ep),
    )
    bare_adapter = sg.SGLangRuntimeAdapter(driver_only, rank=0)
    for fn in (
        bare_adapter.is_fully_idle,
        bare_adapter.result_queue_empty,
        bare_adapter.sync_forward_stream,
        bare_adapter.clear_gdn_states,
        bare_adapter.audit_stale_state,
    ):
        with pytest.raises(pv.PolicyLifecycleError):
            fn()

    # Truthy non-bool returns from drain probes must fail closed (never coerce via bool()).
    truthy_drain_adapter = sg.SGLangRuntimeAdapter(
        driver_only, worker_drain_fn=lambda: {"idle": False}  # type: ignore[arg-type,return-value]
    )
    with pytest.raises(pv.PolicyLifecycleError, match="must return bool"):
        truthy_drain_adapter.is_fully_idle()
    with pytest.raises(pv.PolicyLifecycleError, match="must return bool"):
        truthy_drain_adapter.result_queue_empty()

    truthy_engine_adapter = sg.SGLangRuntimeAdapter(
        SimpleNamespace(is_fully_idle=lambda: "busy", result_queue_empty=lambda: 1)
    )
    with pytest.raises(pv.PolicyLifecycleError, match="must return bool"):
        truthy_engine_adapter.is_fully_idle()
    with pytest.raises(pv.PolicyLifecycleError, match="must return bool"):
        truthy_engine_adapter.result_queue_empty()

    # Missing even a single drain method on a raw engine must fail closed in controller.
    missing_sync_engine = SimpleNamespace(
        ranks=(0,),
        pause_generation=lambda: None,
        continue_generation=lambda: None,
        is_fully_idle=lambda: True,
        result_queue_empty=lambda: True,
        flush_cache=lambda: True,
        update_weights=lambda ep, *, flush_cache=False: _make_acks(ep, (0,)),
        clear_gdn_states=lambda: None,
        audit_stale_state=lambda: sg.StaleStateAudit(0, 0, 0),
    )
    ctrl_missing = sg.MilesSGLangLifecycleController(
        engine=missing_sync_engine, initial_epoch=EPOCH_V1, expected_ranks=(0,)
    )
    with pytest.raises(pv.PolicyLifecycleError, match="sync_forward_stream"):
        ctrl_missing.execute_weight_update(EPOCH_V2)
    assert ctrl_missing.state is pv.LifecycleState.QUARANTINED

    # 2. tree_cache=None fails closed by default; succeeds only with radix_cache_disabled=True.
    pool = SimpleNamespace(
        mamba_cache=SimpleNamespace(temporal=[[[0.0]]], conv=[[[[0.0]]]]),
        clear_slots=lambda _idxs: None,
    )
    no_tree_adapter = sg.SGLangRuntimeAdapter(SimpleNamespace(req_to_token_pool=pool))
    with pytest.raises(pv.PolicyLifecycleError, match="tree_cache is None"):
        no_tree_adapter.audit_stale_state()

    disabled_tree_adapter = sg.SGLangRuntimeAdapter(
        SimpleNamespace(req_to_token_pool=pool), radix_cache_disabled=True
    )
    assert disabled_tree_adapter.audit_stale_state() == sg.StaleStateAudit(0, 0, 0)

    bad_tree_adapter = sg.SGLangRuntimeAdapter(
        SimpleNamespace(req_to_token_pool=pool, tree_cache=object())
    )
    with pytest.raises(pv.PolicyLifecycleError, match="Unsupported tree_cache"):
        bad_tree_adapter.audit_stale_state()

    # 3. CuMem IMA guard blocks GDN clear/audit before touching buffers while KV_CACHE is unmapped.
    clear_touched = [0]
    pool_ima = SimpleNamespace(
        mamba_cache=SimpleNamespace(temporal=[[[1.0]]], conv=[[[[1.0]]]]),
        clear_slots=lambda _idxs: clear_touched.__setitem__(0, clear_touched[0] + 1),
    )
    ima_engine = SimpleNamespace(
        req_to_token_pool=pool_ima,
        release_memory_occupation=lambda *, tags=None: None,
        resume_memory_occupation=lambda *, tags=None: None,
    )
    ima_adapter = sg.SGLangRuntimeAdapter(ima_engine, radix_cache_disabled=True)
    with pytest.raises(TypeError, match="sequence of MemoryTag/str"):
        ima_adapter.release_memory_occupation(tags="kv_cache")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sequence of MemoryTag/str"):
        ima_adapter.resume_memory_occupation(tags="kv_cache")  # type: ignore[arg-type]
    ima_adapter.release_memory_occupation(tags=[sg.MemoryTag.KV_CACHE])
    assert not ima_adapter.kv_cache_mapped
    with pytest.raises(pv.PolicyLifecycleError, match="CuMem IMA guard"):
        ima_adapter.clear_gdn_states()
    with pytest.raises(pv.PolicyLifecycleError, match="CuMem IMA guard"):
        ima_adapter.audit_stale_state()
    assert clear_touched[0] == 0

    ima_adapter.resume_memory_occupation(tags=["kv_cache"])
    assert ima_adapter.kv_cache_mapped
    ima_adapter.clear_gdn_states()
    assert clear_touched[0] == 1

    # Failed release_memory_occupation must still fail-closed sync kv_cache_mapped=False on a
    # separate gdn_adapter so subsequent GDN accesses cannot trigger unmapped CuMem IMA.
    failing_rel_rt = _FakeRuntime(ranks=(0,), fail="release")
    separate_gdn = sg.SGLangRuntimeAdapter(
        SimpleNamespace(req_to_token_pool=pool_ima), radix_cache_disabled=True
    )
    ctrl_sep = sg.MilesSGLangLifecycleController(
        engine=failing_rel_rt,
        initial_epoch=EPOCH_V1,
        expected_ranks=(0,),
        gdn_adapter=separate_gdn,
    )
    with pytest.raises(RuntimeError, match="release boom"):
        ctrl_sep.release_memory_occupation(tags=(sg.MemoryTag.KV_CACHE,))
    assert not separate_gdn.kv_cache_mapped
    with pytest.raises(pv.PolicyLifecycleError, match="CuMem IMA guard"):
        separate_gdn.clear_gdn_states()

    # 4. Decoupled multi-rank worker_*_fn callbacks succeed cleanly and reject missing rank acks.
    cleared_flag = [False]
    synced_flag = [False]
    reported_ranks: list[int] = [0, 1]
    rpc_adapter = sg.SGLangRuntimeAdapter(
        driver_only,
        rank=0,
        worker_drain_fn=lambda: True,
        worker_sync_stream_fn=lambda: synced_flag.__setitem__(0, True),
        worker_clear_gdn_fn=lambda _slots: cleared_flag.__setitem__(0, True),
        worker_audit_fn=lambda: {r: sg.StaleStateAudit(0, 0, 0) for r in reported_ranks},
    )
    rpc_ctrl = sg.MilesSGLangLifecycleController(
        engine=rpc_adapter, initial_epoch=EPOCH_V1, expected_ranks=(0, 1)
    )
    assert rpc_ctrl.execute_weight_update(EPOCH_V2) == EPOCH_V2
    assert synced_flag[0] and cleared_flag[0]

    # Missing rank 1 from worker_audit_fn must fail closed with IncompleteRankAckError.
    reported_ranks[:] = [0]
    with pytest.raises(pv.IncompleteRankAckError, match="invalidation_acks"):
        rpc_ctrl.execute_weight_update(EPOCH_V3)
    assert rpc_ctrl.state is pv.LifecycleState.QUARANTINED


def test_adapter_asyncio_loop_safety_and_quarantine_abort_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Install lightweight stub for sglang.srt.managers.io_struct so the test stays stdlib-only.
    io_stub = ModuleType("sglang.srt.managers.io_struct")
    io_stub.PauseGenerationReqInput = lambda: "pause_req"  # type: ignore[attr-defined]
    io_stub.ContinueGenerationReqInput = lambda: "continue_req"  # type: ignore[attr-defined]
    for pkg_name in ("sglang", "sglang.srt", "sglang.srt.managers"):
        monkeypatch.setitem(sys.modules, pkg_name, ModuleType(pkg_name))
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.io_struct", io_stub)

    seen_ops: list[tuple[str, Any]] = []

    class _FakeTokenizerManager:
        async def pause_generation(self, req: Any) -> None:
            seen_ops.append(("pause", req))

        async def continue_generation(self, req: Any) -> None:
            seen_ops.append(("continue", req))

    # 1. Async direct engine.pause_generation must fail closed on sync call (no unawaited coro).
    async def _async_direct_pause() -> None:
        seen_ops.append(("direct_pause", None))

    async_direct_adapter = sg.SGLangRuntimeAdapter(
        SimpleNamespace(pause_generation=_async_direct_pause)
    )
    with pytest.raises(pv.PolicyLifecycleError, match="async_pause_generation"):
        async_direct_adapter.pause_generation()
    asyncio.run(async_direct_adapter.async_pause_generation())
    assert seen_ops == [("direct_pause", None)]
    seen_ops.clear()

    # 2. Running event loop on SAME thread: sync call raises cleanly; async_* succeeds.
    async def _run_in_same_loop() -> None:
        loop = asyncio.get_running_loop()
        eng = SimpleNamespace(loop=loop, tokenizer_manager=_FakeTokenizerManager())
        adapter = sg.SGLangRuntimeAdapter(eng, loop_timeout_s=2.0)
        with pytest.raises(pv.PolicyLifecycleError, match="running event loop thread"):
            adapter.pause_generation()
        with pytest.raises(pv.PolicyLifecycleError, match="running event loop thread"):
            adapter.continue_generation()
        await adapter.async_pause_generation()
        await adapter.async_continue_generation()

    asyncio.run(_run_in_same_loop())
    assert seen_ops == [("pause", "pause_req"), ("continue", "continue_req")]

    # 2. Running event loop on BACKGROUND thread: sync call dispatches via run_coroutine_threadsafe.
    bg_loop = asyncio.new_event_loop()
    bg_ready = threading.Event()

    def _run_bg_loop() -> None:
        asyncio.set_event_loop(bg_loop)
        bg_loop.call_soon(bg_ready.set)
        bg_loop.run_forever()

    bg_thread = threading.Thread(target=_run_bg_loop, daemon=True)
    bg_thread.start()
    assert bg_ready.wait(timeout=5.0)
    try:
        seen_ops.clear()
        bg_eng = SimpleNamespace(loop=bg_loop, tokenizer_manager=_FakeTokenizerManager())
        bg_adapter = sg.SGLangRuntimeAdapter(bg_eng, loop_timeout_s=2.0)
        bg_adapter.pause_generation()
        bg_adapter.continue_generation()
        assert seen_ops == [("pause", "pause_req"), ("continue", "continue_req")]
    finally:
        bg_loop.call_soon_threadsafe(bg_loop.stop)
        bg_thread.join(timeout=5.0)
        bg_loop.close()

    # 3. recover_from_quarantine refuses overwrite while undrained/non-idle; succeeds w/ abort.
    runtime = _FakeRuntime()
    controller = _make_controller(runtime)
    assert controller.admit_rollout("still-running") == EPOCH_V1
    runtime.idle = False
    controller._barrier.quarantine("simulated mid-flight fault")

    with pytest.raises(pv.PolicyLifecycleError, match="Drain incomplete"):
        controller.recover_from_quarantine(EPOCH_V2)
    assert runtime.weight_update_calls == 0

    aborted = [False]

    def _abort_inflight() -> None:
        aborted[0] = True
        runtime.idle = True

    assert controller.recover_from_quarantine(EPOCH_V2, on_abort=_abort_inflight) == EPOCH_V2
    assert aborted[0]
    assert runtime.weight_update_calls == 1
    assert controller.state is pv.LifecycleState.SERVING
    assert controller._barrier.is_drained

    # Also verify recover_from_quarantine rejects when barrier is drained but engine is non-idle.
    rt_busy = _FakeRuntime()
    ctrl_busy = _make_controller(rt_busy)
    ctrl_busy._barrier.quarantine("busy engine fault")
    rt_busy.idle = False
    with pytest.raises(pv.PolicyLifecycleError, match="Engine not idle"):
        ctrl_busy.recover_from_quarantine(EPOCH_V2)
    assert rt_busy.weight_update_calls == 0


def test_concurrency_toctou_interrupt_sweep_and_stdlib_import() -> None:
    runtime = _FakeRuntime()
    controller = _make_controller(runtime)
    toctou_blocked = [False]

    def _flush_probe() -> None:
        assert controller.state is pv.LifecycleState.SERVING
        assert not controller.residency.generation_paused
        with pytest.raises(pv.PolicyLifecycleError, match="paused or updating"):
            controller.admit_rollout("sneaky")
        toctou_blocked[0] = True

    runtime.on_flush = _flush_probe
    controller.invalidate_all_caches()
    assert toctou_blocked[0]
    runtime.on_flush = None

    assert controller.admit_rollout("w1") == EPOCH_V1
    worker = threading.Thread(
        target=lambda: controller.complete_rollout("w1", _make_segment(EPOCH_V1, (0, 2)))
    )

    def _drain_join(_epoch: pv.PolicyEpoch) -> None:
        worker.start()
        worker.join(timeout=5.0)

    controller.execute_weight_update(EPOCH_V2, on_drain=_drain_join)
    assert not worker.is_alive()
    assert controller.current_epoch == EPOCH_V2

    def _make_barrier_case() -> tuple[Any, Callable[[], Any]]:
        barrier = pv.PolicyVersionBarrier(EPOCH_V1, expected_ranks=(0,))
        acks_fn = _fixed_acks(_make_acks(EPOCH_V2, (0,)))
        return barrier, lambda: barrier.run_update(
            EPOCH_V2,
            drain_fn=_noop_drain,
            update_fn=acks_fn,
            invalidate_fn=_ok_invalidate,
        )

    def _make_controller_case() -> tuple[Any, Callable[[], Any]]:
        ctrl = _make_controller(_FakeRuntime(ranks=(0,)))
        return ctrl, lambda: ctrl.execute_weight_update(EPOCH_V2)

    # Sweep KeyboardInterrupt at every executed line to verify fail-closed quarantine and recovery.
    for module_path, case_factory in (
        (pv.__file__, _make_barrier_case),
        (sg.__file__, _make_controller_case),
    ):
        assert module_path is not None
        interrupted_count = 0
        reached_completion = False
        previous_trace = sys.gettrace()

        for step in range(1, 1000):
            target_obj, run_fn = case_factory()
            hit_flag = [False]
            try:
                sys.settrace(_make_interrupt_tracer(module_path, step, hit_flag))
                try:
                    run_fn()
                finally:
                    sys.settrace(previous_trace)
            except KeyboardInterrupt:
                interrupted_count += 1
                assert target_obj.state in (
                    pv.LifecycleState.SERVING,
                    pv.LifecycleState.QUARANTINED,
                )
                if target_obj.state is pv.LifecycleState.QUARANTINED:
                    if isinstance(target_obj, pv.PolicyVersionBarrier):
                        recovered = target_obj.recover_from_quarantine(
                            EPOCH_V2,
                            acks=_make_acks(EPOCH_V2, (0,)),
                            cache_invalidated=True,
                        )
                    else:
                        recovered = target_obj.recover_from_quarantine(EPOCH_V2)
                    assert recovered == EPOCH_V2
            else:
                assert not hit_flag[0]
                assert target_obj.state is pv.LifecycleState.SERVING
                reached_completion = True
                break

        assert (
            reached_completion
        ), f"Interrupt sweep did not finish within 1000 steps for {module_path}"
        assert interrupted_count >= 5

    # Verify zero third-party top-level imports under python -O (explicit raise, never assert).
    probe = (
        "import pathlib, sys, types\n"
        "root = pathlib.Path('.').resolve()\n"
        "parts = ('rl_engine', 'integrations', 'orchestrators', 'miles')\n"
        "for i in range(1, 5):\n"
        "    name = '.'.join(parts[:i])\n"
        "    mod = types.ModuleType(name)\n"
        "    mod.__path__ = [str(root.joinpath(*parts[:i]))]\n"
        "    sys.modules[name] = mod\n"
        "import rl_engine.integrations.orchestrators.miles.policy_version\n"
        "import rl_engine.integrations.orchestrators.miles.sglang_lifecycle\n"
        "bad = [k for k in ('torch', 'numpy', 'sglang', 'miles', 'megatron') if k in sys.modules]\n"
        "if bad:\n"
        "    raise RuntimeError(f'unexpected imports: {bad}')\n"
    )
    result = subprocess.run([sys.executable, "-O", "-c", probe], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
