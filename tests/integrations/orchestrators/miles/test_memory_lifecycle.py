# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from math import copysign
from threading import Barrier

import pytest

from rl_engine.integrations.orchestrators.miles.memory_lifecycle import (
    AccessMode,
    BufferDescriptor,
    BufferKind,
    EngineOffloadPolicy,
    EngineRole,
    EnvGuardError,
    InvalidPhaseTransitionError,
    InvalidResidencyTransitionError,
    LeaseState,
    MemoryLifecycleError,
    MemoryLifecycleStateMachine,
    OffloadPolicy,
    PhaseBufferPool,
    PhaseName,
    PrematureBufferReuseError,
    RematerializeCoverageItem,
    ResidencyState,
    ShardingConsistencyError,
    ShardingLayoutSpec,
    validate_rematerialize_coverage,
)


@pytest.mark.parametrize("tp,pp,dp,ep,world", [(1, 1, 4, 4, 4), (2, 1, 2, 4, 4), (1, 2, 8, 8, 16)])
def test_qwen_sharding(tp, pp, dp, ep, world):
    ShardingLayoutSpec(EngineRole.TRAINING, world, tp, pp, 1, dp, ep, 1, True, 256, 2, 48)


@pytest.mark.parametrize(
    "changes",
    [
        {"kv_shard_source": "ep"},
        {"gdn_shard_source": "ep"},
        {"num_experts": 255},
        {"world_size": 8},
        {"sp_enabled": False},
        {"cp": True},
        {"etp": 2},
        {"num_attention_kv_heads": 3},
        {"num_gdn_value_heads": 3},
        {"kv_shard_source": "unknown"},
        {"num_experts": False},
    ],
)
def test_invalid_qwen_sharding(changes):
    layout = ShardingLayoutSpec(EngineRole.TRAINING, 4, 2, 1, 1, 2, 4, 1, True, 256, 2, 48)
    with pytest.raises(ShardingConsistencyError):
        replace(layout, **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"colocate_memory_peak_device": "gpu", "offload_train": False},
        {"colocate_memory_peak_device": "gpu", "offload_rollout": False},
        {"chunked_optimizer_state_offload": True, "async_ckpt_save": True},
        {"placement_mode": "disaggregated", "needs_rollout_offload": True},
        {"rematerialize_param_from_master_weight": True, "offload_train": False},
        {"rematerialize_param_from_master_weight": True, "offload_train_target": "disk"},
        {"rematerialize_param_from_master_weight": True, "lora_enabled": True},
        {"rematerialize_param_from_master_weight": True, "use_precision_aware_optimizer": True},
        {"overlap_cpu_optimizer_d2h_h2d": True},
        {"colocate_memory_peak_device": "gpu", "offload_train_target": "disk"},
        {"needs_rollout_offload": True, "offload_rollout_level": ()},
    ],
)
def test_invalid_policy(changes):
    with pytest.raises(EnvGuardError):
        replace(OffloadPolicy(offload_train=True, offload_rollout=True), **changes)


def test_selective_offload_uses_physical_device_overlap():
    for rollout, enabled, expected in [
        (("node-b:0",), True, False),
        (("node-a:1", "node-a:0"), True, True),
        (("node-a:0",), False, False),
    ]:
        engine = EngineOffloadPolicy("rollout-0", rollout, ("node-a:0",), enabled)
        assert engine.needs_rollout_offload is expected
        assert engine.enable_memory_saver is expected


@pytest.mark.parametrize("precision,cast", [(True, "hdo_replay"), (False, "mcore_main_to_model")])
def test_rematerialization_inventory(precision, cast):
    items = [
        RematerializeCoverageItem(f"layer.{i}.A_log", "float32", True, False, False, True)
        for i in range(30)
    ] + [
        RematerializeCoverageItem("expert_bias", "bfloat16", True, True, False, True),
        RematerializeCoverageItem("frozen", "bfloat16", False, True, False, True),
        RematerializeCoverageItem("expert", "bfloat16", True, False, True, False),
        RematerializeCoverageItem("dense", "bfloat16", True, True, False, False),
    ]
    expected = {item.name for item in items}
    assert validate_rematerialize_coverage(items, precision, expected_names=expected) == cast
    for index in (0, 30, 31, 32, 33):
        incomplete = items[:index] + items[index + 1 :]
        with pytest.raises(ShardingConsistencyError, match=items[index].name):
            validate_rematerialize_coverage(incomplete, precision, expected_names=expected)
        incomplete.append(
            replace(
                items[index], in_ddp_buffer=index < 32, in_ep_buffer=False, in_extras_backup=False
            )
        )
        with pytest.raises(ShardingConsistencyError, match=items[index].name):
            validate_rematerialize_coverage(incomplete, precision, expected_names=expected)


def descriptor(kind=BufferKind.WEIGHT_STAGING, **kwargs):
    return BufferDescriptor(
        "staging",
        kind,
        EngineRole.TRAINING,
        "node-a:0",
        128,
        "bfloat16",
        "tp0",
        reusable_across_phases=True,
        **kwargs,
    )


def acquire(pool, mode=AccessMode.WRITE, **kwargs):
    return pool.acquire(
        "staging", holder="producer", phase=PhaseName.WEIGHT_UPDATE, mode=mode, **kwargs
    )


@pytest.mark.parametrize(
    "first,second",
    [
        (AccessMode.WRITE, AccessMode.WRITE),
        (AccessMode.READ, AccessMode.WRITE),
        (AccessMode.WRITE, AccessMode.READ),
    ],
)
def test_conflicting_leases(first, second):
    pool = PhaseBufferPool([descriptor()])
    acquire(pool, first)
    with pytest.raises(PrematureBufferReuseError):
        acquire(pool, second)


def test_readers_share_generation_until_last_release():
    pool = PhaseBufferPool([descriptor()])
    first = acquire(pool, AccessMode.READ)
    second = acquire(pool, AccessMode.READ)
    pool.release(first)
    assert pool.generation("staging") == 0
    pool.release(second)
    assert pool.generation("staging") == acquire(pool).generation == 1
    assert pool.reuse_checks()["max_concurrent_leases"] == 2


@pytest.mark.parametrize("kind", [BufferKind.IPC_SHARED, BufferKind.WEIGHT_STAGING])
def test_ipc_requires_each_consumer_and_full_group_barrier(kind):
    ranks = (0, 1, 2, 3)
    pool = PhaseBufferPool([descriptor(kind, requires_group_barrier=True, barrier_ranks=ranks)])
    lease = acquire(pool, event_token="copy")
    for rank in (0, 1, 2):
        pool.record_consumer_ack(lease, rank)
    with pytest.raises(PrematureBufferReuseError):
        pool.record_barrier(lease, "ipc", ranks[:3])
    with pytest.raises(PrematureBufferReuseError):
        pool.record_barrier(lease, "ipc", ranks)
    with pytest.raises(PrematureBufferReuseError):
        pool.release(lease)
    assert pool.lease_state(lease) == LeaseState.SYNC_PENDING
    with pytest.raises(PrematureBufferReuseError):
        acquire(pool)
    pool.record_consumer_ack(lease, 3)
    with pytest.raises(PrematureBufferReuseError):
        pool.release(lease)
    pool.record_barrier(lease, "ipc", ranks)
    with pytest.raises(PrematureBufferReuseError):
        pool.release(lease)
    pool.record_event_complete(lease, "copy")
    pool.release(lease)
    assert acquire(pool).generation == 1
    assert pool.reuse_checks()["barrier_gated_releases"] == 1


def test_lease_identity_generation_and_policy_version():
    pool = PhaseBufferPool([descriptor(policy_version=2)])
    with pytest.raises(PrematureBufferReuseError):
        acquire(pool, policy_version=1)
    first = acquire(pool, policy_version=2)
    with pytest.raises(PrematureBufferReuseError):
        pool.release(replace(first, holder="stranger"))
    pool.release(first)
    second = acquire(pool, policy_version=3)
    for stale in (first, replace(second, generation=0), replace(second)):
        with pytest.raises(PrematureBufferReuseError):
            pool.release(stale)
    pool.release(second)
    with pytest.raises(PrematureBufferReuseError):
        acquire(pool, expected_generation=1)


@pytest.mark.parametrize(
    "residency",
    [
        ResidencyState.PAUSED,
        ResidencyState.FREED,
        ResidencyState.OFFLOADED_CPU,
        ResidencyState.OFFLOADED_DISK,
    ],
)
def test_acquire_requires_resident_storage(residency):
    pool = PhaseBufferPool([descriptor()])
    pool.set_residency("staging", residency)
    with pytest.raises(InvalidResidencyTransitionError):
        acquire(pool)


def test_live_lease_prevents_physical_residency_change():
    pool = PhaseBufferPool([descriptor()])
    acquire(pool)
    with pytest.raises(PrematureBufferReuseError):
        pool.set_residency("staging", ResidencyState.PAUSED)


def test_grad_pause_requires_completion_and_explicit_discard():
    sm = MemoryLifecycleStateMachine(OffloadPolicy())
    sm.grad_sync_in_flight = True
    with pytest.raises(InvalidPhaseTransitionError):
        sm.pause_train_tag("grad_buffer", discard_grads=True)
    sm.grad_sync_in_flight = False
    sm.has_unconsumed_grads = True
    with pytest.raises(InvalidPhaseTransitionError):
        sm.pause_train_tag("grad_buffer")
    sm.pause_train_tag("grad_buffer", discard_grads=True)
    with pytest.raises(InvalidResidencyTransitionError):
        sm.pause_train_tag("grad_buffer")
    sm.resume_train_tag("grad_buffer")
    with pytest.raises(InvalidResidencyTransitionError):
        sm.resume_train_tag("grad_buffer")


def test_optimizer_and_swap_require_finished_work():
    pool = PhaseBufferPool([descriptor(BufferKind.OPT_STATE_GPU)])
    sm = MemoryLifecycleStateMachine(OffloadPolicy(), pool)
    with pytest.raises(InvalidPhaseTransitionError):
        sm.transition(PhaseName.TRAIN_OPTIMIZER_STEP)
    sm.transition(PhaseName.ROLLOUT_ACTIVE)
    with pytest.raises(InvalidPhaseTransitionError):
        sm.transition(PhaseName.ROLLOUT_TO_TRAIN_SWAP)
    sm.sglang_idle = True
    sm.transition(PhaseName.ROLLOUT_TO_TRAIN_SWAP)
    sm.transition(PhaseName.TRAIN_FORWARD_BACKWARD)
    sm.active_async_ckpt = True
    with pytest.raises(InvalidPhaseTransitionError):
        sm.transition(PhaseName.TRAIN_OPTIMIZER_STEP)
    sm.active_async_ckpt = False
    sm.grad_sync_in_flight = True
    with pytest.raises(InvalidPhaseTransitionError):
        sm.transition(PhaseName.TRAIN_OPTIMIZER_STEP)
    sm.grad_sync_in_flight = False
    sm.transition(PhaseName.TRAIN_OPTIMIZER_STEP)
    lease = pool.acquire(
        "staging", holder="hdo", phase=sm.phase, mode=AccessMode.WRITE, event_token="h2d"
    )
    with pytest.raises(InvalidPhaseTransitionError):
        sm.transition(PhaseName.TRAIN_TO_UPDATE_SWAP)
    pool.record_event_complete(lease, "h2d")
    pool.release(lease)
    sm.transition(PhaseName.TRAIN_TO_UPDATE_SWAP)


def test_active_checkpoint_blocks_cpu_optimizer_buffer():
    pool = PhaseBufferPool([descriptor(BufferKind.OPT_STATE_CPU)])
    sm = MemoryLifecycleStateMachine(OffloadPolicy(), pool)
    sm.active_async_ckpt = True
    with pytest.raises(PrematureBufferReuseError):
        acquire(pool)
    sm.active_async_ckpt = False
    pool.release(acquire(pool))


def test_failure_retires_live_storage_keeps_first_root_and_serializes():
    pool = PhaseBufferPool([descriptor()])
    sm = MemoryLifecycleStateMachine(OffloadPolicy(), pool)
    lease = acquire(pool)
    first = RuntimeError("copy failed")
    sm.fail(first)
    sm.fail(RuntimeError("cleanup failed"))
    assert sm.first_failure is first
    assert sm.phase == PhaseName.ERRORED
    assert pool.lease_state(lease) == LeaseState.RETIRED
    assert pool.generation("staging") == 1
    with pytest.raises(PrematureBufferReuseError):
        acquire(pool)
    report = json.loads(json.dumps(sm.evidence().to_dict()))
    assert report["measurement_status"] == "simulated"
    assert report["first_failure"]["message"] == "copy failed"
    window = report["peak_bytes_by_window"]["errored"]
    assert window["lifecycle_window"] == "errored"
    assert set(window["device"]) == {
        "train_weights_bytes",
        "rollout_weights_bytes",
        "gradients_bytes",
        "master_params_bytes",
        "optimizer_states_bytes",
        "kv_cache_bytes",
        "gdn_recurrent_state_bytes",
        "gdn_conv_state_bytes",
        "activations_bytes",
        "comm_buffers_bytes",
        "graph_capture_buffers_bytes",
        "phase_temp_buffers_bytes",
    }
    assert set(window["host"]) == {
        "cpu_optimizer_offload_bytes",
        "host_resident_weights_bytes",
        "transfer_staging_buffers_bytes",
        "process_overhead_bytes",
    }
    assert all(
        window[key] is None
        for key in (
            "device_allocated_peak_bytes",
            "device_reserved_peak_bytes",
            "host_peak_bytes",
            "transfer_d2h_ms",
            "transfer_h2d_ms",
            "offload_ms",
            "onload_ms",
            "sync_wait_ms",
        )
    )


def test_simulated_metrics_use_capacity_lifecycle_names():
    sm = MemoryLifecycleStateMachine(OffloadPolicy())
    sm.transition(PhaseName.ROLLOUT_ACTIVE, now_ms=10)
    sm.record_window_metrics(
        PhaseName.ROLLOUT_ACTIVE, device_allocated_peak_bytes=10, kv_cache_bytes=3
    )
    sm.record_window_metrics(PhaseName.ROLLOUT_ACTIVE, transfer_d2h_ms=0.75, kv_cache_bytes=2)
    sm.sglang_idle = True
    sm.transition(PhaseName.ROLLOUT_TO_TRAIN_SWAP, now_ms=12)
    sm.transition(PhaseName.TRAIN_FORWARD_BACKWARD, now_ms=13)
    report = sm.evidence().to_dict()
    rollout = report["peak_bytes_by_window"]["rollout_active"]
    assert rollout["lifecycle_window"] == "rollout_phase"
    assert rollout["device_allocated_peak_bytes"] == 10
    assert rollout["device"]["kv_cache_bytes"] == 3
    assert rollout["transfer_d2h_ms"] == 0.75
    assert (
        report["peak_bytes_by_window"]["train_forward_backward"]["lifecycle_window"]
        == "train_phase"
    )
    assert report["phase_transitions"][1]["duration_ms"] == 2


def test_failed_lifecycle_seals_idle_allocations_as_well_as_live_leases():
    pool = PhaseBufferPool([descriptor()])
    sm = MemoryLifecycleStateMachine(OffloadPolicy(), pool)
    sm.fail(RuntimeError("engine state is unknown"))
    with pytest.raises(PrematureBufferReuseError, match="engine state is unknown"):
        acquire(pool)


@pytest.mark.parametrize(
    "dtype",
    [
        "FLOAT32",
        "Float32",
        "fp32",
        "f32",
        "torch.float32",
        " float32 ",
        " TORCH.FP32 ",
    ],
)
def test_fp32_alias_requires_extras(dtype):
    item = RematerializeCoverageItem("A_log", dtype, True, True, False, False)
    with pytest.raises(ShardingConsistencyError, match="A_log.*extras"):
        validate_rematerialize_coverage([item], False)
    assert (
        validate_rematerialize_coverage([replace(item, in_extras_backup=True)], False)
        == "mcore_main_to_model"
    )


@pytest.mark.parametrize("dtype", [123, "", "   ", "torch.", "torch.  "])
def test_invalid_dtype_even_when_covered(dtype):
    item = RematerializeCoverageItem("dense", dtype, True, True, False, True)
    with pytest.raises(ShardingConsistencyError, match="dense.*metadata"):
        validate_rematerialize_coverage([item], False)


@pytest.mark.parametrize(
    "name,names",
    [
        ("   ", None),
        ("dense", ("dense", "dense")),
        ("dense", ("dense", "   ")),
    ],
)
def test_inventory_rejects_blank_and_duplicate_names(name, names):
    item = RematerializeCoverageItem(name, "bfloat16", True, True, False, False)
    with pytest.raises(ShardingConsistencyError, match="invalid or duplicate"):
        validate_rematerialize_coverage([item], False, expected_names=names)


@pytest.mark.parametrize(
    "engine_id,rollout,train",
    [
        ("   ", ("node:0",), ("node:0",)),
        ("rollout", ("   ",), ("node:0",)),
        ("rollout", ("node:0",), ("   ",)),
    ],
)
def test_engine_offload_rejects_blank_identities(engine_id, rollout, train):
    with pytest.raises(EnvGuardError):
        EngineOffloadPolicy(engine_id, rollout, train, True)


def test_barrier_id_must_identify_a_nonblank_group():
    pool = PhaseBufferPool([descriptor(requires_group_barrier=True, barrier_ranks=(0,))])
    lease = acquire(pool)
    pool.record_consumer_ack(lease, 0)
    with pytest.raises(PrematureBufferReuseError):
        pool.record_barrier(lease, " \t ", (0,))
    with pytest.raises(PrematureBufferReuseError):
        pool.release(lease)
    pool.record_barrier(lease, "ipc-tp", (0,))
    pool.release(lease)


def test_signed_zero_ms_is_reported_as_positive_zero():
    sm = MemoryLifecycleStateMachine(OffloadPolicy())
    sm.record_window_metrics(PhaseName.INIT, offload_ms=-0.0)
    window = sm.evidence().to_dict()["peak_bytes_by_window"]["init"]
    assert window["offload_ms"] == 0.0
    assert copysign(1, window["offload_ms"]) == 1


@pytest.mark.parametrize("operation", ["descriptor", "generation", "acquire", "set_residency"])
def test_unknown_buffer_ids_raise_domain_error(operation):
    pool = PhaseBufferPool()
    with pytest.raises(MemoryLifecycleError, match="missing"):
        if operation == "acquire":
            pool.acquire("missing", holder="train", phase=PhaseName.INIT, mode=AccessMode.READ)
        elif operation == "set_residency":
            pool.set_residency("missing", ResidencyState.PAUSED)
        else:
            getattr(pool, operation)("missing")


def test_cpu_optimizer_writer_blocks_checkpoint_start():
    pool = PhaseBufferPool([descriptor(BufferKind.OPT_STATE_CPU)])
    sm = MemoryLifecycleStateMachine(OffloadPolicy(), pool)
    lease = acquire(pool)
    with pytest.raises(PrematureBufferReuseError, match="writable CPU optimizer state"):
        sm.active_async_ckpt = True
    assert sm.active_async_ckpt is False
    pool.release(lease)
    sm.active_async_ckpt = True
    assert sm.active_async_ckpt is True


def test_ipc_consumer_acknowledgements_can_arrive_concurrently():
    ranks = (0, 1, 2, 3)
    pool = PhaseBufferPool(
        [descriptor(BufferKind.IPC_SHARED, requires_group_barrier=True, barrier_ranks=ranks)]
    )
    start = Barrier(len(ranks))

    def acknowledge(lease, rank):
        start.wait(timeout=5)
        pool.record_consumer_ack(lease, rank)

    with ThreadPoolExecutor(max_workers=len(ranks)) as executor:
        for generation in range(20):
            lease = acquire(pool, expected_generation=generation)
            futures = [executor.submit(acknowledge, lease, rank) for rank in ranks]
            for future in futures:
                future.result(timeout=5)
            pool.record_barrier(lease, "ipc-tp", ranks)
            pool.release(lease)
    assert pool.generation("staging") == pool.reuse_checks()["barrier_gated_releases"] == 20
