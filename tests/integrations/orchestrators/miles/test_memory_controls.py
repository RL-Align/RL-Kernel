# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from contextlib import contextmanager

import pytest

from rl_engine.integrations.orchestrators.miles.memory_controls import (
    execute_colocated_swap_cycle,
    rollout_release_memory,
    rollout_resume_memory,
    run_weight_update_window,
    train_offload_grad_buffer,
    train_sleep,
    train_wake_up,
    validate_colocate_env_guards,
)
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
    MemoryLifecycleStateMachine,
    OffloadPolicy,
    PhaseBufferPool,
    PhaseName,
    PrematureBufferReuseError,
    RematerializeCoverageItem,
    ResidencyState,
    ShardingConsistencyError,
)


class Train:
    def __init__(self, calls):
        self.calls = calls
        self.active = False
        self.fail_destroy = False
        self.suppress = False

    def clear_memory(self, clear_host_memory):
        self.calls.append(("clear", clear_host_memory))

    def destroy_process_groups(self):
        self.calls.append("destroy")
        if self.fail_destroy:
            raise RuntimeError("destroy failed")

    def reload_process_groups(self):
        self.calls.append("reload")

    def tms_pause(self, tag):
        self.calls.append(("pause", tag))

    def tms_resume(self, tag):
        self.calls.append(("resume", tag))

    @contextmanager
    def tms_disable(self):
        self.calls.append("disable")
        self.active = True
        try:
            yield
        except RuntimeError:
            if not self.suppress:
                raise
        finally:
            self.active = False
            self.calls.append("enable")

    def offload_grad_buffers(self, synchronize, empty_cache):
        self.calls.append(("ddp_offload", synchronize, empty_cache))

    def restore_grad_buffers(self, synchronize):
        self.calls.append(("ddp_restore", synchronize))

    def replay_hdo_copy_back(self):
        self.calls.append("hdo")

    def copy_main_params_to_model_params(self):
        self.calls.append("main_to_model")

    def sync_rematerialized_params(self):
        self.calls.append("param_sync")

    def restore_rematerialize_extras(self):
        self.calls.append("extras")

    def device_sync(self):
        self.calls.append("train_sync")


class Rollout:
    def __init__(self, calls, idle=True):
        self.calls = calls
        self.idle = idle

    def is_idle(self):
        self.calls.append("idle")
        return self.idle

    def flush_cache(self):
        self.calls.append("flush")

    def release_memory_occupation(self, tags):
        self.calls.append(("release", tags))

    def resume_memory_occupation(self, tags):
        self.calls.append(("onload", tags))

    def barrier_tp_cpu(self):
        self.calls.append("tp_barrier")

    def device_sync(self):
        self.calls.append("rollout_sync")


class Collective:
    def __init__(self, calls, failure=None):
        self.calls = calls
        self.failure = failure

    def barrier(self, group_name, ranks):
        self.calls.append(("barrier", group_name, ranks))
        if self.failure:
            raise self.failure

    def ipc_collect(self):
        self.calls.append("ipc_collect")

    def empty_cache(self):
        self.calls.append("empty_cache")


def test_sglang_0522_flush_before_release():
    policy = OffloadPolicy(offload_rollout=True, needs_rollout_offload=True)
    sm = MemoryLifecycleStateMachine(policy)
    calls = []
    rollout = Rollout(calls)
    rollout_release_memory(
        sm, rollout, tags=("kv_cache", "cuda_graph"), policy=policy, sglang_version="0.5.22"
    )
    assert calls == [
        "idle",
        "flush",
        "rollout_sync",
        ("release", ["kv_cache", "cuda_graph"]),
        "rollout_sync",
    ]
    with pytest.raises(InvalidResidencyTransitionError):
        rollout_release_memory(sm, rollout, tags=("kv_cache", "cuda_graph"), policy=policy)
    assert sm.rollout_tags["kv_cache"] == ResidencyState.PAUSED


@pytest.mark.parametrize("idle", [False, True])
def test_rollout_unsafe_release_blocks_engine_calls(idle):
    sm = MemoryLifecycleStateMachine(
        OffloadPolicy(offload_rollout=True, needs_rollout_offload=True, cuda_graph_enabled=True)
    )
    calls = []
    tags = ("kv_cache",) if idle else ("kv_cache", "cuda_graph")
    error = InvalidResidencyTransitionError if idle else InvalidPhaseTransitionError
    with pytest.raises(error):
        rollout_release_memory(
            sm, Rollout(calls, idle), tags=tags, policy=sm.policy, env={"NCCL_GRAPH_REGISTER": "0"}
        )
    assert calls in ([], ["idle"])


def test_rollout_resume_orders_graph_weights_and_kv():
    sm = MemoryLifecycleStateMachine(
        OffloadPolicy(offload_rollout=True, needs_rollout_offload=True)
    )
    calls = []
    rollout = Rollout(calls)
    rollout_release_memory(
        sm, rollout, tags=("weights", "kv_cache", "cuda_graph"), policy=sm.policy
    )
    calls.clear()
    rollout_resume_memory(sm, rollout, tags=("kv_cache", "weights", "cuda_graph"))
    assert calls == [
        ("onload", ["cuda_graph"]),
        ("onload", ["weights"]),
        "tp_barrier",
        ("onload", ["kv_cache"]),
        "rollout_sync",
    ]


@pytest.mark.parametrize("env", [{}, {"NCCL_GRAPH_REGISTER": "1"}, {"NCCL_GRAPH_REGISTER": 0}])
def test_nccl_graph_register_fails_closed(env):
    policy = OffloadPolicy(
        offload_rollout=True, needs_rollout_offload=True, cuda_graph_enabled=True
    )
    with pytest.raises(EnvGuardError):
        validate_colocate_env_guards(policy, env)
    assert (
        validate_colocate_env_guards(policy, {"NCCL_GRAPH_REGISTER": "0"})["nccl_graph_register"]
        == "0"
    )


def test_lora_order_and_idempotent_actor_boundaries():
    calls = []
    policy = OffloadPolicy(offload_train=True, lora_enabled=True)
    sm = MemoryLifecycleStateMachine(policy)
    train = Train(calls)
    train_sleep(sm, train, policy=policy)
    train_sleep(sm, train, policy=policy)
    train_wake_up(sm, train, policy=policy)
    train_wake_up(sm, train, policy=policy)
    assert calls == [
        ("clear", True),
        "destroy",
        ("pause", "grad_buffer"),
        ("pause", "default"),
        ("resume", "default"),
        ("resume", "grad_buffer"),
        ("clear", False),
        "reload",
    ]


def test_early_gradient_pause_skips_second_pause_and_ddp_reload_is_audited():
    calls = []
    policy = OffloadPolicy(offload_train=True, lora_enabled=True)
    sm = MemoryLifecycleStateMachine(policy)
    train = Train(calls)
    sm.has_unconsumed_grads = True
    with pytest.raises(InvalidPhaseTransitionError):
        train_offload_grad_buffer(sm, train, policy=policy)
    train_offload_grad_buffer(sm, train, policy=policy, discard_grads=True)
    train_sleep(sm, train, policy=policy)
    train_wake_up(sm, train, policy=policy)
    assert calls.count(("pause", "grad_buffer")) == 1

    train_offload_grad_buffer(sm, train, policy=policy, via_ddp=True)
    assert sm.train_tags["grad_buffer"] == ResidencyState.FREED
    train_wake_up(sm, train, policy=policy)
    assert ("ddp_restore", True) in calls
    assert any(event.get("zeroed_on_reload") for event in sm.evidence().to_dict()["events"])


def test_non_lora_cannot_offload_gradients_early():
    policy = OffloadPolicy(offload_train=True)
    calls = []
    with pytest.raises(EnvGuardError):
        train_offload_grad_buffer(MemoryLifecycleStateMachine(policy), Train(calls), policy=policy)
    assert calls == []


def setup_window(policy):
    desc = BufferDescriptor(
        "ipc",
        BufferKind.IPC_SHARED,
        EngineRole.TRAINING,
        "0",
        32,
        "bf16",
        "tp0",
        reusable_across_phases=True,
        requires_group_barrier=True,
        barrier_ranks=(0, 1),
    )
    pool = PhaseBufferPool([desc])
    sm = MemoryLifecycleStateMachine(policy, pool)
    sm.transition(PhaseName.ROLLOUT_ACTIVE)
    sm.sglang_idle = True
    sm.transition(PhaseName.ROLLOUT_TO_TRAIN_SWAP)
    sm.transition(PhaseName.TRAIN_FORWARD_BACKWARD)
    sm.transition(PhaseName.TRAIN_OPTIMIZER_STEP)
    sm.transition(PhaseName.TRAIN_TO_UPDATE_SWAP)
    calls = []
    train = Train(calls)
    train_sleep(sm, train, policy=policy)
    return sm, pool, calls, train


@pytest.mark.parametrize(
    "failure",
    ["missing_ack", "barrier", "transfer", "destroy", "suppressed_transfer", None],
)
def test_update_window_sync_and_first_failure(failure):
    policy = OffloadPolicy(offload_train=True)
    sm, pool, calls, train = setup_window(policy)
    train.fail_destroy = failure in {"transfer", "destroy"}
    train.suppress = failure == "suppressed_transfer"
    seen = []
    root = RuntimeError("transfer failed")

    def reconnect():
        assert train.active and sm.tms_disabled_depth == 1
        calls.append("reconnect")

    def transfer(lease):
        assert train.active and sm.tms_disabled_depth == 1
        assert sm.process_groups_alive and sm.temporary_process_groups
        assert sm.train_tags["param_buffer"] == ResidencyState.RESIDENT
        calls.append("transfer")
        seen.append(lease)
        if failure in {"transfer", "suppressed_transfer"}:
            raise root
        pool.record_consumer_ack(lease, 0)
        if failure != "missing_ack":
            pool.record_consumer_ack(lease, 1)

    backend = Collective(calls, failure=root if failure == "barrier" else None)

    def run():
        run_weight_update_window(
            sm,
            train,
            pool,
            policy=policy,
            transfer_fn=transfer,
            reconnect_fn=reconnect,
            barrier_backend=backend,
            staging_lease_id="ipc",
            ipc_ranks=(0, 1),
        )

    if failure is None:
        run()
        assert pool.lease_state(seen[0]) == LeaseState.RELEASED
        assert (
            calls.index("reconnect")
            < calls.index("transfer")
            < calls.index(("barrier", "ipc", (0, 1)))
        )
        assert sm.phase == PhaseName.UPDATE_TO_ROLLOUT_SWAP
    else:
        with pytest.raises((PrematureBufferReuseError, RuntimeError)) as error:
            run()
        assert sm.phase == PhaseName.ERRORED
        if seen:
            assert pool.lease_state(seen[0]) == LeaseState.RETIRED
            assert pool.generation("ipc") == 1
        assert sm.first_failure is error.value
        if failure in {"transfer", "suppressed_transfer", "barrier"}:
            assert sm.first_failure is root
        if failure == "missing_ack":
            assert ("barrier", "ipc", (0, 1)) not in calls
        if failure in {"missing_ack", "barrier", "transfer", "suppressed_transfer"}:
            assert calls.count(("pause", None)) == 1
    assert sm.tms_disabled_depth == 0 and not train.active
    assert not sm.process_groups_alive or train.fail_destroy
    assert not sm.temporary_process_groups or train.fail_destroy
    assert calls.count("destroy") == (1 if not seen else 2)


@pytest.mark.parametrize("precision,copy_call", [(True, "hdo"), (False, "main_to_model")])
def test_rematerialization_defers_param_pause_and_restores_correct_path(precision, copy_call):
    policy = OffloadPolicy(
        offload_train=True,
        rematerialize_param_from_master_weight=True,
        use_precision_aware_optimizer=precision,
        optimizer_cpu_offload=precision,
    )
    sm, pool, calls, train = setup_window(policy)
    assert sm.train_tags["param_buffer"] == ResidencyState.RESIDENT
    assert ("pause", "param_buffer") not in calls
    with pytest.raises(ShardingConsistencyError):
        train_wake_up(sm, train, policy=policy)

    def transfer(lease):
        calls.append("transfer")
        for rank in (0, 1):
            pool.record_consumer_ack(lease, rank)

    run_weight_update_window(
        sm,
        train,
        pool,
        policy=policy,
        transfer_fn=transfer,
        barrier_backend=Collective(calls),
        staging_lease_id="ipc",
        ipc_ranks=(0, 1),
    )
    assert calls.index("transfer") < calls.index(("pause", "param_buffer"))
    assert sm.train_tags["param_buffer"] == ResidencyState.PAUSED
    train_wake_up(
        sm,
        train,
        policy=policy,
        coverage=[RematerializeCoverageItem("A_log", "float32", True, False, False, True)],
    )
    assert calls.index(("resume", "param_buffer")) < calls.index(copy_call)
    first_copy = calls.index(copy_call)
    assert calls[first_copy : first_copy + 4] == [copy_call, "param_sync", "extras", "train_sync"]
    assert calls.index("reload", calls.index(("resume", "param_buffer"))) < first_copy
    assert ("hdo" in calls) is precision
    assert ("main_to_model" in calls) is (not precision)


@pytest.mark.parametrize("peak_device", ["cpu", "gpu"])
def test_two_complete_colocated_iterations(peak_device):
    policy = OffloadPolicy(
        offload_train=True,
        offload_rollout=True,
        needs_rollout_offload=True,
        cuda_graph_enabled=True,
        lora_enabled=True,
        colocate_memory_peak_device=peak_device,
    )
    desc = BufferDescriptor(
        "stage",
        BufferKind.WEIGHT_STAGING,
        EngineRole.TRAINING,
        "0",
        32,
        "bf16",
        "tp0",
        reusable_across_phases=True,
    )
    pool = PhaseBufferPool([desc])
    sm = MemoryLifecycleStateMachine(policy, pool)
    calls = []
    train = Train(calls)
    rollout = Rollout(calls)
    collective = Collective(calls)
    engine = EngineOffloadPolicy("local-rollout", ("0",), ("0",), True)
    train_sleep(sm, train, policy=policy)

    for version in (1, 2):
        calls.clear()
        report = execute_colocated_swap_cycle(
            sm,
            train,
            rollout,
            policy=policy,
            staging_lease_id="stage",
            transfer_fn=lambda lease: calls.append("transfer"),
            barrier_backend=collective,
            forward_backward=lambda: calls.append("forward"),
            optimizer_step=lambda: calls.append("optimizer"),
            env={"NCCL_GRAPH_REGISTER": "0"},
            engine_policy=engine,
            policy_version=version,
        ).to_dict()
        if peak_device == "gpu":
            assert calls.index(("release", ["kv_cache", "cuda_graph"])) < calls.index("reload")
            assert calls.index("reload") < calls.index(("release", ["weights"]))
            assert calls.index(("pause", "grad_buffer")) < calls.index(("onload", ["weights"]))
            assert calls.index(("onload", ["weights"])) < calls.index("destroy")
        else:
            assert calls.index(("release", ["weights", "kv_cache", "cuda_graph"])) < calls.index(
                "reload"
            )
            assert calls.index("destroy") < calls.index(("onload", ["weights"]))
        assert calls.index("forward") < calls.index("optimizer") < calls.index("transfer")
        assert calls.index("transfer") < calls.index(("onload", ["kv_cache"]))
        assert calls.index(("onload", ["kv_cache"])) < calls.index("ipc_collect")
        assert sm.phase == PhaseName.ROLLOUT_ACTIVE and sm.policy_version == version
        assert report["measurement_status"] == "simulated"
        assert report["buffer_reuse_checks"]["total_releases"] == version
        assert report["peak_bytes_by_window"]["weight_update"]["transfer_h2d_ms"] is None
        assert report["engine_offload"]["local-rollout"]["needs_rollout_offload"] is True
        assert report["env_guards"]["tms_disable_during_update"] is True


def test_missing_barrier_backend_rejects_before_borrowing_storage():
    policy = OffloadPolicy(offload_train=True)
    sm, pool, calls, train = setup_window(policy)
    original_calls = list(calls)
    with pytest.raises(PrematureBufferReuseError):
        run_weight_update_window(
            sm,
            train,
            pool,
            policy=policy,
            transfer_fn=lambda lease: pytest.fail("transferred"),
            barrier_backend=None,
            staging_lease_id="ipc",
            ipc_ranks=(0, 1),
        )
    assert calls == original_calls
    assert sm.phase == PhaseName.TRAIN_TO_UPDATE_SWAP
    assert pool.reuse_checks()["total_acquires"] == 0


def test_refused_flush_leaves_engine_resident():
    class BusyCache(Rollout):
        def flush_cache(self):
            super().flush_cache()
            return False

    policy = OffloadPolicy(offload_rollout=True, needs_rollout_offload=True)
    sm = MemoryLifecycleStateMachine(policy)
    calls = []
    with pytest.raises(InvalidPhaseTransitionError, match="flush failed"):
        rollout_release_memory(sm, BusyCache(calls), tags=("kv_cache",), policy=policy)
    assert calls == ["idle", "flush"]
    assert sm.rollout_tags["kv_cache"] == ResidencyState.RESIDENT


def test_gpu_swap_rejects_weights_before_wake():
    policy = OffloadPolicy(
        offload_train=True,
        offload_rollout=True,
        needs_rollout_offload=True,
        colocate_memory_peak_device="gpu",
    )
    sm = MemoryLifecycleStateMachine(policy)
    sm.transition(PhaseName.ROLLOUT_ACTIVE)
    sm.sglang_idle = True
    sm.transition(PhaseName.ROLLOUT_TO_TRAIN_SWAP)
    calls = []
    with pytest.raises(InvalidPhaseTransitionError, match="KV, wake, then weights"):
        rollout_release_memory(sm, Rollout(calls), tags=("weights",), policy=policy)
    with pytest.raises(InvalidPhaseTransitionError, match="before wake"):
        train_wake_up(sm, Train(calls), policy=policy)
    assert calls == []


def test_kv_tag_guards_gdn_storage():
    gdn = BufferDescriptor(
        "gdn",
        BufferKind.ROLLOUT_GDN_STATE,
        EngineRole.ROLLOUT,
        "0",
        48,
        "bf16",
        "tp0",
        reusable_across_phases=True,
    )
    pool = PhaseBufferPool([gdn])
    policy = OffloadPolicy(offload_rollout=True, needs_rollout_offload=True)
    sm = MemoryLifecycleStateMachine(policy, pool)
    calls = []
    rollout = Rollout(calls)
    rollout_release_memory(sm, rollout, tags=("kv_cache",), policy=policy)

    def read_gdn():
        return pool.acquire(
            "gdn", holder="rollout", phase=PhaseName.ROLLOUT_ACTIVE, mode=AccessMode.READ
        )

    with pytest.raises(InvalidResidencyTransitionError):
        read_gdn()
    rollout_resume_memory(sm, rollout, tags=("kv_cache",))
    pool.release(read_gdn())


def test_rematerialized_cycle_can_wake_on_next_iteration():
    policy = OffloadPolicy(
        offload_train=True,
        offload_rollout=False,
        rematerialize_param_from_master_weight=True,
        use_precision_aware_optimizer=True,
        optimizer_cpu_offload=True,
    )
    desc = BufferDescriptor(
        "stage",
        BufferKind.WEIGHT_STAGING,
        EngineRole.TRAINING,
        "0",
        32,
        "bf16",
        "tp0",
        reusable_across_phases=True,
    )
    sm = MemoryLifecycleStateMachine(policy, PhaseBufferPool([desc]))
    calls = []
    train, rollout = Train(calls), Rollout(calls)
    coverage = [RematerializeCoverageItem("A_log", "float32", True, False, False, True)]
    for _ in range(2):
        report = execute_colocated_swap_cycle(
            sm,
            train,
            rollout,
            policy=policy,
            staging_lease_id="stage",
            transfer_fn=lambda lease: calls.append("transfer"),
            forward_backward=lambda: calls.append("forward"),
            optimizer_step=lambda: calls.append("optimizer"),
            env={},
            coverage=coverage,
            expected_names={"A_log"},
        ).to_dict()
    assert calls.count(("pause", "param_buffer")) == 2
    assert calls.count("hdo") == 1
    assert report["rematerialize_coverage"] == {"cast_mode": "hdo_replay", "parameter_count": 1}


def cycle_fixture(offload_rollout):
    policy = OffloadPolicy(offload_rollout=offload_rollout, needs_rollout_offload=offload_rollout)
    desc = BufferDescriptor(
        "stage",
        BufferKind.WEIGHT_STAGING,
        EngineRole.TRAINING,
        "0",
        32,
        "bf16",
        "tp0",
        reusable_across_phases=True,
    )
    sm = MemoryLifecycleStateMachine(policy, PhaseBufferPool([desc]))
    calls = []
    return sm, calls, Train(calls), Rollout(calls)


@pytest.mark.parametrize("offload_rollout", [False, True])
def test_busy_rollout_cycle_can_retry_with_same_lifecycle(offload_rollout):
    sm, calls, train, rollout = cycle_fixture(offload_rollout)
    rollout.idle = False

    def run():
        return execute_colocated_swap_cycle(
            sm,
            train,
            rollout,
            policy=sm.policy,
            staging_lease_id="stage",
            transfer_fn=lambda lease: calls.append("transfer"),
            forward_backward=lambda: calls.append("forward"),
            optimizer_step=lambda: calls.append("optimizer"),
            env={},
        )

    with pytest.raises(InvalidPhaseTransitionError, match="idle"):
        run()
    assert calls == ["idle"]
    assert sm.phase == PhaseName.INIT
    assert sm.first_failure is None
    assert sm.pool.reuse_checks()["total_acquires"] == 0

    rollout.idle = True
    calls.clear()
    report = run().to_dict()
    assert calls.count("idle") == 1
    assert ("flush" in calls) is offload_rollout
    assert sm.phase == PhaseName.ROLLOUT_ACTIVE
    assert report["buffer_reuse_checks"]["total_releases"] == 1


def test_reload_failure_never_destroys_uncreated_temporary_groups():
    policy = OffloadPolicy(offload_train=True)
    sm, pool, calls, train = setup_window(policy)
    calls.clear()
    root = RuntimeError("reload failed")

    def failed_reload():
        calls.append("reload")
        raise root

    train.reload_process_groups = failed_reload
    with pytest.raises(RuntimeError) as error:
        run_weight_update_window(
            sm,
            train,
            pool,
            policy=policy,
            staging_lease_id="ipc",
            ipc_ranks=(0, 1),
            transfer_fn=lambda lease: pytest.fail("transfer ran"),
            barrier_backend=Collective(calls),
        )
    assert error.value is sm.first_failure is root
    assert calls == ["reload"]
    assert sm.temporary_process_groups is False
    assert sm.process_groups_alive is False
    assert sm.phase == PhaseName.ERRORED


@pytest.mark.parametrize("asleep", [False, True])
def test_non_lora_ddp_freed_gradients_physically_restore(asleep):
    policy = OffloadPolicy(offload_train=True)
    sm = MemoryLifecycleStateMachine(policy)
    calls = []
    train = Train(calls)
    sm.pause_train_tag("grad_buffer", freed=True)
    if asleep:
        train_sleep(sm, train, policy=policy)
    assert sm.train_tags["grad_buffer"] == ResidencyState.FREED
    restore = train.restore_grad_buffers

    def restore_before_publishing(synchronize):
        assert sm.train_tags["grad_buffer"] == ResidencyState.FREED
        restore(synchronize)

    train.restore_grad_buffers = restore_before_publishing
    train_wake_up(sm, train, policy=policy)
    assert calls.count(("ddp_restore", True)) == 1
    assert sm.train_tags["grad_buffer"] == ResidencyState.RESIDENT
    assert (
        sum(event.get("zeroed_on_reload") is True for event in sm.evidence().to_dict()["events"])
        == 1
    )


def test_grad_offload_requires_boolean_ddp_selector():
    policy = OffloadPolicy(offload_train=True, lora_enabled=True)
    sm = MemoryLifecycleStateMachine(policy)
    calls = []
    with pytest.raises(EnvGuardError, match="via_ddp"):
        train_offload_grad_buffer(sm, Train(calls), policy=policy, via_ddp=1)
    assert calls == []
    assert sm.train_tags["grad_buffer"] == ResidencyState.RESIDENT


def test_non_offloading_engine_reports_flush_guard_inactive():
    result = validate_colocate_env_guards(
        OffloadPolicy(offload_rollout=True, cuda_graph_enabled=True), {}
    )
    assert result["sglang_flush_before_pause_enforced"] is False


def test_forward_backward_failure_seals_pool_and_preserves_root():
    sm, calls, train, rollout = cycle_fixture(True)
    root = RuntimeError("forward failed")

    def fail_forward():
        raise root

    with pytest.raises(RuntimeError) as error:
        execute_colocated_swap_cycle(
            sm,
            train,
            rollout,
            policy=sm.policy,
            staging_lease_id="stage",
            transfer_fn=lambda lease: pytest.fail("transfer ran"),
            forward_backward=fail_forward,
            optimizer_step=lambda: pytest.fail("optimizer ran"),
            env={},
        )
    assert error.value is sm.first_failure is root
    assert sm.phase == PhaseName.ERRORED
    with pytest.raises(PrematureBufferReuseError, match="forward failed"):
        sm.pool.acquire(
            "stage", holder="update", phase=PhaseName.WEIGHT_UPDATE, mode=AccessMode.WRITE
        )
