# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compose Miles memory controls over injected, synchronous backend boundaries."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Protocol

from .memory_lifecycle import (
    AccessMode,
    BufferKind,
    BufferLease,
    EngineOffloadPolicy,
    EnvGuardError,
    InvalidPhaseTransitionError,
    InvalidResidencyTransitionError,
    LifecycleEvidenceReport,
    MemoryLifecycleStateMachine,
    OffloadPolicy,
    PhaseBufferPool,
    PhaseName,
    PrematureBufferReuseError,
    RematerializeCoverageItem,
    ResidencyState,
    ShardingConsistencyError,
    rollout_offload_tags,
    validate_rematerialize_coverage,
)


class TrainMemoryBackend(Protocol):
    def clear_memory(self, clear_host_memory: bool) -> None: ...
    def destroy_process_groups(self) -> None: ...
    def reload_process_groups(self) -> None: ...
    def tms_pause(self, tag: str | None) -> None: ...
    def tms_resume(self, tag: str | None) -> None: ...
    def tms_disable(self) -> AbstractContextManager[object]: ...
    def offload_grad_buffers(self, synchronize: bool, empty_cache: bool) -> None: ...
    def restore_grad_buffers(self, synchronize: bool) -> None: ...
    def replay_hdo_copy_back(self) -> None: ...
    def copy_main_params_to_model_params(self) -> None: ...

    def sync_rematerialized_params(self) -> None:
        """Call start_param_sync(force_sync=True) on each Megatron model chunk."""
        ...

    def restore_rematerialize_extras(self) -> None:
        """Copy pinned extras backups into the model tensors."""
        ...

    def device_sync(self) -> None: ...


class RolloutMemoryBackend(Protocol):
    def is_idle(self) -> bool: ...
    def flush_cache(self) -> bool | None: ...
    def release_memory_occupation(self, tags: list[str]) -> None: ...
    def resume_memory_occupation(self, tags: list[str]) -> None: ...
    def barrier_tp_cpu(self) -> None: ...
    def device_sync(self) -> None: ...


class CollectiveBarrierBackend(Protocol):
    def barrier(self, group_name: str, ranks: tuple[int, ...]) -> None: ...
    def ipc_collect(self) -> None: ...
    def empty_cache(self) -> None: ...


def validate_colocate_env_guards(
    policy: OffloadPolicy,
    env: Mapping[str, str],
    *,
    sglang_version: str | None = None,
) -> dict[str, str | bool | None]:
    register = env.get("NCCL_GRAPH_REGISTER")
    if policy.needs_rollout_offload and policy.cuda_graph_enabled and register != "0":
        raise EnvGuardError("set NCCL_GRAPH_REGISTER=0 before initializing rollout process groups")
    return {
        "nccl_graph_register": register,
        "sglang_version": sglang_version,
        "sglang_flush_before_pause_enforced": policy.needs_rollout_offload,
    }


def _check_policy(sm: MemoryLifecycleStateMachine, policy: OffloadPolicy) -> None:
    sm.require_usable()
    if policy != sm.policy:
        raise EnvGuardError("control policy must match the lifecycle policy")


@contextmanager
def _operation(sm: MemoryLifecycleStateMachine) -> Iterator[None]:
    try:
        yield
    except BaseException as error:
        if sm.first_failure is None:
            sm.fail(error)
        raise


def train_sleep(
    sm: MemoryLifecycleStateMachine,
    backend: TrainMemoryBackend,
    *,
    policy: OffloadPolicy,
    discard_grads: bool = False,
) -> None:
    _check_policy(sm, policy)
    if not policy.offload_train or policy.offload_train_target != "cpu":
        raise EnvGuardError("train sleep requires CPU offload")
    if sm.asleep:
        return
    split = policy.rematerialize_param_from_master_weight or policy.lora_enabled
    tags: tuple[str, ...] = (
        ("grad_buffer", "default") if split else ("grad_buffer", "default", "param_buffer")
    )
    grad_state = sm.train_tags["grad_buffer"]
    if grad_state == ResidencyState.FREED or (
        policy.lora_enabled and grad_state == ResidencyState.PAUSED
    ):
        tags = tuple(tag for tag in tags if tag != "grad_buffer")
    sm.check_train_pause(tags, discard_grads=discard_grads)
    with _operation(sm):
        backend.clear_memory(clear_host_memory=True)
        for tag in tags:
            sm.pause_train_tag(tag, discard_grads=discard_grads)
        backend.destroy_process_groups()
        sm.process_groups_alive = False
        if split:
            for tag in tags:
                backend.tms_pause(tag)
        else:
            backend.tms_pause(None)
        sm.asleep = True


def train_offload_grad_buffer(
    sm: MemoryLifecycleStateMachine,
    backend: TrainMemoryBackend,
    *,
    policy: OffloadPolicy,
    discard_grads: bool = False,
    via_ddp: bool = False,
) -> None:
    _check_policy(sm, policy)
    if not (policy.offload_train and policy.lora_enabled and policy.offload_train_target == "cpu"):
        raise EnvGuardError("early gradient offload requires LoRA with CPU offload")
    if type(via_ddp) is not bool:
        raise EnvGuardError("via_ddp must be a boolean")
    if sm.asleep:
        raise InvalidPhaseTransitionError("early gradient offload requires an awake actor")
    sm.check_train_pause(("grad_buffer",), discard_grads=discard_grads)
    with _operation(sm):
        sm.pause_train_tag("grad_buffer", discard_grads=discard_grads, freed=via_ddp)
        if via_ddp:
            backend.offload_grad_buffers(synchronize=True, empty_cache=True)
        else:
            backend.tms_pause("grad_buffer")


def _coverage(
    policy: OffloadPolicy,
    coverage: Iterable[RematerializeCoverageItem] | None,
    expected_names: Iterable[str] | None,
) -> tuple[str, int]:
    if coverage is None:
        raise ShardingConsistencyError("rematerialization requires parameter coverage")
    items = tuple(coverage)
    return (
        validate_rematerialize_coverage(
            items, policy.use_precision_aware_optimizer, expected_names=expected_names
        ),
        len(items),
    )


def train_wake_up(
    sm: MemoryLifecycleStateMachine,
    backend: TrainMemoryBackend,
    *,
    policy: OffloadPolicy,
    coverage: Iterable[RematerializeCoverageItem] | None = None,
    expected_names: Iterable[str] | None = None,
) -> None:
    """Restore residency and, for rematerialization, the full Miles parameter restore sequence.

    With training process groups live, write back masters, force parameter synchronization,
    restore extras, then synchronize the device before publishing parameter residency.
    """
    _check_policy(sm, policy)
    sm.check_train_wake()
    cast_mode, coverage_count = None, 0
    if sm.asleep and policy.rematerialize_param_from_master_weight:
        cast_mode, coverage_count = _coverage(policy, coverage, expected_names)

    with _operation(sm):
        if sm.asleep:
            if policy.rematerialize_param_from_master_weight:
                if sm.train_tags["param_buffer"] != ResidencyState.PAUSED:
                    raise InvalidResidencyTransitionError(
                        "rematerialization update has not paused params"
                    )
                for tag in ("default", "param_buffer"):
                    sm.check_train_resume(tag)
                    backend.tms_resume(tag)
                backend.clear_memory(clear_host_memory=False)
                backend.reload_process_groups()
                sm.process_groups_alive = True
                if cast_mode == "hdo_replay":
                    backend.replay_hdo_copy_back()
                else:
                    backend.copy_main_params_to_model_params()
                backend.sync_rematerialized_params()
                backend.restore_rematerialize_extras()
                backend.device_sync()
                for tag in ("default", "param_buffer"):
                    sm.resume_train_tag(tag)
                sm.rematerialize_coverage.update(
                    cast_mode=cast_mode, parameter_count=coverage_count
                )
            elif policy.lora_enabled:
                _resume_train_tag(sm, backend, "default")
            else:
                tags = _train_tms_resume_tags(sm)
                for tag in tags:
                    sm.check_train_resume(tag)
                backend.tms_resume(None)
                for tag in tags:
                    sm.resume_train_tag(tag)

        if sm.train_tags["grad_buffer"] != ResidencyState.RESIDENT:
            sm.check_train_resume("grad_buffer")
            if sm.train_tags["grad_buffer"] == ResidencyState.FREED:
                backend.restore_grad_buffers(synchronize=True)
                sm.resume_train_tag("grad_buffer")
            else:
                _resume_train_tag(sm, backend, "grad_buffer")
        if not sm.process_groups_alive:
            backend.clear_memory(clear_host_memory=False)
            backend.reload_process_groups()
            sm.process_groups_alive = True
        sm.asleep = False
        sm.note_train_wake()


def _train_tms_resume_tags(sm: MemoryLifecycleStateMachine) -> tuple[str, ...]:
    tags = ("default", "param_buffer")
    if sm.train_tags["grad_buffer"] == ResidencyState.FREED:
        return tags
    return (*tags, "grad_buffer")


def _resume_train_tag(
    sm: MemoryLifecycleStateMachine,
    backend: TrainMemoryBackend,
    tag: str,
) -> None:
    sm.check_train_resume(tag)
    backend.tms_resume(tag)
    sm.resume_train_tag(tag)


def rollout_release_memory(
    sm: MemoryLifecycleStateMachine,
    backend: RolloutMemoryBackend,
    *,
    tags: Sequence[str],
    policy: OffloadPolicy,
    sglang_version: str | None = None,
    env: Mapping[str, str] | None = None,
    idle_confirmed: Callable[[], None] | None = None,
) -> None:
    _check_policy(sm, policy)
    if not policy.needs_rollout_offload:
        raise EnvGuardError("this rollout engine is not selected for offload")
    validated = validate_colocate_env_guards(
        policy, {} if env is None else env, sglang_version=sglang_version
    )
    selected = tuple(tags)
    if not set(selected) <= set(rollout_offload_tags(policy)):
        raise EnvGuardError("rollout tags exceed the selected offload policy")
    sm.check_rollout_tags(selected, pause=True)
    if not backend.is_idle():
        raise InvalidPhaseTransitionError("rollout memory release requires an idle engine")
    with _operation(sm):
        sm.sglang_idle = True
        if idle_confirmed is not None:
            idle_confirmed()
        _release_idle_rollout_memory(sm, backend, selected)
        sm.env_guards.update(validated)


def _release_idle_rollout_memory(
    sm: MemoryLifecycleStateMachine,
    backend: RolloutMemoryBackend,
    tags: tuple[str, ...],
) -> None:
    sm.check_rollout_tags(tags, pause=True)
    if backend.flush_cache() is False:
        raise InvalidPhaseTransitionError("rollout cache flush failed")
    backend.device_sync()
    sm.change_rollout_tags(tags, pause=True)
    backend.release_memory_occupation(list(tags))
    backend.device_sync()


def rollout_resume_memory(
    sm: MemoryLifecycleStateMachine,
    backend: RolloutMemoryBackend,
    *,
    tags: Sequence[str],
) -> None:
    selected = tuple(tags)
    sm.check_rollout_tags(selected, pause=False)
    if "kv_cache" in selected:
        predecessors = ("weights", "cuda_graph") if sm.policy.cuda_graph_enabled else ("weights",)
        if any(
            sm.rollout_tags[tag] == ResidencyState.PAUSED and tag not in selected
            for tag in predecessors
        ):
            raise InvalidResidencyTransitionError("resume weights and graph before KV")
    with _operation(sm):
        for tag in ("cuda_graph", "weights", "kv_cache"):
            if tag in selected:
                backend.resume_memory_occupation([tag])
                if tag == "weights":
                    backend.barrier_tp_cpu()
        backend.device_sync()
        sm.change_rollout_tags(selected, pause=False)


@contextmanager
def _update_guard(
    sm: MemoryLifecycleStateMachine,
    backend: TrainMemoryBackend,
) -> Iterator[None]:
    failure: BaseException | None = None
    try:
        with backend.tms_disable():
            sm.tms_disabled_depth += 1
            sm.env_guards["tms_disable_during_update"] = True
            try:
                yield
            except BaseException as error:
                failure = error
                raise
            finally:
                sm.tms_disabled_depth -= 1
    except BaseException as error:
        if failure is not None and failure is not error:
            sm.record_event("tms_cleanup_failure", message=str(error))
            raise failure from error
        raise
    if failure is not None:
        raise failure


@contextmanager
def _temporary_groups(
    sm: MemoryLifecycleStateMachine,
    backend: TrainMemoryBackend,
) -> Iterator[None]:
    if not sm.asleep:
        yield
        return
    backend.reload_process_groups()
    sm.temporary_process_groups = sm.process_groups_alive = True
    failure: BaseException | None = None
    try:
        sm.record_event("temporary_groups_reload")
        yield
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            backend.destroy_process_groups()
        except BaseException as error:
            sm.record_event("temporary_groups_cleanup_failure", message=str(error))
            if failure is None:
                raise
        else:
            sm.temporary_process_groups = sm.process_groups_alive = False
            sm.record_event("temporary_groups_destroy")


@contextmanager
def _export_residency(
    sm: MemoryLifecycleStateMachine,
    backend: TrainMemoryBackend,
    policy: OffloadPolicy,
) -> Iterator[None]:
    if not sm.asleep or policy.rematerialize_param_from_master_weight:
        yield
        return
    tags = ("default",) if policy.lora_enabled else _train_tms_resume_tags(sm)
    control_tag = "default" if policy.lora_enabled else None
    for tag in tags:
        sm.check_train_resume(tag)
    backend.tms_resume(control_tag)
    for tag in tags:
        sm.resume_train_tag(tag)
    yield
    sm.check_train_pause(tags, discard_grads=False)
    for tag in tags:
        sm.pause_train_tag(tag)
    backend.tms_pause(control_tag)


def run_weight_update_window(
    sm: MemoryLifecycleStateMachine,
    train_backend: TrainMemoryBackend,
    pool: PhaseBufferPool,
    *,
    policy: OffloadPolicy,
    transfer_fn: Callable[[BufferLease], None],
    barrier_backend: CollectiveBarrierBackend | None,
    staging_lease_id: str,
    ipc_ranks: tuple[int, ...] = (),
    policy_version: int | None = None,
    reconnect_fn: Callable[[], None] | None = None,
) -> None:
    _check_policy(sm, policy)
    if sm.phase != PhaseName.TRAIN_TO_UPDATE_SWAP or pool is not sm.pool:
        raise InvalidPhaseTransitionError(
            "weight update requires the train-to-update phase and pool"
        )
    version = sm.policy_version if policy_version is None else policy_version
    sm.require_policy_version(version)
    desc = pool.descriptor(staging_lease_id)
    if desc.kind not in (BufferKind.WEIGHT_STAGING, BufferKind.IPC_SHARED):
        raise PrematureBufferReuseError("weight update requires a staging allocation")
    if (
        any(type(rank) is not int for rank in ipc_ranks)
        or len(ipc_ranks) != len(desc.barrier_ranks)
        or set(ipc_ranks) != set(desc.barrier_ranks)
        or (desc.requires_group_barrier and barrier_backend is None)
    ):
        raise PrematureBufferReuseError(
            "weight update needs the staging allocation's barrier group"
        )
    lease = pool.acquire(
        staging_lease_id,
        holder="weight_update",
        phase=PhaseName.WEIGHT_UPDATE,
        mode=AccessMode.WRITE,
        policy_version=version,
        event_token="weight_update_device_sync",
    )
    try:
        with _temporary_groups(sm, train_backend), _export_residency(sm, train_backend, policy):
            with _update_guard(sm, train_backend):
                sm.transition(PhaseName.WEIGHT_UPDATE)
                if reconnect_fn is not None:
                    reconnect_fn()
                transfer_fn(lease)
                train_backend.device_sync()
                pool.record_event_complete(lease, "weight_update_device_sync")
                if barrier_backend is not None and desc.requires_group_barrier:
                    pool.require_consumer_acks(lease)
                    barrier_backend.barrier(staging_lease_id, ipc_ranks)
                    pool.record_barrier(lease, staging_lease_id, ipc_ranks)
            if policy.rematerialize_param_from_master_weight:
                sm.pause_train_tag("param_buffer")
                train_backend.tms_pause("param_buffer")
        pool.release(lease)
        sm.publish_policy_version(version)
        sm.transition(PhaseName.UPDATE_TO_ROLLOUT_SWAP)
    except BaseException as error:
        sm.fail(error, buffer_ids=(staging_lease_id,))
        raise


def execute_colocated_swap_cycle(
    sm: MemoryLifecycleStateMachine,
    train_backend: TrainMemoryBackend,
    rollout_backend: RolloutMemoryBackend,
    *,
    policy: OffloadPolicy,
    staging_lease_id: str,
    transfer_fn: Callable[[BufferLease], None],
    forward_backward: Callable[[], None],
    optimizer_step: Callable[[], None],
    env: Mapping[str, str],
    barrier_backend: CollectiveBarrierBackend | None = None,
    engine_policy: EngineOffloadPolicy | None = None,
    ipc_ranks: tuple[int, ...] = (),
    policy_version: int | None = None,
    reconnect_fn: Callable[[], None] | None = None,
    coverage: Iterable[RematerializeCoverageItem] | None = None,
    expected_names: Iterable[str] | None = None,
    sglang_version: str | None = None,
) -> LifecycleEvidenceReport:
    _check_policy(sm, policy)
    if policy.placement_mode == "disaggregated":
        raise EnvGuardError("colocated cycle requires colocated placement")
    if sm.phase not in (PhaseName.INIT, PhaseName.ROLLOUT_ACTIVE):
        raise InvalidPhaseTransitionError("a cycle must start in init or active rollout")
    guards = validate_colocate_env_guards(policy, env, sglang_version=sglang_version)
    if engine_policy is not None and (
        engine_policy.needs_rollout_offload != policy.needs_rollout_offload
        or engine_policy.offload_rollout != policy.offload_rollout
    ):
        raise EnvGuardError("engine offload policy disagrees with the cycle policy")
    if policy.offload_train and policy.offload_train_target != "cpu":
        raise EnvGuardError("colocated cycle requires CPU train offload")
    if policy_version is not None:
        sm.require_policy_version(policy_version)
    remat_items = None if coverage is None else tuple(coverage)
    names = None if expected_names is None else tuple(expected_names)
    if policy.rematerialize_param_from_master_weight:
        _coverage(policy, remat_items, names)

    tags = rollout_offload_tags(policy) if policy.needs_rollout_offload else ()
    if not rollout_backend.is_idle():
        raise InvalidPhaseTransitionError("colocated swap requires an idle rollout engine")
    with _operation(sm):
        sm.env_guards.update(guards)
        if engine_policy is not None:
            sm.engine_offload[engine_policy.engine_id] = {
                "needs_rollout_offload": engine_policy.needs_rollout_offload,
                "enable_memory_saver": engine_policy.enable_memory_saver,
            }
        if sm.phase == PhaseName.INIT:
            sm.transition(PhaseName.ROLLOUT_ACTIVE)
        sm.sglang_idle = True
        sm.transition(PhaseName.ROLLOUT_TO_TRAIN_SWAP)
        if tags:
            initial_tags = (
                tuple(tag for tag in tags if tag != "weights") if sm.interleaved_swap else tags
            )
            _release_idle_rollout_memory(sm, rollout_backend, initial_tags)
        train_wake_up(sm, train_backend, policy=policy, coverage=remat_items, expected_names=names)
        if sm.interleaved_swap:
            rollout_release_memory(
                sm,
                rollout_backend,
                tags=("weights",),
                policy=policy,
                sglang_version=sglang_version,
                env=env,
            )
        sm.transition(PhaseName.TRAIN_FORWARD_BACKWARD)
        forward_backward()
        sm.transition(PhaseName.TRAIN_OPTIMIZER_STEP)
        optimizer_step()
        sm.transition(PhaseName.TRAIN_TO_UPDATE_SWAP)

        if sm.interleaved_swap:
            train_backend.clear_memory(clear_host_memory=False)
            if policy.lora_enabled:
                train_offload_grad_buffer(sm, train_backend, policy=policy)
            rollout_resume_memory(sm, rollout_backend, tags=("weights",))
        if policy.offload_train:
            train_sleep(sm, train_backend, policy=policy)
        if "weights" in tags and not sm.interleaved_swap:
            rollout_resume_memory(sm, rollout_backend, tags=("weights",))
        run_weight_update_window(
            sm,
            train_backend,
            sm.pool,
            policy=policy,
            transfer_fn=transfer_fn,
            barrier_backend=barrier_backend,
            staging_lease_id=staging_lease_id,
            ipc_ranks=ipc_ranks,
            policy_version=policy_version,
            reconnect_fn=reconnect_fn,
        )
        remaining = tuple(tag for tag in tags if tag != "weights")
        if remaining:
            rollout_resume_memory(sm, rollout_backend, tags=remaining)
        if barrier_backend is not None:
            barrier_backend.ipc_collect()
            barrier_backend.empty_cache()
        sm.transition(PhaseName.ROLLOUT_ACTIVE)
    return sm.evidence()
