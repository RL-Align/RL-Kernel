# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common import weight_update as weight_update_module
from rl_engine.integrations.common.weight_update import (
    RolloutRequestLease,
    StaleCacheError,
    StaleWeightVersionError,
    VersionedCacheRegistry,
    VLLMWeightUpdateCacheFence,
    WeightUnchangedError,
    WeightUpdateAck,
    WeightUpdateAckError,
    WeightUpdateBarrierError,
    WeightUpdateBarrierToken,
    WeightUpdateCoordinator,
    validate_full_state_update,
)
from rl_engine.integrations.common.ray_actor_manager import (
    RayRolloutWorkerHandle,
    _RayWorkerActor,
)
from rl_engine.integrations.common.weights import (
    AscendLocalTensorCopyBridge,
    AscendSharedMemoryTensorBridge,
    SharedMemoryTensorBridge,
    TensorDescriptor,
    VLLMCheckpointWeightReloadAdapter,
    VLLMInProcessWeightReloadAdapter,
    WeightBridgeUnavailableError,
    WeightManifestValidationError,
    WeightUpdateRejectedError,
    make_ascend_weight_bridge,
    make_ascend_weight_install_adapter,
    make_weight_bridge,
)
from rl_engine.integrations.engines.train.contract import TrainingStageResult


def _model(offset: float = 0.0) -> torch.nn.Module:
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 4),
        torch.nn.LayerNorm(4),
        torch.nn.Linear(4, 2, bias=False),
    )
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            parameter.fill_(offset + index + 1)
    return model


def _mutate_model(model: torch.nn.Module, delta: float = 0.5) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(delta)


class RecordingEngine:
    def __init__(self, events: list[str] | None = None):
        self.events = events if events is not None else []
        self.loaded: dict[str, torch.Tensor] = {}
        self.reload_calls: list[dict[str, torch.Tensor]] = []
        self.prefix_resets = 0
        self.kv_resets = 0
        self.weight_refreshes = 0

    def reload_weights(self, *, weights_iterator, is_checkpoint_format):
        del is_checkpoint_format
        loaded = {str(name): tensor.detach().clone() for name, tensor in weights_iterator}
        self.events.append("reload_weights")
        self.reload_calls.append(loaded)
        self.loaded = loaded

    def reset_prefix_cache(self):
        self.events.append("reset_prefix_cache")
        self.prefix_resets += 1
        return True

    def reset_kv_cache(self):
        self.events.append("reset_kv_cache")
        self.kv_resets += 1
        return True

    def refresh_weight_cache(self):
        self.events.append("refresh_weight_cache")
        self.weight_refreshes += 1
        return True


class _FakeRolloutBarrierWorker:
    """Compact rollout-worker double for Part 1 unit tests."""

    def __init__(self, worker_id: str, *, bridge, adapter, cache_fence) -> None:
        self.worker_id, self.bridge = worker_id, bridge
        self.weight_install_adapter, self.cache_fence = adapter, cache_fence
        self.cache_registry = VersionedCacheRegistry()
        self.active_weight_version = self.active_weight_update_id = None
        self.shared_weights: dict[str, torch.Tensor] = {}
        self.update_state = "idle"
        self.quarantine_reason = self.failed_update_reason = None
        self._epoch, self._staged, self._committed, self._prev = 0, None, None, None

    @property
    def cache_epoch(self) -> int:
        return self.cache_registry.cache_epoch

    def _ack(self, m) -> WeightUpdateAck:
        return WeightUpdateAck(
            self.worker_id, m.update_id, m.weight_version,
            "acknowledged", self.cache_epoch, self._epoch,
        )

    def _restore(self) -> None:
        if self._committed is None:
            self.active_weight_version = self.active_weight_update_id = None
            self.shared_weights = {}
            return
        m, w = self._committed
        self.weight_install_adapter.install(m, w)
        if self.cache_fence is not None:
            self.cache_fence.refresh_weight_caches(m.weight_version, cache_epoch=self.cache_epoch)
        self.active_weight_version, self.active_weight_update_id = m.weight_version, m.update_id
        self.shared_weights = dict(w)

    def begin_weight_update(self, target_version: int, *, timeout: float = 30.0):
        del timeout
        if self.quarantine_reason:
            raise WeightUpdateBarrierError(f"quarantined: {self.quarantine_reason}")
        self._epoch += 1
        self.cache_registry.advance_epoch("weight_update", target_version=target_version)
        if self.cache_fence is not None:
            self.cache_fence.fence_weight_update(target_version, cache_epoch=self.cache_epoch)
        self.update_state = "fenced"
        return WeightUpdateBarrierToken(
            f"{self.worker_id}:{self._epoch}", self.worker_id, target_version,
            self.active_weight_version, self._epoch, self.cache_epoch, 0, time.perf_counter(),
        )

    def stage_weight_update(self, m):
        imp = self.bridge.import_update(m)
        self.weight_install_adapter.install(m, imp)
        self.bridge.acknowledge(m.update_id)
        self._staged = (m, {k: v.detach().clone() for k, v in imp.items()})
        self.update_state = "staged"
        return self._ack(m)

    def activate_weight_update(self, m):
        if self.cache_fence is not None:
            self.cache_fence.refresh_weight_caches(m.weight_version, cache_epoch=self.cache_epoch)
        self.update_state = "activated"
        return self._ack(m)

    def finalize_weight_update(self, m):
        self.active_weight_version, self.active_weight_update_id = m.weight_version, m.update_id
        self.shared_weights = dict(self._staged[1]) if self._staged else {}
        self.update_state = "finalized"
        return self._ack(m)

    def commit_weight_update(self, m):
        prev_id = self._committed[0].update_id if self._committed else None
        self._prev, self._committed = self._committed, (
            m, dict(self._staged[1]) if self._staged else {}
        )
        self._staged = None
        self.active_weight_version, self.active_weight_update_id = m.weight_version, m.update_id
        self.shared_weights, self.update_state = dict(self._committed[1]), "committed"
        if prev_id and prev_id != m.update_id:
            self.bridge.release(prev_id)
        return self._ack(m)

    def unfence_weight_update(self, m):
        if self.update_state != "committed" or self.active_weight_update_id != m.update_id:
            raise WeightUpdateBarrierError(f"cannot unfence in state {self.update_state!r}")
        self.update_state = "idle"
        return self._ack(m)

    def abort_weight_update(self, reason: str):
        if self._staged is not None:
            self.bridge.release(self._staged[0].update_id)
            self._staged = None
        self._restore()
        self.update_state = "idle"
        return {"status": "aborted", "reason": reason}

    def rollback_committed_weight_update(self, m, reason: str):
        if self._committed and self._committed[0].update_id == m.update_id:
            self._committed = self._prev
        elif self._staged and self._staged[0].update_id == m.update_id:
            self._staged = None
        self.bridge.release(m.update_id)
        self._restore()
        self.update_state = "idle"
        return {"ok": True, "status": "rolled_back", "reason": reason}

    def quarantine_weight_update(self, reason: str):
        self.quarantine_reason = self.failed_update_reason = reason
        self.update_state = "failed"
        if self._prev is not None:
            self._committed = self._prev
        self._restore()
        return {"status": "quarantined", "reason": reason}

    force_fence_weight_update = quarantine_weight_update

    def recover_from_failed_update(self):
        if self.quarantine_reason:
            raise WeightUpdateBarrierError(f"quarantined: {self.quarantine_reason}")
        self.failed_update_reason = None
        self.update_state = "idle"
        return {"status": "recovered", "active_weight_version": self.active_weight_version}

    def begin_request(self, *, expected_weight_version=None, request_id=None):
        if self.quarantine_reason:
            raise WeightUpdateBarrierError(f"quarantined: {self.quarantine_reason}")
        if self.update_state != "idle":
            raise WeightUpdateBarrierError(f"update_state={self.update_state!r}")
        if expected_weight_version is not None:
            if isinstance(expected_weight_version, bool) or not isinstance(
                expected_weight_version, int
            ):
                raise WeightUpdateBarrierError("expected_weight_version must be an integer")
            if expected_weight_version != self.active_weight_version:
                raise StaleWeightVersionError(f"stale version {expected_weight_version}")
        return RolloutRequestLease(
            request_id or f"{self.worker_id}-req", self.worker_id,
            self.active_weight_version, self.cache_epoch, self._epoch, time.perf_counter(),
        )

    def end_request(self, request_id: str) -> None:
        del request_id

    def cache_store(self, scope: str, key: str, value, *, lease: RolloutRequestLease) -> None:
        self.cache_registry.store(
            scope, key, value, weight_version=lease.weight_version, cache_epoch=lease.cache_epoch
        )

    def cache_lookup(self, scope: str, key: str, *, lease: RolloutRequestLease):
        return self.cache_registry.lookup(
            scope, key, weight_version=lease.weight_version, cache_epoch=lease.cache_epoch
        )

    def release_weights(self, update_id: str | None = None) -> None:
        if update_id is not None:
            self.bridge.release(update_id)
            return
        for slot in (self._staged, self._committed):
            if slot is not None:
                self.bridge.release(slot[0].update_id)
        self._staged = self._committed = None


def _make_executor(
    worker_id: str = "rollout-0",
    *,
    engine: RecordingEngine | None = None,
    events: list[str] | None = None,
    cache_fence: object | None = "auto",
    source_rank: int = 0,
) -> _FakeRolloutBarrierWorker:
    engine = engine or RecordingEngine(events)
    bridge = AscendSharedMemoryTensorBridge(source_worker=worker_id, source_rank=source_rank)
    adapter = VLLMInProcessWeightReloadAdapter(
        engine, synchronize_cuda=False, synchronize_npu=False
    )
    fence = VLLMWeightUpdateCacheFence(engine) if cache_fence == "auto" else cache_fence
    return _FakeRolloutBarrierWorker(worker_id, bridge=bridge, adapter=adapter, cache_fence=fence)


class _SabotageWorker:
    def __init__(self, inner, mode: str = ""):
        self.inner = inner
        self.mode = mode

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @property
    def active_weight_version(self):
        return self.inner.active_weight_version

    @property
    def update_state(self):
        return self.inner.update_state

    def stage_weight_update(self, manifest):
        ack = self.inner.stage_weight_update(manifest)
        if self.mode == "missing":
            return None
        if self.mode == "wrong_version":
            return replace(ack, weight_version=0)
        if self.mode == "wrong_update":
            return replace(ack, update_id="another-update")
        if self.mode == "rejected":
            return WeightUpdateAck(
                worker_id=ack.worker_id,
                update_id=ack.update_id,
                weight_version=ack.weight_version,
                status="rejected",
                detail="sabotaged",
            )
        return ack


def _training_result(consumed: int, published: int) -> TrainingStageResult:
    now = time.perf_counter()
    return TrainingStageResult(
        iteration=0,
        consumed_weight_version=consumed,
        published_weight_version=published,
        metrics={},
        started_at=now,
        finished_at=now,
    )


def test_ascend_bridge_and_install_adapter_selection_fail_closed():
    bridge = make_ascend_weight_bridge("shared-memory")
    assert isinstance(bridge, AscendSharedMemoryTensorBridge)
    local = make_ascend_weight_bridge("local-clone")
    assert isinstance(local, AscendLocalTensorCopyBridge)
    manifest = bridge.publish(_model(), weight_version=0)
    assert manifest.transport == "shared-memory"
    assert manifest.metadata["weight_bridge"]["source_devices"] == ["cpu"]
    consumer = AscendSharedMemoryTensorBridge(source_worker="rollout", source_rank=1)
    imported = consumer.import_update(manifest)
    assert set(imported) == set(manifest.tensors)
    consumer.acknowledge(manifest.update_id)
    consumer.release(manifest.update_id)
    bridge.release(manifest.update_id)

    for transport in ("cuda-vmm", "cuda-ipc", "rdma", "unknown-transport"):
        with pytest.raises(WeightBridgeUnavailableError):
            make_ascend_weight_bridge(transport)
    with pytest.raises(WeightBridgeUnavailableError, match="not supported on Ascend"):
        make_weight_bridge("cuda-vmm", platform="ascend")

    engine = RecordingEngine()
    in_process = make_ascend_weight_install_adapter(engine, mode="in-process-reload")
    assert isinstance(in_process, VLLMInProcessWeightReloadAdapter)
    checkpoint = make_ascend_weight_install_adapter(
        engine,
        mode="checkpoint-reload",
        weights_path="/tmp/checkpoint",
    )
    assert isinstance(checkpoint, VLLMCheckpointWeightReloadAdapter)
    for mode in ("cuda-vmm-external-storage", "cuda-ipc"):
        with pytest.raises(WeightBridgeUnavailableError, match="CUDA-only"):
            make_ascend_weight_install_adapter(engine, mode=mode)

    real = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    class FakeNpuTensor:
        device = SimpleNamespace(type="npu")

        def detach(self):
            return self

        def to(self, device, non_blocking=False):
            assert str(device) == "cpu"
            assert non_blocking is False
            return real

    class FakeCudaTensor:
        device = SimpleNamespace(type="cuda")

    with pytest.raises(WeightBridgeUnavailableError, match="CPU tensors only"):
        SharedMemoryTensorBridge()._stage_source_tensor("weight", FakeNpuTensor())
    staged, source = AscendSharedMemoryTensorBridge()._stage_source_tensor(
        "weight", FakeNpuTensor()
    )
    assert source == "npu"
    assert torch.equal(staged, real)
    with pytest.raises(WeightBridgeUnavailableError, match="CPU tensors only"):
        AscendSharedMemoryTensorBridge()._stage_source_tensor("weight", FakeCudaTensor())


def test_vllm_cache_fence_ordering_and_missing_hook_fail_closed():
    events: list[str] = []
    engine = RecordingEngine(events)
    fence = VLLMWeightUpdateCacheFence(engine)
    pre_record = fence.fence_weight_update(3, cache_epoch=7)
    assert pre_record["phase"] == "pre_install"
    assert [call["hook"] for call in pre_record["calls"]] == [
        "reset_prefix_cache",
        "reset_kv_cache",
    ]
    assert events == ["reset_prefix_cache", "reset_kv_cache"]
    assert pre_record["missing_hooks"] == []

    post_record = fence.refresh_weight_caches(3, cache_epoch=7)
    assert post_record["phase"] == "post_install"
    assert [call["hook"] for call in post_record["calls"]] == ["refresh_weight_cache"]
    assert events == ["reset_prefix_cache", "reset_kv_cache", "refresh_weight_cache"]

    explicit_calls: list[str] = []
    explicit = VLLMWeightUpdateCacheFence(
        object(),
        reset_prefix_cache=lambda: explicit_calls.append("prefix"),
        reset_kv_cache=lambda: explicit_calls.append("kv"),
        refresh_weight_cache=lambda: explicit_calls.append("weight"),
    )
    explicit.fence_weight_update(4, cache_epoch=8)
    explicit.refresh_weight_caches(4, cache_epoch=8)
    assert explicit_calls == ["prefix", "kv", "weight"]

    # Missing refresh_weight_cache still fails closed upfront during fence_weight_update.
    with pytest.raises(WeightBridgeUnavailableError, match="refresh_weight_cache"):
        VLLMWeightUpdateCacheFence(
            object(),
            reset_prefix_cache=lambda: True,
            reset_kv_cache=lambda: True,
        ).fence_weight_update(1, cache_epoch=1)

    with pytest.raises(WeightBridgeUnavailableError, match="lacks runtime hooks"):
        VLLMWeightUpdateCacheFence(object()).fence_weight_update(1, cache_epoch=1)

    # Full coordinator update installs weights BEFORE refresh_weight_cache runs.
    coord_events: list[str] = []
    coord_engine = RecordingEngine(coord_events)
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    coordinator = WeightUpdateCoordinator(
        publisher, {"rollout-0": _make_executor("rollout-0", engine=coord_engine)}
    )
    try:
        coordinator.publish_and_apply(_model(), weight_version=0, metadata={"step": 0})
        assert coord_events == [
            "reset_prefix_cache",
            "reset_kv_cache",
            "reload_weights",
            "refresh_weight_cache",
        ]
    finally:
        coordinator.close()


def test_coordinator_v0_v1_update_requires_all_acks_and_changes_bytes():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": RecordingEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine) for worker_id, engine in engines.items()
    }
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        manifest_v0 = coordinator.publish(
            model,
            weight_version=0,
            metadata={"step": 0},
        )
        record_v0 = coordinator.apply_update(manifest_v0)
        assert coordinator.active_weight_version == 0
        assert record_v0["status"] == "ok"
        assert record_v0["changed_tensors"] == sorted(model.state_dict())
        assert set(record_v0["acknowledgements"]) == set(executors)
        for worker_id, executor in executors.items():
            assert executor.active_weight_version == 0
            ack = record_v0["acknowledgements"][worker_id]
            assert ack["acknowledged"] is True
            assert ack["update_id"] == manifest_v0.update_id
            assert torch.equal(
                executor.shared_weights["0.weight"],
                model.state_dict()["0.weight"],
            )

        _mutate_model(model, 0.5)
        manifest_v1 = coordinator.publish(
            model,
            weight_version=1,
            metadata={"step": 1},
            training_result=_training_result(0, 1),
        )
        record_v1 = coordinator.apply_update(manifest_v1)
        assert coordinator.active_weight_version == 1
        assert record_v1["previous_version"] == 0
        assert record_v1["changed_tensors"]
        assert set(record_v1["changed_tensors"]) == set(model.state_dict())
        assert publisher.update_status(manifest_v0.update_id) == "released"
        for worker_id, executor in executors.items():
            assert executor.active_weight_version == 1
            assert executor.active_weight_update_id == manifest_v1.update_id
            assert record_v1["acknowledgements"][worker_id]["weight_version"] == 1
            assert torch.equal(
                engines[worker_id].loaded["0.weight"],
                model.state_dict()["0.weight"],
            )
            assert not torch.equal(
                engines[worker_id].reload_calls[0]["0.weight"],
                engines[worker_id].loaded["0.weight"],
            )
    finally:
        coordinator.close()
    assert publisher.update_status(manifest_v1.update_id) == "released"


def test_coordinator_rejects_unchanged_partial_and_stale_updates():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    executor = _make_executor("rollout-0")
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-0": executor})
    try:
        with pytest.raises(WeightUpdateRejectedError, match="only complete full-state"):
            coordinator.publish(model, weight_version=0, metadata={"update_kind": "lora"})
        with pytest.raises(WeightUpdateRejectedError, match="LoRA/partial"):
            coordinator.publish(model, weight_version=0, metadata={"lora_rank": 8})
        with pytest.raises(WeightBridgeUnavailableError, match="weight layout"):
            coordinator.publish(
                model,
                weight_version=0,
                metadata={"layout": {"kind": "zero-shard"}},
            )
        with pytest.raises(WeightUpdateRejectedError, match="full_state_only"):
            validate_full_state_update({"full_state_only": False})
        assert coordinator.active_weight_version is None

        manifest_v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(manifest_v0)

        with pytest.raises(WeightUpdateRejectedError, match="does not match"):
            coordinator.publish(
                model,
                weight_version=1,
                metadata={},
                training_result=_training_result(0, 2),
            )
        with pytest.raises(WeightUpdateRejectedError, match="must consume"):
            coordinator.publish(
                model,
                weight_version=1,
                metadata={},
                training_result=_training_result(1, 1),
            )
        with pytest.raises(WeightUnchangedError, match="identical"):
            coordinator.publish(model, weight_version=1, metadata={"step": 1})
        assert coordinator.active_weight_version == 0

        _mutate_model(model, 0.25)
        manifest_v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="already pending"):
            coordinator.publish(model, weight_version=2, metadata={"step": 2})
        coordinator.apply_update(manifest_v1)
        with pytest.raises(WeightUpdateRejectedError, match="increase above"):
            coordinator.apply_update(manifest_v0)
        with pytest.raises(WeightUpdateRejectedError, match="monotonically"):
            coordinator.publish(model, weight_version=1, metadata={"step": 2})
        _mutate_model(model, 0.25)
        pending_v2 = coordinator.publish(model, weight_version=2, metadata={"step": 2})
        coordinator.release_pending_update()
        assert publisher.update_status(pending_v2.update_id) == "released"
    finally:
        coordinator.close()


@pytest.mark.parametrize("mode", ["missing", "wrong_version", "wrong_update", "rejected"])
def test_one_sided_or_missing_ack_fails_closed_and_restores_v0(mode):
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": RecordingEngine() for i in range(2)}
    inner_executors = {
        worker_id: _make_executor(worker_id, engine=engine) for worker_id, engine in engines.items()
    }
    workers = {
        worker_id: _SabotageWorker(executor) for worker_id, executor in inner_executors.items()
    }
    coordinator = WeightUpdateCoordinator(publisher, workers)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        workers["rollout-1"].mode = mode
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateAckError):
            coordinator.apply_update(v1)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        with pytest.raises(WeightUpdateBarrierError, match="blocked"):
            coordinator.assert_generation_allowed(0)
        assert publisher.update_status(v1.update_id) == "released"
        for worker_id, executor in inner_executors.items():
            assert executor.active_weight_version == 0
            assert executor.active_weight_update_id == v0.update_id
            assert executor.update_state == "idle"
            assert torch.equal(executor.shared_weights["0.weight"], v0_state["0.weight"])
            assert torch.equal(engines[worker_id].loaded["0.weight"], v0_state["0.weight"])
        recovered = coordinator.recover_from_failed_update()
        assert recovered["status"] == "recovered"
        assert not coordinator.is_blocked
        assert coordinator.assert_generation_allowed(0) == 0
    finally:
        coordinator.close()


def test_gloo_cross_process_shared_memory_version_barrier(tmp_path):
    torch_distributed = pytest.importorskip("torch.distributed")
    if not torch_distributed.is_gloo_available():
        pytest.skip("Gloo backend is not available")

    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    manifest_v0 = publisher.publish(model, weight_version=0, metadata={"step": 0})
    _mutate_model(model, 0.5)
    manifest_v1 = publisher.publish(model, weight_version=1, metadata={"step": 1})
    init_file = tmp_path / "gloo-init"
    try:
        torch.multiprocessing.spawn(
            _gloo_rollout_child,
            args=(2, str(init_file), manifest_v0, manifest_v1),
            nprocs=2,
            join=True,
        )
    finally:
        publisher.release(manifest_v0.update_id)
        publisher.release(manifest_v1.update_id)


def test_coordinator_works_with_ray_rollout_worker_handle():
    class FakeObjectRef:
        def __init__(self, value):
            self.value = value

    class FakeActorHandle:
        def __init__(self, worker):
            self.worker = worker

        def __getattr__(self, name):
            method = getattr(self.worker, name)

            class RemoteMethod:
                def remote(self, *args, **kwargs):
                    return FakeObjectRef(method(*args, **kwargs))

            return RemoteMethod()

    class FakeRay:
        def get(self, ref):
            return ref.value

    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    executor = _make_executor("rollout-ray", engine=RecordingEngine())
    handle = RayRolloutWorkerHandle(FakeActorHandle(_RayWorkerActor(executor)), FakeRay())
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-ray": handle})
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        assert handle.active_weight_version == 0
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        record = coordinator.apply_update(v1)
        assert handle.active_weight_version == 1
        assert record["acknowledgements"]["rollout-ray"]["weight_version"] == 1
    finally:
        coordinator.close()


def _gloo_rollout_child(rank: int, world_size: int, init_file: str, manifest_v0, manifest_v1):
    import torch.distributed as dist

    executor = _make_executor(f"rollout-{rank}", source_rank=rank)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        for manifest in (manifest_v0, manifest_v1):
            token = executor.begin_weight_update(manifest.weight_version, timeout=5.0)
            ack = executor.stage_weight_update(manifest)
            assert ack.weight_version == token.target_version
            # Two-phase collective barrier: gather all staged acknowledgements
            # before any rank activates/finalizes, and keep every rank fenced.
            staged = [None] * world_size
            dist.all_gather_object(
                staged,
                {
                    "update_id": ack.update_id,
                    "weight_version": ack.weight_version,
                    "acknowledged": ack.acknowledged,
                },
            )
            assert all(
                item["acknowledged"]
                and item["update_id"] == manifest.update_id
                and item["weight_version"] == manifest.weight_version
                for item in staged
            )
            with pytest.raises(WeightUpdateBarrierError):
                executor.begin_request(expected_weight_version=manifest.weight_version)
            executor.activate_weight_update(manifest)
            executor.finalize_weight_update(manifest)
            finalized = [None] * world_size
            dist.all_gather_object(
                finalized,
                {
                    "weight_version": executor.active_weight_version,
                    "state": executor.update_state,
                },
            )
            assert all(
                item["state"] == "finalized"
                and item["weight_version"] == manifest.weight_version
                for item in finalized
            )
            with pytest.raises(WeightUpdateBarrierError):
                executor.begin_request(expected_weight_version=manifest.weight_version)
            executor.commit_weight_update(manifest)
            committed = [None] * world_size
            dist.all_gather_object(
                committed,
                {
                    "weight_version": executor.active_weight_version,
                    "state": executor.update_state,
                },
            )
            assert all(
                item["state"] == "committed"
                and item["weight_version"] == manifest.weight_version
                for item in committed
            )
            with pytest.raises(WeightUpdateBarrierError):
                executor.begin_request(expected_weight_version=manifest.weight_version)
            executor.unfence_weight_update(manifest)
            all_versions = [None] * world_size
            dist.all_gather_object(all_versions, executor.active_weight_version)
            assert all_versions == [manifest.weight_version] * world_size
            assert executor.update_state == "idle"
        lease = executor.begin_request(expected_weight_version=1)
        executor.cache_store("kv", f"rank-{rank}", {"v": 1}, lease=lease)
        assert executor.cache_lookup("kv", f"rank-{rank}", lease=lease) == {"v": 1}
        executor.end_request(lease.request_id)
        with pytest.raises(StaleWeightVersionError):
            executor.begin_request(expected_weight_version=0)
        dist.barrier()
    finally:
        executor.release_weights()
        dist.destroy_process_group()


def test_publish_rejects_stale_consumed_version_lineage():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    executor = _make_executor("rollout-lineage", engine=RecordingEngine())
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-lineage": executor})
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(
            model,
            weight_version=1,
            metadata={"step": 1},
            training_result=_training_result(0, 1),
        )
        coordinator.apply_update(v1)
        _mutate_model(model, 0.25)
        with pytest.raises(WeightUpdateRejectedError, match="stale lineage"):
            coordinator.publish(
                model,
                weight_version=2,
                metadata={"step": 2},
                training_result=_training_result(0, 2),
            )
        assert coordinator.active_weight_version == 1
        v2 = coordinator.publish(
            model,
            weight_version=2,
            metadata={"step": 2},
            training_result=_training_result(1, 2),
        )
        assert v2.weight_version == 2
        coordinator.release_pending_update()
    finally:
        coordinator.close()


@pytest.mark.parametrize("failure_mode", ["before_inner", "after_inner"])
def test_commit_failure_rolls_back_all_workers_without_v1_v0_split(failure_mode):
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    events_by_worker = {f"rollout-{i}": [] for i in range(2)}
    engines = {
        worker_id: RecordingEngine(events)
        for worker_id, events in events_by_worker.items()
    }
    executors = {
        worker_id: _make_executor(worker_id, engine=engine, events=events_by_worker[worker_id])
        for worker_id, engine in engines.items()
    }
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weight = engines["rollout-0"].loaded["0.weight"].clone()
        worker_a = executors["rollout-0"]
        worker_b = executors["rollout-1"]
        original_commit = worker_b.commit_weight_update
        probe_results: list[str] = []

        def failing_commit(manifest):
            if failure_mode == "after_inner":
                original_commit(manifest)
            # Probe worker A from inside B's failing commit: A has already
            # completed commit_weight_update, so it must stay strictly fenced
            # and refuse both v1 and v0 requests until unfence/rollback runs.
            assert worker_a.update_state == "committed"
            for probed_version in (1, 0):
                try:
                    lease = worker_a.begin_request(expected_weight_version=probed_version)
                except WeightUpdateBarrierError as exc:
                    probe_results.append(f"blocked_v{probed_version}:{exc}")
                else:
                    worker_a.end_request(lease.request_id)
                    probe_results.append(f"SERVED_V{probed_version}")
            raise RuntimeError("injected B commit failure")

        worker_b.commit_weight_update = failing_commit
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="injected B commit failure"):
            coordinator.apply_update(v1)

        assert len(probe_results) == 2
        assert all(item.startswith("blocked_") for item in probe_results)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert publisher.update_status(v1.update_id) == "released"
        for worker_id, executor in executors.items():
            assert executor.active_weight_version == 0
            assert executor.update_state == "idle"
            assert executor.quarantine_reason is None
            assert torch.equal(engines[worker_id].loaded["0.weight"], v0_weight)
            with pytest.raises(WeightUpdateBarrierError):
                executor.begin_request(expected_weight_version=1)
            lease = executor.begin_request(expected_weight_version=0)
            executor.end_request(lease.request_id)
        with pytest.raises(WeightUpdateBarrierError, match="blocked"):
            with coordinator.rollout_request("rollout-0", expected_weight_version=0):
                pass
        recovered = coordinator.recover_from_failed_update()
        assert recovered["status"] == "recovered"
        assert not coordinator.is_blocked
        with coordinator.rollout_request("rollout-0", expected_weight_version=0):
            pass
    finally:
        coordinator.close()


class _RollbackResultWorker:
    def __init__(self, inner, result: object):
        self._inner = inner
        self._result = result

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def rollback_committed_weight_update(self, manifest, reason):
        del manifest, reason
        return self._result


def test_rollback_result_parser_requires_explicit_validated_success():
    parse = weight_update_module._parse_rollback_result
    for result in (
        True,
        {"ok": True},
        {"status": "ok"},
        {"status": "rolled_back"},
        {"status": "quarantined"},
        {"ok": True, "status": "rolled_back"},
    ):
        handled, error = parse(result)
        assert handled is True
        assert error is None
    for result in (
        False,
        None,
        {},
        {"ok": False},
        {"ok": 1},
        {"ok": "true"},
        {"status": "failed"},
        {"status": "rejected"},
        {"ok": True, "status": "failed"},
        {"rolled_back": True},
        "rolled_back",
        1,
        [True],
    ):
        handled, error = parse(result)
        assert handled is False
        assert error


def test_rollback_mapping_ok_false_is_rejected_and_quarantines_committed_worker():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": RecordingEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine) for worker_id, engine in engines.items()
    }
    worker_a = executors["rollout-0"]
    worker_b = executors["rollout-1"]
    coordinator = WeightUpdateCoordinator(
        publisher,
        {
            "rollout-0": _RollbackResultWorker(worker_a, {"ok": False}),
            "rollout-1": worker_b,
        },
    )
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weight = engines["rollout-0"].loaded["0.weight"].clone()

        def fail_b_commit(manifest):
            del manifest
            raise RuntimeError("injected B commit failure")

        worker_b.commit_weight_update = fail_b_commit
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="injected B commit failure"):
            coordinator.apply_update(v1)

        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert publisher.update_status(v1.update_id) == "released"
        failure = coordinator._last_failure
        assert failure is not None
        assert failure.aborts["rollout-0"]["rolled_back"] is False
        assert "rollback_result_error" in failure.aborts["rollout-0"]
        assert worker_a.active_weight_version == 0
        assert worker_a.update_state == "failed"
        assert worker_a.quarantine_reason
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            worker_a.begin_request(expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError):
            worker_a.begin_request(expected_weight_version=1)
        assert worker_b.active_weight_version == 0
        assert worker_b.update_state == "idle"
        with pytest.raises(WeightUpdateBarrierError):
            worker_b.begin_request(expected_weight_version=1)
        lease = worker_b.begin_request(expected_weight_version=0)
        worker_b.end_request(lease.request_id)
        assert torch.equal(engines["rollout-1"].loaded["0.weight"], v0_weight)
    finally:
        coordinator.close()


@pytest.mark.parametrize("call_inner_commit", [False, True])
def test_commit_ack_bool_weight_version_true_fails_closed_without_v1_release(
    call_inner_commit,
):
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": RecordingEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine) for worker_id, engine in engines.items()
    }
    worker_b = executors["rollout-1"]
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weights = {
            worker_id: engines[worker_id].loaded["0.weight"].clone()
            for worker_id in engines
        }
        original_commit = worker_b.commit_weight_update

        def malformed_commit_ack(manifest):
            if call_inner_commit:
                original_commit(manifest)
            return {
                "status": "acknowledged",
                "update_id": manifest.update_id,
                "worker_id": worker_b.worker_id,
                "weight_version": True,
            }

        worker_b.commit_weight_update = malformed_commit_ack
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateAckError, match="weight_version"):
            coordinator.apply_update(v1)

        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert publisher.update_status(v1.update_id) == "released"
        for worker_id, executor in executors.items():
            assert executor.active_weight_version == 0
            assert executor.update_state == "idle"
            assert executor.quarantine_reason is None
            assert torch.equal(engines[worker_id].loaded["0.weight"], v0_weights[worker_id])
            with pytest.raises(WeightUpdateBarrierError):
                executor.begin_request(expected_weight_version=1)
            lease = executor.begin_request(expected_weight_version=0)
            executor.end_request(lease.request_id)
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
        with coordinator.rollout_request("rollout-0", expected_weight_version=0):
            pass
    finally:
        coordinator.close()


def test_bool_weight_version_rejected_for_generation_and_request_checks():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engine = RecordingEngine()
    executor = _make_executor("rollout-0", engine=engine)
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-0": executor})
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        with pytest.raises(WeightUpdateBarrierError, match="integer"):
            coordinator.assert_generation_allowed(False)
        with pytest.raises(WeightUpdateBarrierError, match="integer"):
            with coordinator.rollout_request("rollout-0", expected_weight_version=False):
                pass
        with pytest.raises(WeightUpdateBarrierError, match="integer"):
            executor.begin_request(expected_weight_version=False)
        with pytest.raises(StaleWeightVersionError):
            executor.cache_registry.store(
                "kv",
                "bool-version",
                "value",
                weight_version=True,
                cache_epoch=executor.cache_epoch,
            )
    finally:
        coordinator.close()


def test_flat_buffer_shared_storage_partial_mutation_and_single_pass_publish():
    class FlatBufferModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._flat = torch.arange(24, dtype=torch.float32)
            self.w0 = torch.nn.Parameter(self._flat[:12].view(3, 4))
            self.w1 = torch.nn.Parameter(self._flat[12:24].view(3, 4))
            self.state_dict_calls = 0

        def state_dict(self, *args, **kwargs):
            self.state_dict_calls += 1
            return super().state_dict(*args, **kwargs)

    # Verify logical-byte hashing on BF16 slices, strided views, and empty slices.
    bf16_flat = torch.arange(16, dtype=torch.bfloat16)
    s0, s1 = bf16_flat[:8].view(2, 4), bf16_flat[8:16].view(2, 4)
    d1_before = TensorDescriptor.from_tensor("s1", s1)
    assert d1_before.sha256 == TensorDescriptor.from_tensor("s1", s1.clone()).sha256
    with torch.no_grad():
        s0.add_(1)
    assert TensorDescriptor.from_tensor("s1", s1).sha256 == d1_before.sha256
    assert (
        TensorDescriptor.from_tensor("t", s1.t()).sha256
        == TensorDescriptor.from_tensor("t", s1.t().contiguous()).sha256
    )
    assert (
        TensorDescriptor.from_tensor("empty", bf16_flat[4:4]).sha256
        == TensorDescriptor.from_tensor("empty", torch.empty(0, dtype=torch.bfloat16)).sha256
    )

    model = FlatBufferModel()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engine = RecordingEngine()
    executor = _make_executor("rollout-flat", engine=engine)
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-flat": executor})
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        assert model.state_dict_calls == 1
        coordinator.apply_update(v0)

        with torch.no_grad():
            model.w0.add_(2.0)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        assert model.state_dict_calls == 2
        assert v1.tensors["w0"].sha256 == TensorDescriptor.from_tensor("w0", model.w0).sha256
        assert v1.tensors["w1"].sha256 == TensorDescriptor.from_tensor("w1", model.w1).sha256
        record = coordinator.apply_update(v1)
        assert record["changed_tensors"] == ["w0"]
        assert torch.equal(engine.loaded["w0"], model.w0.detach())
        assert torch.equal(engine.loaded["w1"], model.w1.detach())
    finally:
        coordinator.close()


def test_per_call_require_parameter_change_false_and_preflight_release():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    executor = _make_executor("rollout-0", engine=RecordingEngine())
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-0": executor})
    try:
        v0, _ = coordinator.publish_and_apply(model, weight_version=0, metadata={"step": 0})
        assert v0.weight_version == 0

        v1, rec1 = coordinator.publish_and_apply(
            model,
            weight_version=1,
            metadata={"step": 1},
            require_parameter_change=False,
        )
        assert coordinator.active_weight_version == 1
        assert rec1["changed_tensors"] == []
        assert publisher.update_status(v0.update_id) == "released"

        v2 = coordinator.publish(
            model,
            weight_version=2,
            metadata={"step": 2},
            require_parameter_change=False,
        )
        rec2 = coordinator.apply_update(v2)
        assert coordinator.active_weight_version == 2
        assert rec2["changed_tensors"] == []
        assert publisher.update_status(v1.update_id) == "released"

        v3 = coordinator.publish(
            model,
            weight_version=3,
            metadata={"step": 3},
            require_parameter_change=False,
        )
        with pytest.raises(WeightUnchangedError, match="identical checksums"):
            coordinator.apply_update(v3, require_parameter_change=True)
        assert publisher.update_status(v3.update_id) == "released"
        assert coordinator._pending_manifest is None  # noqa: SLF001

        _mutate_model(model, 0.5)
        v4, rec4 = coordinator.publish_and_apply(model, weight_version=4, metadata={"step": 4})
        assert coordinator.active_weight_version == 4
        assert set(rec4["changed_tensors"]) == set(model.state_dict())
        assert publisher.update_status(v2.update_id) == "released"
        assert publisher.update_status(v4.update_id) == "published"
    finally:
        coordinator.close()


def test_vllm_reload_adapters_gate_npu_sync_on_is_available(monkeypatch):
    calls: list[str] = []
    npu_state = {"available": False}
    fake_npu = SimpleNamespace(
        is_available=lambda: npu_state["available"],
        synchronize=lambda: calls.append("npu"),
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("cuda"))

    engine = RecordingEngine()
    in_proc = VLLMInProcessWeightReloadAdapter(engine)
    ckpt = VLLMCheckpointWeightReloadAdapter(engine, weights_path="/tmp/ckpt")

    in_proc._synchronize_device()  # noqa: SLF001
    ckpt._synchronize_device()  # noqa: SLF001
    assert calls == ["cuda", "cuda"]

    calls.clear()
    npu_state["available"] = True
    in_proc._synchronize_device()  # noqa: SLF001
    ckpt._synchronize_device()  # noqa: SLF001
    assert calls == ["npu", "cuda", "npu", "cuda"]

    calls.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    in_proc._synchronize_device()  # noqa: SLF001
    ckpt._synchronize_device()  # noqa: SLF001
    assert calls == ["npu", "npu"]


def test_ray_handle_forwards_recover_and_rechecks_post_recovery_state():
    class FakeActorHandle:
        def __init__(self, worker):
            self.worker = worker

        def __getattr__(self, name):
            fn = getattr(self.worker, name)
            return SimpleNamespace(remote=lambda *a, **kw: SimpleNamespace(value=fn(*a, **kw)))

    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    executor = _make_executor("rollout-ray-rec", engine=RecordingEngine())
    handle = RayRolloutWorkerHandle(
        FakeActorHandle(_RayWorkerActor(executor)),
        SimpleNamespace(get=lambda ref: ref.value),
    )
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-ray-rec": handle})
    try:
        coordinator.apply_update(coordinator.publish(model, weight_version=0, metadata={"step": 0}))
        coordinator._blocked_reason = "injected non-quarantined failure"  # noqa: SLF001
        executor.update_state = "failed"
        executor.quarantine_reason = None

        orig_recover = executor.recover_from_failed_update
        executor.recover_from_failed_update = lambda: {"status": "noop"}
        with pytest.raises(WeightUpdateBarrierError, match="expected_state"):
            coordinator.recover_from_failed_update()
        assert coordinator.is_blocked is True

        def bad_version_recover():
            executor.update_state = "idle"
            executor.active_weight_version = 99
            return {"status": "recovered"}

        executor.recover_from_failed_update = bad_version_recover
        with pytest.raises(WeightUpdateBarrierError, match="expected_version"):
            coordinator.recover_from_failed_update()
        assert coordinator.is_blocked is True

        executor.active_weight_version, executor.update_state = 0, "failed"
        executor.recover_from_failed_update = orig_recover
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
        assert not coordinator.is_blocked
        assert handle.update_state == "idle"
    finally:
        coordinator.close()


def test_bool_cache_epoch_rejected_in_registry_and_fence():
    registry = VersionedCacheRegistry()
    with pytest.raises(StaleCacheError, match="non-integer cache epoch"):
        registry.store("kv", "k", "v", weight_version=0, cache_epoch=False)
    registry.store("kv", "k", "v", weight_version=0, cache_epoch=0)
    with pytest.raises(StaleCacheError, match="non-integer cache epoch"):
        registry.lookup("kv", "k", weight_version=0, cache_epoch=False)
    registry.advance_epoch("update", target_version=1)
    with pytest.raises(StaleCacheError, match="non-integer cache epoch"):
        registry.store("kv", "k1", "v1", weight_version=1, cache_epoch=True)
    registry.store("kv", "k1", "v1", weight_version=1, cache_epoch=1)
    with pytest.raises(StaleCacheError, match="non-integer cache epoch"):
        registry.lookup("kv", "k1", weight_version=1, cache_epoch=True)

    fence = VLLMWeightUpdateCacheFence(RecordingEngine())
    for bad_epoch in (True, False):
        with pytest.raises(WeightManifestValidationError, match="cache_epoch must be an integer"):
            fence.fence_weight_update(1, cache_epoch=bad_epoch)


@pytest.mark.parametrize(
    ("bad_mode", "match"),
    [
        ("none", "no barrier token"),
        ("wrong_worker", "identity mismatch"),
        ("wrong_version", "mismatched barrier token"),
        ("bool_version", "invalid barrier token target_version"),
    ],
)
def test_invalid_or_missing_barrier_token_fails_closed_before_staging(bad_mode, match):
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    executors = {f"rollout-{i}": _make_executor(f"rollout-{i}") for i in range(2)}
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        coordinator.apply_update(coordinator.publish(model, weight_version=0, metadata={"step": 0}))
        stage_calls: list[str] = []
        for worker_id, worker in executors.items():
            orig_stage = worker.stage_weight_update

            def _record_stage(manifest, _orig=orig_stage, _wid=worker_id):
                stage_calls.append(_wid)
                return _orig(manifest)

            worker.stage_weight_update = _record_stage

        worker_b = executors["rollout-1"]
        orig_begin = worker_b.begin_weight_update

        def _bad_begin(target_version, *, timeout=30.0):
            token = orig_begin(target_version, timeout=timeout)
            if bad_mode == "none":
                return None
            if bad_mode == "wrong_worker":
                return replace(token, worker_id="rollout-other")
            if bad_mode == "wrong_version":
                return replace(token, target_version=0)
            return {"worker_id": "rollout-1", "target_version": True}

        worker_b.begin_weight_update = _bad_begin
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match=match):
            coordinator.apply_update(v1)

        assert stage_calls == []
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert publisher.update_status(v1.update_id) == "released"
        for worker in executors.values():
            assert worker.active_weight_version == 0
            assert worker.update_state == "idle"
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
    finally:
        coordinator.close()


@pytest.mark.parametrize(
    ("phase", "field", "bad_value", "match"),
    [
        ("token", "cache_epoch", None, "invalid barrier token cache_epoch"),
        ("token", "cache_epoch", True, "invalid barrier token cache_epoch"),
        ("token", "cache_epoch", 1, "did not advance cache_epoch"),
        ("token", "barrier_epoch", None, "invalid barrier token barrier_epoch"),
        ("token", "barrier_epoch", False, "invalid barrier token barrier_epoch"),
        ("token", "barrier_epoch", 1, "did not advance barrier_epoch"),
        ("stage_ack", "cache_epoch", None, "invalid acknowledgement cache_epoch"),
        ("stage_ack", "cache_epoch", True, "invalid acknowledgement cache_epoch"),
        ("stage_ack", "cache_epoch", 1, "mismatched acknowledgement cache_epoch"),
        ("commit_ack", "cache_epoch", 1, "mismatched acknowledgement cache_epoch"),
        ("unfence_ack", "barrier_epoch", 1, "mismatched acknowledgement barrier_epoch"),
    ],
)
def test_cache_and_barrier_epoch_validation_fails_closed(phase, field, bad_value, match):
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    executors = {f"rollout-{i}": _make_executor(f"rollout-{i}") for i in range(2)}
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        coordinator.apply_update(coordinator.publish(model, weight_version=0, metadata={"step": 0}))
        worker = executors["rollout-1"]
        if phase == "token":
            orig = worker.begin_weight_update

            def _bad_begin(target_version, *, timeout=30.0):
                tok = orig(target_version, timeout=timeout)
                return replace(tok, **{field: bad_value})

            worker.begin_weight_update = _bad_begin
        else:
            method_name = {
                "stage_ack": "stage_weight_update",
                "commit_ack": "commit_weight_update",
                "unfence_ack": "unfence_weight_update",
            }[phase]
            orig = getattr(worker, method_name)

            def _bad_ack(manifest, _orig=orig):
                ack = _orig(manifest)
                return replace(ack, **{field: bad_value})

            setattr(worker, method_name, _bad_ack)

        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match=match):
            coordinator.apply_update(v1)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert publisher.update_status(v1.update_id) == "released"
    finally:
        coordinator.close()


def test_recover_from_failed_update_checks_and_clears_failed_update_reason():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    executor = _make_executor("rollout-0", engine=RecordingEngine())
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-0": executor})
    try:
        coordinator.apply_update(coordinator.publish(model, weight_version=0, metadata={"step": 0}))
        coordinator._blocked_reason = "stale failure state"  # noqa: SLF001
        executor.failed_update_reason = "lingering worker failure"
        assert executor.update_state == "idle"

        orig_recover = executor.recover_from_failed_update
        executor.recover_from_failed_update = lambda: {"status": "noop"}
        with pytest.raises(WeightUpdateBarrierError, match="failed_update_reason"):
            coordinator.recover_from_failed_update()
        assert coordinator.is_blocked is True

        executor.recover_from_failed_update = orig_recover
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
        assert not coordinator.is_blocked
        assert executor.failed_update_reason is None
    finally:
        coordinator.close()


def test_premature_unfence_during_commit_fails_closed():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    executors = {f"rollout-{i}": _make_executor(f"rollout-{i}") for i in range(2)}
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        coordinator.apply_update(coordinator.publish(model, weight_version=0, metadata={"step": 0}))
        worker_a = executors["rollout-0"]
        orig_commit = worker_a.commit_weight_update

        def _premature_commit(manifest):
            ack = orig_commit(manifest)
            worker_a.update_state = "idle"
            return ack

        worker_a.commit_weight_update = _premature_commit
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="prematurely unfenced"):
            coordinator.apply_update(v1)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
    finally:
        coordinator.close()
