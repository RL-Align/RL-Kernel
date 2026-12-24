# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common import weight_update as weight_update_module
from rl_engine.integrations.common.weight_update import (
    StaleCacheError,
    StaleWeightVersionError,
    VersionedCacheRegistry,
    VLLMWeightUpdateCacheFence,
    WeightUnchangedError,
    WeightUpdateAck,
    WeightUpdateAckError,
    WeightUpdateBarrierError,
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
    VLLMWeightInstallAdapter,
    WeightBridgeUnavailableError,
    WeightManifestValidationError,
    WeightUpdateRejectedError,
    make_ascend_weight_bridge,
    make_ascend_weight_install_adapter,
    make_weight_bridge,
)
from rl_engine.integrations.engines.rollout.interface import RolloutExecutor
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


class _FailingInstallAdapter(VLLMWeightInstallAdapter):
    def __init__(self, engine, events):
        super().__init__(engine, install_callable=self._fail)
        self.events = events
        self.armed = False

    def _fail(self, manifest, tensors):
        del manifest, tensors
        self.events.append("install_failed")
        if self.armed:
            raise RuntimeError("injected install failure")
        self.events.append("install_ok")

    def install(self, manifest, tensors):
        if not self.armed:
            self.events.append("install_ok")
            self.active_weight_version = manifest.weight_version
            self.active_update_id = manifest.update_id
            return
        self._fail(manifest, tensors)


def _make_executor(
    worker_id: str = "rollout-0",
    *,
    engine: RecordingEngine | None = None,
    events: list[str] | None = None,
    failing_adapter: bool = False,
    cache_fence: object | None = "auto",
    source_rank: int = 0,
) -> RolloutExecutor:
    engine = engine or RecordingEngine(events)
    bridge = AscendSharedMemoryTensorBridge(source_worker=worker_id, source_rank=source_rank)
    if failing_adapter:
        adapter = _FailingInstallAdapter(engine, events if events is not None else engine.events)
    else:
        adapter = VLLMInProcessWeightReloadAdapter(
            engine,
            synchronize_cuda=False,
            synchronize_npu=False,
        )
    fence = VLLMWeightUpdateCacheFence(engine) if cache_fence == "auto" else cache_fence
    return RolloutExecutor(
        {"platform": "ascend", "weight_transport": "shared-memory"},
        weight_bridge=bridge,
        weight_install_adapter=adapter,
        cache_fence=fence,
        worker_id=worker_id,
    )


class _SabotageWorker:
    def __init__(self, inner: RolloutExecutor, mode: str = ""):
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

    with pytest.raises(WeightBridgeUnavailableError, match="CUDA-only"):
        RolloutExecutor({"platform": "ascend", "weight_transport": "cuda-vmm"})
    default_executor = RolloutExecutor({"platform": "ascend"})
    assert isinstance(default_executor.bridge, AscendSharedMemoryTensorBridge)
    assert default_executor.weight_transport == "shared-memory"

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

        executor_events = []
        direct = RolloutExecutor(
            {"platform": "ascend", "weight_transport": "shared-memory"},
            weight_bridge=AscendSharedMemoryTensorBridge(source_worker="r2", source_rank=0),
            weight_install_adapter=VLLMWeightInstallAdapter(
                object(),
                install_callable=lambda _m, _t: executor_events.append("install"),
            ),
            worker_id="rollout-direct",
        )
        manifest_direct = publisher.publish(
            model,
            weight_version=5,
            metadata={"layout": {"kind": "full-state"}},
        )
        direct.update_weights(manifest_direct)
        with pytest.raises(WeightUpdateRejectedError, match="monotonically"):
            direct.update_weights(manifest_direct)
        with pytest.raises(WeightUpdateRejectedError, match="only complete full-state"):
            direct.update_weights(
                replace(manifest_direct, weight_version=6, metadata={"update_kind": "lora"})
            )
        direct.release_weights()
        publisher.release(manifest_direct.update_id)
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


def test_install_failure_on_one_worker_aborts_all_workers():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": RecordingEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine, failing_adapter=True)
        for worker_id, engine in engines.items()
    }
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        executors["rollout-1"].weight_install_adapter.armed = True
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError):
            coordinator.apply_update(v1)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert publisher.update_status(v1.update_id) == "released"
        for executor in executors.values():
            assert executor.active_weight_version == 0
            assert executor.active_weight_update_id == v0.update_id
            assert "0.weight" in executor.shared_weights
        assert executors["rollout-0"].active_weight_version == 0
        assert executors["rollout-0"].update_state == "idle"
        assert executors["rollout-1"].update_state == "failed"
        assert executors["rollout-1"].quarantine_reason
        with pytest.raises(WeightUpdateBarrierError, match="failed"):
            coordinator.assert_generation_allowed(0)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executors["rollout-1"].begin_request(expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executors["rollout-1"].recover_from_failed_update()
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            coordinator.recover_from_failed_update()
        executors["rollout-1"].weight_install_adapter.armed = False
        resynced = executors["rollout-1"].resync_weight_update()
        assert resynced["active_weight_version"] == 0
        assert executors["rollout-1"].update_state == "idle"
        recovered = coordinator.recover_from_failed_update()
        assert recovered["status"] == "recovered"
    finally:
        coordinator.close()


def test_drain_order_cache_fencing_and_stale_cache_version_rejection():
    events: list[str] = []
    engine = RecordingEngine(events)
    executor = _make_executor("rollout-0", engine=engine)
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    model = _model()
    try:
        v0 = publisher.publish(model, weight_version=0, metadata={"step": 0})
        executor.update_weights(v0)
        events.clear()
        executor.update_events.clear()
        engine.prefix_resets = 0
        engine.kv_resets = 0
        engine.weight_refreshes = 0
        cache_epoch_v0 = executor.cache_epoch

        lease_v0 = executor.begin_request(expected_weight_version=0)
        executor.cache_store("prefix", "shared-prefix", {"kv": "v0"}, lease=lease_v0)
        executor.cache_store("kv", "page-0", {"bytes": "v0"}, lease=lease_v0)
        token_container: dict[str, object] = {}
        errors: list[BaseException] = []

        def run_begin():
            try:
                token_container["token"] = executor.begin_weight_update(1, timeout=5.0)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        thread = threading.Thread(target=run_begin)
        thread.start()
        deadline = time.monotonic() + 2.0
        while executor.update_state != "draining" and time.monotonic() < deadline:
            time.sleep(0.001)
        assert executor.update_state == "draining"
        assert executor.inflight_request_ids == (lease_v0.request_id,)
        executor.end_request(lease_v0.request_id)
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert errors == []
        token = token_container["token"]
        assert token.cache_epoch > cache_epoch_v0
        assert executor.update_state == "fenced"
        assert events == ["reset_prefix_cache", "reset_kv_cache"]
        assert len(executor.cache_registry) == 0
        assert executor._last_cache_invalidation["cleared_entries"] == 2  # noqa: SLF001

        _mutate_model(model, 0.5)
        v1 = publisher.publish(model, weight_version=1, metadata={"step": 1})
        ack = executor.stage_weight_update(v1)
        assert ack.acknowledged and ack.weight_version == 1
        assert events == [
            "reset_prefix_cache",
            "reset_kv_cache",
            "reload_weights",
        ]
        executor.activate_weight_update(v1)
        assert events == [
            "reset_prefix_cache",
            "reset_kv_cache",
            "reload_weights",
            "refresh_weight_cache",
        ]
        final_ack = executor.finalize_weight_update(v1)
        assert final_ack.acknowledged
        assert executor.active_weight_version == 1
        assert executor.update_state == "finalized"
        with pytest.raises(WeightUpdateBarrierError):
            executor.begin_request(expected_weight_version=1)
        commit_ack = executor.commit_weight_update(v1)
        assert commit_ack.acknowledged
        assert executor.active_weight_version == 1
        assert executor.update_state == "committed"
        with pytest.raises(WeightUpdateBarrierError):
            executor.begin_request(expected_weight_version=1)
        unfence_ack = executor.unfence_weight_update(v1)
        assert unfence_ack.acknowledged
        assert executor.active_weight_version == 1
        assert executor.update_state == "idle"

        with pytest.raises(StaleCacheError):
            executor.cache_lookup("prefix", "shared-prefix", lease=lease_v0)
        with pytest.raises(StaleCacheError):
            executor.cache_store("kv", "stale-write", {"bytes": "v0"}, lease=lease_v0)
        with pytest.raises(StaleWeightVersionError):
            executor.begin_request(expected_weight_version=0)
        with pytest.raises(StaleWeightVersionError):
            executor.generate_candidates(["prompt"], expected_weight_version=0)

        lease_v1 = executor.begin_request(expected_weight_version=1)
        with pytest.raises(StaleCacheError):
            executor.cache_lookup("prefix", "shared-prefix", lease=lease_v1)
        executor.cache_store("prefix", "shared-prefix", {"kv": "v1"}, lease=lease_v1)
        assert executor.cache_lookup("prefix", "shared-prefix", lease=lease_v1) == {"kv": "v1"}
        executor.end_request(lease_v1.request_id)

        names = [event["event"] for event in executor.update_events]
        assert names.index("request_finished") < names.index("requests_drained")
        assert names.index("requests_drained") < names.index("caches_invalidated")
        assert names.index("caches_invalidated") < names.index("update_fenced")
        assert names.index("update_fenced") < names.index("staged")
        assert executor._last_cache_invalidation["runtime_fence"]["calls"][0]["hook"] == (
            "reset_prefix_cache"
        )
        assert engine.prefix_resets == 1
        assert engine.kv_resets == 1
        assert engine.weight_refreshes == 1
        executor.release_weights()
    finally:
        publisher.release(v0.update_id)
        publisher.release(v1.update_id) if "v1" in locals() else None


def test_drain_timeout_and_missing_cache_hooks_fail_closed():
    engine = RecordingEngine()
    executor = _make_executor("rollout-timeout", engine=engine)
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    model = _model()
    manifest = publisher.publish(model, weight_version=0, metadata={"step": 0})
    executor.update_weights(manifest)
    lease = executor.begin_request(expected_weight_version=0)
    cache_epoch_before = executor.cache_epoch
    with pytest.raises(WeightUpdateBarrierError, match="timed out draining"):
        executor.begin_weight_update(1, timeout=0.01)
    assert executor.update_state == "idle"
    assert executor.active_weight_version == 0
    assert executor.cache_epoch == cache_epoch_before
    executor.end_request(lease.request_id)

    missing_hook_executor = _make_executor(
        "rollout-missing-hooks",
        engine=RecordingEngine(),
        cache_fence=None,
    )
    publisher2 = AscendSharedMemoryTensorBridge(source_worker="trainer-2", source_rank=0)
    manifest0 = publisher2.publish(model, weight_version=0, metadata={"step": 0})
    missing_hook_executor.update_weights(manifest0)
    missing_hook_executor.cache_fence = VLLMWeightUpdateCacheFence(object())
    with pytest.raises(WeightBridgeUnavailableError, match="lacks runtime hooks"):
        missing_hook_executor.begin_weight_update(1, timeout=1.0)
    assert missing_hook_executor.update_state == "failed"
    assert missing_hook_executor.active_weight_version == 0
    with pytest.raises(WeightUpdateBarrierError, match="failed"):
        missing_hook_executor.begin_request(expected_weight_version=0)
    missing_hook_executor.abort_weight_update("cache fence missing")
    missing_hook_executor.recover_from_failed_update()
    assert missing_hook_executor.update_state == "idle"
    lease_after = missing_hook_executor.begin_request(expected_weight_version=0)
    missing_hook_executor.end_request(lease_after.request_id)
    executor.release_weights()
    missing_hook_executor.release_weights()
    publisher.release(manifest.update_id)
    publisher2.release(manifest0.update_id)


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


class _WriteThenFailAdapter(VLLMWeightInstallAdapter):
    """Adapter that writes the manifest into the engine before optionally failing."""

    def __init__(self, engine, events, *, fail_versions=()):
        super().__init__(engine)
        self.events = events
        self.fail_versions = set(fail_versions)
        self.active_weight_version = None
        self.active_update_id = None

    def install(self, manifest, tensors):
        weights = [
            (str(name), tensor.detach().clone())
            for name, tensor in dict(tensors).items()
        ]
        self.engine.reload_weights(weights_iterator=weights, is_checkpoint_format=True)
        self.events.append(f"adapter_install_v{manifest.weight_version}")
        if manifest.weight_version in self.fail_versions:
            self.events.append(f"adapter_install_failed_v{manifest.weight_version}")
            raise RuntimeError(
                f"injected post-write install failure v{manifest.weight_version}"
            )
        self.active_weight_version = manifest.weight_version
        self.active_update_id = manifest.update_id

    def release(self, update_id):
        if self.active_update_id == update_id:
            self.active_update_id = None


class _FalseCacheResetEngine(RecordingEngine):
    def __init__(self, events=None):
        super().__init__(events)
        self.fail_kv_reset = False

    def reset_kv_cache(self):
        self.events.append("reset_kv_cache")
        self.kv_resets += 1
        if self.fail_kv_reset:
            return False
        return True


def _make_manual_executor(
    worker_id: str,
    engine: RecordingEngine,
    adapter: VLLMWeightInstallAdapter | None,
    *,
    events: list[str] | None = None,
) -> RolloutExecutor:
    events = events if events is not None else engine.events
    fence = VLLMWeightUpdateCacheFence(engine)
    return RolloutExecutor(
        {"platform": "ascend", "weight_transport": "shared-memory"},
        weight_bridge=AscendSharedMemoryTensorBridge(source_worker=worker_id, source_rank=0),
        weight_install_adapter=adapter,
        cache_fence=fence,
        worker_id=worker_id,
    )


def test_finalize_failure_prevents_peer_v1_serving_and_blocks_all_workers():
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
        guard_results: list[str] = []

        def fail_finalize_after_peer_check(manifest):
            del manifest
            try:
                lease = worker_a.begin_request(expected_weight_version=1)
            except WeightUpdateBarrierError as exc:
                guard_results.append(f"blocked: {exc}")
            else:
                guard_results.append("SERVED_V1")
                worker_a.end_request(lease.request_id)
            raise RuntimeError("injected B finalize failure")

        worker_b.weight_install_adapter.finalize_weight_update = (
            fail_finalize_after_peer_check
        )
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="finalize failure"):
            coordinator.apply_update(v1)

        assert guard_results and guard_results[0].startswith("blocked:")
        assert "SERVED_V1" not in " ".join(guard_results)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert publisher.update_status(v1.update_id) == "released"
        assert worker_a.active_weight_version == 0
        assert worker_b.active_weight_version == 0
        assert worker_b.update_state == "failed"
        assert worker_b.quarantine_reason
        for worker_id, executor in executors.items():
            assert executor.active_weight_version == 0
            with pytest.raises(WeightUpdateBarrierError):
                executor.begin_request(expected_weight_version=1)
            assert worker_id in executors
        with pytest.raises(StaleWeightVersionError):
            worker_a.generate_candidates(["prompt"], expected_weight_version=1)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            worker_b.begin_request(expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError, match="blocked"):
            with coordinator.rollout_request("rollout-0", expected_weight_version=0):
                pass
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            worker_b.recover_from_failed_update()
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            coordinator.recover_from_failed_update()
        assert torch.equal(engines["rollout-0"].loaded["0.weight"], v0_weight)

        del worker_b.weight_install_adapter.finalize_weight_update
        resynced = worker_b.resync_weight_update()
        assert resynced["active_weight_version"] == 0
        assert worker_b.update_state == "idle"
        recovered = coordinator.recover_from_failed_update()
        assert recovered["status"] == "recovered"
        with coordinator.rollout_request("rollout-0", expected_weight_version=0):
            pass
    finally:
        coordinator.close()


@pytest.mark.parametrize("mode", ["stage", "direct"])
def test_post_write_install_failure_is_quarantined_and_rejects_stale_v0(mode):
    model = _model()
    events: list[str] = []
    engine = RecordingEngine(events)
    adapter = _WriteThenFailAdapter(engine, events)
    executor = _make_manual_executor("rollout-0", engine, adapter)
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    coordinator = None
    try:
        if mode == "stage":
            coordinator = WeightUpdateCoordinator(publisher, {"rollout-0": executor})
            v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
            coordinator.apply_update(v0)
        else:
            v0 = publisher.publish(model, weight_version=0, metadata={"step": 0})
            executor.update_weights(v0)
        v0_weight = engine.loaded["0.weight"].clone()
        adapter.fail_versions.add(1)
        _mutate_model(model, 0.5)
        if mode == "stage":
            with pytest.raises(
                WeightUpdateBarrierError,
                match="post-write install failure",
            ):
                coordinator.publish_and_apply(
                    model,
                    weight_version=1,
                    metadata={"step": 1},
                )
            assert coordinator.active_weight_version == 0
            assert coordinator.is_blocked is True
        else:
            v1 = publisher.publish(model, weight_version=1, metadata={"step": 1})
            with pytest.raises(RuntimeError, match="post-write install"):
                executor.update_weights(v1)
        assert executor.update_state == "failed"
        assert executor.quarantine_reason
        assert executor.active_weight_version == 0
        assert not torch.equal(engine.loaded["0.weight"], v0_weight)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor.begin_request(expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor.generate_candidates(["prompt"], expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor.recover_from_failed_update()
        if coordinator is not None:
            with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
                coordinator.recover_from_failed_update()

        adapter.fail_versions.clear()
        resynced = executor.resync_weight_update()
        assert resynced["active_weight_version"] == 0
        assert executor.update_state == "idle"
        assert torch.equal(engine.loaded["0.weight"], v0_weight)
        if coordinator is not None:
            assert coordinator.recover_from_failed_update()["status"] == "recovered"
            with coordinator.rollout_request("rollout-0", expected_weight_version=0):
                pass
        else:
            lease = executor.begin_request(expected_weight_version=0)
            executor.end_request(lease.request_id)
    finally:
        if coordinator is not None:
            coordinator.close()
        else:
            executor.release_weights()
    publisher.release(v0.update_id)
    if "v1" in locals():
        publisher.release(v1.update_id)


def test_abort_restore_failure_quarantines_worker_and_blocks_coordinator_recovery():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    events0: list[str] = []
    events1: list[str] = []
    engine0 = RecordingEngine(events0)
    engine1 = RecordingEngine(events1)
    adapter0 = _WriteThenFailAdapter(engine0, events0)
    executor0 = _make_manual_executor("rollout-0", engine0, adapter0)
    executor1 = _make_manual_executor(
        "rollout-1",
        engine1,
        VLLMInProcessWeightReloadAdapter(engine1, synchronize_cuda=False, synchronize_npu=False),
    )
    workers = {
        "rollout-0": executor0,
        "rollout-1": _SabotageWorker(executor1),
    }
    coordinator = WeightUpdateCoordinator(publisher, workers)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        workers["rollout-1"].mode = "wrong_version"
        adapter0.fail_versions.add(0)
        _mutate_model(model, 0.5)
        with pytest.raises(WeightUpdateAckError):
            coordinator.publish_and_apply(
                model,
                weight_version=1,
                metadata={"step": 1},
            )
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert executor1.update_state == "idle"
        assert executor1.active_weight_version == 0
        assert executor0.update_state == "failed"
        assert executor0.quarantine_reason
        assert executor0.active_weight_version == 0
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor0.begin_request(expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor0.recover_from_failed_update()
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            coordinator.recover_from_failed_update()

        adapter0.fail_versions.clear()
        assert executor0.resync_weight_update()["active_weight_version"] == 0
        assert executor0.update_state == "idle"
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
    finally:
        coordinator.close()


@pytest.mark.parametrize("hook_name", ["activate_weight_update", "finalize_weight_update"])
def test_activate_and_finalize_hook_failures_quarantine_worker(hook_name):
    model = _model()
    events: list[str] = []
    engine = RecordingEngine(events)
    executor = _make_executor("rollout-0", engine=engine, events=events)
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-0": executor})
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weight = engine.loaded["0.weight"].clone()

        def fail_hook(manifest):
            raise RuntimeError(f"injected {hook_name} failure for {manifest.weight_version}")

        setattr(executor.weight_install_adapter, hook_name, fail_hook)
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match=f"{hook_name} failure"):
            coordinator.apply_update(v1)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert executor.update_state == "failed"
        assert executor.quarantine_reason
        assert executor.active_weight_version == 0
        assert not torch.equal(engine.loaded["0.weight"], v0_weight)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor.begin_request(expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor.recover_from_failed_update()
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            coordinator.recover_from_failed_update()

        delattr(executor.weight_install_adapter, hook_name)
        resynced = executor.resync_weight_update()
        assert resynced["active_weight_version"] == 0
        assert executor.update_state == "idle"
        assert torch.equal(engine.loaded["0.weight"], v0_weight)
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
        with coordinator.rollout_request("rollout-0", expected_weight_version=0):
            pass
    finally:
        coordinator.close()


def test_false_cache_reset_and_invalidator_fail_closed_without_activation():
    events: list[str] = []
    engine = _FalseCacheResetEngine(events)
    fence = VLLMWeightUpdateCacheFence(engine)
    engine.fail_kv_reset = True
    with pytest.raises(WeightUpdateBarrierError, match="returned False"):
        fence.fence_weight_update(1, cache_epoch=1)
    assert "refresh_weight_cache" not in events

    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engine = _FalseCacheResetEngine()
    executor = _make_executor("rollout-0", engine=engine)
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-0": executor})
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        engine.fail_kv_reset = True
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="returned False"):
            coordinator.apply_update(v1)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert executor.active_weight_version == 0
        assert executor.update_state == "failed"
        with pytest.raises(WeightUpdateBarrierError):
            executor.begin_request(expected_weight_version=0)
        engine.fail_kv_reset = False
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
        lease = executor.begin_request(expected_weight_version=0)
        executor.end_request(lease.request_id)
    finally:
        coordinator.close()

    invalidator_engine = RecordingEngine()
    invalidator_executor = _make_executor("rollout-invalidator", engine=invalidator_engine)
    publisher2 = AscendSharedMemoryTensorBridge(source_worker="trainer-2", source_rank=0)
    model2 = _model()
    try:
        v0 = publisher2.publish(model2, weight_version=0, metadata={"step": 0})
        invalidator_executor.update_weights(v0)
        invalidator_executor.register_cache_invalidator("bad", lambda _info: False)
        _mutate_model(model2, 0.25)
        v1 = publisher2.publish(model2, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="cache invalidator"):
            invalidator_executor.begin_weight_update(1)
        assert invalidator_executor.active_weight_version == 0
        assert invalidator_executor.update_state == "failed"
        with pytest.raises(WeightUpdateBarrierError):
            invalidator_executor.begin_request(expected_weight_version=0)
        invalidator_executor.abort_weight_update("cache invalidator rejected update")
        invalidator_executor.recover_from_failed_update()
        lease = invalidator_executor.begin_request(expected_weight_version=0)
        invalidator_executor.end_request(lease.request_id)
    finally:
        invalidator_executor.release_weights()
        publisher2.release(v0.update_id)
        publisher2.release(v1.update_id)


def test_direct_update_cache_fence_failure_after_write_quarantines_worker():
    model = _model()
    engine = _FalseCacheResetEngine()
    executor = _make_executor("rollout-direct-fence", engine=engine)
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    try:
        v0 = publisher.publish(model, weight_version=0, metadata={"step": 0})
        executor.update_weights(v0)
        v0_weight = engine.loaded["0.weight"].clone()
        engine.fail_kv_reset = True
        _mutate_model(model, 0.5)
        v1 = publisher.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="returned False"):
            executor.update_weights(v1)
        assert executor.update_state == "failed"
        assert executor.quarantine_reason
        assert executor.active_weight_version == 0
        assert not torch.equal(engine.loaded["0.weight"], v0_weight)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor.begin_request(expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor.recover_from_failed_update()
        engine.fail_kv_reset = False
        assert executor.resync_weight_update()["active_weight_version"] == 0
        assert executor.update_state == "idle"
        assert torch.equal(engine.loaded["0.weight"], v0_weight)
        lease = executor.begin_request(expected_weight_version=0)
        executor.end_request(lease.request_id)
    finally:
        executor.release_weights()
        publisher.release(v0.update_id)
        publisher.release(v1.update_id)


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


def test_post_write_bridge_ack_failure_quarantines_worker():
    model = _model()
    events: list[str] = []
    engine = RecordingEngine(events)
    executor = _make_executor("rollout-ack-failure", engine=engine, events=events)
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-ack-failure": executor})
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weight = engine.loaded["0.weight"].clone()
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        original_acknowledge = executor.bridge.acknowledge

        def failing_acknowledge(update_id):
            if update_id == v1.update_id:
                raise RuntimeError("injected bridge acknowledge failure")
            return original_acknowledge(update_id)

        executor.bridge.acknowledge = failing_acknowledge
        with pytest.raises(WeightUpdateBarrierError, match="acknowledge failure"):
            coordinator.apply_update(v1)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert executor.update_state == "failed"
        assert executor.quarantine_reason
        assert executor.active_weight_version == 0
        assert not torch.equal(engine.loaded["0.weight"], v0_weight)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor.begin_request(expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            coordinator.recover_from_failed_update()

        executor.bridge.acknowledge = original_acknowledge
        assert executor.resync_weight_update()["active_weight_version"] == 0
        assert executor.update_state == "idle"
        assert torch.equal(engine.loaded["0.weight"], v0_weight)
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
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


def test_finalize_or_commit_noop_none_is_rejected_without_split():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": RecordingEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine)
        for worker_id, engine in engines.items()
    }
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weight = engines["rollout-0"].loaded["0.weight"].clone()
        worker_b = executors["rollout-1"]
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        worker_b.finalize_weight_update = lambda manifest: None
        with pytest.raises(WeightUpdateAckError, match="missing acknowledgement"):
            coordinator.apply_update(v1)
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
        recovered = coordinator.recover_from_failed_update()
        assert recovered["status"] == "recovered"

        del worker_b.finalize_weight_update
        _mutate_model(model, 0.25)
        v2 = coordinator.publish(model, weight_version=2, metadata={"step": 2})
        worker_b.commit_weight_update = lambda manifest: None
        with pytest.raises(WeightUpdateAckError, match="missing acknowledgement"):
            coordinator.apply_update(v2)
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert publisher.update_status(v2.update_id) == "released"
        for worker_id, executor in executors.items():
            assert executor.active_weight_version == 0
            assert executor.update_state == "idle"
            assert torch.equal(engines[worker_id].loaded["0.weight"], v0_weight)
            with pytest.raises(WeightUpdateBarrierError):
                executor.begin_request(expected_weight_version=2)
            lease = executor.begin_request(expected_weight_version=0)
            executor.end_request(lease.request_id)
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
    finally:
        coordinator.close()


def test_commit_failure_after_peer_served_v1_quarantines_committed_worker():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": RecordingEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine)
        for worker_id, engine in engines.items()
    }
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weight = engines["rollout-0"].loaded["0.weight"].clone()
        worker_a = executors["rollout-0"]
        worker_b = executors["rollout-1"]
        served: list[str] = []

        def fail_unfence_after_a_serves(manifest):
            try:
                lease = worker_a.begin_request(expected_weight_version=1)
            except WeightUpdateBarrierError as exc:
                served.append(f"blocked: {exc}")
            else:
                served.append("SERVED_V1")
                worker_a.end_request(lease.request_id)
            raise RuntimeError("injected B unfence failure")

        worker_b.unfence_weight_update = fail_unfence_after_a_serves
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="injected B unfence failure"):
            coordinator.apply_update(v1)

        assert served == ["SERVED_V1"]
        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert publisher.update_status(v1.update_id) == "released"
        assert worker_a.active_weight_version == 0
        assert worker_a.update_state == "failed"
        assert worker_a.quarantine_reason
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            worker_a.begin_request(expected_weight_version=0)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            coordinator.recover_from_failed_update()
        assert worker_b.active_weight_version == 0
        assert worker_b.update_state == "idle"
        assert torch.equal(engines["rollout-1"].loaded["0.weight"], v0_weight)
        with pytest.raises(WeightUpdateBarrierError):
            worker_b.begin_request(expected_weight_version=1)

        resynced = worker_a.resync_weight_update()
        assert resynced["active_weight_version"] == 0
        assert worker_a.update_state == "idle"
        assert torch.equal(engines["rollout-0"].loaded["0.weight"], v0_weight)
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
        with coordinator.rollout_request("rollout-0", expected_weight_version=0):
            pass
    finally:
        coordinator.close()


class _RollbackResultWorker:
    def __init__(self, inner: RolloutExecutor, result: object):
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


def test_rollback_and_quarantine_double_exception_hard_fences_all_workers(monkeypatch):
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": RecordingEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine) for worker_id, engine in engines.items()
    }
    worker_a = executors["rollout-0"]
    worker_b = executors["rollout-1"]
    coordinator = WeightUpdateCoordinator(publisher, executors)

    def fail_a_rollback(manifest, reason):
        del manifest, reason
        raise RuntimeError("injected A rollback failure")

    def fail_a_quarantine(reason):
        del reason
        raise RuntimeError("injected A quarantine failure")

    def fail_b_commit(manifest):
        del manifest
        raise RuntimeError("injected B commit failure")

    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        monkeypatch.setattr(worker_a, "rollback_committed_weight_update", fail_a_rollback)
        monkeypatch.setattr(worker_a, "quarantine_weight_update", fail_a_quarantine)
        monkeypatch.setattr(worker_b, "commit_weight_update", fail_b_commit)
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="injected B commit failure"):
            coordinator.apply_update(v1)

        assert coordinator.active_weight_version == 0
        assert coordinator.is_blocked is True
        assert "force-fencing" in (coordinator.blocked_reason or "")
        assert publisher.update_status(v1.update_id) == "released"
        failure = coordinator._last_failure
        assert failure is not None
        assert failure.hard_fenced is True
        assert failure.aborts["rollout-0"]["force_fenced"] is True
        assert "quarantine_error" in failure.aborts["rollout-0"]
        assert failure.aborts["rollout-1"]["force_fenced"] is True
        for executor in executors.values():
            assert executor.active_weight_version == 0
            assert executor.update_state == "failed"
            assert executor.quarantine_reason
            for expected_version in (None, 0, 1):
                with pytest.raises(WeightUpdateBarrierError):
                    executor.begin_request(expected_weight_version=expected_version)
        with pytest.raises(WeightUpdateBarrierError, match="hard-blocked"):
            coordinator.recover_from_failed_update()
        with pytest.raises(WeightUpdateBarrierError, match="blocked"):
            with coordinator.rollout_request("rollout-0", expected_weight_version=0):
                pass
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
    engine = _FalseCacheResetEngine()
    executor = _make_executor("rollout-ray-rec", engine=engine)
    handle = RayRolloutWorkerHandle(
        FakeActorHandle(_RayWorkerActor(executor)),
        SimpleNamespace(get=lambda ref: ref.value),
    )
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-ray-rec": handle})
    try:
        coordinator.apply_update(coordinator.publish(model, weight_version=0, metadata={"step": 0}))
        engine.fail_kv_reset = True
        _mutate_model(model, 0.5)
        with pytest.raises(WeightUpdateBarrierError, match="returned False"):
            coordinator.publish_and_apply(model, weight_version=1, metadata={"step": 1})
        assert handle.update_state == "failed"
        assert handle.quarantine_reason is None

        orig_recover = executor.recover_from_failed_update
        executor.recover_from_failed_update = lambda: {"status": "noop"}
        with pytest.raises(WeightUpdateBarrierError, match="failed_update_reason"):
            coordinator.recover_from_failed_update()
        assert coordinator.is_blocked is True

        def bad_state_recover():
            executor._failed_update_reason = None  # noqa: SLF001
            return {"status": "noop"}

        executor.recover_from_failed_update = bad_state_recover
        with pytest.raises(WeightUpdateBarrierError, match="expected_state"):
            coordinator.recover_from_failed_update()
        assert coordinator.is_blocked is True

        def bad_version_recover():
            executor._failed_update_reason = None  # noqa: SLF001
            executor._update_state = "idle"  # noqa: SLF001
            executor.active_weight_version = 99
            return {"status": "recovered"}

        executor.recover_from_failed_update = bad_version_recover
        with pytest.raises(WeightUpdateBarrierError, match="expected_version"):
            coordinator.recover_from_failed_update()
        assert coordinator.is_blocked is True

        executor.active_weight_version = 0
        executor._update_state = "failed"  # noqa: SLF001
        executor.recover_from_failed_update = orig_recover
        engine.fail_kv_reset = False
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
        executor._failed_update_reason = "lingering worker failure"  # noqa: SLF001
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
            worker_a._update_state = "idle"  # noqa: SLF001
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


class _DerivedCacheEngine(RecordingEngine):
    """Engine tracking derived weight-cache buffers built from currently loaded weights."""

    def __init__(self, events: list[str] | None = None):
        super().__init__(events)
        self.derived_cache: dict[str, torch.Tensor] = {}
        self.fail_weight_refresh: str | None = None

    def refresh_weight_cache(self):
        self.events.append("refresh_weight_cache")
        self.weight_refreshes += 1
        if self.fail_weight_refresh == "false":
            return False
        if self.fail_weight_refresh == "raise":
            raise RuntimeError("injected refresh_weight_cache failure")
        self.derived_cache = {k: v.detach().clone() for k, v in self.loaded.items()}
        return True


@pytest.mark.parametrize("failure_kind", ["false", "raise"])
def test_resync_rebuilds_derived_weight_cache_and_quarantines_on_refresh_failure(failure_kind):
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engine = _DerivedCacheEngine()
    executor = _make_executor("rollout-resync-cache", engine=engine)
    coordinator = WeightUpdateCoordinator(publisher, {"rollout-resync-cache": executor})
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weight = engine.loaded["0.weight"].clone()
        assert torch.equal(engine.derived_cache["0.weight"], v0_weight)

        # Fail finalize AFTER activate_weight_update has already refreshed derived caches to V1.
        executor.weight_install_adapter.finalize_weight_update = (
            lambda _m: (_ for _ in ()).throw(RuntimeError("injected finalize failure"))
        )
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="finalize failure"):
            coordinator.apply_update(v1)

        v1_weight = model.state_dict()["0.weight"].detach().clone()
        assert executor.update_state == "failed"
        assert executor.quarantine_reason
        assert torch.equal(engine.derived_cache["0.weight"], v1_weight)

        # If derived weight-cache refresh fails during resync, worker must stay quarantined.
        del executor.weight_install_adapter.finalize_weight_update
        engine.fail_weight_refresh = failure_kind
        with pytest.raises(WeightUpdateBarrierError, match="refreshing weight caches"):
            executor.resync_weight_update()
        assert executor.update_state == "failed"
        assert executor.quarantine_reason
        assert torch.equal(engine.derived_cache["0.weight"], v1_weight)
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            executor.begin_request(expected_weight_version=0)

        # Once refresh succeeds, both runtime weights and derived buffers match V0.
        engine.fail_weight_refresh = None
        resynced = executor.resync_weight_update()
        assert resynced["active_weight_version"] == 0
        assert executor.update_state == "idle"
        assert torch.equal(engine.loaded["0.weight"], v0_weight)
        assert torch.equal(engine.derived_cache["0.weight"], v0_weight)
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
    finally:
        coordinator.close()


@pytest.mark.parametrize("inject_abort_refresh_failure", [False, True])
def test_abort_restore_rebuilds_derived_weight_cache_and_quarantines_on_failure(
    inject_abort_refresh_failure,
):
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": _DerivedCacheEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine)
        for worker_id, engine in engines.items()
    }
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weight = engines["rollout-0"].loaded["0.weight"].clone()
        worker_a = executors["rollout-0"]
        worker_b = executors["rollout-1"]

        def fail_b_finalize(_manifest):
            if inject_abort_refresh_failure:
                engines["rollout-0"].fail_weight_refresh = "raise"
            raise RuntimeError("injected B finalize failure")

        worker_b.weight_install_adapter.finalize_weight_update = fail_b_finalize
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        with pytest.raises(WeightUpdateBarrierError, match="injected B finalize failure"):
            coordinator.apply_update(v1)

        if inject_abort_refresh_failure:
            assert worker_a.update_state == "failed"
            assert worker_a.quarantine_reason
            assert "cache refresh failed" in worker_a.quarantine_reason
            with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
                worker_a.begin_request(expected_weight_version=0)
            engines["rollout-0"].fail_weight_refresh = None
            assert worker_a.resync_weight_update()["active_weight_version"] == 0

        assert worker_a.update_state == "idle"
        assert torch.equal(engines["rollout-0"].loaded["0.weight"], v0_weight)
        assert torch.equal(engines["rollout-0"].derived_cache["0.weight"], v0_weight)
    finally:
        coordinator.close()


def test_resync_blocks_or_drains_inflight_v1_request_after_peer_unfence_failure():
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": _DerivedCacheEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine)
        for worker_id, engine in engines.items()
    }
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        v0_weight = engines["rollout-0"].loaded["0.weight"].clone()
        worker_a = executors["rollout-0"]
        worker_b = executors["rollout-1"]
        open_leases = []

        def fail_b_unfence_with_a_inflight(_manifest):
            # Keep worker A's V1 request lease OPEN across worker B's unfence failure!
            lease = worker_a.begin_request(expected_weight_version=1)
            open_leases.append(lease)
            raise RuntimeError("injected B unfence failure")

        worker_b.unfence_weight_update = fail_b_unfence_with_a_inflight
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        v1_weight = model.state_dict()["0.weight"].detach().clone()
        with pytest.raises(WeightUpdateBarrierError, match="injected B unfence failure"):
            coordinator.apply_update(v1)

        assert len(open_leases) == 1
        lease_v1 = open_leases[0]
        assert worker_a.update_state == "failed"
        assert worker_a.quarantine_reason
        assert worker_a.inflight_request_ids == (lease_v1.request_id,)
        # V1 weights & derived cache must NOT have been overwritten while lease_v1 is active.
        assert torch.equal(engines["rollout-0"].loaded["0.weight"], v1_weight)
        assert torch.equal(engines["rollout-0"].derived_cache["0.weight"], v1_weight)

        # Immediate resync (default timeout=0.0) fails closed without reinstalling V0.
        with pytest.raises(WeightUpdateBarrierError, match="in flight"):
            worker_a.resync_weight_update()
        assert worker_a.update_state == "failed"
        assert torch.equal(engines["rollout-0"].loaded["0.weight"], v1_weight)
        assert torch.equal(engines["rollout-0"].derived_cache["0.weight"], v1_weight)

        # Short-timeout resync also times out fail-closed without touching V1 weights.
        with pytest.raises(WeightUpdateBarrierError, match="timed out draining"):
            worker_a.resync_weight_update(timeout=0.02)
        assert worker_a.update_state == "failed"
        assert torch.equal(engines["rollout-0"].loaded["0.weight"], v1_weight)

        # Blocking resync drains lease_v1 while keeping admission fenced, then restores V0.
        resync_result: dict[str, object] = {}
        resync_errors: list[BaseException] = []

        def run_resync():
            try:
                resync_result["value"] = worker_a.resync_weight_update(timeout=5.0)
            except BaseException as exc:  # noqa: BLE001
                resync_errors.append(exc)

        thread = threading.Thread(target=run_resync)
        thread.start()
        time.sleep(0.02)
        assert thread.is_alive()
        with pytest.raises(WeightUpdateBarrierError, match="quarantined"):
            worker_a.begin_request(expected_weight_version=0)
        assert torch.equal(engines["rollout-0"].loaded["0.weight"], v1_weight)

        worker_a.end_request(lease_v1.request_id)
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert resync_errors == []
        assert resync_result["value"]["active_weight_version"] == 0
        assert worker_a.update_state == "idle"
        assert torch.equal(engines["rollout-0"].loaded["0.weight"], v0_weight)
        assert torch.equal(engines["rollout-0"].derived_cache["0.weight"], v0_weight)
        assert coordinator.recover_from_failed_update()["status"] == "recovered"
        with coordinator.rollout_request("rollout-0", expected_weight_version=0):
            pass
    finally:
        coordinator.close()


@pytest.mark.parametrize(
    "bad_timeout",
    [float("nan"), float("inf"), float("-inf"), -0.1, True, False, "1.0"],
)
def test_resync_and_begin_reject_invalid_or_non_finite_timeout(bad_timeout):
    model = _model()
    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    engines = {f"rollout-{i}": _DerivedCacheEngine() for i in range(2)}
    executors = {
        worker_id: _make_executor(worker_id, engine=engine)
        for worker_id, engine in engines.items()
    }
    coordinator = WeightUpdateCoordinator(publisher, executors)
    try:
        v0 = coordinator.publish(model, weight_version=0, metadata={"step": 0})
        coordinator.apply_update(v0)
        worker_a = executors["rollout-0"]
        worker_b = executors["rollout-1"]

        with pytest.raises(ValueError, match="finite number >= 0"):
            worker_a.begin_weight_update(1, timeout=bad_timeout)
        assert worker_a.update_state == "idle"
        assert worker_a.active_weight_version == 0

        open_leases = []

        def fail_b_unfence(_manifest):
            open_leases.append(worker_a.begin_request(expected_weight_version=1))
            raise RuntimeError("injected B unfence failure")

        worker_b.unfence_weight_update = fail_b_unfence
        _mutate_model(model, 0.5)
        v1 = coordinator.publish(model, weight_version=1, metadata={"step": 1})
        v1_weight = model.state_dict()["0.weight"].detach().clone()
        with pytest.raises(WeightUpdateBarrierError, match="injected B unfence failure"):
            coordinator.apply_update(v1)

        assert worker_a.update_state == "failed"
        quarantine_before = worker_a.quarantine_reason
        assert quarantine_before
        with pytest.raises(ValueError, match="finite number >= 0"):
            worker_a.resync_weight_update(timeout=bad_timeout)
        assert worker_a.update_state == "failed"
        assert worker_a.quarantine_reason == quarantine_before
        assert torch.equal(engines["rollout-0"].loaded["0.weight"], v1_weight)
        worker_a.end_request(open_leases[0].request_id)
    finally:
        coordinator.close()
