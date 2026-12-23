# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from rl_engine.integrations.common.weights import WeightUpdateManifest


class RayUnavailableError(RuntimeError):
    """Raised when the optional Ray runtime cannot be imported."""


@dataclass(frozen=True)
class RayRuntimeConfig:
    """Configuration for lazy Ray runtime initialization."""

    auto_init: bool = True
    init_kwargs: Mapping[str, Any] = field(default_factory=dict)
    shutdown_ray_on_close: bool = False

    def resolved_init_kwargs(self) -> dict[str, Any]:
        kwargs = {"ignore_reinit_error": True}
        kwargs.update(dict(self.init_kwargs))
        return kwargs


@dataclass(frozen=True)
class RayActorOptions:
    """Ray actor resource and lifecycle options."""

    num_cpus: Optional[float] = None
    num_gpus: Optional[float] = None
    resources: Mapping[str, float] = field(default_factory=dict)
    name: Optional[str] = None
    namespace: Optional[str] = None
    max_restarts: Optional[int] = None
    max_task_retries: Optional[int] = None
    scheduling_strategy: Any = None
    lifetime: Optional[str] = None

    def to_ray_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {}
        for key in (
            "num_cpus",
            "num_gpus",
            "name",
            "namespace",
            "max_restarts",
            "max_task_retries",
            "scheduling_strategy",
            "lifetime",
        ):
            value = getattr(self, key)
            if value is not None:
                options[key] = value
        if self.resources:
            options["resources"] = dict(self.resources)
        return options


@dataclass(frozen=True)
class RayWorkerSpec:
    """Factory and constructor arguments for a worker hosted in a Ray actor."""

    worker_factory: Any
    args: Sequence[Any] = field(default_factory=tuple)
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    actor_options: RayActorOptions = field(default_factory=RayActorOptions)


class RayActorManager:
    """Create, wrap, and clean up Ray actors for RL-Kernel workers."""

    def __init__(
        self,
        runtime_config: Optional[RayRuntimeConfig] = None,
        *,
        ray_module: Any = None,
    ):
        self.runtime_config = runtime_config or RayRuntimeConfig()
        self._ray = ray_module
        self._actors: list[Any] = []

    def __enter__(self) -> RayActorManager:
        self.ensure_runtime()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.shutdown()

    def ensure_runtime(self) -> Any:
        if self._ray is None:
            self._ray = _load_ray()
        if self.runtime_config.auto_init and not self._ray.is_initialized():
            self._ray.init(**self.runtime_config.resolved_init_kwargs())
        return self._ray

    def create_worker_actor(self, spec: RayWorkerSpec) -> Any:
        ray = self.ensure_runtime()
        remote_actor = ray.remote(_RayWorkerActor)
        options = spec.actor_options.to_ray_options()
        if options:
            remote_actor = remote_actor.options(**options)
        actor = remote_actor.remote(
            spec.worker_factory,
            *tuple(spec.args),
            **dict(spec.kwargs),
        )
        self._actors.append(actor)
        return actor

    def create_rollout_worker(self, spec: RayWorkerSpec) -> RayRolloutWorkerHandle:
        actor = self.create_worker_actor(spec)
        return RayRolloutWorkerHandle(actor, self.ensure_runtime())

    def create_training_worker(self, spec: RayWorkerSpec) -> RayTrainingWorkerHandle:
        actor = self.create_worker_actor(spec)
        return RayTrainingWorkerHandle(actor, self.ensure_runtime())

    def health_check(self) -> list[Mapping[str, Any]]:
        ray = self.ensure_runtime()
        return [ray.get(actor.health_check.remote()) for actor in self._actors]

    def shutdown(self) -> None:
        if self._ray is None:
            return
        for actor in reversed(self._actors):
            self._ray.kill(actor, no_restart=True)
        self._actors.clear()
        if self.runtime_config.shutdown_ray_on_close and hasattr(self._ray, "shutdown"):
            self._ray.shutdown()


class RayRolloutWorkerHandle:
    """Synchronous `RolloutWorker` protocol adapter for a Ray actor."""

    def __init__(self, actor: Any, ray_module: Any):
        self.actor = actor
        self._ray = ray_module

    def rollout(self, spec: Any) -> Any:
        return self._ray.get(self.actor.rollout.remote(spec))

    def update_weights(self, manifest: WeightUpdateManifest) -> Any:
        return self._ray.get(self.actor.update_weights.remote(manifest))

    @property
    def active_weight_version(self) -> Optional[int]:
        return self._ray.get(self.actor.active_weight_version.remote())

    @property
    def cache_epoch(self) -> Optional[int]:
        return self._ray.get(self.actor.cache_epoch.remote())

    @property
    def update_state(self) -> Optional[str]:
        return self._ray.get(self.actor.update_state.remote())

    @property
    def quarantine_reason(self) -> Optional[str]:
        return self._ray.get(self.actor.quarantine_reason.remote())

    @property
    def failed_update_reason(self) -> Optional[str]:
        return self._ray.get(self.actor.failed_update_reason.remote())

    def release_weights(self) -> Any:
        return self._ray.get(self.actor.release_weights.remote())

    def begin_weight_update(self, target_version: int, *, timeout: float = 30.0) -> Any:
        return self._ray.get(
            self.actor.begin_weight_update.remote(target_version, timeout=timeout)
        )

    def stage_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self._ray.get(self.actor.stage_weight_update.remote(manifest))

    def activate_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self._ray.get(self.actor.activate_weight_update.remote(manifest))

    def finalize_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self._ray.get(self.actor.finalize_weight_update.remote(manifest))

    def commit_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self._ray.get(self.actor.commit_weight_update.remote(manifest))

    def unfence_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self._ray.get(self.actor.unfence_weight_update.remote(manifest))

    def abort_weight_update(self, reason: str) -> Any:
        return self._ray.get(self.actor.abort_weight_update.remote(reason))

    def rollback_committed_weight_update(
        self,
        manifest: WeightUpdateManifest,
        reason: str,
    ) -> Any:
        return self._ray.get(
            self.actor.rollback_committed_weight_update.remote(manifest, reason)
        )

    def quarantine_weight_update(self, reason: str) -> Any:
        return self._ray.get(self.actor.quarantine_weight_update.remote(reason))

    def force_fence_weight_update(self, reason: str) -> Any:
        return self._ray.get(self.actor.force_fence_weight_update.remote(reason))

    def recover_from_failed_update(self) -> Any:
        return self._ray.get(self.actor.recover_from_failed_update.remote())

    def begin_request(
        self,
        *,
        expected_weight_version: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> Any:
        return self._ray.get(
            self.actor.begin_request.remote(
                expected_weight_version=expected_weight_version,
                request_id=request_id,
            )
        )

    def end_request(self, request_id: str) -> Any:
        return self._ray.get(self.actor.end_request.remote(request_id))


class RayTrainingWorkerHandle:
    """Synchronous `TrainingWorker` protocol adapter for a Ray actor."""

    def __init__(self, actor: Any, ray_module: Any):
        self.actor = actor
        self._ray = ray_module

    def train(self, rollout: Any) -> Any:
        return self._ray.get(self.actor.train.remote(rollout))

    def publish_weights(
        self,
        *,
        weight_version: int,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> WeightUpdateManifest:
        return self._ray.get(
            self.actor.publish_weights.remote(
                weight_version=weight_version,
                metadata=metadata,
            )
        )

    def release_weights(self, update_id: str) -> Any:
        return self._ray.get(self.actor.release_weights.remote(update_id))


class _RayWorkerActor:
    """Ray-hosted shim around an arbitrary local RL-Kernel worker."""

    def __init__(self, worker_factory: Any, *args: Any, **kwargs: Any):
        if callable(worker_factory):
            self.worker = worker_factory(*args, **kwargs)
        else:
            if args or kwargs:
                raise TypeError("constructor args require a callable worker_factory")
            self.worker = worker_factory

    def rollout(self, spec: Any) -> Any:
        return self.worker.rollout(spec)

    def train(self, rollout: Any) -> Any:
        return self.worker.train(rollout)

    def update_weights(self, manifest: WeightUpdateManifest) -> Any:
        return self.worker.update_weights(manifest)

    def publish_weights(
        self,
        *,
        weight_version: int,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> WeightUpdateManifest:
        return self.worker.publish_weights(
            weight_version=weight_version,
            metadata=metadata,
        )

    def release_weights(self, update_id: Optional[str] = None) -> Any:
        if update_id is None:
            return self.worker.release_weights()
        return self.worker.release_weights(update_id)

    def begin_weight_update(self, target_version: int, *, timeout: float = 30.0) -> Any:
        return self.worker.begin_weight_update(target_version, timeout=timeout)

    def stage_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self.worker.stage_weight_update(manifest)

    def activate_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self.worker.activate_weight_update(manifest)

    def finalize_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self.worker.finalize_weight_update(manifest)

    def commit_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self.worker.commit_weight_update(manifest)

    def unfence_weight_update(self, manifest: WeightUpdateManifest) -> Any:
        return self.worker.unfence_weight_update(manifest)

    def abort_weight_update(self, reason: str) -> Any:
        return self.worker.abort_weight_update(reason)

    def rollback_committed_weight_update(
        self,
        manifest: WeightUpdateManifest,
        reason: str,
    ) -> Any:
        return self.worker.rollback_committed_weight_update(manifest, reason)

    def quarantine_weight_update(self, reason: str) -> Any:
        return self.worker.quarantine_weight_update(reason)

    def force_fence_weight_update(self, reason: str) -> Any:
        return self.worker.force_fence_weight_update(reason)

    def recover_from_failed_update(self) -> Any:
        return self.worker.recover_from_failed_update()

    def begin_request(
        self,
        *,
        expected_weight_version: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> Any:
        return self.worker.begin_request(
            expected_weight_version=expected_weight_version,
            request_id=request_id,
        )

    def end_request(self, request_id: str) -> Any:
        return self.worker.end_request(request_id)

    def health_check(self) -> Mapping[str, Any]:
        return {
            "status": "ok",
            "worker_type": type(self.worker).__name__,
        }

    def active_weight_version(self) -> Optional[int]:
        return getattr(self.worker, "active_weight_version", None)

    def cache_epoch(self) -> Optional[int]:
        return getattr(self.worker, "cache_epoch", None)

    def update_state(self) -> Optional[str]:
        return getattr(self.worker, "update_state", None)

    def quarantine_reason(self) -> Optional[str]:
        return getattr(self.worker, "quarantine_reason", None)

    def failed_update_reason(self) -> Optional[str]:
        return getattr(self.worker, "failed_update_reason", None)


def _load_ray() -> Any:
    try:
        return importlib.import_module("ray")
    except ImportError as exc:
        raise RayUnavailableError(
            "Ray is not installed or cannot be imported. Install a Ray runtime "
            "supported by the active Python/platform environment before creating "
            "Ray actors."
        ) from exc
