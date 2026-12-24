# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import math
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import torch

from rl_engine.integrations.common.weight_update import (
    RolloutRequestLease,
    StaleCacheError,
    StaleWeightVersionError,
    VersionedCacheRegistry,
    WeightUpdateAck,
    WeightUpdateAckError,
    WeightUpdateBarrierError,
    WeightUpdateBarrierToken,
    validate_full_state_update,
)
from rl_engine.integrations.common.weights import (
    WeightBridgeError,
    WeightBridgeUnavailableError,
    WeightConsumer,
    WeightInstallAdapter,
    WeightUpdateManifest,
    WeightUpdateRejectedError,
    make_weight_bridge,
)
from rl_engine.integrations.engines.rollout.vllm.sampler import (
    VLLMSamplerConfig,
    VLLMSharedPrefixSampler,
)
from rl_engine.runtime.registry import kernel_registry, resolve_logp_op_type
from rl_engine.utils.logger import logger

_CUDA_ONLY_TRANSPORTS = frozenset(
    {"cuda-vmm", "cuda-vmm-fd", "cuda-ipc", "ipc", "multi-node", "rdma", "nccl-rdma"}
)


@dataclass
class _StagedWeightState:
    manifest: WeightUpdateManifest
    tensors: dict[str, torch.Tensor]
    ack: WeightUpdateAck


@dataclass
class _RollbackWeightState:
    manifest: Optional[WeightUpdateManifest]
    tensors: dict[str, torch.Tensor]
    update_id: Optional[str]
    weight_version: Optional[int]
    update_epoch: int


def _validate_drain_timeout(timeout: float, *, name: str) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0, got {timeout!r}")
    value = float(timeout)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {timeout!r}")
    return value


class RolloutExecutor:
    """
    Unified execution engine for RL rollout (sampling) phase.
    Manages shared weights and dispatches hardware-specific kernels for large-scale sampling.
    """

    def __init__(
        self,
        model_config: Optional[dict] = None,
        *,
        weight_bridge: Optional[WeightConsumer] = None,
        weight_transport: Optional[str] = None,
        weight_install_adapter: Optional[WeightInstallAdapter] = None,
        cache_fence: Optional[Any] = None,
        cache_registry: Optional[VersionedCacheRegistry] = None,
        worker_id: str = "rollout",
    ):
        self.config = model_config or {}
        configured_platform = (
            str(self.config.get("platform", self.config.get("device_type", ""))).strip().lower()
        )
        self.platform = "npu" if configured_platform in {"ascend", "npu"} else configured_platform
        requested_transport = weight_transport or str(self.config.get("weight_transport", ""))
        if not requested_transport:
            requested_transport = "shared-memory" if self.platform == "npu" else "cuda-vmm"
        if self.platform == "npu" and requested_transport in _CUDA_ONLY_TRANSPORTS:
            raise WeightBridgeUnavailableError(
                f"weight transport {requested_transport!r} relies on CUDA-only VMM/IPC and "
                "is not supported on Ascend NPU; use shared-memory or local-clone full-state."
            )
        self.bridge = weight_bridge or make_weight_bridge(
            requested_transport,
            platform="ascend" if self.platform == "npu" else "auto",
        )
        bridge_transport = str(getattr(self.bridge, "transport", requested_transport))
        if self.platform == "npu" and bridge_transport in _CUDA_ONLY_TRANSPORTS:
            raise WeightBridgeUnavailableError(
                f"weight bridge transport {bridge_transport!r} is not supported on Ascend NPU"
            )
        self.weight_transport = bridge_transport
        self.shared_weights: dict[str, torch.Tensor] = {}
        self.weight_install_adapter = weight_install_adapter
        self.cache_fence = cache_fence
        self.cache_registry = cache_registry or VersionedCacheRegistry()
        self.worker_id = str(worker_id)
        self.active_weight_version: Optional[int] = None
        self.active_weight_update_id: Optional[str] = None
        self.active_weight_manifest: Optional[WeightUpdateManifest] = None
        self.weight_update_epoch = 0
        self._barrier_counter = 0
        self._condition = threading.Condition(threading.RLock())
        self._inflight_requests: dict[str, RolloutRequestLease] = {}
        self._request_counter = 0
        self._update_state = "idle"
        self._barrier_token: Optional[WeightUpdateBarrierToken] = None
        self._staged_update: Optional[_StagedWeightState] = None
        self._rollback_update: Optional[_RollbackWeightState] = None
        self._committed_rollback: Optional[_RollbackWeightState] = None
        self._committed_update_id: Optional[str] = None
        self._committed_ack: Optional[WeightUpdateAck] = None
        self._commit_generation_served = False
        self._failed_update_reason: Optional[str] = None
        self._quarantine_reason: Optional[str] = None
        self._runtime_write_attempted = False
        self._cache_invalidators: list[tuple[str, Callable[[Mapping[str, Any]], Any]]] = []
        self._last_cache_invalidation: Optional[dict[str, Any]] = None
        self._event_sequence = 0
        self.update_events: list[dict[str, Any]] = []
        self.logp_op_type = resolve_logp_op_type(
            self.config.get("logp_backend"),
            require_batch_invariant=bool(self.config.get("require_batch_invariant_logp", False)),
        )
        self.logp_op = None
        self.attn_op = None
        self.sampler_config: Optional[VLLMSamplerConfig] = None
        self.sampler: Optional[VLLMSharedPrefixSampler] = None

        logger.info("Initializing RolloutExecutor with weight transport %s", requested_transport)

    @property
    def cache_epoch(self) -> int:
        return self.cache_registry.cache_epoch

    @property
    def update_state(self) -> str:
        return self._update_state

    @property
    def failed_update_reason(self) -> Optional[str]:
        return self._failed_update_reason

    @property
    def quarantine_reason(self) -> Optional[str]:
        return self._quarantine_reason

    @property
    def is_quarantined(self) -> bool:
        return self._quarantine_reason is not None

    @property
    def inflight_request_ids(self) -> tuple[str, ...]:
        with self._condition:
            return tuple(sorted(self._inflight_requests))

    def _record_event(self, name: str, **fields: Any) -> None:
        self._event_sequence += 1
        event = {"sequence": self._event_sequence, "event": name, "time": time.perf_counter()}
        event.update(fields)
        if len(self.update_events) >= 512:
            del self.update_events[:128]
        self.update_events.append(event)

    def register_cache_invalidator(
        self,
        name: str,
        callback: Callable[[Mapping[str, Any]], Any],
    ) -> None:
        if not callable(callback):
            raise TypeError("cache invalidator must be callable")
        if any(existing == name for existing, _ in self._cache_invalidators):
            raise ValueError(f"cache invalidator {name!r} is already registered")
        self._cache_invalidators.append((str(name), callback))

    def _invalidate_caches(self, target_version: int, *, reason: str) -> dict[str, Any]:
        info = self.cache_registry.advance_epoch(reason, target_version=target_version)
        invalidation = {
            "target_version": int(target_version),
            "cache_epoch": info["cache_epoch"],
            "reason": reason,
        }
        callback_results: list[dict[str, Any]] = []
        for name, callback in list(self._cache_invalidators):
            result = callback(invalidation)
            callback_results.append({"name": name, "result": result})
            if result is False:
                raise WeightUpdateBarrierError(
                    f"cache invalidator {name!r} returned False for target weight version "
                    f"{target_version}; refusing to activate the new version"
                )
        fence_result = None
        if self.cache_fence is not None:
            fence_method = getattr(self.cache_fence, "fence_weight_update", None)
            if not callable(fence_method):
                raise WeightBridgeUnavailableError(
                    "cache_fence must provide fence_weight_update(target_version, cache_epoch=...)"
                )
            fence_result = fence_method(
                int(target_version),
                cache_epoch=int(info["cache_epoch"]),
            )
        record = {
            **info,
            "invalidators": callback_results,
            "runtime_fence": fence_result,
        }
        self._last_cache_invalidation = record
        self._record_event(
            "caches_invalidated",
            target_version=int(target_version),
            cache_epoch=int(info["cache_epoch"]),
            cleared_entries=int(info["cleared_entries"]),
            runtime_fence=fence_result is not None,
        )
        return record

    def _refresh_weight_caches(
        self,
        target_version: int,
        *,
        cache_epoch: int,
    ) -> Optional[dict[str, Any]]:
        if self.cache_fence is None:
            return None
        refresh_method = getattr(self.cache_fence, "refresh_weight_caches", None)
        if not callable(refresh_method):
            return None
        result = refresh_method(int(target_version), cache_epoch=int(cache_epoch))
        self._record_event(
            "weight_caches_refreshed",
            target_version=int(target_version),
            cache_epoch=int(cache_epoch),
        )
        return result

    def _call_adapter_hook(self, name: str, *args: Any, **kwargs: Any) -> None:
        hook = getattr(self.weight_install_adapter, name, None)
        if callable(hook):
            hook(*args, **kwargs)

    def _release_update_artifacts(self, update_id: Optional[str]) -> list[str]:
        if not update_id:
            return []
        release_errors: list[str] = []
        if self.weight_install_adapter is not None:
            try:
                self.weight_install_adapter.release(update_id)
            except Exception as exc:  # pragma: no cover - cleanup path
                logger.exception("Failed to release adapter update %s", update_id)
                release_errors.append(f"adapter release failed: {exc}")
        try:
            self.bridge.release(update_id)
        except Exception as exc:  # pragma: no cover - cleanup path
            logger.exception("Failed to release bridge update %s", update_id)
            release_errors.append(f"bridge release failed: {exc}")
        return release_errors

    def _assert_generation_allowed_locked(self) -> None:
        if self._quarantine_reason:
            raise WeightUpdateBarrierError(
                f"rollout worker {self.worker_id} is quarantined after a failed post-write "
                "weight update and must be explicitly resynced before serving any request: "
                f"{self._quarantine_reason}"
            )
        if self._update_state != "idle":
            raise WeightUpdateBarrierError(
                f"rollout requests are fenced during weight update state {self._update_state!r}"
            )
        if self._failed_update_reason:
            raise WeightUpdateBarrierError(
                "rollout generation is blocked after a failed weight update: "
                f"{self._failed_update_reason}"
            )

    def begin_request(
        self,
        *,
        expected_weight_version: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> RolloutRequestLease:
        with self._condition:
            self._assert_generation_allowed_locked()
            if expected_weight_version is not None and (
                isinstance(expected_weight_version, bool)
                or not isinstance(expected_weight_version, int)
            ):
                raise WeightUpdateBarrierError(
                    "expected_weight_version must be an integer, got "
                    f"{expected_weight_version!r}"
                )
            if (
                expected_weight_version is not None
                and expected_weight_version != self.active_weight_version
            ):
                self._record_event(
                    "request_rejected_stale_version",
                    requested_version=expected_weight_version,
                    active_version=self.active_weight_version,
                )
                raise StaleWeightVersionError(
                    f"stale rollout request for weight version {expected_weight_version}; "
                    f"active version is {self.active_weight_version}"
                )
            if request_id is None:
                self._request_counter += 1
                request_id = f"{self.worker_id}-request-{self._request_counter}"
            request_id = str(request_id)
            if request_id in self._inflight_requests:
                raise WeightUpdateBarrierError(f"duplicate rollout request id {request_id!r}")
            lease = RolloutRequestLease(
                request_id=request_id,
                worker_id=self.worker_id,
                weight_version=self.active_weight_version,
                cache_epoch=self.cache_registry.cache_epoch,
                update_epoch=self.weight_update_epoch,
                started_at=time.perf_counter(),
            )
            self._inflight_requests[request_id] = lease
            if self._committed_update_id is not None:
                self._commit_generation_served = True
            self._record_event(
                "request_started",
                request_id=request_id,
                weight_version=lease.weight_version,
                cache_epoch=lease.cache_epoch,
            )
            return lease

    def end_request(self, request_id: str) -> None:
        with self._condition:
            lease = self._inflight_requests.pop(str(request_id), None)
            if lease is not None:
                self._record_event(
                    "request_finished",
                    request_id=lease.request_id,
                    weight_version=lease.weight_version,
                )
                self._condition.notify_all()

    @contextmanager
    def request_scope(
        self,
        *,
        expected_weight_version: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> Iterator[RolloutRequestLease]:
        lease = self.begin_request(
            expected_weight_version=expected_weight_version,
            request_id=request_id,
        )
        try:
            yield lease
        finally:
            self.end_request(lease.request_id)

    def cache_store(
        self,
        scope: str,
        key: str,
        value: Any,
        *,
        lease: RolloutRequestLease,
    ) -> Any:
        with self._condition:
            if (
                lease.cache_epoch != self.cache_registry.cache_epoch
                or lease.weight_version != self.active_weight_version
            ):
                raise StaleCacheError(
                    f"cannot write {scope}:{key} from stale request lease "
                    f"(version={lease.weight_version}, active={self.active_weight_version}, "
                    f"epoch={lease.cache_epoch}, active_epoch={self.cache_registry.cache_epoch})"
                )
            return self.cache_registry.store(
                scope,
                key,
                value,
                weight_version=lease.weight_version,
                cache_epoch=lease.cache_epoch,
            )

    def cache_lookup(self, scope: str, key: str, *, lease: RolloutRequestLease) -> Any:
        with self._condition:
            if (
                lease.cache_epoch != self.cache_registry.cache_epoch
                or lease.weight_version != self.active_weight_version
            ):
                raise StaleCacheError(
                    f"stale cache lookup {scope}:{key} (version={lease.weight_version}, "
                    f"active={self.active_weight_version}, epoch={lease.cache_epoch}, "
                    f"active_epoch={self.cache_registry.cache_epoch})"
                )
            return self.cache_registry.lookup(
                scope,
                key,
                weight_version=lease.weight_version,
                cache_epoch=lease.cache_epoch,
            )

    def begin_weight_update(
        self,
        target_version: int,
        *,
        timeout: float = 30.0,
    ) -> WeightUpdateBarrierToken:
        if isinstance(target_version, bool) or not isinstance(target_version, int):
            raise WeightUpdateBarrierError("target weight version must be an integer")
        if target_version < 0:
            raise WeightUpdateBarrierError("target weight version must be >= 0")
        drain_timeout = _validate_drain_timeout(timeout, name="drain timeout")
        with self._condition:
            if self._update_state != "idle":
                raise WeightUpdateBarrierError(
                    f"weight update barrier already active in state {self._update_state!r}"
                )
            if self._failed_update_reason:
                raise WeightUpdateBarrierError(
                    f"worker is blocked after a failed weight update: {self._failed_update_reason}"
                )
            if (
                self.active_weight_version is not None
                and target_version <= self.active_weight_version
            ):
                raise WeightUpdateBarrierError(
                    "target weight version must increase monotonically above active "
                    f"version (got {target_version}, active {self.active_weight_version})"
                )
            self._barrier_counter += 1
            barrier_epoch = self._barrier_counter
            started = time.perf_counter()
            self._runtime_write_attempted = False
            previous_committed_rollback = self._committed_rollback
            self._committed_rollback = None
            self._committed_update_id = None
            self._committed_ack = None
            self._commit_generation_served = False
            if (
                previous_committed_rollback is not None
                and previous_committed_rollback.update_id
                and previous_committed_rollback.update_id != self.active_weight_update_id
            ):
                self._release_update_artifacts(previous_committed_rollback.update_id)
            self._rollback_update = _RollbackWeightState(
                manifest=self.active_weight_manifest,
                tensors=dict(self.shared_weights),
                update_id=self.active_weight_update_id,
                weight_version=self.active_weight_version,
                update_epoch=self.weight_update_epoch,
            )
            self._update_state = "draining"
            inflight_at_start = len(self._inflight_requests)
            self._record_event(
                "update_begin",
                target_version=target_version,
                active_version=self.active_weight_version,
                inflight_requests=inflight_at_start,
            )
            deadline = time.monotonic() + drain_timeout
            while self._inflight_requests:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    inflight_ids = sorted(self._inflight_requests)
                    self._update_state = "idle"
                    self._rollback_update = None
                    self._barrier_token = None
                    self._record_event(
                        "drain_timeout",
                        target_version=target_version,
                        inflight_requests=inflight_ids,
                    )
                    raise WeightUpdateBarrierError(
                        "timed out draining in-flight rollout requests for weight update "
                        f"to version {target_version}: {inflight_ids}"
                    )
                self._condition.wait(remaining)
            self._record_event(
                "requests_drained",
                target_version=target_version,
                drained_requests=inflight_at_start,
            )
            token = WeightUpdateBarrierToken(
                barrier_id=str(uuid.uuid4()),
                worker_id=self.worker_id,
                target_version=target_version,
                previous_version=self.active_weight_version,
                barrier_epoch=barrier_epoch,
                cache_epoch=self.cache_registry.cache_epoch,
                drained_requests=inflight_at_start,
                started_at=started,
            )
            try:
                invalidation = self._invalidate_caches(
                    target_version,
                    reason=f"weight update to version {target_version}",
                )
            except Exception as exc:
                self._update_state = "failed"
                self._failed_update_reason = f"cache fence failed: {exc}"
                self._barrier_token = None
                self._record_event(
                    "cache_fence_failed",
                    target_version=target_version,
                    error=str(exc),
                )
                if isinstance(exc, WeightBridgeError):
                    raise
                raise WeightUpdateBarrierError(
                    f"cache fence failed for weight update to version {target_version}: {exc}"
                ) from exc
            token = replace(token, cache_epoch=int(invalidation["cache_epoch"]))
            self._barrier_token = token
            self._update_state = "fenced"
            self._record_event(
                "update_fenced",
                target_version=target_version,
                cache_epoch=token.cache_epoch,
                barrier_epoch=token.barrier_epoch,
            )
            return token

    def stage_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck:
        with self._condition:
            if self._update_state != "fenced" or self._barrier_token is None:
                raise WeightUpdateBarrierError(
                    "stage_weight_update requires an active update barrier in 'fenced' state; "
                    f"current state is {self._update_state!r}"
                )
            token = self._barrier_token
            if manifest.weight_version != token.target_version:
                raise WeightUpdateBarrierError(
                    f"staged manifest version {manifest.weight_version} does not match "
                    f"barrier target {token.target_version}"
                )
            validate_full_state_update(manifest.metadata)
            if manifest.tensor_count == 0:
                raise WeightUpdateBarrierError("cannot stage a weight update with no tensors")
            self._record_event(
                "stage_started",
                update_id=manifest.update_id,
                weight_version=manifest.weight_version,
            )
            write_attempted = False
            try:
                imported = dict(self.bridge.import_update(manifest))
                if self.weight_install_adapter is not None:
                    write_attempted = True
                    self._runtime_write_attempted = True
                    self.weight_install_adapter.install(manifest, imported)
                self.bridge.acknowledge(manifest.update_id)
                status_fn = getattr(self.bridge, "update_status", None)
                if callable(status_fn) and status_fn(manifest.update_id) != "acknowledged":
                    raise WeightUpdateAckError(
                        f"bridge did not acknowledge update {manifest.update_id}: "
                        f"status={status_fn(manifest.update_id)!r}"
                    )
            except Exception as exc:
                try:
                    self.bridge.reject(
                        manifest.update_id,
                        f"rollout weight install failed: {exc}",
                    )
                except Exception:
                    logger.exception(
                        "Failed to reject weight update %s",
                        manifest.update_id,
                    )
                self._update_state = "failed"
                self._failed_update_reason = f"weight install failed: {exc}"
                if write_attempted or self._runtime_write_attempted:
                    self._quarantine_reason = (
                        "post-write install/ack failure for weight version "
                        f"{manifest.weight_version}: {exc}"
                    )
                self._record_event(
                    "stage_failed",
                    update_id=manifest.update_id,
                    error=str(exc),
                    quarantined=self._quarantine_reason is not None,
                )
                raise
            ack = WeightUpdateAck(
                worker_id=self.worker_id,
                update_id=manifest.update_id,
                weight_version=manifest.weight_version,
                status="acknowledged",
                cache_epoch=token.cache_epoch,
                barrier_epoch=token.barrier_epoch,
            )
            self._staged_update = _StagedWeightState(
                manifest=manifest,
                tensors=imported,
                ack=ack,
            )
            self._update_state = "staged"
            self._record_event(
                "staged",
                update_id=manifest.update_id,
                weight_version=manifest.weight_version,
            )
            return ack

    def activate_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck:
        with self._condition:
            staged = self._staged_update
            if (
                self._update_state != "staged"
                or staged is None
                or self._barrier_token is None
                or staged.manifest.update_id != manifest.update_id
            ):
                raise WeightUpdateBarrierError(
                    "activate_weight_update requires the same staged manifest "
                    f"{manifest.update_id!r} in 'staged' state; current state is "
                    f"{self._update_state!r}"
                )
            token = self._barrier_token
            self.shared_weights = staged.tensors
            self.active_weight_version = manifest.weight_version
            self.active_weight_update_id = manifest.update_id
            self.active_weight_manifest = manifest
            self.weight_update_epoch = token.barrier_epoch
            self._update_state = "activating"
            try:
                self._call_adapter_hook("activate_weight_update", manifest)
                self._refresh_weight_caches(
                    manifest.weight_version,
                    cache_epoch=token.cache_epoch,
                )
            except Exception as exc:
                self._update_state = "failed"
                self._failed_update_reason = f"adapter activation failed: {exc}"
                self._quarantine_reason = (
                    "post-write adapter activation failed for weight version "
                    f"{manifest.weight_version}: {exc}"
                )
                self._record_event(
                    "activate_failed",
                    update_id=manifest.update_id,
                    error=str(exc),
                    quarantined=True,
                )
                raise WeightUpdateBarrierError(
                    f"adapter activation failed for weight version {manifest.weight_version}: {exc}"
                ) from exc
            self._record_event(
                "activated",
                update_id=manifest.update_id,
                weight_version=manifest.weight_version,
                cache_epoch=token.cache_epoch,
                barrier_epoch=token.barrier_epoch,
            )
            return staged.ack

    def finalize_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck:
        with self._condition:
            staged = self._staged_update
            if (
                self._update_state != "activating"
                or staged is None
                or staged.manifest.update_id != manifest.update_id
            ):
                raise WeightUpdateBarrierError(
                    "finalize_weight_update requires the activated manifest "
                    f"{manifest.update_id!r}; current state is {self._update_state!r}"
                )
            try:
                self._call_adapter_hook("finalize_weight_update", manifest)
            except Exception as exc:
                self._update_state = "failed"
                self._failed_update_reason = f"adapter finalize failed: {exc}"
                self._quarantine_reason = (
                    "post-write adapter finalize failed for weight version "
                    f"{manifest.weight_version}: {exc}"
                )
                self._record_event(
                    "finalize_failed",
                    update_id=manifest.update_id,
                    error=str(exc),
                    quarantined=True,
                )
                raise WeightUpdateBarrierError(
                    f"adapter finalize failed for weight version {manifest.weight_version}: {exc}"
                ) from exc
            ack = staged.ack
            # Phase 1 completion: stay fenced until the coordinator commits every
            # worker, so no worker serves V1 while a peer can still fail finalize.
            self._update_state = "finalized"
            self._record_event(
                "finalized",
                update_id=manifest.update_id,
                weight_version=manifest.weight_version,
                phase="prepared",
            )
            self._condition.notify_all()
            return ack

    def commit_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck:
        with self._condition:
            staged = self._staged_update
            if (
                self._update_state != "finalized"
                or staged is None
                or self._barrier_token is None
                or staged.manifest.update_id != manifest.update_id
            ):
                raise WeightUpdateBarrierError(
                    "commit_weight_update requires the same finalized manifest "
                    f"{manifest.update_id!r} in 'finalized' state; current state is "
                    f"{self._update_state!r}"
                )
            if self.active_weight_update_id != manifest.update_id:
                raise WeightUpdateBarrierError(
                    f"commit_weight_update active update {self.active_weight_update_id!r} does "
                    f"not match manifest {manifest.update_id!r}"
                )
            rollback = self._rollback_update
            release_errors: list[str] = []
            previous_committed = self._committed_rollback
            if (
                previous_committed is not None
                and previous_committed.update_id
                and previous_committed.update_id != manifest.update_id
                and (
                    rollback is None or previous_committed.update_id != rollback.update_id
                )
            ):
                release_errors.extend(
                    self._release_update_artifacts(previous_committed.update_id)
                )
            ack = staged.ack
            # Retain the previous committed snapshot until the next update and
            # keep the worker fenced in 'committed' state until the coordinator
            # invokes unfence_weight_update() after every peer acknowledges
            # commit, preventing any mixed V1/V0 serving window.
            self._committed_rollback = rollback
            self._committed_update_id = manifest.update_id
            self._committed_ack = ack
            self._commit_generation_served = False
            self._staged_update = None
            self._rollback_update = None
            self._barrier_token = None
            self._runtime_write_attempted = False
            self._failed_update_reason = None
            self._quarantine_reason = None
            self._update_state = "committed"
            self._record_event(
                "committed",
                update_id=manifest.update_id,
                weight_version=manifest.weight_version,
                fenced=True,
                release_errors=release_errors,
            )
            self._condition.notify_all()
            return ack

    def unfence_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck:
        """Open the request fence after all rollout workers have committed."""

        with self._condition:
            ack = self._committed_ack
            if (
                self._update_state != "committed"
                or ack is None
                or self._committed_update_id != manifest.update_id
                or self.active_weight_update_id != manifest.update_id
            ):
                raise WeightUpdateBarrierError(
                    "unfence_weight_update requires the committed manifest "
                    f"{manifest.update_id!r} in 'committed' state; current state is "
                    f"{self._update_state!r}"
                )
            self._committed_ack = None
            self._update_state = "idle"
            self._record_event(
                "unfenced",
                update_id=manifest.update_id,
                weight_version=manifest.weight_version,
            )
            self._condition.notify_all()
            return ack

    def rollback_committed_weight_update(
        self,
        manifest: WeightUpdateManifest,
        reason: str,
    ) -> bool:
        """Undo a commit after a peer worker failed during commit or unfence.

        Returns ``False`` when this worker is not holding the given committed
        update (so the coordinator falls back to abort).  Returns ``True``
        after either restoring the previous committed version or quarantining
        the worker when rollback is unsafe or impossible.
        """

        with self._condition:
            if not (
                self._update_state in ("committed", "idle")
                and self._committed_update_id == manifest.update_id
                and self.active_weight_update_id == manifest.update_id
            ):
                return False
            rollback = self._committed_rollback
            if rollback is None or rollback.manifest is None:
                self.quarantine_weight_update(
                    f"{reason}; worker {self.worker_id} committed weight version "
                    f"{manifest.weight_version} with no previous committed manifest to "
                    "roll back to"
                )
                return True
            if self._inflight_requests or self._commit_generation_served:
                self.quarantine_weight_update(
                    f"{reason}; worker {self.worker_id} already served weight version "
                    f"{manifest.weight_version}; refusing unsafe rollback"
                )
                return True
            restore_failed: Optional[str] = None
            try:
                if self.weight_install_adapter is not None:
                    self.weight_install_adapter.install(rollback.manifest, rollback.tensors)
                if rollback.weight_version is not None:
                    self._refresh_weight_caches(
                        rollback.weight_version,
                        cache_epoch=self.cache_registry.cache_epoch,
                    )
                self.bridge.import_update(rollback.manifest)
                self.bridge.acknowledge(rollback.manifest.update_id)
            except Exception as exc:
                restore_failed = f"restore runtime failed: {exc}"
            if restore_failed is None:
                try:
                    self._call_adapter_hook("abort_weight_update", reason)
                except Exception as exc:  # pragma: no cover - defensive hook path
                    restore_failed = f"adapter abort hook failed: {exc}"
            if restore_failed is not None:
                self._staged_update = None
                self._barrier_token = None
                self._runtime_write_attempted = False
                self._rollback_update = rollback
                self._committed_rollback = None
                self._committed_update_id = None
                self._committed_ack = None
                self.shared_weights = rollback.tensors
                self.active_weight_version = rollback.weight_version
                self.active_weight_update_id = rollback.update_id
                self.active_weight_manifest = rollback.manifest
                self.weight_update_epoch = rollback.update_epoch
                self._update_state = "failed"
                self._failed_update_reason = f"{reason}; rollback failed: {restore_failed}"
                self._quarantine_reason = self._failed_update_reason
                self._record_event(
                    "rollback_committed_failed",
                    update_id=manifest.update_id,
                    weight_version=manifest.weight_version,
                    reason=reason,
                    error=restore_failed,
                    quarantined=True,
                )
                self._condition.notify_all()
                return True
            release_errors = self._release_update_artifacts(manifest.update_id)
            self.shared_weights = rollback.tensors
            self.active_weight_version = rollback.weight_version
            self.active_weight_update_id = rollback.update_id
            self.active_weight_manifest = rollback.manifest
            self.weight_update_epoch = rollback.update_epoch
            self._rollback_update = None
            self._committed_rollback = None
            self._committed_update_id = None
            self._committed_ack = None
            self._commit_generation_served = False
            self._staged_update = None
            self._barrier_token = None
            self._runtime_write_attempted = False
            self._failed_update_reason = None
            self._quarantine_reason = None
            self._update_state = "idle"
            self._record_event(
                "rolled_back_committed",
                update_id=manifest.update_id,
                restored_version=rollback.weight_version,
                reason=reason,
                release_errors=release_errors,
            )
            self._condition.notify_all()
            return True

    def quarantine_weight_update(self, reason: str) -> None:
        """Block request serving after an unrecoverable commit-phase failure."""

        with self._condition:
            rollback = self._rollback_update or self._committed_rollback
            if rollback is not None and rollback.manifest is not None:
                self.shared_weights = rollback.tensors
                self.active_weight_version = rollback.weight_version
                self.active_weight_update_id = rollback.update_id
                self.active_weight_manifest = rollback.manifest
                self.weight_update_epoch = rollback.update_epoch
                self._rollback_update = rollback
            else:
                self.shared_weights = {}
                self.active_weight_version = None
                self.active_weight_update_id = None
                self.active_weight_manifest = None
                self.weight_update_epoch = 0
                self._rollback_update = None
            self._staged_update = None
            self._committed_rollback = None
            self._committed_update_id = None
            self._committed_ack = None
            self._barrier_token = None
            self._runtime_write_attempted = False
            self._update_state = "failed"
            self._failed_update_reason = reason
            self._quarantine_reason = self._quarantine_reason or reason
            self._record_event(
                "quarantined",
                reason=reason,
                active_version=self.active_weight_version,
                active_update_id=self.active_weight_update_id,
            )
            self._condition.notify_all()

    def force_fence_weight_update(self, reason: str) -> None:
        """Hard-fence this worker locally without invoking runtime hooks.

        Called by the coordinator when rollback and quarantine both failed, so
        no request may be served until an explicit resync/restart even if the
        worker's runtime weight state could not be verified.
        """

        with self._condition:
            rollback = self._rollback_update or self._committed_rollback
            if rollback is None and self.active_weight_manifest is not None:
                rollback = _RollbackWeightState(
                    manifest=self.active_weight_manifest,
                    tensors=dict(self.shared_weights),
                    update_id=self.active_weight_update_id,
                    weight_version=self.active_weight_version,
                    update_epoch=self.weight_update_epoch,
                )
            if rollback is not None and rollback.manifest is not None:
                self.shared_weights = dict(rollback.tensors)
                self.active_weight_version = rollback.weight_version
                self.active_weight_update_id = rollback.update_id
                self.active_weight_manifest = rollback.manifest
                self.weight_update_epoch = rollback.update_epoch
                self._rollback_update = rollback
            else:
                self.shared_weights = {}
                self.active_weight_version = None
                self.active_weight_update_id = None
                self.active_weight_manifest = None
                self.weight_update_epoch = 0
                self._rollback_update = None
            self._staged_update = None
            self._committed_rollback = None
            self._committed_update_id = None
            self._committed_ack = None
            self._commit_generation_served = False
            self._barrier_token = None
            self._runtime_write_attempted = False
            self._update_state = "failed"
            self._failed_update_reason = reason
            self._quarantine_reason = self._quarantine_reason or reason
            self._record_event(
                "force_fenced",
                reason=reason,
                active_version=self.active_weight_version,
                active_update_id=self.active_weight_update_id,
            )
            self._condition.notify_all()

    def abort_weight_update(self, reason: str) -> None:
        with self._condition:
            staged = self._staged_update
            rollback = self._rollback_update
            token = self._barrier_token
            activated = self._update_state in {"activating", "finalized"} or (
                staged is not None and self.active_weight_update_id == staged.manifest.update_id
            )
            touched_runtime = bool(
                self._runtime_write_attempted or staged is not None or activated
            )
            existing_quarantine = self._quarantine_reason
            restore_failed: Optional[str] = None
            release_errors: list[str] = []
            if touched_runtime:
                previous_manifest = rollback.manifest if rollback is not None else None
                previous_tensors = rollback.tensors if rollback is not None else {}
                if existing_quarantine is None:
                    if previous_manifest is None:
                        restore_failed = "no previously committed weight manifest is retained"
                    else:
                        if self.weight_install_adapter is not None:
                            try:
                                self.weight_install_adapter.install(
                                    previous_manifest,
                                    previous_tensors,
                                )
                            except Exception as exc:
                                restore_failed = f"restore install failed: {exc}"
                        if (
                            restore_failed is None
                            and rollback is not None
                            and rollback.weight_version is not None
                        ):
                            try:
                                self._refresh_weight_caches(
                                    rollback.weight_version,
                                    cache_epoch=self.cache_registry.cache_epoch,
                                )
                            except Exception as exc:
                                restore_failed = f"restore weight cache refresh failed: {exc}"
                        if restore_failed is None:
                            try:
                                self.bridge.import_update(previous_manifest)
                                self.bridge.acknowledge(previous_manifest.update_id)
                            except Exception as exc:
                                restore_failed = f"restore bridge ack failed: {exc}"
                    if rollback is not None:
                        self.shared_weights = rollback.tensors
                        self.active_weight_version = rollback.weight_version
                        self.active_weight_update_id = rollback.update_id
                        self.active_weight_manifest = rollback.manifest
                        self.weight_update_epoch = rollback.update_epoch
                    else:
                        self.shared_weights = {}
                        self.active_weight_version = None
                        self.active_weight_update_id = None
                        self.active_weight_manifest = None
                        self.weight_update_epoch = 0
                    if staged is not None:
                        if self.weight_install_adapter is not None:
                            try:
                                self.weight_install_adapter.release(staged.manifest.update_id)
                            except Exception as exc:
                                logger.exception(
                                    "Failed to release staged adapter update %s",
                                    staged.manifest.update_id,
                                )
                                release_errors.append(f"staged adapter release failed: {exc}")
                        try:
                            self.bridge.release(staged.manifest.update_id)
                        except Exception as exc:
                            logger.exception(
                                "Failed to release staged bridge update %s",
                                staged.manifest.update_id,
                            )
                            release_errors.append(f"staged bridge release failed: {exc}")
                    try:
                        self._call_adapter_hook("abort_weight_update", reason)
                    except Exception as exc:  # pragma: no cover - defensive hook path
                        restore_failed = restore_failed or f"adapter abort hook failed: {exc}"
                else:
                    # A post-write failure is not safely rollbackable: restore the
                    # previous metadata/version for consensus, retain the rollback
                    # snapshot for explicit resync, and keep the worker fenced.
                    if rollback is not None:
                        self.shared_weights = rollback.tensors
                        self.active_weight_version = rollback.weight_version
                        self.active_weight_update_id = rollback.update_id
                        self.active_weight_manifest = rollback.manifest
                        self.weight_update_epoch = rollback.update_epoch
                    if staged is not None:
                        if self.weight_install_adapter is not None:
                            try:
                                self.weight_install_adapter.release(staged.manifest.update_id)
                            except Exception as exc:
                                logger.exception(
                                    "Failed to release staged adapter update %s",
                                    staged.manifest.update_id,
                                )
                                release_errors.append(f"staged adapter release failed: {exc}")
                        try:
                            self.bridge.release(staged.manifest.update_id)
                        except Exception as exc:
                            logger.exception(
                                "Failed to release staged bridge update %s",
                                staged.manifest.update_id,
                            )
                            release_errors.append(f"staged bridge release failed: {exc}")
                    try:
                        self._call_adapter_hook("abort_weight_update", reason)
                    except Exception as exc:  # pragma: no cover - defensive hook path
                        logger.exception("Adapter abort hook failed: %s", exc)
                    restore_failed = existing_quarantine
            quarantine_reason = existing_quarantine
            if restore_failed:
                quarantine_reason = quarantine_reason or (
                    f"{reason}; rollback failed: {restore_failed}"
                )
            self._staged_update = None
            self._barrier_token = None
            if quarantine_reason:
                self._quarantine_reason = quarantine_reason
                self._update_state = "failed"
                self._failed_update_reason = reason
                if self._rollback_update is None:
                    self._rollback_update = rollback
            elif touched_runtime:
                if rollback is not None and rollback.manifest is not None:
                    self._rollback_update = None
                    self._update_state = "idle"
                    self._failed_update_reason = None
                    self._quarantine_reason = None
                else:
                    self._rollback_update = rollback
                    self._update_state = "failed"
                    self._failed_update_reason = reason
                    self._quarantine_reason = reason
            elif self._update_state == "failed" and self._failed_update_reason:
                # Preserve a fail-closed reason (for example a failed cache fence)
                # when the runtime weights were never written.
                self._rollback_update = None
            else:
                self._rollback_update = None
                self._update_state = "idle"
            self._runtime_write_attempted = False
            self._record_event(
                "aborted",
                target_version=token.target_version if token is not None else None,
                reason=reason,
                touched_runtime=touched_runtime,
                restored_previous=rollback is not None
                and rollback.manifest is not None
                and restore_failed is None
                and quarantine_reason is None,
                restore_failed=restore_failed,
                quarantined=self._quarantine_reason is not None,
                release_errors=release_errors,
            )
            self._condition.notify_all()

    def recover_from_failed_update(self) -> None:
        with self._condition:
            if self._update_state not in ("failed", "idle"):
                raise WeightUpdateBarrierError(
                    f"cannot recover rollout worker {self.worker_id} from active state "
                    f"{self._update_state!r}"
                )
            if self._update_state == "idle" and not self._failed_update_reason:
                return
            if self._quarantine_reason:
                raise WeightUpdateBarrierError(
                    f"cannot recover quarantined rollout worker {self.worker_id} without an "
                    f"explicit weight resync: {self._quarantine_reason}"
                )
            if self._staged_update is not None or self._rollback_update is not None:
                raise WeightUpdateBarrierError(
                    "cannot recover failed weight update state while "
                    "staged/rollback data is retained"
                )
            self._failed_update_reason = None
            self._quarantine_reason = None
            self._runtime_write_attempted = False
            self._update_state = "idle"
            self._record_event("recovered_from_failed_update")
            self._condition.notify_all()

    def resync_weight_update(self, *, timeout: float = 0.0) -> dict[str, Any]:
        """Explicitly reinstall the last committed manifest to clear quarantine.

        Refuses (or waits up to ``timeout`` seconds while keeping new request
        admission fenced) to reinstall weights while any in-flight request lease
        is still active, and rebuilds derived weight caches for the restored
        version before returning to ``"idle"``.
        """

        drain_timeout = _validate_drain_timeout(timeout, name="resync drain timeout")

        with self._condition:
            if self._update_state != "failed" or not self._quarantine_reason:
                raise WeightUpdateBarrierError(
                    "resync_weight_update requires a quarantined worker after a failed "
                    f"post-write update; current state is {self._update_state!r}"
                )
            rollback = self._rollback_update
            if rollback is None or rollback.manifest is None:
                raise WeightUpdateBarrierError(
                    f"rollout worker {self.worker_id} has no retained committed manifest to "
                    "resync; restart/reinitialize the worker before serving requests"
                )
            if self._inflight_requests:
                if drain_timeout == 0:
                    inflight_ids = sorted(self._inflight_requests)
                    self._record_event(
                        "resync_blocked_inflight",
                        weight_version=rollback.weight_version,
                        inflight_requests=inflight_ids,
                    )
                    raise WeightUpdateBarrierError(
                        f"cannot resync rollout worker {self.worker_id} while rollout requests "
                        f"are still in flight: {inflight_ids}"
                    )
                deadline = time.monotonic() + drain_timeout
                while self._inflight_requests:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        inflight_ids = sorted(self._inflight_requests)
                        self._record_event(
                            "resync_drain_timeout",
                            weight_version=rollback.weight_version,
                            inflight_requests=inflight_ids,
                        )
                        raise WeightUpdateBarrierError(
                            f"timed out draining in-flight rollout requests before resyncing "
                            f"rollout worker {self.worker_id}: {inflight_ids}"
                        )
                    self._condition.wait(remaining)
                # Re-verify quarantine state after waiting on the condition.
                if self._update_state != "failed" or not self._quarantine_reason:
                    raise WeightUpdateBarrierError(
                        "resync_weight_update requires a quarantined worker after a failed "
                        f"post-write update; current state is {self._update_state!r}"
                    )
                rollback = self._rollback_update
                if rollback is None or rollback.manifest is None:
                    raise WeightUpdateBarrierError(
                        f"rollout worker {self.worker_id} has no retained committed manifest to "
                        "resync; restart/reinitialize the worker before serving requests"
                    )
            previous_manifest = rollback.manifest
            previous_tensors = rollback.tensors
            if self.weight_install_adapter is not None:
                try:
                    self.weight_install_adapter.install(previous_manifest, previous_tensors)
                except Exception as exc:
                    self._quarantine_reason = f"resync reinstall failed: {exc}"
                    self._failed_update_reason = self._quarantine_reason
                    raise WeightUpdateBarrierError(
                        f"resync of rollout worker {self.worker_id} failed while reinstalling "
                        f"weight version {rollback.weight_version}: {exc}"
                    ) from exc
            if rollback.weight_version is not None:
                try:
                    invalidation = self._invalidate_caches(
                        rollback.weight_version,
                        reason=f"resync weight update to version {rollback.weight_version}",
                    )
                    self._refresh_weight_caches(
                        rollback.weight_version,
                        cache_epoch=int(invalidation["cache_epoch"]),
                    )
                except Exception as exc:
                    self._quarantine_reason = f"resync weight cache refresh failed: {exc}"
                    self._failed_update_reason = self._quarantine_reason
                    self._record_event(
                        "resync_failed",
                        update_id=rollback.update_id,
                        weight_version=rollback.weight_version,
                        error=str(exc),
                        quarantined=True,
                    )
                    raise WeightUpdateBarrierError(
                        f"resync of rollout worker {self.worker_id} failed while refreshing "
                        f"weight caches for version {rollback.weight_version}: {exc}"
                    ) from exc
            try:
                self.bridge.import_update(previous_manifest)
                self.bridge.acknowledge(previous_manifest.update_id)
            except Exception as exc:
                self._quarantine_reason = f"resync bridge restore failed: {exc}"
                self._failed_update_reason = self._quarantine_reason
                raise WeightUpdateBarrierError(
                    f"resync of rollout worker {self.worker_id} failed while restoring bridge "
                    f"weight version {rollback.weight_version}: {exc}"
                ) from exc
            self.shared_weights = dict(previous_tensors)
            self.active_weight_version = rollback.weight_version
            self.active_weight_update_id = rollback.update_id
            self.active_weight_manifest = previous_manifest
            self.weight_update_epoch = rollback.update_epoch
            self._staged_update = None
            self._rollback_update = None
            self._committed_ack = None
            self._barrier_token = None
            self._runtime_write_attempted = False
            self._failed_update_reason = None
            self._quarantine_reason = None
            self._update_state = "idle"
            self._record_event(
                "resynced",
                update_id=rollback.update_id,
                weight_version=rollback.weight_version,
            )
            self._condition.notify_all()
            return {
                "status": "resynced",
                "worker_id": self.worker_id,
                "active_weight_version": rollback.weight_version,
                "active_weight_update_id": rollback.update_id,
            }

    def update_weights(self, manifest: WeightUpdateManifest) -> Mapping[str, torch.Tensor]:
        """
        Import a complete published weight manifest and switch active version.

        The underlying bridge owns transport-specific semantics. Same-node CPU
        shared-memory imports return aliases to the published shared segment;
        CUDA VMM imports return aliases to the published GPU allocation. Legacy
        CUDA IPC remains capability-gated until its lifecycle is validated.
        """
        with self._condition:
            self._assert_generation_allowed_locked()
            if self._inflight_requests:
                raise WeightUpdateBarrierError(
                    "cannot apply a direct weight update while rollout requests are in flight; "
                    f"drain requests first: {sorted(self._inflight_requests)}"
                )
            validate_full_state_update(manifest.metadata)
            if manifest.tensor_count == 0:
                raise WeightUpdateRejectedError("cannot apply a weight update with no tensors")
            if (
                isinstance(manifest.weight_version, bool)
                or not isinstance(manifest.weight_version, int)
                or manifest.weight_version < 0
            ):
                raise WeightUpdateRejectedError(
                    "weight_version must be a non-negative integer, got "
                    f"{manifest.weight_version!r}"
                )
            if (
                self.active_weight_version is not None
                and manifest.weight_version <= self.active_weight_version
            ):
                raise WeightUpdateRejectedError(
                    "weight_version must increase monotonically above the active version "
                    f"(got {manifest.weight_version}, active {self.active_weight_version})"
                )
            logger.info(
                "Importing weight update %s version=%s transport=%s",
                manifest.update_id,
                manifest.weight_version,
                manifest.transport,
            )
            previous_update_id = self.active_weight_update_id
            previous_committed_rollback = self._committed_rollback
            self._committed_rollback = None
            self._committed_update_id = None
            self._committed_ack = None
            self._commit_generation_served = False
            if (
                previous_committed_rollback is not None
                and previous_committed_rollback.update_id
                and previous_committed_rollback.update_id != previous_update_id
            ):
                self._release_update_artifacts(previous_committed_rollback.update_id)
            self._rollback_update = _RollbackWeightState(
                manifest=self.active_weight_manifest,
                tensors=dict(self.shared_weights),
                update_id=self.active_weight_update_id,
                weight_version=self.active_weight_version,
                update_epoch=self.weight_update_epoch,
            )
            self._runtime_write_attempted = False
            try:
                imported = dict(self.bridge.import_update(manifest))
                if self.weight_install_adapter is not None:
                    self._runtime_write_attempted = True
                    self.weight_install_adapter.install(manifest, imported)
                try:
                    invalidation = self._invalidate_caches(
                        manifest.weight_version,
                        reason=f"direct weight update {manifest.update_id}",
                    )
                    self._refresh_weight_caches(
                        manifest.weight_version,
                        cache_epoch=int(invalidation["cache_epoch"]),
                    )
                except Exception as exc:
                    try:
                        self.bridge.reject(
                            manifest.update_id,
                            f"rollout cache fence failed: {exc}",
                        )
                    except Exception:
                        logger.exception(
                            "Failed to reject weight update %s",
                            manifest.update_id,
                        )
                    self._update_state = "failed"
                    self._failed_update_reason = f"cache fence failed: {exc}"
                    self._quarantine_reason = (
                        "post-write cache fence failed for weight version "
                        f"{manifest.weight_version}: {exc}"
                    )
                    self._record_event(
                        "direct_update_failed",
                        update_id=manifest.update_id,
                        error=str(exc),
                        quarantined=True,
                    )
                    raise
                self.bridge.acknowledge(manifest.update_id)
            except Exception as exc:
                if not (
                    isinstance(exc, WeightBridgeError)
                    and self._update_state == "failed"
                    and self._quarantine_reason is not None
                ):
                    try:
                        self.bridge.reject(
                            manifest.update_id,
                            f"rollout weight install failed: {exc}",
                        )
                    except Exception:
                        logger.exception(
                            "Failed to reject weight update %s",
                            manifest.update_id,
                        )
                if self._runtime_write_attempted or self._update_state == "failed":
                    self._update_state = "failed"
                    self._failed_update_reason = (
                        self._failed_update_reason or f"weight install failed: {exc}"
                    )
                    if self._quarantine_reason is None:
                        self._quarantine_reason = (
                            "post-write direct update failure for weight version "
                            f"{manifest.weight_version}: {exc}"
                        )
                    self._record_event(
                        "direct_update_failed",
                        update_id=manifest.update_id,
                        error=str(exc),
                        quarantined=True,
                    )
                    # Retain _rollback_update for explicit resync; active metadata
                    # and shared_weights remain at the previous committed version.
                else:
                    self._rollback_update = None
                raise
            self.shared_weights = imported
            self.active_weight_version = manifest.weight_version
            self.active_weight_update_id = manifest.update_id
            self.active_weight_manifest = manifest
            self._rollback_update = None
            self._runtime_write_attempted = False
            self._failed_update_reason = None
            self._quarantine_reason = None
            if previous_update_id is not None and previous_update_id != manifest.update_id:
                self.release_weight_update(previous_update_id)
            logger.info("Activated %s imported weight tensors.", len(self.shared_weights))
            return self.shared_weights

    def release_weights(self) -> None:
        """Release the active weight update held by this rollout worker."""
        committed_rollback = self._committed_rollback
        self._committed_rollback = None
        self._committed_update_id = None
        self._commit_generation_served = False
        if (
            committed_rollback is not None
            and committed_rollback.update_id
            and committed_rollback.update_id != self.active_weight_update_id
        ):
            self._release_update_artifacts(committed_rollback.update_id)
        if self.active_weight_update_id is None:
            return
        update_id = self.active_weight_update_id
        if self.weight_install_adapter is not None:
            self.weight_install_adapter.release(update_id)
        self.bridge.release(update_id)
        self.shared_weights = {}
        self.active_weight_update_id = None
        self.active_weight_manifest = None

    def release_weight_update(self, update_id: str) -> None:
        """Release a specific manifest update, active or already superseded."""
        if self.weight_install_adapter is not None:
            self.weight_install_adapter.release(update_id)
        self.bridge.release(update_id)
        if self.active_weight_update_id == update_id:
            self.shared_weights = {}
            self.active_weight_update_id = None
            self.active_weight_manifest = None

    def update_weights_via_ipc(self, ipc_handles: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        """
        Backward-compatible IPC entry point.

        Raw CUDA IPC handle imports are intentionally unavailable until issue
        #13 validates CUDA IPC snapshot visibility and handle lifetime in a real
        target runtime. New callers should pass a `WeightUpdateManifest` to
        `update_weights(...)` instead.
        """
        del ipc_handles
        raise WeightBridgeUnavailableError(
            "Raw CUDA IPC handle imports are not production-ready. Publish a "
            "WeightUpdateManifest and call update_weights(...) so the bridge can "
            "validate version, tensor metadata, acknowledgement, and release lifecycle."
        )

    def _prepare_kernels(self):
        """
        Hardware-aware operator initialization.
        Dynamically retrieves optimal operator objects for CUDA or ROCm environments.
        """
        if not self.logp_op:
            # Retrieves the best implementation based on hardware.
            self.logp_op = kernel_registry.get_op(self.logp_op_type)
            self.attn_op = kernel_registry.get_op("attn")

            logger.info(
                f"Active Kernels -> Logp({self.logp_op_type}): {type(self.logp_op).__name__},"
                f" Attn: {type(self.attn_op).__name__}"
            )

    def _prepare_sampler(self) -> VLLMSharedPrefixSampler:
        """
        Lazily construct the vLLM-backed sampler.

        vLLM import and engine construction are deferred so CPU-only tests and
        kernel-only workflows do not pay the sampler startup cost.
        """
        if self.sampler is None:
            if self.sampler_config is None:
                self.sampler_config = VLLMSamplerConfig.from_model_config(self.config)
            sampler_config = self.sampler_config
            self.sampler = VLLMSharedPrefixSampler(sampler_config)
            logger.info(
                "Initialized vLLM rollout sampler "
                f"(prefix_cache={sampler_config.enable_prefix_caching}, "
                f"num_generations={sampler_config.num_generations})"
            )
        return self.sampler

    def generate_candidates(
        self,
        prompts: str | Sequence[str],
        *,
        num_generations: Optional[int] = None,
        sampling_params: Optional[Mapping[str, Any]] = None,
        expected_weight_version: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Generate GRPO rollout candidates through vLLM with shared prefix caching.
        """
        with self.request_scope(
            expected_weight_version=expected_weight_version,
            request_id=request_id,
        ) as lease:
            sampler = self._prepare_sampler()
            result = sampler.generate(
                prompts,
                num_generations=num_generations,
                sampling_params=sampling_params,
            )
        if isinstance(result, Mapping):
            return {
                **result,
                "weight_version": lease.weight_version,
                "cache_epoch": lease.cache_epoch,
                "update_epoch": lease.update_epoch,
            }
        return result

    def execute_rollout(self, input_ids: torch.Tensor):
        """
        Execute sampling using optimized fused kernels.
        Solves the O(G * L * V) memory wall for GRPO rollout.
        """
        self._prepare_kernels()

        # Optimized workflow:
        # 1. High-throughput Attention computation.
        # 2. Fused Logprobs calculation to bypass VRAM bottlenecks.

        logger.info("Executing optimized rollout...")

        # Example: result = self.logp_op.forward(input_ids, self.shared_weights)

        return {"status": "success", "device": "cuda" if torch.cuda.is_available() else "rocm"}
