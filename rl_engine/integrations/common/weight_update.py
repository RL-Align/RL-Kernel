# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Versioned parameter-update coordinator, barrier and cache fencing.

This module builds on the existing ``WeightUpdateManifest`` and bridge
lifecycle in :mod:`rl_engine.integrations.common.weights`.  It adds the missing
cross-worker barrier:

1. training publishes one complete weight version after an optimizer step;
2. every rollout worker fences new requests and drains in-flight requests,
   invalidates versioned caches, imports/installs the update and acknowledges it;
3. only when every expected worker acknowledged the same update id and version
   may the coordinator activate generation at the new version.

Any rejected or failed install, missing/mismatched acknowledgement, stale cache
or stale-version request fails closed: generation is blocked and the active
version does not advance.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional, Protocol, Sequence

import torch

from rl_engine.integrations.common.weights import (
    TensorDescriptor,
    WeightBridgeError,
    WeightBridgeUnavailableError,
    WeightManifestValidationError,
    WeightPublisher,
    WeightUpdateManifest,
    WeightUpdateRejectedError,
    WeightLayout,
)
from rl_engine.utils.logger import logger

_FULL_STATE_KINDS = frozenset({"full-state", "full_state", "replicated"})
_FORBIDDEN_UPDATE_METADATA_KEYS = (
    "lora",
    "lora_rank",
    "adapter_only",
    "partial",
    "partial_update",
    "delta",
)


class WeightUpdateBarrierError(WeightBridgeError):
    """Raised when a weight-update barrier or request fence blocks progress."""


class WeightUpdateAckError(WeightUpdateBarrierError):
    """Raised when an acknowledgement is missing, rejected or mismatched."""


class StaleWeightVersionError(WeightUpdateBarrierError):
    """Raised when a request or update carries an obsolete weight version."""


class StaleCacheError(WeightUpdateBarrierError):
    """Raised when cached KV/prefix/weight-derived state belongs to an old epoch."""


class WeightUnchangedError(WeightUpdateRejectedError):
    """Raised when a new weight version has identical full-state parameter bytes."""


def validate_full_state_update(metadata: Optional[Mapping[str, Any]]) -> None:
    """Fail closed unless metadata declares a complete full-state update."""

    if metadata is not None and not isinstance(metadata, Mapping):
        raise WeightManifestValidationError("weight update metadata must be a mapping")
    manifest_metadata = dict(metadata or {})
    layout = WeightLayout.from_metadata(manifest_metadata)
    layout.validate_supported()
    kind = manifest_metadata.get(
        "update_kind",
        manifest_metadata.get("weight_update_kind", "full-state"),
    )
    if not isinstance(kind, str) or kind not in _FULL_STATE_KINDS:
        raise WeightUpdateRejectedError(
            "only complete full-state (or replicated) weight updates are supported; "
            f"got update_kind={kind!r}. LoRA/partial/delta updates are not supported."
        )
    for key in _FORBIDDEN_UPDATE_METADATA_KEYS:
        value = manifest_metadata.get(key)
        if value not in (None, False, 0, "", [], {}):
            raise WeightUpdateRejectedError(
                f"LoRA/partial weight update metadata {key!r}={value!r} is not supported; "
                "publish a complete full-state snapshot."
            )
    if manifest_metadata.get("full_state") is False:
        raise WeightUpdateRejectedError("full_state=false is not supported for weight updates")
    if manifest_metadata.get("full_state_only") is False:
        raise WeightUpdateRejectedError(
            "full_state_only=false is not supported; publish a complete full-state update"
        )
    if layout.kind not in _FULL_STATE_KINDS:
        raise WeightUpdateRejectedError("weight update layout must be full-state or replicated")


def _validate_manifest_full_state(manifest: WeightUpdateManifest) -> None:
    validate_full_state_update(manifest.metadata)
    if manifest.tensor_count == 0:
        raise WeightManifestValidationError("weight update manifest contains no tensors")


def _expect_version_int(value: Any, path: str) -> int:
    if not _is_strict_int(value):
        raise WeightManifestValidationError(
            f"{path} must be an integer, got {type(value).__name__}"
        )
    if value < 0:
        raise WeightManifestValidationError(f"{path} must be >= 0, got {value}")
    return value


def _is_strict_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


_ROLLBACK_SUCCESS_STATUSES = frozenset(
    {
        "ok",
        "success",
        "succeeded",
        "rolled_back",
        "rolled-back",
        "quarantined",
        "resynced",
    }
)


def _parse_rollback_result(result: Any) -> tuple[bool, Optional[str]]:
    """Parse a worker rollback result without relying on generic truthiness."""

    if result is True:
        return True, None
    if isinstance(result, Mapping):
        has_ok = "ok" in result
        has_status = "status" in result
        if not has_ok and not has_status:
            return False, (
                "rollback mapping must declare an explicit ok=True or allowed status field; "
                f"got {dict(result)!r}"
            )
        ok = result.get("ok")
        if has_ok and ok is not True:
            return False, f"rollback mapping ok field is not True: {ok!r}"
        status = result.get("status")
        if has_status and (
            not isinstance(status, str) or status not in _ROLLBACK_SUCCESS_STATUSES
        ):
            return False, f"rollback mapping has unsupported status: {status!r}"
        return True, None
    if result is False or result is None:
        return False, f"rollback returned {result!r}"
    return False, f"malformed rollback result {result!r}"


@dataclass(frozen=True)
class RolloutRequestLease:
    """Handle for one in-flight rollout request within a weight/cache epoch."""

    request_id: str
    worker_id: str
    weight_version: Optional[int]
    cache_epoch: int
    update_epoch: int
    started_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "worker_id": self.worker_id,
            "weight_version": self.weight_version,
            "cache_epoch": self.cache_epoch,
            "update_epoch": self.update_epoch,
            "started_at": self.started_at,
        }


@dataclass(frozen=True)
class WeightUpdateBarrierToken:
    """Record returned by ``begin_weight_update``."""

    barrier_id: str
    worker_id: str
    target_version: int
    previous_version: Optional[int]
    barrier_epoch: int
    cache_epoch: int
    drained_requests: int
    started_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "barrier_id": self.barrier_id,
            "worker_id": self.worker_id,
            "target_version": self.target_version,
            "previous_version": self.previous_version,
            "barrier_epoch": self.barrier_epoch,
            "cache_epoch": self.cache_epoch,
            "drained_requests": self.drained_requests,
            "started_at": self.started_at,
        }


@dataclass(frozen=True)
class WeightUpdateAck:
    """Explicit per-worker acknowledgement returned by the barrier API."""

    worker_id: str
    update_id: str
    weight_version: int
    status: str
    cache_epoch: Optional[int] = None
    barrier_epoch: Optional[int] = None
    detail: Optional[str] = None

    @property
    def acknowledged(self) -> bool:
        return self.status == "acknowledged"

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "update_id": self.update_id,
            "weight_version": self.weight_version,
            "status": self.status,
            "cache_epoch": self.cache_epoch,
            "barrier_epoch": self.barrier_epoch,
            "detail": self.detail,
            "acknowledged": self.acknowledged,
        }


@dataclass
class _CacheEntry:
    scope: str
    key: str
    value: Any
    weight_version: int
    cache_epoch: int
    created_at: float


class VersionedCacheRegistry:
    """In-memory version/epoch-isolated cache for KV, prefix and derived state."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str], _CacheEntry] = {}
        self._cache_epoch = 0
        self._history: list[dict[str, Any]] = []

    @property
    def cache_epoch(self) -> int:
        with self._lock:
            return self._cache_epoch

    @property
    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._history]

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def keys(self) -> list[tuple[str, str]]:
        with self._lock:
            return sorted(self._entries)

    def advance_epoch(
        self,
        reason: str,
        *,
        target_version: Optional[int] = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._cache_epoch += 1
            cleared_keys = [f"{scope}:{key}" for scope, key in sorted(self._entries)]
            self._entries.clear()
            info = {
                "cache_epoch": self._cache_epoch,
                "reason": str(reason),
                "target_version": target_version,
                "cleared_entries": len(cleared_keys),
                "cleared_keys": cleared_keys,
            }
            self._history.append(info)
            return info

    def store(
        self,
        scope: str,
        key: str,
        value: Any,
        *,
        weight_version: Optional[int],
        cache_epoch: int,
    ) -> _CacheEntry:
        with self._lock:
            if not _is_strict_int(cache_epoch):
                raise StaleCacheError(
                    f"cannot store {scope}:{key} with non-integer cache epoch {cache_epoch!r}"
                )
            if cache_epoch != self._cache_epoch:
                raise StaleCacheError(
                    f"cannot store {scope}:{key} in stale cache epoch {cache_epoch}; "
                    f"active cache epoch is {self._cache_epoch}"
                )
            if weight_version is None:
                raise StaleWeightVersionError(
                    f"cannot store {scope}:{key} without an active weight version"
                )
            if not _is_strict_int(weight_version):
                raise StaleWeightVersionError(
                    f"cannot store {scope}:{key} with non-integer weight version "
                    f"{weight_version!r}"
                )
            entry = _CacheEntry(
                scope=str(scope),
                key=str(key),
                value=value,
                weight_version=weight_version,
                cache_epoch=cache_epoch,
                created_at=time.perf_counter(),
            )
            self._entries[(str(scope), str(key))] = entry
            return entry

    def lookup(
        self,
        scope: str,
        key: str,
        *,
        weight_version: Optional[int],
        cache_epoch: int,
    ) -> Any:
        with self._lock:
            if not _is_strict_int(cache_epoch):
                raise StaleCacheError(
                    f"cache lookup {scope}:{key} has non-integer cache epoch {cache_epoch!r}"
                )
            if cache_epoch != self._cache_epoch:
                raise StaleCacheError(
                    f"cache lookup {scope}:{key} used stale cache epoch {cache_epoch}; "
                    f"active cache epoch is {self._cache_epoch}"
                )
            entry = self._entries.get((str(scope), str(key)))
            if entry is None:
                raise StaleCacheError(
                    f"cache entry {scope}:{key} is not present for weight version {weight_version}"
                )
            if weight_version is not None and not _is_strict_int(weight_version):
                raise StaleCacheError(
                    f"cache lookup {scope}:{key} has non-integer weight version "
                    f"{weight_version!r}"
                )
            if weight_version is None or entry.weight_version != weight_version:
                raise StaleCacheError(
                    f"cache entry {scope}:{key} belongs to weight version "
                    f"{entry.weight_version}, request expects {weight_version}"
                )
            if entry.cache_epoch != cache_epoch:
                raise StaleCacheError(
                    f"cache entry {scope}:{key} belongs to cache epoch "
                    f"{entry.cache_epoch}, active epoch is {cache_epoch}"
                )
            return entry.value

    def invalidate(self, reason: str, *, target_version: Optional[int] = None) -> dict[str, Any]:
        return self.advance_epoch(reason, target_version=target_version)

    def clear_scope(self, scope: str, *, reason: str = "scope_clear") -> int:
        with self._lock:
            removed = [key for key in self._entries if key[0] == str(scope)]
            for key in removed:
                del self._entries[key]
            self._history.append(
                {
                    "cache_epoch": self._cache_epoch,
                    "reason": str(reason),
                    "target_version": None,
                    "cleared_entries": len(removed),
                    "cleared_keys": [f"{scope_name}:{key}" for scope_name, key in sorted(removed)],
                }
            )
            return len(removed)


def _resolve_engine_hook(
    engine: Any,
    explicit: Optional[Callable[..., Any]],
    names: Sequence[str],
) -> tuple[Optional[Callable[..., Any]], Optional[str]]:
    if explicit is not None:
        if not callable(explicit):
            raise WeightBridgeUnavailableError("explicit cache fence hook must be callable")
        return explicit, "explicit"
    if engine is None:
        return None, None
    holders: list[tuple[str, Any]] = [("engine", engine)]
    llm_engine = getattr(engine, "llm_engine", None)
    if llm_engine is not None:
        holders.append(("llm_engine", llm_engine))
    for holder_name, holder in holders:
        for name in names:
            candidate = getattr(holder, name, None)
            if callable(candidate):
                return candidate, f"{holder_name}.{name}"
    return None, None


class VLLMWeightUpdateCacheFence:
    """Fence vLLM prefix/KV/weight-derived caches across a weight update.

    The fence separates pre-install invalidation from post-install rebuild:

    1. :meth:`fence_weight_update` runs during ``begin_weight_update`` (after
       in-flight requests drain and before new weights are installed).  It
       validates that all required hooks—including ``refresh_weight_cache``—are
       present upfront (failing closed before touching weights) and invokes
       ``reset_prefix_cache`` followed by ``reset_kv_cache`` so stale prefix/KV
       entries cannot survive across parameter versions.
    2. :meth:`refresh_weight_caches` runs after new weights are installed in
       ``stage_weight_update`` and before requests are unfenced.  It invokes
       ``refresh_weight_cache`` (or ``invalidate_weight_caches`` /
       ``reset_weight_cache``) so any engine that recomputes derived weight
       caches (packed/quantized/NZ buffers, scales, etc.) rebuilds them from
       the newly installed weights rather than the previous version.
    """

    def __init__(
        self,
        engine: Any = None,
        *,
        reset_prefix_cache: Optional[Callable[..., Any]] = None,
        reset_kv_cache: Optional[Callable[..., Any]] = None,
        refresh_weight_cache: Optional[Callable[..., Any]] = None,
        require_runtime_hooks: bool = True,
    ) -> None:
        self.engine = engine
        self._explicit = {
            "reset_prefix_cache": reset_prefix_cache,
            "reset_kv_cache": reset_kv_cache,
            "refresh_weight_cache": refresh_weight_cache,
        }
        self.require_runtime_hooks = bool(require_runtime_hooks)
        self.history: list[dict[str, Any]] = []

    def _resolve_hooks(
        self,
    ) -> tuple[dict[str, tuple[Optional[Callable[..., Any]], Optional[str]]], list[str]]:
        resolved: dict[str, tuple[Optional[Callable[..., Any]], Optional[str]]] = {
            "reset_prefix_cache": _resolve_engine_hook(
                self.engine,
                self._explicit["reset_prefix_cache"],
                ("reset_prefix_cache",),
            ),
            "reset_kv_cache": _resolve_engine_hook(
                self.engine,
                self._explicit["reset_kv_cache"],
                ("reset_kv_cache", "clear_kv_cache"),
            ),
            "refresh_weight_cache": _resolve_engine_hook(
                self.engine,
                self._explicit["refresh_weight_cache"],
                ("refresh_weight_cache", "invalidate_weight_caches", "reset_weight_cache"),
            ),
        }
        missing = [name for name, (hook, _source) in resolved.items() if hook is None]
        if self.require_runtime_hooks and missing:
            raise WeightBridgeUnavailableError(
                "vLLM weight update cache fence lacks runtime hooks: "
                + ", ".join(missing)
                + ". Provide explicit callables or engine methods before updating weights."
            )
        return resolved, missing

    def _invoke_hooks(
        self,
        hook_names: Sequence[str],
        *,
        version: int,
        epoch: int,
        phase: str,
    ) -> dict[str, Any]:
        resolved, missing = self._resolve_hooks()
        calls: list[dict[str, Any]] = []
        try:
            for name in hook_names:
                hook, source = resolved[name]
                if hook is not None:
                    outcome = hook()
                    if outcome is False:
                        raise WeightUpdateBarrierError(
                            f"vLLM cache fence hook {name!r} returned False for weight "
                            f"version {version}; refusing to activate the new version"
                        )
                    calls.append(
                        {"hook": name, "source": source, "returned_false": False}
                    )
        except WeightBridgeError:
            raise
        except Exception as exc:
            raise WeightUpdateBarrierError(
                f"vLLM cache fence failed for weight version {version}: {exc}"
            ) from exc
        record = {
            "phase": phase,
            "target_version": version,
            "cache_epoch": epoch,
            "calls": calls,
            "missing_hooks": missing,
            "fenced_at": time.perf_counter(),
        }
        self.history.append(record)
        return record

    def fence_weight_update(self, target_version: int, *, cache_epoch: int) -> dict[str, Any]:
        """Validate all hooks upfront and reset prefix + KV caches pre-install."""

        version = _expect_version_int(target_version, "target_version")
        epoch = _expect_version_int(cache_epoch, "cache_epoch")
        return self._invoke_hooks(
            ("reset_prefix_cache", "reset_kv_cache"),
            version=version,
            epoch=epoch,
            phase="pre_install",
        )

    def refresh_weight_caches(self, target_version: int, *, cache_epoch: int) -> dict[str, Any]:
        """Refresh weight-derived runtime caches after new weights are installed."""

        version = _expect_version_int(target_version, "target_version")
        epoch = _expect_version_int(cache_epoch, "cache_epoch")
        return self._invoke_hooks(
            ("refresh_weight_cache",),
            version=version,
            epoch=epoch,
            phase="post_install",
        )


@dataclass
class _WorkerUpdateFailure:
    worker_id: str
    error: str


@dataclass
class _CoordinatorFailure:
    target_version: int
    reason: str
    aborts: dict[str, dict[str, Any]] = field(default_factory=dict)
    hard_fenced: bool = False


class BarrierRolloutWorker(Protocol):
    """Rollout worker protocol used by the versioned update coordinator."""

    worker_id: str

    @property
    def active_weight_version(self) -> Optional[int]: ...

    def begin_weight_update(
        self,
        target_version: int,
        *,
        timeout: float = 30.0,
    ) -> WeightUpdateBarrierToken: ...

    def stage_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck: ...

    def activate_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck: ...

    def finalize_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck: ...

    def commit_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck: ...

    def unfence_weight_update(self, manifest: WeightUpdateManifest) -> WeightUpdateAck: ...

    def abort_weight_update(self, reason: str) -> None: ...

    def rollback_committed_weight_update(
        self,
        manifest: WeightUpdateManifest,
        reason: str,
    ) -> bool: ...

    def quarantine_weight_update(self, reason: str) -> None: ...

    def force_fence_weight_update(self, reason: str) -> None: ...


def _descriptor_signature(descriptor: TensorDescriptor) -> tuple[Any, ...]:
    return (
        tuple(descriptor.shape),
        descriptor.dtype,
        descriptor.sha256,
    )


def _changed_descriptors(
    previous: Mapping[str, TensorDescriptor],
    current: Mapping[str, TensorDescriptor],
) -> list[str]:
    previous_names = set(previous)
    current_names = set(current)
    if previous_names != current_names:
        missing = sorted(previous_names - current_names)
        extra = sorted(current_names - previous_names)
        raise WeightManifestValidationError(
            "full-state weight update must keep the same tensor set: "
            f"missing={missing}, extra={extra}"
        )
    changed: list[str] = []
    for name in sorted(current_names):
        old = previous[name]
        new = current[name]
        if tuple(old.shape) != tuple(new.shape) or old.dtype != new.dtype:
            raise WeightManifestValidationError(
                f"full-state weight update changed shape/dtype for tensor {name}: "
                f"{old.shape}/{old.dtype} -> {new.shape}/{new.dtype}"
            )
        if old.sha256 != new.sha256:
            changed.append(name)
    return changed


def _manifest_changed_tensors(
    previous: WeightUpdateManifest,
    current: WeightUpdateManifest,
) -> list[str]:
    return _changed_descriptors(previous.tensors, current.tensors)


def _ack_field(ack: Any, name: str, default: Any = None) -> Any:
    if isinstance(ack, Mapping):
        return ack.get(name, default)
    return getattr(ack, name, default)


def _normalize_ack(
    ack: Any,
    *,
    worker_id: str,
    manifest: WeightUpdateManifest,
    expected_cache_epoch: Optional[int] = None,
    expected_barrier_epoch: Optional[int] = None,
) -> dict[str, Any]:
    if ack is None:
        raise WeightUpdateAckError(
            f"missing acknowledgement from rollout worker {worker_id!r} for update "
            f"{manifest.update_id} version {manifest.weight_version}"
        )
    status = _ack_field(ack, "status")
    update_id = _ack_field(ack, "update_id")
    weight_version = _ack_field(ack, "weight_version")
    reported_worker = _ack_field(ack, "worker_id", worker_id)
    detail = _ack_field(ack, "detail")
    if reported_worker not in (None, worker_id):
        raise WeightUpdateAckError(
            f"rollout worker ack identity mismatch: expected {worker_id!r}, got {reported_worker!r}"
        )
    if status == "rejected":
        raise WeightUpdateAckError(
            f"rollout worker {worker_id!r} rejected update {update_id}: {detail or 'no reason'}"
        )
    if status != "acknowledged":
        raise WeightUpdateAckError(
            f"rollout worker {worker_id!r} returned missing/invalid acknowledgement "
            f"status {status!r} for update {update_id}"
        )
    if update_id != manifest.update_id:
        raise WeightUpdateAckError(
            f"one-sided acknowledgement from rollout worker {worker_id!r}: "
            f"expected update_id {manifest.update_id}, got {update_id}"
        )
    if not _is_strict_int(weight_version):
        raise WeightUpdateAckError(
            f"rollout worker {worker_id!r} returned invalid acknowledgement weight_version "
            f"{weight_version!r} for update {manifest.update_id}: expected an integer"
        )
    if weight_version != manifest.weight_version:
        raise WeightUpdateAckError(
            f"mismatched acknowledgement from rollout worker {worker_id!r}: "
            f"expected weight_version {manifest.weight_version}, got {weight_version}"
        )
    cache_epoch = _ack_field(ack, "cache_epoch")
    if not _is_strict_int(cache_epoch) or cache_epoch < 1:
        raise WeightUpdateAckError(
            f"rollout worker {worker_id!r} returned invalid acknowledgement cache_epoch "
            f"{cache_epoch!r} for update {manifest.update_id}: expected an integer >= 1"
        )
    if expected_cache_epoch is not None and cache_epoch != expected_cache_epoch:
        raise WeightUpdateAckError(
            f"mismatched acknowledgement cache_epoch from rollout worker {worker_id!r}: "
            f"expected {expected_cache_epoch}, got {cache_epoch}"
        )
    barrier_epoch = _ack_field(ack, "barrier_epoch")
    if not _is_strict_int(barrier_epoch) or barrier_epoch < 1:
        raise WeightUpdateAckError(
            f"rollout worker {worker_id!r} returned invalid acknowledgement barrier_epoch "
            f"{barrier_epoch!r} for update {manifest.update_id}: expected an integer >= 1"
        )
    if expected_barrier_epoch is not None and barrier_epoch != expected_barrier_epoch:
        raise WeightUpdateAckError(
            f"mismatched acknowledgement barrier_epoch from rollout worker {worker_id!r}: "
            f"expected {expected_barrier_epoch}, got {barrier_epoch}"
        )
    return {
        "worker_id": worker_id,
        "update_id": update_id,
        "weight_version": weight_version,
        "status": status,
        "cache_epoch": cache_epoch,
        "barrier_epoch": barrier_epoch,
        "detail": detail,
        "acknowledged": True,
    }


def _normalize_barrier_token(
    token: Any,
    *,
    worker_id: str,
    target_version: int,
    previous_cache_epoch: Optional[int] = None,
    previous_barrier_epoch: Optional[int] = None,
) -> dict[str, Any]:
    if token is None:
        raise WeightUpdateBarrierError(
            f"rollout worker {worker_id!r} returned no barrier token for weight "
            f"version {target_version}"
        )
    if isinstance(token, Mapping):
        result = dict(token)
        reported_worker = result.get("worker_id")
        reported_version = result.get("target_version")
    else:
        reported_worker = getattr(token, "worker_id", None)
        reported_version = getattr(token, "target_version", None)
        result = {"worker_id": reported_worker, "target_version": reported_version}
        for key in (
            "barrier_id",
            "previous_version",
            "barrier_epoch",
            "cache_epoch",
            "drained_requests",
        ):
            value = getattr(token, key, None)
            if value is not None:
                result[key] = value
    if reported_worker != worker_id:
        raise WeightUpdateBarrierError(
            f"rollout worker barrier token identity mismatch: expected {worker_id!r}, "
            f"got {reported_worker!r}"
        )
    if not _is_strict_int(reported_version):
        raise WeightUpdateBarrierError(
            f"rollout worker {worker_id!r} returned invalid barrier token target_version "
            f"{reported_version!r}: expected integer {target_version}"
        )
    if reported_version != target_version:
        raise WeightUpdateBarrierError(
            f"mismatched barrier token from rollout worker {worker_id!r}: "
            f"expected target_version {target_version}, got {reported_version}"
        )
    cache_epoch = result.get("cache_epoch")
    if not _is_strict_int(cache_epoch) or cache_epoch < 1:
        raise WeightUpdateBarrierError(
            f"rollout worker {worker_id!r} returned invalid barrier token cache_epoch "
            f"{cache_epoch!r}: expected an integer >= 1"
        )
    if previous_cache_epoch is not None and cache_epoch <= previous_cache_epoch:
        raise WeightUpdateBarrierError(
            f"rollout worker {worker_id!r} did not advance cache_epoch during barrier "
            f"(got {cache_epoch}, previous {previous_cache_epoch})"
        )
    barrier_epoch = result.get("barrier_epoch")
    if not _is_strict_int(barrier_epoch) or barrier_epoch < 1:
        raise WeightUpdateBarrierError(
            f"rollout worker {worker_id!r} returned invalid barrier token barrier_epoch "
            f"{barrier_epoch!r}: expected an integer >= 1"
        )
    if previous_barrier_epoch is not None and barrier_epoch <= previous_barrier_epoch:
        raise WeightUpdateBarrierError(
            f"rollout worker {worker_id!r} did not advance barrier_epoch during barrier "
            f"(got {barrier_epoch}, previous {previous_barrier_epoch})"
        )
    return result


class WeightUpdateCoordinator:
    """Two-phase training-publish / rollout-ack barrier with fail-closed state."""

    def __init__(
        self,
        publisher: WeightPublisher,
        rollout_workers: Mapping[str, Any],
        *,
        require_parameter_change: bool = True,
    ) -> None:
        if not hasattr(publisher, "publish") or not hasattr(publisher, "release"):
            raise TypeError("publisher must implement the WeightPublisher protocol")
        if not isinstance(rollout_workers, Mapping) or not rollout_workers:
            raise ValueError("rollout_workers must be a non-empty mapping")
        workers: dict[str, Any] = {}
        for raw_id, worker in rollout_workers.items():
            worker_id = str(raw_id).strip()
            if not worker_id:
                raise ValueError("rollout worker ids must be non-empty")
            if worker_id in workers:
                raise ValueError(f"duplicate rollout worker id {worker_id!r}")
            for method in (
                "begin_weight_update",
                "stage_weight_update",
                "activate_weight_update",
                "finalize_weight_update",
                "commit_weight_update",
                "unfence_weight_update",
                "abort_weight_update",
            ):
                if not callable(getattr(worker, method, None)):
                    raise TypeError(f"rollout worker {worker_id!r} lacks barrier method {method}()")
            workers[worker_id] = worker
        self.publisher = publisher
        self._workers = workers
        self.require_parameter_change = bool(require_parameter_change)
        self.active_weight_version: Optional[int] = None
        self.active_manifest: Optional[WeightUpdateManifest] = None
        self.update_epoch = 0
        self._worker_cache_epochs: dict[str, int] = {}
        self._worker_barrier_epochs: dict[str, int] = {}
        self._pending_manifest: Optional[WeightUpdateManifest] = None
        self._pending_changed_tensors: list[str] = []
        self._pending_require_parameter_change: Optional[bool] = None
        self._blocked_reason: Optional[str] = None
        self._hard_blocked_reason: Optional[str] = None
        self._force_fenced_workers: dict[str, str] = {}
        self._last_failure: Optional[_CoordinatorFailure] = None
        self.last_update_record: Optional[dict[str, Any]] = None

    @property
    def worker_ids(self) -> tuple[str, ...]:
        return tuple(self._workers)

    @property
    def blocked_reason(self) -> Optional[str]:
        return self._blocked_reason

    @property
    def is_blocked(self) -> bool:
        return self._blocked_reason is not None

    def _validate_training_result(
        self,
        training_result: Any,
        version: int,
        *,
        active_weight_version: Optional[int] = None,
    ) -> None:
        consumed = getattr(training_result, "consumed_weight_version", None)
        published = getattr(training_result, "published_weight_version", None)
        if isinstance(consumed, bool) or not isinstance(consumed, int):
            raise WeightManifestValidationError(
                "training_result.consumed_weight_version must be an integer"
            )
        if published is None or isinstance(published, bool) or not isinstance(published, int):
            raise WeightManifestValidationError(
                "training_result.published_weight_version must be an integer"
            )
        if published != version:
            raise WeightUpdateRejectedError(
                f"published weight version {version} does not match "
                f"training_result.published_weight_version {published}"
            )
        if consumed >= published:
            raise WeightUpdateRejectedError(
                "training_result must consume a version < published version, got "
                f"consumed={consumed}, published={published}"
            )
        if active_weight_version is not None and consumed != active_weight_version:
            raise WeightUpdateRejectedError(
                "training_result.consumed_weight_version must match the active committed "
                f"weight version {active_weight_version} to reject stale lineage; "
                f"got consumed={consumed}, active={active_weight_version}, "
                f"published={published}"
            )

    def publish(
        self,
        model: torch.nn.Module,
        *,
        weight_version: int,
        metadata: Optional[Mapping[str, Any]] = None,
        training_result: Any = None,
        require_parameter_change: Optional[bool] = None,
    ) -> WeightUpdateManifest:
        if self.is_blocked:
            raise WeightUpdateBarrierError(
                "weight update coordinator is blocked after a failed update: "
                f"{self._blocked_reason}"
            )
        version = _expect_version_int(weight_version, "weight_version")
        if self._pending_manifest is not None:
            raise WeightUpdateBarrierError(
                "a published weight update is already pending distribution: "
                f"{self._pending_manifest.update_id} "
                f"version {self._pending_manifest.weight_version}"
            )
        if self.active_weight_version is not None and version <= self.active_weight_version:
            raise WeightUpdateRejectedError(
                "weight_version must increase monotonically above the active version "
                f"(got {version}, active {self.active_weight_version})"
            )
        if training_result is not None:
            self._validate_training_result(
                training_result,
                version,
                active_weight_version=self.active_weight_version,
            )
        manifest_metadata = dict(metadata or {})
        validate_full_state_update(manifest_metadata)
        check_change = (
            self.require_parameter_change
            if require_parameter_change is None
            else bool(require_parameter_change)
        )
        missing_sentinel = object()
        prev_publisher_version = getattr(
            self.publisher, "_latest_published_weight_version", missing_sentinel
        )
        manifest = self.publisher.publish(
            model,
            weight_version=version,
            metadata=manifest_metadata,
        )
        try:
            _validate_manifest_full_state(manifest)
            if self.active_manifest is not None:
                changed = _manifest_changed_tensors(self.active_manifest, manifest)
                if check_change and not changed:
                    raise WeightUnchangedError(
                        f"weight version {version} has identical full-state parameter checksums "
                        f"to active version {self.active_weight_version}; refusing a stale update"
                    )
            else:
                changed = sorted(manifest.tensors)
        except Exception:
            try:
                self.publisher.release(manifest.update_id)
            except Exception:
                logger.exception(
                    "Failed to release invalid published update %s", manifest.update_id
                )
            if (
                prev_publisher_version is not missing_sentinel
                and getattr(
                    self.publisher, "_latest_published_weight_version", missing_sentinel
                )
                == version
            ):
                try:
                    self.publisher._latest_published_weight_version = (  # noqa: SLF001
                        prev_publisher_version
                    )
                except Exception:
                    pass
            raise
        self._pending_manifest = manifest
        self._pending_changed_tensors = changed
        self._pending_require_parameter_change = check_change
        return manifest

    def apply_update(
        self,
        manifest: Optional[WeightUpdateManifest] = None,
        *,
        timeout: float = 30.0,
        require_parameter_change: Optional[bool] = None,
    ) -> dict[str, Any]:
        if self.is_blocked:
            raise WeightUpdateBarrierError(
                "weight update coordinator is blocked after a failed update: "
                f"{self._blocked_reason}"
            )
        pending = manifest if manifest is not None else self._pending_manifest
        if pending is None:
            raise WeightUpdateBarrierError("no published weight update is pending distribution")
        if (
            self._pending_manifest is not None
            and pending.update_id != self._pending_manifest.update_id
        ):
            raise WeightUpdateBarrierError(
                "manifest does not match the pending published update "
                f"{self._pending_manifest.update_id}"
            )
        is_pending = (
            self._pending_manifest is not None
            and pending.update_id == self._pending_manifest.update_id
        )
        if require_parameter_change is not None:
            check_change = bool(require_parameter_change)
        elif is_pending and self._pending_require_parameter_change is not None:
            check_change = self._pending_require_parameter_change
        else:
            check_change = self.require_parameter_change
        try:
            _validate_manifest_full_state(pending)
            _expect_version_int(pending.weight_version, "manifest.weight_version")
            if self.active_weight_version is not None and (
                pending.weight_version <= self.active_weight_version
            ):
                raise WeightUpdateRejectedError(
                    "weight update version must increase above the active version "
                    f"(got {pending.weight_version}, active {self.active_weight_version})"
                )
            changed_tensors = list(self._pending_changed_tensors)
            if self.active_manifest is not None:
                changed_tensors = _manifest_changed_tensors(self.active_manifest, pending)
                if check_change and not changed_tensors:
                    raise WeightUnchangedError(
                        f"weight update version {pending.weight_version} has identical checksums "
                        f"to active version {self.active_weight_version}"
                    )
            elif not changed_tensors:
                changed_tensors = sorted(pending.tensors)
        except Exception:
            if is_pending:
                self.release_pending_update()
            raise

        worker_ids = sorted(self._workers)
        tokens: dict[str, dict[str, Any]] = {}
        acks: dict[str, dict[str, Any]] = {}
        activated: list[str] = []
        finalized: list[str] = []
        committed: list[str] = []
        unfenced: list[str] = []
        previous_manifest = self.active_manifest
        try:
            for worker_id in worker_ids:
                worker = self._workers[worker_id]
                pre_cache_epoch = getattr(worker, "cache_epoch", None)
                prev_cache_epoch = self._worker_cache_epochs.get(worker_id)
                if _is_strict_int(pre_cache_epoch):
                    prev_cache_epoch = (
                        pre_cache_epoch
                        if prev_cache_epoch is None
                        else max(prev_cache_epoch, pre_cache_epoch)
                    )
                prev_barrier_epoch = self._worker_barrier_epochs.get(worker_id)
                token = worker.begin_weight_update(pending.weight_version, timeout=timeout)
                tokens[worker_id] = _normalize_barrier_token(
                    token,
                    worker_id=worker_id,
                    target_version=pending.weight_version,
                    previous_cache_epoch=prev_cache_epoch,
                    previous_barrier_epoch=prev_barrier_epoch,
                )
            for worker_id in worker_ids:
                worker = self._workers[worker_id]
                ack = worker.stage_weight_update(pending)
                acks[worker_id] = _normalize_ack(
                    ack,
                    worker_id=worker_id,
                    manifest=pending,
                    expected_cache_epoch=tokens[worker_id]["cache_epoch"],
                    expected_barrier_epoch=tokens[worker_id]["barrier_epoch"],
                )
            missing_ack = sorted(set(worker_ids) - set(acks))
            if missing_ack:
                raise WeightUpdateAckError(
                    "one-sided/missing acknowledgements from workers: " + ", ".join(missing_ack)
                )
            for worker_id in worker_ids:
                worker = self._workers[worker_id]
                ack = worker.activate_weight_update(pending)
                _normalize_ack(
                    ack,
                    worker_id=worker_id,
                    manifest=pending,
                    expected_cache_epoch=tokens[worker_id]["cache_epoch"],
                    expected_barrier_epoch=tokens[worker_id]["barrier_epoch"],
                )
                activated.append(worker_id)
            for worker_id in worker_ids:
                worker = self._workers[worker_id]
                result = worker.finalize_weight_update(pending)
                _normalize_ack(
                    result,
                    worker_id=worker_id,
                    manifest=pending,
                    expected_cache_epoch=tokens[worker_id]["cache_epoch"],
                    expected_barrier_epoch=tokens[worker_id]["barrier_epoch"],
                )
                finalized.append(worker_id)
            # Commit while keeping every worker strictly fenced so no worker can
            # serve the new version if a peer fails during commit.
            for worker_id in worker_ids:
                worker = self._workers[worker_id]
                result = worker.commit_weight_update(pending)
                _normalize_ack(
                    result,
                    worker_id=worker_id,
                    manifest=pending,
                    expected_cache_epoch=tokens[worker_id]["cache_epoch"],
                    expected_barrier_epoch=tokens[worker_id]["barrier_epoch"],
                )
                if getattr(worker, "update_state", None) == "idle":
                    raise WeightUpdateBarrierError(
                        f"rollout worker {worker_id!r} prematurely unfenced during "
                        f"commit_weight_update for version {pending.weight_version}"
                    )
                committed.append(worker_id)
            # Only after EVERY worker has acknowledged commit may we open the
            # request fence across workers.
            for worker_id in worker_ids:
                worker = self._workers[worker_id]
                result = worker.unfence_weight_update(pending)
                _normalize_ack(
                    result,
                    worker_id=worker_id,
                    manifest=pending,
                    expected_cache_epoch=tokens[worker_id]["cache_epoch"],
                    expected_barrier_epoch=tokens[worker_id]["barrier_epoch"],
                )
                unfenced.append(worker_id)
        except Exception as exc:
            reason = f"weight update to version {pending.weight_version} failed: {exc}"
            self._blocked_reason = reason
            aborts: dict[str, dict[str, Any]] = {}
            committed_set = set(committed) | set(unfenced)
            hard_fence_required = False
            for worker_id in worker_ids:
                worker = self._workers[worker_id]
                try:
                    rollback_error: Optional[str] = None
                    rollback_result_error: Optional[str] = None
                    rollback_handled = False
                    rollback = getattr(worker, "rollback_committed_weight_update", None)
                    if callable(rollback):
                        try:
                            rollback_handled, rollback_result_error = _parse_rollback_result(
                                rollback(pending, reason)
                            )
                        except Exception as rollback_exc:
                            rollback_error = str(rollback_exc)
                    else:
                        rollback_result_error = (
                            "worker lacks rollback_committed_weight_update()"
                        )
                    if rollback_handled:
                        quarantine_reason = getattr(worker, "quarantine_reason", None)
                        aborts[worker_id] = {
                            "rolled_back": not quarantine_reason,
                            "quarantined": bool(quarantine_reason),
                            "rollback_handled": True,
                        }
                        if quarantine_reason:
                            aborts[worker_id]["quarantine_reason"] = str(quarantine_reason)
                        continue
                    abort_error: Optional[str] = None
                    try:
                        worker.abort_weight_update(reason)
                        aborts[worker_id] = {"aborted": True}
                    except Exception as abort_exc:
                        abort_error = str(abort_exc)
                        aborts[worker_id] = {"aborted": False, "error": abort_error}
                    aborts[worker_id]["rolled_back"] = False
                    if rollback_error is not None:
                        aborts[worker_id]["rollback_error"] = rollback_error
                    if rollback_result_error is not None:
                        aborts[worker_id]["rollback_result_error"] = rollback_result_error
                    worker_state = getattr(worker, "update_state", None)
                    worker_version = getattr(worker, "active_weight_version", None)
                    serving_target = worker_id in committed_set or (
                        worker_state == "idle" and worker_version == pending.weight_version
                    )
                    quarantine_required = (
                        serving_target or rollback_error is not None or abort_error is not None
                    )
                    if quarantine_required:
                        quarantine = getattr(worker, "quarantine_weight_update", None)
                        if callable(quarantine):
                            try:
                                quarantine(reason)
                                aborts[worker_id]["quarantined"] = True
                            except Exception as quarantine_exc:
                                aborts[worker_id]["quarantine_error"] = str(quarantine_exc)
                                hard_fence_required = True
                        else:
                            aborts[worker_id]["fail_closed"] = True
                            aborts[worker_id]["quarantine_error"] = (
                                "worker lacks quarantine_weight_update()"
                            )
                            hard_fence_required = True
                except Exception as recovery_exc:  # pragma: no cover - defensive path
                    aborts.setdefault(worker_id, {})["recovery_error"] = str(recovery_exc)
                    hard_fence_required = True
            if hard_fence_required:
                hard_reason = (
                    "rollback/quarantine failed for weight update to version "
                    f"{pending.weight_version}; force-fencing all affected workers: {reason}"
                )
                self._hard_blocked_reason = hard_reason
                self._blocked_reason = hard_reason
                for worker_id in worker_ids:
                    worker = self._workers[worker_id]
                    entry = aborts.setdefault(worker_id, {})
                    fencer = getattr(worker, "force_fence_weight_update", None)
                    fence_error: Optional[str] = None
                    if callable(fencer):
                        try:
                            fencer(hard_reason)
                            entry["force_fenced"] = True
                        except Exception as fence_exc:
                            fence_error = str(fence_exc)
                    else:
                        fence_error = "worker lacks force_fence_weight_update()"
                    if fence_error is not None:
                        entry["force_fence_error"] = fence_error
                        self._force_fenced_workers[worker_id] = (
                            f"{hard_reason}; local force fence failed: {fence_error}"
                        )
                    else:
                        self._force_fenced_workers[worker_id] = hard_reason
            self._last_failure = _CoordinatorFailure(
                target_version=pending.weight_version,
                reason=reason,
                aborts=aborts,
                hard_fenced=hard_fence_required,
            )
            try:
                self.publisher.release(pending.update_id)
            except Exception:
                logger.exception(
                    "Failed to release failed publisher weight update %s",
                    pending.update_id,
                )
            self._pending_manifest = None
            self._pending_changed_tensors = []
            self._pending_require_parameter_change = None
            if isinstance(exc, WeightBridgeError):
                raise
            raise WeightUpdateBarrierError(f"{reason}; generation is blocked") from exc

        previous_version = self.active_weight_version
        if previous_manifest is not None and previous_manifest.update_id != pending.update_id:
            try:
                self.publisher.release(previous_manifest.update_id)
            except Exception:
                logger.exception(
                    "Failed to release superseded publisher weight update %s",
                    previous_manifest.update_id,
                )
        self.active_weight_version = pending.weight_version
        self.active_manifest = pending
        for worker_id in worker_ids:
            self._worker_cache_epochs[worker_id] = tokens[worker_id]["cache_epoch"]
            self._worker_barrier_epochs[worker_id] = tokens[worker_id]["barrier_epoch"]
        self._pending_manifest = None
        self._pending_changed_tensors = []
        self._pending_require_parameter_change = None
        self.update_epoch += 1
        record = {
            "status": "ok",
            "update_id": pending.update_id,
            "weight_version": pending.weight_version,
            "previous_version": previous_version,
            "update_epoch": self.update_epoch,
            "tensor_count": pending.tensor_count,
            "total_nbytes": pending.total_nbytes,
            "changed_tensors": list(changed_tensors),
            "acknowledgements": acks,
            "barriers": tokens,
            "activated_worker_ids": activated,
            "finalized_worker_ids": finalized,
            "committed_worker_ids": committed,
            "unfenced_worker_ids": unfenced,
            "finished_at": time.perf_counter(),
        }
        self.last_update_record = record
        logger.info(
            "Activated weight version %s across %s rollout workers (update=%s)",
            pending.weight_version,
            len(worker_ids),
            pending.update_id,
        )
        return record

    def publish_and_apply(
        self,
        model: torch.nn.Module,
        *,
        weight_version: int,
        metadata: Optional[Mapping[str, Any]] = None,
        training_result: Any = None,
        timeout: float = 30.0,
        require_parameter_change: Optional[bool] = None,
    ) -> tuple[WeightUpdateManifest, dict[str, Any]]:
        manifest = self.publish(
            model,
            weight_version=weight_version,
            metadata=metadata,
            training_result=training_result,
            require_parameter_change=require_parameter_change,
        )
        try:
            record = self.apply_update(
                manifest,
                timeout=timeout,
                require_parameter_change=require_parameter_change,
            )
        except Exception:
            if (
                self._pending_manifest is not None
                and self._pending_manifest.update_id == manifest.update_id
            ):
                self.release_pending_update()
            raise
        return manifest, record

    def release_pending_update(self) -> None:
        pending = self._pending_manifest
        if pending is None:
            return
        try:
            self.publisher.release(pending.update_id)
        finally:
            self._pending_manifest = None
            self._pending_changed_tensors = []
            self._pending_require_parameter_change = None

    def assert_generation_allowed(
        self,
        expected_weight_version: Optional[int] = None,
    ) -> int:
        if self.is_blocked:
            raise WeightUpdateBarrierError(
                f"generation is blocked after a failed weight update: {self._blocked_reason}"
            )
        active = self.active_weight_version
        if expected_weight_version is not None:
            if not _is_strict_int(expected_weight_version):
                raise WeightUpdateBarrierError(
                    "expected_weight_version must be an integer, got "
                    f"{expected_weight_version!r}"
                )
            if expected_weight_version != active:
                raise StaleWeightVersionError(
                    f"stale rollout request for weight version {expected_weight_version}; "
                    f"active version is {active}"
                )
        if active is None:
            raise WeightUpdateBarrierError(
                "no weight version is active yet; apply an initial weight update first"
            )
        return active

    @contextmanager
    def rollout_request(
        self,
        worker_id: str,
        *,
        expected_weight_version: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> Iterator[RolloutRequestLease]:
        try:
            worker = self._workers[str(worker_id)]
        except KeyError as exc:
            raise KeyError(f"unknown rollout worker {worker_id!r}") from exc
        expected = (
            expected_weight_version
            if expected_weight_version is not None
            else self.active_weight_version
        )
        self.assert_generation_allowed(expected)
        request_scope = getattr(worker, "request_scope", None)
        if callable(request_scope):
            with request_scope(
                expected_weight_version=expected,
                request_id=request_id,
            ) as lease:
                yield lease
            return
        begin = getattr(worker, "begin_request", None)
        end = getattr(worker, "end_request", None)
        if not callable(begin) or not callable(end):
            raise TypeError(f"rollout worker {worker_id!r} does not expose request fencing methods")
        lease = begin(
            expected_weight_version=expected,
            request_id=request_id,
        )
        try:
            yield lease
        finally:
            end(lease.request_id if hasattr(lease, "request_id") else lease)

    def recover_from_failed_update(self) -> dict[str, Any]:
        """Unblock only when every worker is still exactly at the committed version."""

        if not self.is_blocked:
            return {"status": "not_blocked", "active_weight_version": self.active_weight_version}
        if self._hard_blocked_reason is not None:
            raise WeightUpdateBarrierError(
                "weight update coordinator is hard-blocked after rollback/quarantine failure; "
                "all affected workers require explicit resync and coordinator restart: "
                f"{self._hard_blocked_reason}"
            )
        mismatches: dict[str, Any] = {}
        for worker_id, worker in self._workers.items():
            worker_version = getattr(worker, "active_weight_version", None)
            worker_state = getattr(worker, "update_state", None)
            quarantine = getattr(worker, "quarantine_reason", None)
            failed_reason = getattr(worker, "failed_update_reason", None)
            if quarantine:
                mismatches[worker_id] = {
                    "quarantined": True,
                    "quarantine_reason": str(quarantine),
                    "worker_version": worker_version,
                    "expected_version": self.active_weight_version,
                }
                continue
            if worker_version != self.active_weight_version:
                mismatches[worker_id] = {
                    "worker_version": worker_version,
                    "expected_version": self.active_weight_version,
                }
                continue
            if worker_state not in (None, "idle") or failed_reason:
                recover = getattr(worker, "recover_from_failed_update", None)
                if not callable(recover):
                    mismatch: dict[str, Any] = {}
                    if worker_state not in (None, "idle"):
                        mismatch["worker_state"] = worker_state
                    if failed_reason:
                        mismatch["failed_update_reason"] = str(failed_reason)
                    mismatches[worker_id] = mismatch
                    continue
                try:
                    recover()
                except Exception as exc:
                    mismatches[worker_id] = {"recover_error": str(exc)}
                    continue
                remaining_quarantine = getattr(worker, "quarantine_reason", None)
                remaining_failed_reason = getattr(worker, "failed_update_reason", None)
                post_state = getattr(worker, "update_state", None)
                post_version = getattr(worker, "active_weight_version", None)
                if remaining_quarantine:
                    mismatches[worker_id] = {
                        "quarantine_reason": str(remaining_quarantine)
                    }
                elif remaining_failed_reason:
                    mismatches[worker_id] = {
                        "failed_update_reason": str(remaining_failed_reason)
                    }
                elif post_state not in (None, "idle"):
                    mismatches[worker_id] = {
                        "worker_state": post_state,
                        "expected_state": "idle",
                    }
                elif post_version != self.active_weight_version:
                    mismatches[worker_id] = {
                        "worker_version": post_version,
                        "expected_version": self.active_weight_version,
                    }
        if mismatches:
            raise WeightUpdateBarrierError(
                "cannot recover weight update barrier; workers are not at the committed version: "
                f"{mismatches}"
            )
        previous_reason = self._blocked_reason
        self._blocked_reason = None
        self._last_failure = None
        return {
            "status": "recovered",
            "active_weight_version": self.active_weight_version,
            "previous_blocked_reason": previous_reason,
        }

    def close(self) -> None:
        """Release the pending/active published update and worker resources."""

        if self._pending_manifest is not None:
            try:
                self.release_pending_update()
            except Exception:
                logger.exception("Failed to release pending weight update during close")
        for worker in list(self._workers.values()):
            release = getattr(worker, "release_weights", None)
            if callable(release):
                try:
                    release()
                except Exception:
                    logger.exception("Failed to release rollout worker weights during close")
        if self.active_manifest is not None:
            try:
                self.publisher.release(self.active_manifest.update_id)
            except Exception:
                logger.exception("Failed to release active weight update during close")
            self.active_manifest = None
        self.active_weight_version = None

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "BarrierRolloutWorker",
    "RolloutRequestLease",
    "StaleCacheError",
    "StaleWeightVersionError",
    "VersionedCacheRegistry",
    "VLLMWeightUpdateCacheFence",
    "WeightUnchangedError",
    "WeightUpdateAck",
    "WeightUpdateAckError",
    "WeightUpdateBarrierError",
    "WeightUpdateBarrierToken",
    "WeightUpdateCoordinator",
    "validate_full_state_update",
]
