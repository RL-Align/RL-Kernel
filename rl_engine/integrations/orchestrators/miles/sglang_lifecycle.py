# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SGLang lifecycle, hybrid GDN invalidation, and colocated sleep/wake controller for Miles."""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from threading import get_ident
from typing import Any, NamedTuple

from rl_engine.integrations.orchestrators.miles import policy_version as pv


class MemoryTag(str, Enum):
    """GPU memory residency tags managed by SGLang's CUDA VMM memory saver."""

    KV_CACHE = "kv_cache"
    WEIGHTS = "weights"
    CUDA_GRAPH = "cuda_graph"


def _has_nonzero(value: Any) -> bool:
    """Recursively check whether a nested Python sequence or scalar contains a non-zero value."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_has_nonzero(item) for item in value)
    return bool(value)


def _dirty_slots(tensor: Any) -> int:
    """Count dirty slots along dim 1 of a ``[layers, slots, ...]`` GDN state buffer."""
    if hasattr(tensor, "movedim") and hasattr(tensor, "reshape"):
        num_slots = int(tensor.shape[1])
        if num_slots == 0:
            return 0
        slot_view = tensor.movedim(1, 0).reshape(num_slots, -1)
        return int((slot_view != 0).any(dim=1).sum().item())

    if not (isinstance(tensor, Sequence) and tensor and isinstance(tensor[0], Sequence)):
        raise pv.PolicyLifecycleError(f"Cannot infer slot dim 1 from {type(tensor).__name__}")

    num_slots = len(tensor[0])
    dirty_count = 0
    for slot_index in range(num_slots):
        if any(_has_nonzero(layer[slot_index]) for layer in tensor):
            dirty_count += 1
    return dirty_count


def _stream_context(forward_stream: Any, torch_module: Any) -> Any:
    """Return a stream context manager when ``forward_stream`` supports binding, else no-op."""
    if forward_stream is None:
        return nullcontext()
    if hasattr(forward_stream, "__enter__") and hasattr(forward_stream, "__exit__"):
        return forward_stream
    if torch_module is not None:
        cuda_mod = getattr(torch_module, "cuda", None)
        stream_cls = getattr(cuda_mod, "Stream", None)
        if (
            cuda_mod is not None
            and stream_cls is not None
            and isinstance(forward_stream, stream_cls)
        ):
            return cuda_mod.stream(forward_stream)
    return nullcontext()


@dataclass(frozen=True)
class StaleStateAudit:
    """Post-invalidation audit across SGLang KV cache and hybrid GDN temporal/conv buffers."""

    kv_cache_entries_remaining: int
    gdn_temporal_dirty_slots: int
    gdn_conv_dirty_slots: int

    def __post_init__(self) -> None:
        pv._non_neg_int(self.kv_cache_entries_remaining, "kv_cache_entries_remaining")
        pv._non_neg_int(self.gdn_temporal_dirty_slots, "gdn_temporal_dirty_slots")
        pv._non_neg_int(self.gdn_conv_dirty_slots, "gdn_conv_dirty_slots")

    @property
    def dirty_families(self) -> tuple[str, ...]:
        """Names of state families that still contain non-zero or un-evicted entries."""
        families: list[str] = []
        if self.kv_cache_entries_remaining:
            families.append("kv_cache")
        if self.gdn_temporal_dirty_slots:
            families.append("gdn_temporal")
        if self.gdn_conv_dirty_slots:
            families.append("gdn_conv")
        return tuple(families)

    @property
    def is_clean(self) -> bool:
        return not self.dirty_families


def _aggregate_audits(audits: Iterable[StaleStateAudit]) -> StaleStateAudit:
    """Sum KV and hybrid GDN dirty counters across multiple per-rank audits."""
    audit_list = tuple(audits)
    return StaleStateAudit(
        kv_cache_entries_remaining=sum(a.kv_cache_entries_remaining for a in audit_list),
        gdn_temporal_dirty_slots=sum(a.gdn_temporal_dirty_slots for a in audit_list),
        gdn_conv_dirty_slots=sum(a.gdn_conv_dirty_slots for a in audit_list),
    )


def _require_bool(value: Any, label: str) -> bool:
    """Require an explicit ``bool`` response so truthy objects cannot bypass drain checks."""
    if not isinstance(value, bool):
        raise pv.PolicyLifecycleError(f"{label} must return bool, got {value!r}")
    return value


def _normalize_adapter_tags(tags: Sequence[str | MemoryTag] | None) -> list[str] | None:
    """Reject raw str/bytes tags and normalize MemoryTag items to plain strings."""
    if tags is None:
        return None
    if isinstance(tags, (str, bytes)):
        raise TypeError("tags must be a sequence of MemoryTag/str or None")
    normalized: list[str] = []
    for tag in tags:
        if isinstance(tag, MemoryTag):
            normalized.append(tag.value)
        elif isinstance(tag, str):
            normalized.append(tag)
        else:
            raise TypeError(f"Tag must be MemoryTag or str, got {type(tag).__name__}")
    return normalized


class MemoryResidencySnapshot(NamedTuple):
    """Snapshot of mapped GPU memory tags, validity flags, and generation pause state."""

    weights_mapped: bool
    kv_cache_mapped: bool
    cuda_graph_mapped: bool
    weights_valid: bool
    cache_invalidated: bool
    generation_paused: bool

    @property
    def can_serve(self) -> bool:
        """Return True when all memory tags are mapped, weights are valid, and caches are clean."""
        return (
            self.weights_mapped
            and self.kv_cache_mapped
            and self.cuda_graph_mapped
            and self.weights_valid
            and self.cache_invalidated
        )


class SGLangRuntimeAdapter:
    """Zero-hard-import adapter wiring a live SGLang engine, scheduler, and MambaPool to Miles."""

    def __init__(
        self,
        engine: Any,
        *,
        rank: int = 0,
        scheduler: Any = None,
        weight_updater: Any = None,
        radix_cache_disabled: bool = False,
        kv_cache_mapped: bool = True,
        loop_timeout_s: float = 30.0,
        worker_drain_fn: Callable[[], bool] | None = None,
        worker_sync_stream_fn: Callable[[], None] | None = None,
        worker_clear_gdn_fn: Callable[[Sequence[int] | None], None] | None = None,
        worker_audit_fn: (
            Callable[[], StaleStateAudit | Mapping[int, StaleStateAudit]] | None
        ) = None,
        worker_abort_fn: Callable[[], None] | None = None,
    ) -> None:
        self._rank = pv._non_neg_int(rank, "rank")
        if not isinstance(radix_cache_disabled, bool):
            raise TypeError("radix_cache_disabled must be bool")
        if not isinstance(kv_cache_mapped, bool):
            raise TypeError("kv_cache_mapped must be bool")
        if isinstance(loop_timeout_s, bool) or not isinstance(loop_timeout_s, (int, float)):
            raise TypeError("loop_timeout_s must be a positive finite number")
        timeout_float = float(loop_timeout_s)
        if not math.isfinite(timeout_float) or timeout_float <= 0.0:
            raise ValueError(f"loop_timeout_s must be finite > 0, got {loop_timeout_s!r}")

        self._engine = engine
        self._updater = weight_updater
        self._scheduler = scheduler if scheduler is not None else getattr(engine, "scheduler", None)
        state_source = self._scheduler if self._scheduler is not None else engine
        self._pool = getattr(state_source, "req_to_token_pool", None)
        self._tree_cache = getattr(state_source, "tree_cache", None)
        self._radix_cache_disabled = radix_cache_disabled
        self._kv_cache_mapped = kv_cache_mapped
        self._loop_timeout_s = timeout_float
        self._worker_drain_fn = worker_drain_fn
        self._worker_sync_stream_fn = worker_sync_stream_fn
        self._worker_clear_gdn_fn = worker_clear_gdn_fn
        self._worker_audit_fn = worker_audit_fn
        self._worker_abort_fn = worker_abort_fn

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def kv_cache_mapped(self) -> bool:
        return self._kv_cache_mapped

    def set_kv_cache_mapped(self, mapped: bool) -> None:
        """Update CuMem ``KV_CACHE`` residency state used to guard against unmapped GPU IMA."""
        if not isinstance(mapped, bool):
            raise TypeError("mapped must be bool")
        self._kv_cache_mapped = mapped

    @property
    def has_abort_hook(self) -> bool:
        """Return True when an explicit inflight-abort callback or engine method is configured."""
        return self._worker_abort_fn is not None or hasattr(self._engine, "abort_inflight")

    def abort_inflight(self) -> None:
        """Abort in-flight requests via ``worker_abort_fn`` or ``engine.abort_inflight()``."""
        if self._worker_abort_fn is not None:
            self._worker_abort_fn()
            return
        if hasattr(self._engine, "abort_inflight"):
            self._engine.abort_inflight()
            return
        raise pv.PolicyLifecycleError("No worker_abort_fn or engine.abort_inflight() configured")

    def _mamba(self) -> Any:
        """Resolve the underlying ``MambaPool`` holding ``mamba_cache`` (temporal + conv)."""
        mamba_pool = getattr(self._pool, "mamba_pool", self._pool)
        if not getattr(mamba_pool, "mamba_cache", None):
            raise pv.PolicyLifecycleError("MambaPool with mamba_cache required")
        return mamba_pool

    def _build_tm_request(self, request_class_name: str) -> Any:
        io_struct = __import__("sglang.srt.managers.io_struct", fromlist=[request_class_name])
        request_cls = getattr(io_struct, request_class_name)
        return request_cls()

    async def _async_call_pause_or_continue(
        self, method_name: str, request_class_name: str
    ) -> None:
        if hasattr(self._engine, method_name):
            result = getattr(self._engine, method_name)()
            if inspect.isawaitable(result):
                await result
            return
        tokenizer_manager = getattr(self._engine, "tokenizer_manager", None)
        if tokenizer_manager is None or not hasattr(tokenizer_manager, method_name):
            raise pv.PolicyLifecycleError(
                f"Engine lacks {method_name}() and tokenizer_manager.{method_name}()"
            )
        await getattr(tokenizer_manager, method_name)(self._build_tm_request(request_class_name))

    async def async_pause_generation(self) -> None:
        """Coroutine variant of ``pause_generation()`` safe inside a running asyncio event loop."""
        await self._async_call_pause_or_continue("pause_generation", "PauseGenerationReqInput")

    async def async_continue_generation(self) -> None:
        """Coroutine variant of ``continue_generation()`` safe inside a running event loop."""
        await self._async_call_pause_or_continue(
            "continue_generation", "ContinueGenerationReqInput"
        )

    def _call_pause_or_continue(self, method_name: str, request_class_name: str) -> None:
        """Invoke pause/continue on engine directly or via SGLang 0.5.x ``tokenizer_manager``."""
        if hasattr(self._engine, method_name):
            method = getattr(self._engine, method_name)
            if inspect.iscoroutinefunction(method):
                raise pv.PolicyLifecycleError(
                    f"engine.{method_name}() is async; await async_{method_name}() instead"
                )
            result = method()
            if inspect.isawaitable(result):
                if hasattr(result, "close"):
                    result.close()
                raise pv.PolicyLifecycleError(
                    f"engine.{method_name}() returned an awaitable; "
                    f"await async_{method_name}() instead"
                )
            return

        loop = getattr(self._engine, "loop", None)
        tokenizer_manager = getattr(self._engine, "tokenizer_manager", None)
        if loop is None or tokenizer_manager is None or not hasattr(tokenizer_manager, method_name):
            raise pv.PolicyLifecycleError(
                f"Engine lacks {method_name}() and loop/tokenizer_manager.{method_name}()"
            )

        # Check loop.is_running() before creating the coroutine to avoid unawaited-coro warnings.
        if loop.is_running():
            running_loop: asyncio.AbstractEventLoop | None = None
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is loop:
                raise pv.PolicyLifecycleError(
                    f"Cannot call sync {method_name}() from the running event loop thread; "
                    f"await async_{method_name}() or call from another thread"
                )
            coro = getattr(tokenizer_manager, method_name)(
                self._build_tm_request(request_class_name)
            )
            try:
                future = asyncio.run_coroutine_threadsafe(coro, loop)
            except BaseException:
                coro.close()
                raise
            future.result(timeout=self._loop_timeout_s)
            return

        coro = getattr(tokenizer_manager, method_name)(self._build_tm_request(request_class_name))
        loop.run_until_complete(coro)

    def pause_generation(self) -> None:
        self._call_pause_or_continue("pause_generation", "PauseGenerationReqInput")

    def continue_generation(self) -> None:
        self._call_pause_or_continue("continue_generation", "ContinueGenerationReqInput")

    def release_memory_occupation(self, *, tags: Sequence[str | MemoryTag] | None = None) -> None:
        """Release SGLang CuMem pages and fail-closed mark ``kv_cache_mapped=False`` on KV unmap."""
        tag_list = _normalize_adapter_tags(tags)
        affects_kv = tag_list is None or MemoryTag.KV_CACHE.value in tag_list
        try:
            self._engine.release_memory_occupation(tags=tag_list)
        finally:
            if affects_kv:
                self._kv_cache_mapped = False

    def resume_memory_occupation(self, *, tags: Sequence[str | MemoryTag] | None = None) -> None:
        """Resume SGLang CuMem pages and mark ``kv_cache_mapped=True`` only after success."""
        tag_list = _normalize_adapter_tags(tags)
        affects_kv = tag_list is None or MemoryTag.KV_CACHE.value in tag_list
        self._engine.resume_memory_occupation(tags=tag_list)
        if affects_kv:
            self._kv_cache_mapped = True

    def flush_cache(self) -> bool:
        """Call SGLang ``flush_cache()`` and strictly normalize its response to ``bool``."""
        response = self._engine.flush_cache()
        if isinstance(response, dict):
            success = response.get("success")
        else:
            success = getattr(response, "success", response)
        if not isinstance(success, bool):
            raise TypeError(f"Unsupported flush_cache() response: {response!r}")
        return success

    def update_weights(self, target: pv.PolicyEpoch, *, flush_cache: bool = False) -> Any:
        """Push updated weights with ``flush_cache=False`` and normalize the result into ack(s)."""
        if self._updater is not None:
            result = self._updater(self._engine, target, flush_cache)
        else:
            result = self._engine.update_weights(target, flush_cache=flush_cache)

        if isinstance(result, pv.WeightSyncAck):
            return result
        if result is True or (isinstance(result, tuple) and result and result[0] is True):
            return pv.WeightSyncAck(self._rank, target.version, target.weight_checksum)
        if isinstance(result, Iterable) and not isinstance(result, (str, bytes, dict)):
            acks = tuple(result)
            if acks and all(isinstance(ack, pv.WeightSyncAck) for ack in acks):
                return acks
        raise pv.IncompleteRankAckError(f"Weight update failed on rank {self._rank}: {result!r}")

    def is_fully_idle(self) -> bool:
        """Verify scheduler idleness via idempotent worker callback, scheduler, or engine hook."""
        if self._worker_drain_fn is not None:
            return _require_bool(self._worker_drain_fn(), "worker_drain_fn()")
        if self._scheduler is not None:
            if hasattr(self._scheduler, "is_fully_idle"):
                return _require_bool(self._scheduler.is_fully_idle(), "scheduler.is_fully_idle()")
            if hasattr(self._scheduler, "running_batch") and hasattr(
                self._scheduler, "waiting_queue"
            ):
                running_batch = self._scheduler.running_batch
                running_empty = running_batch is None or _require_bool(
                    running_batch.is_empty(), "running_batch.is_empty()"
                )
                waiting_empty = not self._scheduler.waiting_queue
                return running_empty and waiting_empty
            raise pv.PolicyLifecycleError(
                "Scheduler lacks is_fully_idle() and running_batch/waiting_queue attributes"
            )
        if hasattr(self._engine, "is_fully_idle"):
            return _require_bool(self._engine.is_fully_idle(), "engine.is_fully_idle()")
        raise pv.PolicyLifecycleError(
            "Cannot verify engine idleness: attach scheduler, engine.is_fully_idle(), "
            "or worker_drain_fn"
        )

    def result_queue_empty(self) -> bool:
        """Verify no buffered outputs remain via worker callback, scheduler, or engine hook."""
        if self._worker_drain_fn is not None:
            return _require_bool(self._worker_drain_fn(), "worker_drain_fn()")
        if self._scheduler is not None:
            if hasattr(self._scheduler, "result_queue"):
                return not self._scheduler.result_queue
            if hasattr(self._scheduler, "result_queue_empty"):
                return _require_bool(
                    self._scheduler.result_queue_empty(), "scheduler.result_queue_empty()"
                )
            raise pv.PolicyLifecycleError("Scheduler lacks result_queue and result_queue_empty()")
        if hasattr(self._engine, "result_queue_empty"):
            return _require_bool(self._engine.result_queue_empty(), "engine.result_queue_empty()")
        raise pv.PolicyLifecycleError(
            "Cannot verify result_queue_empty: attach scheduler, engine.result_queue_empty(), "
            "or worker_drain_fn"
        )

    def sync_forward_stream(self) -> None:
        """Synchronize the GPU forward stream via worker callback, scheduler, or engine hook."""
        if self._worker_sync_stream_fn is not None:
            self._worker_sync_stream_fn()
            return
        if self._scheduler is not None:
            forward_stream = getattr(self._scheduler, "forward_stream", None)
            if forward_stream is not None:
                forward_stream.synchronize()
                return
            if hasattr(self._scheduler, "sync_forward_stream"):
                self._scheduler.sync_forward_stream()
                return
            raise pv.PolicyLifecycleError(
                "Scheduler lacks forward_stream and sync_forward_stream()"
            )
        if hasattr(self._engine, "sync_forward_stream"):
            self._engine.sync_forward_stream()
            return
        raise pv.PolicyLifecycleError(
            "Cannot synchronize forward stream: attach scheduler.forward_stream, "
            "engine.sync_forward_stream(), or worker_sync_stream_fn"
        )

    def clear_gdn_states(self, *, slot_indices: Sequence[int] | None = None) -> None:
        """Perform defense-in-depth physical zeroing of GDN buffers while ``KV_CACHE`` is mapped.

        Upstream SGLang (#14209 / #40480) intentionally makes ``MambaPool.clear()`` reset only
        logical ``free_slots`` indices and defers physical zeroing to ``alloc()`` handout time so
        clearing after ``release_memory_occupation()`` cannot trigger a CUDA Illegal Memory Access
        (IMA) on unmapped CuMem pages. Miles performs full-pool physical zeroing strictly while
        ``kv_cache_mapped`` is True to satisfy epoch-boundary zero-residue physical auditing.
        """
        if not self._kv_cache_mapped:
            raise pv.PolicyLifecycleError(
                "Cannot access GDN state buffers while kv_cache is unmapped (CuMem IMA guard)"
            )
        if self._worker_clear_gdn_fn is not None:
            self._worker_clear_gdn_fn(slot_indices)
            return

        mamba_pool = self._mamba()
        mamba_cache = mamba_pool.mamba_cache
        temporal = mamba_cache.temporal
        num_slots = int(temporal.shape[1]) if hasattr(temporal, "shape") else len(temporal[0])

        if slot_indices is None:
            target_slots = list(range(num_slots))
        else:
            target_slots = list(slot_indices)
        if not target_slots:
            return

        torch_module: Any = None
        is_torch_tensor = type(temporal).__module__.startswith("torch")
        if is_torch_tensor:
            import torch

            torch_module = torch

        has_clear_slots = hasattr(mamba_pool, "clear_slots")
        if not has_clear_slots and not hasattr(temporal, "zero_"):
            raise pv.PolicyLifecycleError("MambaPool lacks clear_slots() and tensor zero_()")

        forward_stream = getattr(self._scheduler, "forward_stream", None)
        with _stream_context(forward_stream, torch_module):
            # Allocate index tensor on forward_stream only when needed, avoiding cross-stream
            # H2D races and skipping H2D allocation altogether on full-pool zero_().
            slot_arg: Any = None
            if has_clear_slots or slot_indices is not None:
                if is_torch_tensor:
                    slot_arg = torch_module.tensor(
                        target_slots, device=temporal.device, dtype=torch_module.int64
                    )
                else:
                    slot_arg = target_slots

            # SGLang 0.5.x capability probe: use MambaPool.clear_slots() on forward_stream when
            # exposed, otherwise fall back to direct in-place zeroing on (temporal, *conv).
            if has_clear_slots:
                mamba_pool.clear_slots(slot_arg)
            else:
                for state_buffer in (temporal, *mamba_cache.conv):
                    if slot_indices is None:
                        state_buffer.zero_()
                    else:
                        state_buffer.index_fill_(1, slot_arg, 0)

        # Synchronize forward_stream before returning so index tensors stay live until kernels
        # finish and the subsequent audit_stale_state() on the default stream cannot race.
        if forward_stream is not None and hasattr(forward_stream, "synchronize"):
            forward_stream.synchronize()

    def _audit_local(self) -> StaleStateAudit:
        mamba_cache = self._mamba().mamba_cache
        tree_cache = self._tree_cache

        # SGLang 0.5.x MambaRadixCache exposes full_*/mamba_* counters and raises
        # NotImplementedError on legacy evictable_size()/protected_size().
        if tree_cache is None:
            if not self._radix_cache_disabled:
                raise pv.PolicyLifecycleError(
                    "tree_cache is None; attach tree_cache, pass worker_audit_fn, "
                    "or set radix_cache_disabled=True when prefix caching is disabled"
                )
            kv_entries = 0
        elif (
            hasattr(tree_cache, "full_evictable_size")
            and hasattr(tree_cache, "mamba_evictable_size")
            and hasattr(tree_cache, "full_protected_size")
            and hasattr(tree_cache, "mamba_protected_size")
        ):
            kv_entries = (
                int(tree_cache.full_evictable_size())
                + int(tree_cache.mamba_evictable_size())
                + int(tree_cache.full_protected_size())
                + int(tree_cache.mamba_protected_size())
            )
        elif hasattr(tree_cache, "evictable_size") and hasattr(tree_cache, "protected_size"):
            kv_entries = int(tree_cache.evictable_size()) + int(tree_cache.protected_size())
        else:
            raise pv.PolicyLifecycleError(
                f"Unsupported tree_cache object lacking size probes: {type(tree_cache).__name__}"
            )

        temporal_dirty = _dirty_slots(mamba_cache.temporal)
        conv_dirty = sum(_dirty_slots(conv_buf) for conv_buf in mamba_cache.conv)
        return StaleStateAudit(kv_entries, temporal_dirty, conv_dirty)

    def audit_stale_state_by_rank(self) -> dict[int, StaleStateAudit]:
        """Return per-rank ``StaleStateAudit`` records while ``KV_CACHE`` pages are resident."""
        if not self._kv_cache_mapped:
            raise pv.PolicyLifecycleError(
                "Cannot audit GDN state buffers while kv_cache is unmapped (CuMem IMA guard)"
            )
        if self._worker_audit_fn is not None:
            worker_result = self._worker_audit_fn()
            if isinstance(worker_result, StaleStateAudit):
                return {self._rank: worker_result}
            if isinstance(worker_result, Mapping):
                if not worker_result:
                    raise pv.PolicyLifecycleError("worker_audit_fn returned empty mapping")
                normalized: dict[int, StaleStateAudit] = {}
                for rank_key, audit_val in worker_result.items():
                    rank_int = pv._non_neg_int(rank_key, "worker_audit_fn rank")
                    if not isinstance(audit_val, StaleStateAudit):
                        raise pv.PolicyLifecycleError(
                            f"worker_audit_fn[{rank_int}] must be StaleStateAudit, "
                            f"got {type(audit_val).__name__}"
                        )
                    normalized[rank_int] = audit_val
                return normalized
            raise pv.PolicyLifecycleError(f"Unsupported worker_audit_fn result: {worker_result!r}")
        return {self._rank: self._audit_local()}

    def audit_stale_state(self) -> StaleStateAudit:
        """Return an aggregated ``StaleStateAudit`` across all audited ranks."""
        return _aggregate_audits(self.audit_stale_state_by_rank().values())


class MilesSGLangLifecycleController:
    """Thread-safe, interrupt-safe lifecycle controller coordinating SGLang and Miles."""

    def __init__(
        self,
        *,
        engine: Any,
        initial_epoch: pv.PolicyEpoch,
        expected_ranks: Iterable[int],
        gdn_adapter: Any = None,
        policy: pv.RolloutVersionPolicy = pv.RolloutVersionPolicy.STRICT_SYNC,
        kv_cache_cpu_backup_enabled: bool = False,
    ) -> None:
        barrier = pv.PolicyVersionBarrier(
            initial_epoch,
            expected_ranks=expected_ranks,
            policy=policy,
        )
        self._barrier = barrier
        self._engine = engine
        self._lock = barrier._lock
        self._gdn_adapter = engine if gdn_adapter is None else gdn_adapter
        self._operation_owner: int | None = None
        self._mapped_tags: set[MemoryTag] = set(MemoryTag)
        self._kv_backup_enabled = kv_cache_cpu_backup_enabled
        self._weights_valid = True
        self._cache_invalidated = True
        self._generation_paused = False
        self.last_stale_state_audit: StaleStateAudit | None = None

    @property
    def state(self) -> pv.LifecycleState:
        return self._barrier.state

    @property
    def current_epoch(self) -> pv.PolicyEpoch:
        return self._barrier.current_epoch

    @property
    def quarantine_reason(self) -> str | None:
        return self._barrier.quarantine_reason

    @property
    def residency(self) -> MemoryResidencySnapshot:
        with self._lock:
            return MemoryResidencySnapshot(
                weights_mapped=MemoryTag.WEIGHTS in self._mapped_tags,
                kv_cache_mapped=MemoryTag.KV_CACHE in self._mapped_tags,
                cuda_graph_mapped=MemoryTag.CUDA_GRAPH in self._mapped_tags,
                weights_valid=self._weights_valid,
                cache_invalidated=self._cache_invalidated,
                generation_paused=self._generation_paused,
            )

    def _has_memory_api(self) -> bool:
        return hasattr(self._engine, "release_memory_occupation") and hasattr(
            self._engine, "resume_memory_occupation"
        )

    def _has_engine_abort_hook(self) -> bool:
        if hasattr(self._engine, "has_abort_hook"):
            return bool(self._engine.has_abort_hook)
        return hasattr(self._engine, "abort_inflight")

    @contextmanager
    def _exclusive(self, op: str) -> Iterator[None]:
        """Serialize lifecycle operations and block TOCTOU rollout admissions while active."""
        owner = get_ident()
        acquired = False
        try:
            try:
                with self._lock:
                    if self._operation_owner is not None:
                        raise pv.PolicyLifecycleError(f"Re-entrant or concurrent {op!r}")
                    acquired = True
                    self._operation_owner = owner
                yield
            finally:
                if acquired:
                    with self._lock:
                        self._operation_owner = None
        except KeyboardInterrupt:
            with self._lock:
                if acquired and self._operation_owner == owner:
                    self._operation_owner = None
            raise

    @contextmanager
    def _quarantine_on_failure(
        self, context: str, *, clear_weights_valid: bool = False
    ) -> Iterator[None]:
        """Fail closed into ``QUARANTINED`` if a side-effecting lifecycle step raises."""
        try:
            yield
        except BaseException as exc:
            if not isinstance(exc, GeneratorExit):
                if clear_weights_valid:
                    with self._lock:
                        self._weights_valid = False
                self._barrier.quarantine(f"{context} failed: {exc!r}")
            raise

    def _require(
        self,
        op: str,
        *,
        require_serving: bool = False,
        require_memory_api: bool = False,
        forbid_while_updating: bool = False,
    ) -> None:
        self._barrier._require(op, pv.LifecycleState.SERVING)
        if forbid_while_updating and (self._operation_owner is not None or self._generation_paused):
            raise pv.PolicyLifecycleError(f"{op}: paused or updating")
        if require_memory_api and not self._has_memory_api():
            raise pv.PolicyLifecycleError(f"{op}: memory/residency prerequisites not met")
        if require_serving and not self.residency.can_serve:
            raise pv.PolicyLifecycleError(f"{op}: memory/residency prerequisites not met")

    def _update_memory_occupation(self, tags: Sequence[MemoryTag], *, release: bool) -> None:
        """Invoke SGLang release/resume memory occupation and keep residency flags fail-closed."""
        tag_values = [tag.value for tag in tags]
        succeeded = False
        try:
            if release:
                self._engine.release_memory_occupation(tags=tag_values)
            else:
                self._engine.resume_memory_occupation(tags=tag_values)
            succeeded = True
        finally:
            # Release failures may still have unmapped pages, so update state conservatively;
            # resume updates mapped state only on success and keeps weights/cache invalid until
            # weights are reloaded and caches are explicitly invalidated.
            if release or succeeded:
                with self._lock:
                    if release:
                        self._mapped_tags.difference_update(tags)
                    else:
                        self._mapped_tags.update(tags)
                    if MemoryTag.WEIGHTS in tags:
                        self._weights_valid = False
                    if MemoryTag.KV_CACHE in tags:
                        self._cache_invalidated = False
                if (
                    MemoryTag.KV_CACHE in tags
                    and self._gdn_adapter is not self._engine
                    and hasattr(self._gdn_adapter, "set_kv_cache_mapped")
                ):
                    self._gdn_adapter.set_kv_cache_mapped(not release)

    def _drain_engine(
        self,
        epoch: pv.PolicyEpoch | None = None,
        on_drain: Callable[[pv.PolicyEpoch], Any] | None = None,
        *,
        check_drained: bool = True,
    ) -> None:
        """Pause generation, drain active rollouts, and enforce all 3 engine drain checks."""
        if not self._generation_paused:
            self._engine.pause_generation()
            with self._lock:
                self._generation_paused = True

        if on_drain is not None and epoch is not None:
            on_drain(epoch)

        if check_drained and not self._barrier.is_drained:
            raise pv.PolicyLifecycleError("Drain incomplete: active rollouts remain")

        for method_name in ("is_fully_idle", "result_queue_empty", "sync_forward_stream"):
            if not hasattr(self._engine, method_name):
                raise pv.PolicyLifecycleError(
                    f"Engine lacks required drain verification method {method_name!r}"
                )
        is_idle = self._engine.is_fully_idle() is True
        queue_empty = self._engine.result_queue_empty() is True
        if not is_idle or not queue_empty:
            raise pv.PolicyLifecycleError("Engine not idle or result_queue non-empty")
        self._engine.sync_forward_stream()

    def _apply_weights(self, target_epoch: pv.PolicyEpoch) -> tuple[pv.WeightSyncAck, ...]:
        """Push new weights with flush_cache=False so cache clearing stays explicitly audited."""
        with self._lock:
            self._weights_valid = False
            self._cache_invalidated = False

        raw_result = self._engine.update_weights(target_epoch, flush_cache=False)
        if isinstance(raw_result, pv.WeightSyncAck):
            return (raw_result,)
        if isinstance(raw_result, (str, bytes)) or not isinstance(raw_result, Iterable):
            raise pv.IncompleteRankAckError("update_weights must return ack(s)")
        return tuple(raw_result)

    def _collect_audited_ranks(
        self, epoch: pv.PolicyEpoch | None
    ) -> tuple[StaleStateAudit, tuple[pv.CacheInvalidationAck, ...]]:
        """Audit KV/GDN cleanliness and construct genuine per-rank ``CacheInvalidationAck``s."""
        if hasattr(self._gdn_adapter, "audit_stale_state_by_rank"):
            rank_audits = self._gdn_adapter.audit_stale_state_by_rank()
            if not isinstance(rank_audits, Mapping) or not rank_audits:
                raise pv.PolicyLifecycleError("audit_stale_state_by_rank() returned empty result")
            for rank_key, audit_val in rank_audits.items():
                if not isinstance(audit_val, StaleStateAudit):
                    raise pv.PolicyLifecycleError(
                        f"audit_stale_state_by_rank()[{rank_key!r}] must be StaleStateAudit"
                    )
                if not audit_val.is_clean:
                    raise pv.PolicyLifecycleError(
                        f"Stale state on rank {rank_key} in {audit_val.dirty_families}: "
                        f"{audit_val!r}"
                    )
            aggregate_audit = _aggregate_audits(rank_audits.values())
            if epoch is None:
                return aggregate_audit, ()
            inv_acks = tuple(
                pv.CacheInvalidationAck(rank_key, epoch.version, epoch.weight_checksum)
                for rank_key in sorted(rank_audits)
            )
            return aggregate_audit, inv_acks

        audit = self._gdn_adapter.audit_stale_state()
        if not audit.is_clean:
            raise pv.PolicyLifecycleError(f"Stale state in {audit.dirty_families}: {audit!r}")
        if epoch is None:
            return audit, ()

        if hasattr(self._gdn_adapter, "invalidation_acks"):
            raw_acks = self._gdn_adapter.invalidation_acks(epoch)
            if isinstance(raw_acks, pv.CacheInvalidationAck):
                return audit, (raw_acks,)
            if isinstance(raw_acks, (str, bytes)) or not isinstance(raw_acks, Iterable):
                raise pv.IncompleteRankAckError("invalidation_acks() must return ack(s)")
            return audit, tuple(raw_acks)

        if hasattr(self._gdn_adapter, "ranks"):
            reported_ranks = tuple(self._gdn_adapter.ranks)
        elif hasattr(self._gdn_adapter, "rank"):
            reported_ranks = (self._gdn_adapter.rank,)
        else:
            raise pv.PolicyLifecycleError(
                "Cannot derive per-rank CacheInvalidationAck: gdn_adapter must expose "
                "audit_stale_state_by_rank(), invalidation_acks(), ranks, or rank"
            )
        inv_acks = tuple(
            pv.CacheInvalidationAck(rank_id, epoch.version, epoch.weight_checksum)
            for rank_id in reported_ranks
        )
        return audit, inv_acks

    def _run_invalidation(
        self, epoch: pv.PolicyEpoch | None = None
    ) -> tuple[StaleStateAudit, tuple[pv.CacheInvalidationAck, ...]]:
        """Flush KV cache, physically zero GDN buffers while mapped, and collect clean acks."""
        with self._lock:
            if MemoryTag.KV_CACHE not in self._mapped_tags:
                raise pv.PolicyLifecycleError("Cannot invalidate caches while kv_cache unmapped")
            self._cache_invalidated = False

        if self._engine.flush_cache() is not True:
            raise pv.PolicyLifecycleError("engine.flush_cache() returned False")

        self._gdn_adapter.clear_gdn_states()
        audit, inv_acks = self._collect_audited_ranks(epoch)

        with self._lock:
            self.last_stale_state_audit = audit
            self._cache_invalidated = True
        return audit, inv_acks

    def _unpause_generation(self, context: str) -> None:
        """Resume SGLang generation; quarantine immediately if resuming fails."""
        with self._quarantine_on_failure(f"{context}: continue_generation"):
            self._engine.continue_generation()
            with self._lock:
                self._generation_paused = False

    def admit_rollout(self, req_id: str, *, prompt_token_ids: Sequence[int] = ()) -> pv.PolicyEpoch:
        with self._lock:
            self._require("admit_rollout", require_serving=True, forbid_while_updating=True)
            return self._barrier.admit_rollout(req_id, prompt_token_ids=prompt_token_ids)

    def resume_partial_rollout(self, req_id: str) -> tuple[pv.PolicyEpoch, pv.FrozenRollout]:
        with self._lock:
            self._require(
                "resume_partial_rollout", require_serving=True, forbid_while_updating=True
            )
            return self._barrier.resume_partial_rollout(req_id)

    def freeze_inflight_rollout(self, *args: Any, **kwargs: Any) -> pv.FrozenRollout:
        return self._barrier.freeze_inflight_rollout(*args, **kwargs)

    def complete_rollout(self, *args: Any, **kwargs: Any) -> pv.RolloutProvenance:
        return self._barrier.complete_rollout(*args, **kwargs)

    def _change_memory_occupation(
        self,
        tags: Iterable[str | MemoryTag] | None,
        *,
        release: bool,
    ) -> MemoryResidencySnapshot:
        """Validate split-wake tag ordering and execute a guarded GPU memory release or resume."""
        if isinstance(tags, (str, bytes)):
            raise TypeError("tags must be iterable of MemoryTag/str or None")

        if tags is None:
            normalized_tags = tuple(MemoryTag)
        else:
            normalized_tags = tuple(
                tag if isinstance(tag, MemoryTag) else MemoryTag(tag) for tag in tags
            )
        if not normalized_tags or len(normalized_tags) != len(set(normalized_tags)):
            raise ValueError(f"Invalid or duplicate tags: {normalized_tags!r}")

        op = "release_memory_occupation" if release else "resume_memory_occupation"
        with self._exclusive(op):
            with self._lock:
                self._require(op, require_memory_api=True)
                if release:
                    can_release = self._barrier.is_drained and self._mapped_tags.issuperset(
                        normalized_tags
                    )
                    if not can_release:
                        raise pv.PolicyLifecycleError(f"{op}: invalid residency or drain state")
                else:
                    # Colocated split-wake rule: resume WEIGHTS before KV_CACHE to avoid OOM.
                    tags_unmapped = self._mapped_tags.isdisjoint(normalized_tags)
                    kv_order_ok = (
                        MemoryTag.KV_CACHE not in normalized_tags
                        or MemoryTag.WEIGHTS in self._mapped_tags
                    )
                    can_resume = tags_unmapped and kv_order_ok
                    if not can_resume:
                        raise pv.PolicyLifecycleError(f"{op}: invalid residency or drain state")

            with self._quarantine_on_failure(op):
                if release:
                    self._drain_engine()
                self._update_memory_occupation(normalized_tags, release=release)
                return self.residency

    def release_memory_occupation(
        self, *, tags: Iterable[str | MemoryTag] | None = None
    ) -> MemoryResidencySnapshot:
        return self._change_memory_occupation(tags, release=True)

    def resume_memory_occupation(
        self, *, tags: Iterable[str | MemoryTag] | None = None
    ) -> MemoryResidencySnapshot:
        return self._change_memory_occupation(tags, release=False)

    def invalidate_all_caches(self) -> StaleStateAudit:
        """Manually flush KV and zero GDN state buffers when drained and KV cache is mapped."""
        with self._exclusive("invalidate_all_caches"):
            with self._lock:
                self._require("invalidate_all_caches")
                if MemoryTag.KV_CACHE not in self._mapped_tags or not self._barrier.is_drained:
                    raise pv.PolicyLifecycleError("Need mapped kv_cache and drained rollouts")
            with self._quarantine_on_failure("invalidate_all_caches"):
                audit, _ = self._run_invalidation()
                return audit

    def continue_serving(self) -> MemoryResidencySnapshot:
        """Resume generation once all memory tags are mapped, weights valid, and caches clean."""
        with self._exclusive("continue_serving"):
            with self._lock:
                self._require("continue_serving", require_serving=True)
            if self._generation_paused:
                self._unpause_generation("continue_serving")
            return self.residency

    def execute_weight_update(
        self,
        target: pv.PolicyEpoch,
        *,
        on_drain: Callable[[pv.PolicyEpoch], Any] | None = None,
        on_train_step: Callable[[pv.PolicyEpoch], Any] | None = None,
    ) -> pv.PolicyEpoch:
        """Run one end-to-end policy update (supports both disaggregated and colocated modes)."""
        is_colocated = on_train_step is not None
        op = "execute_colocated_update" if is_colocated else "execute_weight_update"
        with self._exclusive(op):
            with self._lock:
                self._require(op, require_memory_api=is_colocated)
                # Forbid KV CPU backup across weight updates so stale pre-update KV cannot return.
                if len(self._mapped_tags) != len(MemoryTag) or self._kv_backup_enabled:
                    raise pv.PolicyLifecycleError(f"{op}: need all tags mapped & kv_backup=False")

            # Stage 1 (DRAINING): Pause/drain; in colocated mode run logical flush before unmap
            # and defer physical GDN zeroing + audit until KV_CACHE pages are remapped post-update.
            def drain(epoch: pv.PolicyEpoch) -> None:
                self._drain_engine(epoch, on_drain)
                if on_train_step is not None:
                    with self._lock:
                        self._cache_invalidated = False
                    if self._engine.flush_cache() is not True:
                        raise pv.PolicyLifecycleError("engine.flush_cache() returned False")
                    self._update_memory_occupation(
                        (MemoryTag.KV_CACHE, MemoryTag.WEIGHTS), release=True
                    )

            # Stage 2 (UPDATING): Train (colocated), remap WEIGHTS, push weights, collect acks.
            def update(epoch: pv.PolicyEpoch) -> tuple[pv.WeightSyncAck, ...]:
                if on_train_step is not None:
                    on_train_step(epoch)
                    self._update_memory_occupation((MemoryTag.WEIGHTS,), release=False)
                return self._apply_weights(epoch)

            # Stage 3 (INVALIDATING): Remap KV_CACHE (colocated), flush KV, zero GDN, return acks.
            def invalidate(epoch: pv.PolicyEpoch) -> tuple[pv.CacheInvalidationAck, ...]:
                with self._lock:
                    self._weights_valid = True
                if on_train_step is not None:
                    self._update_memory_occupation((MemoryTag.KV_CACHE,), release=False)
                _, inv_acks = self._run_invalidation(epoch)
                if not self.residency.can_serve:
                    raise pv.PolicyLifecycleError("Residency cannot serve after invalidation")
                return inv_acks

            published_epoch = self._barrier.run_update(
                target,
                drain_fn=drain,
                update_fn=update,
                invalidate_fn=invalidate,
            )
            # Stage 4 (SERVING): Epoch atomically flipped; unpause generation.
            self._unpause_generation(op)
            return published_epoch

    def recover_from_quarantine(
        self,
        epoch: pv.PolicyEpoch,
        *,
        on_abort: Callable[[], Any] | None = None,
    ) -> pv.PolicyEpoch:
        """Cold-recover a ``QUARANTINED`` controller after abort/drain, reload, and audit."""
        with self._exclusive("recover_from_quarantine"):
            with self._lock:
                current_epoch = self.current_epoch
                self._barrier._require("recover_from_quarantine", pv.LifecycleState.QUARANTINED)
                if epoch.version < current_epoch.version or (
                    epoch.version == current_epoch.version and epoch != current_epoch
                ):
                    raise pv.StalePolicyVersionError(f"Invalid recovery epoch {epoch!r}")

                needs_weights_resume = MemoryTag.WEIGHTS not in self._mapped_tags
                post_weight_tags = tuple(
                    tag
                    for tag in (MemoryTag.KV_CACHE, MemoryTag.CUDA_GRAPH)
                    if tag not in self._mapped_tags
                )
                missing_memory_api = (
                    needs_weights_resume or bool(post_weight_tags)
                ) and not self._has_memory_api()
                if missing_memory_api or (
                    self._kv_backup_enabled and epoch.version > current_epoch.version
                ):
                    raise pv.PolicyLifecycleError("Invalid kv_backup or missing memory API")

            # Cold recovery order: pause -> explicit abort (if configured) -> verify idle/drained
            # -> resume WEIGHTS -> reload weights & validate acks -> resume KV/graph -> invalidate.
            has_engine_abort = self._has_engine_abort_hook()
            abort_ran = (on_abort is not None) or has_engine_abort

            def _run_abort(_epoch: pv.PolicyEpoch) -> None:
                if on_abort is not None:
                    on_abort()
                if has_engine_abort:
                    self._engine.abort_inflight()

            self._drain_engine(
                epoch,
                on_drain=_run_abort if abort_ran else None,
                check_drained=not abort_ran,
            )

            if needs_weights_resume:
                self._update_memory_occupation((MemoryTag.WEIGHTS,), release=False)

            acks = self._apply_weights(epoch)
            self._barrier.validate_acks(acks, epoch)

            if post_weight_tags:
                self._update_memory_occupation(post_weight_tags, release=False)

            _, inv_acks = self._run_invalidation(epoch)
            self._barrier.validate_invalidation_acks(inv_acks, epoch)

            # Atomically restore SERVING and mark weights valid; re-quarantine on unpause error.
            with self._quarantine_on_failure("recover_from_quarantine", clear_weights_valid=True):
                with self._lock:
                    published_epoch = self._barrier.recover_from_quarantine(
                        epoch,
                        acks=acks,
                        cache_invalidated=True,
                        invalidation_acks=inv_acks,
                    )
                    self._weights_valid = True
                self._unpause_generation("recover_from_quarantine")
                return published_epoch


__all__ = [
    "MemoryResidencySnapshot",
    "MemoryTag",
    "MilesSGLangLifecycleController",
    "SGLangRuntimeAdapter",
    "StaleStateAudit",
]
