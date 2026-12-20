# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unified deterministic TP/CP collectives for Ascend NPUs (HCCL gather-then-fold).

Ascend NPUs lack cross-device IPC staging comparable to CUDA/HIP IPC, so
deterministic reductions gather every rank's input via rank-ordered data
movement (HCCL ``all_gather_into_tensor`` / ``all_gather``) and fold locally
with a declared balanced binary tree over logical rank indices:

- ``fixed_tree_per_add_round_v1``: rounds after every tree add in wire dtype
  (matches CUDA ``ordered_add``, ROCm ``RCCLDeterministicCollective``, and
  ``csrc/ascend/collectives/deterministic_collective_ascend.asc``).
- ``ascend_fixed_tree_fp32_acc_v1``: accumulates all tree levels in FP32 and
  downcasts once at ``final_write``.

Gather-then-fold supports bounded chunked workspace reuse
(``max_workspace_bytes``) so chunked execution is bitwise identical to
unchunked execution.  Accounting/profiling is strictly opt-in
(``enable_accounting=False`` by default) to keep the hot path allocation- and
sync-free.  CP attention ``(out, lse)`` merging delegates to the canonical
:func:`rl_engine.reference.attention.cp_attention.merge_attention_partial_states`.
"""

from __future__ import annotations

import functools
import socket
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import ModuleType, TracebackType
from typing import Any, Literal

import torch
import torch.distributed as dist

from rl_engine.contracts.collectives import (
    SUPPORTED_NESTED_WORLD_SIZES,
    CollectiveBackendCapability,
    CollectiveContractError,
    CollectiveKind,
    CollectiveOrder,
    CollectiveProvenance,
    CollectiveSpec,
    collect_runtime_library_versions,
    dispatch_collective_backend,
    min_gather_workspace_bytes,
)
from rl_engine.reference.attention.cp_attention import (
    AttentionPartialState,
    merge_attention_partial_states,
)

_DEFAULT_MAX_SIZE_BYTES = 64 * 1024 * 1024
_DEFAULT_MAX_WORKSPACE_BYTES = 64 * 1024 * 1024
_REDUCTION_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_INT_SUM_DTYPES = (torch.int32, torch.int64)
_ORDER_FREE_OPS = ("max", "min", "int_sum")
_SIGNATURE_POLICIES = ("always", "first_call", "off")


_P2P_WIRE_TAG_BASE = 1 << 30


class _GroupInitState:
    """Per-process-group initiation ordering state."""

    def __init__(self) -> None:
        # Reentrant so a caller that already owns the per-group ordering lock
        # (e.g. nesting another same-group collective entrypoint on one thread)
        # does not deadlock; different threads still serialize completely.
        self.init_lock = threading.RLock()
        self.next_seq = 1


_GROUP_INIT_STATES_GUARD = threading.Lock()
_GROUP_INIT_STATES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_GROUP_INIT_STATES_STRONG: dict[int, tuple[Any, _GroupInitState]] = {}


def _group_init_state(group: Any) -> _GroupInitState:
    with _GROUP_INIT_STATES_GUARD:
        try:
            state = _GROUP_INIT_STATES.get(group)
        except TypeError:
            key = id(group)
            entry = _GROUP_INIT_STATES_STRONG.get(key)
            if entry is None or entry[0] is not group:
                state = _GroupInitState()
                _GROUP_INIT_STATES_STRONG[key] = (group, state)
            else:
                state = entry[1]
            return state
        if state is None:
            state = _GroupInitState()
            _GROUP_INIT_STATES[group] = state
        return state


def _serialized_on_group(method: Callable[..., Any]) -> Callable[..., Any]:
    """Serialize a same-process-group collective entrypoint on init_lock."""

    @functools.wraps(method)
    def _wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        if int(getattr(self, "world_size", 1)) <= 1:
            return method(self, *args, **kwargs)
        group = self.group if hasattr(self, "group") else self._group
        with _group_init_state(group).init_lock:
            return method(self, *args, **kwargs)

    return _wrapper


def _npu_available() -> bool:
    """Probe torch.npu defensively because it only exists after importing torch_npu."""
    try:
        import torch_npu  # noqa: F401

        return hasattr(torch, "npu") and bool(torch.npu.is_available())
    except Exception:
        return False


def _load_optional_npu_extension() -> ModuleType | None:
    try:
        from rl_engine import _C_npu
    except Exception:
        return None
    required = (
        "deterministic_collective_create",
        "deterministic_collective_destroy",
        "deterministic_collective_stage",
        "deterministic_collective_reduce",
    )
    if any(not hasattr(_C_npu, sym) for sym in required):
        return None
    return _C_npu


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    """Return inclusive-exclusive absolute byte span ``[start, end)``."""
    elem_size = tensor.element_size()
    base = int(tensor.data_ptr())
    if tensor.is_contiguous():
        return base, base + int(tensor.numel()) * elem_size
    min_off = 0
    max_off = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size > 1:
            delta = (size - 1) * stride * elem_size
            if delta < 0:
                min_off += delta
            else:
                max_off += delta
    return base + min_off, base + max_off + elem_size


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True iff ``a`` and ``b`` address overlapping absolute byte ranges."""
    if a.numel() == 0 or b.numel() == 0:
        return False
    if a.device != b.device:
        return False
    a_start, a_end = _tensor_byte_span(a)
    b_start, b_end = _tensor_byte_span(b)
    return a_start < b_end and b_start < a_end


def _is_exact_inplace(input: torch.Tensor, out: torch.Tensor) -> bool:
    return (
        input.device == out.device
        and int(input.data_ptr()) == int(out.data_ptr())
        and input.shape == out.shape
        and input.dtype == out.dtype
        and input.is_contiguous()
        and out.is_contiguous()
    )


def _validate_writable_out_tensor(tensor: torch.Tensor, name: str = "out") -> None:
    """Fail closed before handshake if an in-place write into ``tensor`` would raise."""
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise RuntimeError(
            f"{name} cannot require grad when grad is enabled during an in-place collective write"
        )
    if tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(
            f"{name} is an inference-mode tensor and cannot be written outside inference mode"
        )
    if tensor.numel() > 0 and any(
        st == 0 and sz > 1 for st, sz in zip(tensor.stride(), tensor.shape)
    ):
        raise ValueError(f"{name} cannot be a zero-stride expanded view")


def fixed_tree_reduce_per_add_round(rank_inputs: torch.Tensor) -> torch.Tensor:
    """Balanced rank-tree sum rounding after every add in ``rank_inputs.dtype``."""
    if rank_inputs.dim() < 1:
        raise CollectiveContractError("rank_inputs must have leading rank dimension")
    world_size = int(rank_inputs.size(0))
    if world_size not in SUPPORTED_NESTED_WORLD_SIZES:
        raise CollectiveContractError(
            f"fixed_tree_reduce requires world_size in {SUPPORTED_NESTED_WORLD_SIZES}; "
            f"got {world_size}"
        )
    if rank_inputs.dtype not in _REDUCTION_DTYPES:
        raise CollectiveContractError(
            f"fixed_tree_reduce supports float32/float16/bfloat16; got {rank_inputs.dtype}"
        )
    if world_size == 1:
        return rank_inputs[0].clone()
    work = rank_inputs.clone()
    stride = 1
    while stride < world_size:
        for idx in range(0, world_size, 2 * stride):
            work[idx].add_(work[idx + stride])
        stride *= 2
    return work[0]


def fixed_tree_reduce_fp32_acc(rank_inputs: torch.Tensor) -> torch.Tensor:
    """Balanced rank-tree sum accumulated in FP32 with one final downcast."""
    if rank_inputs.dim() < 1:
        raise CollectiveContractError("rank_inputs must have leading rank dimension")
    world_size = int(rank_inputs.size(0))
    if world_size not in SUPPORTED_NESTED_WORLD_SIZES:
        raise CollectiveContractError(
            f"fixed_tree_reduce requires world_size in {SUPPORTED_NESTED_WORLD_SIZES}; "
            f"got {world_size}"
        )
    if rank_inputs.dtype not in _REDUCTION_DTYPES:
        raise CollectiveContractError(
            f"fixed_tree_reduce supports float32/float16/bfloat16; got {rank_inputs.dtype}"
        )
    out_dtype = rank_inputs.dtype
    if world_size == 1:
        return rank_inputs[0].clone()
    work = rank_inputs.to(torch.float32, copy=True)
    stride = 1
    while stride < world_size:
        for idx in range(0, world_size, 2 * stride):
            work[idx].add_(work[idx + stride])
        stride *= 2
    result = work[0]
    return result if out_dtype == torch.float32 else result.to(out_dtype)


def fixed_tree_reduce(
    rank_inputs: torch.Tensor,
    *,
    order: CollectiveOrder | str = CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
) -> torch.Tensor:
    """Reduce ``[world_size, ...]`` inputs using the explicitly declared tree order."""
    try:
        resolved = CollectiveOrder(order)
    except ValueError as exc:
        raise CollectiveContractError(f"unsupported reduction order: {order!r}") from exc
    if resolved is CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1:
        return fixed_tree_reduce_per_add_round(rank_inputs)
    if resolved is CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1:
        return fixed_tree_reduce_fp32_acc(rank_inputs)
    raise CollectiveContractError(
        f"fixed_tree_reduce only accepts float-sum tree orders; got {resolved.value!r}"
    )


def _validate_cp_partial_shapes(
    out_part: torch.Tensor,
    lse_part: torch.Tensor,
    block_idx: int,
) -> None:
    if isinstance(block_idx, bool) or not isinstance(block_idx, int) or block_idx < 0:
        raise CollectiveContractError(
            f"global_block_index must be a non-negative int; got {block_idx!r}"
        )
    if not isinstance(out_part, torch.Tensor) or not isinstance(lse_part, torch.Tensor):
        raise CollectiveContractError("partial out and lse must be torch.Tensors")
    if out_part.device != lse_part.device:
        raise CollectiveContractError("partial out and lse must be on the same device")
    if lse_part.dtype != torch.float32:
        raise CollectiveContractError(f"CP attention merge requires fp32 lse; got {lse_part.dtype}")
    if out_part.dim() < 2:
        raise CollectiveContractError("partial out must have at least 2 dimensions")
    if lse_part.shape != out_part.shape[:-1]:
        raise CollectiveContractError(
            f"lse shape {tuple(lse_part.shape)} must match out.shape[:-1] "
            f"{tuple(out_part.shape[:-1])}"
        )


def merge_cp_attention_partials_ordered(
    partials: Sequence[tuple[int, torch.Tensor, torch.Tensor]],
    *,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge CP attention ``(global_block_index, out, lse)`` states deterministically.

    Delegates arithmetic to :func:`merge_attention_partial_states` so Ascend CP
    merging shares the exact canonical online-softmax formula with the rest of
    RL-Kernel.  Fully-masked rows (``lse == -inf``) are sanitized via
    ``torch.where`` before merging so ``NaN * 0.0`` cannot poison valid blocks.
    """
    if not partials:
        raise CollectiveContractError("merge_cp_attention_partials_ordered requires >= 1 partial")
    if output_dtype not in _REDUCTION_DTYPES:
        raise CollectiveContractError(
            f"CP attention merge output_dtype must be fp32/fp16/bf16; got {output_dtype}"
        )

    seen_indices: set[int] = set()
    normalized: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    ref_out_shape: tuple[int, ...] | None = None
    ref_device: torch.device | None = None

    for block_idx, out_part, lse_part in partials:
        _validate_cp_partial_shapes(out_part, lse_part, block_idx)
        if block_idx in seen_indices:
            raise CollectiveContractError(f"duplicate global_block_index: {block_idx}")
        seen_indices.add(block_idx)
        if ref_out_shape is None:
            ref_out_shape = tuple(out_part.shape)
            ref_device = out_part.device
        else:
            if tuple(out_part.shape) != ref_out_shape:
                raise CollectiveContractError("all CP attention partials must share shapes")
            if out_part.device != ref_device:
                raise CollectiveContractError("all CP attention partials must share device")
        normalized.append((block_idx, out_part, lse_part))

    normalized.sort(key=lambda item: item[0])

    # Build AttentionPartialState entries in sorted global_block_index order
    # preserving real block indices so gap-free contiguous range checks run,
    # and sanitize masked (-inf LSE) rows so NaN in masked outputs cannot multiply by 0.
    states: list[AttentionPartialState] = []
    for block_idx, out_part, lse_part in normalized:
        out_f32 = out_part.to(torch.float32)
        lse_f32 = lse_part.to(torch.float32)
        masked = torch.isneginf(lse_f32).unsqueeze(-1)
        safe_out = torch.where(masked, torch.zeros_like(out_f32), out_f32)
        states.append(
            AttentionPartialState(
                out=safe_out,
                lse=lse_f32,
                block_start=block_idx,
                block_end=block_idx + 1,
            )
        )

    merged = merge_attention_partial_states(states)
    final_out = merged.out if output_dtype == torch.float32 else merged.out.to(output_dtype)
    return final_out, merged.lse


def _order_free_reduce_dim0(gathered: torch.Tensor, op: str) -> torch.Tensor:
    """Exact order-free reduction along dim 0 with zero-host-sync NaN/zero policy.

    Policy (``propagate_nan_canonical_pos_zero``):
    - ``max`` / ``min`` on floating-point tensors canonicalize ANY winning zero
      (``+0.0`` or ``-0.0``, whether all-zero or mixed with non-zero values) to
      ``+0.0`` and unconditionally propagate ``NaN`` across ranks, making the
      bit pattern invariant to rank permutation without host syncs.
    - ``int_sum`` performs exact modular integer summation for ``int32``/``int64``.
    """
    if op == "int_sum":
        return gathered.sum(dim=0, dtype=gathered.dtype)
    reduced = gathered.max(dim=0).values if op == "max" else gathered.min(dim=0).values
    if gathered.is_floating_point():
        any_nan = torch.isnan(gathered).any(dim=0)
        reduced = torch.where(reduced == 0, torch.zeros_like(reduced), reduced)
        reduced = torch.where(any_nan, torch.full_like(reduced, float("nan")), reduced)
    return reduced


@dataclass(frozen=True)
class CollectiveCallRecord:
    """Opt-in measurement record for one deterministic collective invocation."""

    op_name: str
    order: str
    world_size: int
    dtype: str
    numel: int
    message_bytes: int
    gather_workspace_bytes: int
    chunk_count: int
    chunk_elements: int
    transport_time_ms: float
    collective_time_ms: float
    peak_memory_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "order": self.order,
            "world_size": self.world_size,
            "dtype": self.dtype,
            "numel": self.numel,
            "message_bytes": self.message_bytes,
            "gather_workspace_bytes": self.gather_workspace_bytes,
            "chunk_count": self.chunk_count,
            "chunk_elements": self.chunk_elements,
            "transport_time_ms": round(self.transport_time_ms, 6),
            "collective_time_ms": round(self.collective_time_ms, 6),
            "peak_memory_bytes": self.peak_memory_bytes,
        }


@dataclass
class CollectiveAccounting:
    """Opt-in per-configuration Task 23 measurement and validation ledger."""

    config_name: str = "default"
    tp_world_size: int = 1
    cp_world_size: int = 1
    records: list[CollectiveCallRecord] = field(default_factory=list)
    logprob_validations: list[dict[str, Any]] = field(default_factory=list)

    def record_call(self, record: CollectiveCallRecord) -> None:
        self.records.append(record)

    def record_logprob_validation(
        self,
        *,
        name: str,
        train_logp: torch.Tensor,
        rollout_logp: torch.Tensor,
        threshold: float,
        active_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Record end-to-end logprob parity validation for this TP/CP config."""
        if train_logp.shape != rollout_logp.shape:
            raise CollectiveContractError(
                f"train_logp shape {tuple(train_logp.shape)} != "
                f"rollout_logp shape {tuple(rollout_logp.shape)}"
            )
        diff = (train_logp.to(torch.float32) - rollout_logp.to(torch.float32)).abs()
        if active_mask is not None:
            mask = active_mask.to(dtype=torch.bool, device=diff.device)
            active_tokens = int(mask.sum().item())
            if active_tokens == 0:
                raise CollectiveContractError("zero active tokens is not a valid logprob pass")
            active_diff = diff[mask]
        else:
            active_tokens = int(diff.numel())
            if active_tokens == 0:
                raise CollectiveContractError("zero active tokens is not a valid logprob pass")
            active_diff = diff.reshape(-1)
        max_abs_dlogp = float(active_diff.max().item())
        mean_abs_dlogp = float(active_diff.mean().item())
        entry = {
            "name": name,
            "active_tokens": active_tokens,
            "max_abs_dlogp": max_abs_dlogp,
            "mean_abs_dlogp": mean_abs_dlogp,
            "threshold": float(threshold),
            "passed": max_abs_dlogp <= threshold,
        }
        self.logprob_validations.append(entry)
        return entry

    def reset(self) -> None:
        self.records.clear()
        self.logprob_validations.clear()

    def summary(self) -> dict[str, Any]:
        per_op_counts: dict[str, int] = {}
        for rec in self.records:
            per_op_counts[rec.op_name] = per_op_counts.get(rec.op_name, 0) + 1
        return {
            "config_name": self.config_name,
            "tp_world_size": self.tp_world_size,
            "cp_world_size": self.cp_world_size,
            "call_count": len(self.records),
            "per_op_counts": dict(sorted(per_op_counts.items())),
            "max_gather_workspace_bytes": max(
                (rec.gather_workspace_bytes for rec in self.records),
                default=0,
            ),
            "max_peak_memory_bytes": max(
                (rec.peak_memory_bytes for rec in self.records),
                default=0,
            ),
            "total_transport_time_ms": round(sum(rec.transport_time_ms for rec in self.records), 6),
            "total_collective_time_ms": round(
                sum(rec.collective_time_ms for rec in self.records),
                6,
            ),
            "logprob_validations": list(self.logprob_validations),
        }


class AscendDeterministicCollective:
    """Unified fail-closed Ascend NPU deterministic TP/CP collective.

    Wired into :func:`create_deterministic_collective` and
    :func:`collective_for_group` on Ascend NPUs (mirroring
    :class:`RCCLDeterministicCollective` on ROCm).
    """

    backend_id = "ascend_hccl_gather_fixed_tree"
    transport_only = True
    supports_chunked_gather_fold = True

    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        device: torch.device | str | int | None = None,
        *,
        max_size_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
        max_workspace_bytes: int | None = None,
        reduction_order: CollectiveOrder | str = CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
        verify_signatures: Literal["always", "first_call", "off"] = "always",
        strict: bool = True,
        allow_cpu_simulation: bool = False,
        require_single_node: bool = True,
        enable_accounting: bool = False,
        config_name: str = "ascend_tp_cp",
        tp_world_size: int | None = None,
        cp_world_size: int = 1,
    ) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before collectives")

        self.group = group if group is not None else dist.group.WORLD
        self.rank = int(dist.get_rank(group=self.group))
        self.world_size = int(dist.get_world_size(group=self.group))
        if self.world_size not in SUPPORTED_NESTED_WORLD_SIZES:
            raise ValueError(
                "deterministic collectives require world_size in "
                f"{SUPPORTED_NESTED_WORLD_SIZES}, got {self.world_size}"
            )

        self.strict = bool(strict)
        self.verify_signatures: Any = verify_signatures
        self.allow_cpu_simulation = bool(allow_cpu_simulation)
        self.require_single_node = bool(require_single_node)
        self.enable_accounting = bool(enable_accounting)
        self.max_size_bytes = 0
        self.max_workspace_bytes = 0
        self.reduction_order: Any = None
        self.device: Any = None
        self._is_npu = False
        self._dist_backend = ""

        init_exc: BaseException | None = None
        try:
            if (
                isinstance(max_size_bytes, bool)
                or not isinstance(max_size_bytes, int)
                or max_size_bytes <= 0
            ):
                raise ValueError("max_size_bytes must be a positive integer")
            if max_workspace_bytes is not None and (
                isinstance(max_workspace_bytes, bool)
                or not isinstance(max_workspace_bytes, int)
                or max_workspace_bytes <= 0
            ):
                raise ValueError("max_workspace_bytes must be a positive integer when provided")
            if verify_signatures not in _SIGNATURE_POLICIES:
                raise ValueError(
                    f"verify_signatures must be one of {_SIGNATURE_POLICIES}; "
                    f"got {verify_signatures!r}"
                )
            if self.strict and verify_signatures != "always":
                raise ValueError(
                    "strict=True requires verify_signatures='always' so unilateral local "
                    "validation errors are exchanged across ranks instead of hanging peers; "
                    f"got verify_signatures={verify_signatures!r} (pass strict=False to opt out)"
                )

            try:
                self.reduction_order = CollectiveOrder(reduction_order)
            except ValueError as exc:
                raise CollectiveContractError(
                    f"unsupported reduction_order: {reduction_order!r}"
                ) from exc
            if self.reduction_order not in (
                CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
                CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
            ):
                raise CollectiveContractError(
                    "reduction_order must be fixed_tree_per_add_round_v1 or "
                    f"ascend_fixed_tree_fp32_acc_v1; got {self.reduction_order.value!r}"
                )

            self.max_size_bytes = int(max_size_bytes)
            self.max_workspace_bytes = int(
                max_workspace_bytes
                if max_workspace_bytes is not None
                else min(self.max_size_bytes * self.world_size, _DEFAULT_MAX_WORKSPACE_BYTES)
            )
            # Minimum feasible gather workspace for float16/bfloat16 (2 bytes/elem) is
            # world_size * 2; reject budgets below world_size up front when world_size > 1
            # unless the caller only constructs for world_size == 1.
            if self.world_size > 1 and self.max_workspace_bytes < self.world_size:
                raise ValueError(
                    f"max_workspace_bytes={self.max_workspace_bytes} is smaller than "
                    f"world_size={self.world_size}"
                )
            self.device = self._normalize_device(device)
            self._is_npu = self.device.type == "npu"
            self._dist_backend = str(dist.get_backend(self.group)).lower()
            if self._is_npu and "hccl" not in self._dist_backend:
                raise RuntimeError(
                    "AscendDeterministicCollective on NPU requires an HCCL process group; "
                    f"got backend {self._dist_backend!r}"
                )
        except Exception as exc:
            init_exc = exc

        if self.world_size == 1:
            if init_exc is not None:
                raise init_exc
        else:
            self._exchange_and_validate_meta(init_exc)

        self._lock = threading.Lock()
        self._closed = False
        self._handle = id(self)
        self._workspace: torch.Tensor | None = None
        self._call_index = 0
        # Native AscendC extension state is lazily initialized only when needed.
        self._npu_ext: ModuleType | None = None
        self._npu_ext_probed = False
        self._npu_ext_handle = 0
        self._npu_staging: torch.Tensor | None = None

        self._accounting: CollectiveAccounting | None = (
            CollectiveAccounting(
                config_name=config_name,
                tp_world_size=self.world_size if tp_world_size is None else int(tp_world_size),
                cp_world_size=int(cp_world_size),
            )
            if self.enable_accounting
            else None
        )

    def _normalize_device(self, device: torch.device | str | int | None) -> torch.device:
        if device is None:
            if _npu_available():
                return torch.device("npu", torch.npu.current_device())
            if self.allow_cpu_simulation:
                return torch.device("cpu")
            raise RuntimeError(
                "AscendDeterministicCollective requires an Ascend NPU device "
                "(pass allow_cpu_simulation=True only for CPU reference simulation)"
            )
        if isinstance(device, int):
            if _npu_available():
                normalized = torch.device("npu", device)
            else:
                raise RuntimeError("integer device index requires an available Ascend NPU")
        else:
            normalized = torch.device(device)

        if normalized.type == "npu":
            if not _npu_available():
                raise RuntimeError(
                    "an Ascend NPU device was requested but torch.npu is unavailable"
                )
            current_device = int(torch.npu.current_device())
            if normalized.index is None:
                normalized = torch.device("npu", current_device)
            if normalized.index != current_device:
                raise ValueError(
                    "the collective device must be the current NPU device; call "
                    f"torch.npu.set_device({normalized.index}) first"
                )
            return normalized

        if normalized.type == "cpu":
            if not self.allow_cpu_simulation:
                raise ValueError(
                    "AscendDeterministicCollective rejects CPU device unless "
                    "allow_cpu_simulation=True"
                )
            return normalized

        raise ValueError(
            f"AscendDeterministicCollective requires an NPU device (or CPU simulation), "
            f"got {device!r}"
        )

    def _ensure_npu_native_extension(self, required_bytes: int) -> bool:
        """Lazily initialize _C_npu staging only when native single-chunk reduce runs."""
        if not self._is_npu or required_bytes <= 0:
            return False
        if not self._npu_ext_probed:
            self._npu_ext = _load_optional_npu_extension()
            self._npu_ext_probed = True
        if self._npu_ext is None:
            return False
        chunk_cap = max(1, min(self.max_size_bytes, self.max_workspace_bytes // self.world_size))
        if required_bytes > chunk_cap:
            return False
        if self._npu_ext_handle == 0:
            staging = torch.empty(chunk_cap, dtype=torch.uint8, device=self.device)
            self._npu_ext_handle = int(
                self._npu_ext.deterministic_collective_create(staging, self.world_size, self.rank)
            )
            self._npu_staging = staging
        return True

    @_serialized_on_group
    def _exchange_and_validate_meta(self, init_exc: BaseException | None = None) -> None:
        if self.world_size == 1:
            if init_exc is not None:
                raise init_exc
            return
        local_meta = {
            "capacity": self.max_size_bytes if init_exc is None else None,
            "max_workspace_bytes": self.max_workspace_bytes if init_exc is None else None,
            "reduction_order": (
                self.reduction_order.value
                if isinstance(self.reduction_order, CollectiveOrder)
                else None
            ),
            "strict": self.strict,
            "verify_signatures": self.verify_signatures,
            "hostname": socket.gethostname(),
            "init_error": None if init_exc is None else f"{type(init_exc).__name__}: {init_exc}",
        }
        gathered: list[dict[str, Any] | None] = [None] * self.world_size
        dist.all_gather_object(gathered, local_meta, group=self.group)
        if init_exc is not None:
            raise init_exc
        if any(meta is None for meta in gathered):
            raise RuntimeError("failed to exchange Ascend collective metadata")
        complete = [meta for meta in gathered if meta is not None]
        peer_errors = [
            (r, m["init_error"]) for r, m in enumerate(complete) if m.get("init_error") is not None
        ]
        if peer_errors:
            detail = "; ".join(f"rank {r}: {err}" for r, err in peer_errors)
            raise ValueError(
                f"AscendDeterministicCollective init aborted due to peer error: {detail}"
            )
        if self.require_single_node and len({m["hostname"] for m in complete}) != 1:
            raise ValueError("deterministic collectives require all ranks on one host")
        if {m["capacity"] for m in complete} != {self.max_size_bytes}:
            raise ValueError("all ranks must use the same max_size_bytes")
        if {m["max_workspace_bytes"] for m in complete} != {self.max_workspace_bytes}:
            raise ValueError("all ranks must use the same max_workspace_bytes")
        if {m["reduction_order"] for m in complete} != {self.reduction_order.value}:
            raise ValueError("all ranks must use the same reduction_order")
        if {m["strict"] for m in complete} != {self.strict}:
            raise ValueError("all ranks must use the same strict mode")
        if {m["verify_signatures"] for m in complete} != {self.verify_signatures}:
            raise ValueError("all ranks must use the same verify_signatures policy")

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def workspace_size_bytes(self) -> int:
        ws = self._workspace
        return 0 if ws is None else int(ws.numel())

    @property
    def accounting(self) -> CollectiveAccounting:
        if self._accounting is None:
            raise RuntimeError(
                "accounting is disabled; construct AscendDeterministicCollective with "
                "enable_accounting=True to collect measurements"
            )
        return self._accounting

    def capability(self) -> CollectiveBackendCapability:
        platform = "ascend" if self._is_npu else "cpu_reference"
        return CollectiveBackendCapability(
            backend_id=self.backend_id if self._is_npu else "ascend_cpu_simulation",
            platform=platform,
            supported_world_sizes=SUPPORTED_NESTED_WORLD_SIZES,
            supported_kinds=(
                CollectiveKind.MOVE,
                CollectiveKind.ORDER_FREE,
                CollectiveKind.SUM,
                CollectiveKind.MERGE,
            ),
            supported_orders=(
                CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
                CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
                CollectiveOrder.RANK_ORDERED_GATHER_V1,
                CollectiveOrder.EXACT_ORDER_FREE_V1,
                CollectiveOrder.GLOBAL_BLOCK_INDEX,
            ),
            supported_wire_dtypes=("fp32", "fp16", "bf16", "int32", "int64", "uint8"),
            max_message_bytes=self.max_size_bytes,
            max_workspace_bytes=self.max_workspace_bytes,
            supports_chunked_gather_fold=True,
            supports_multi_node=not self.require_single_node,
            supports_graph_capture=False,
            strict_deterministic=True,
        )

    def provenance(
        self,
        spec: CollectiveSpec,
        *,
        message_bytes: int = 0,
    ) -> CollectiveProvenance:
        cap = self.capability()
        _, prov = dispatch_collective_backend(
            spec,
            (cap,),
            requested_backend=cap.backend_id,
            message_bytes=message_bytes,
            multi_node=not self.require_single_node,
            library_versions=collect_runtime_library_versions(),
        )
        return prov

    # ------------------------------------------------------------------ #
    # Public collectives
    # ------------------------------------------------------------------ #

    @_serialized_on_group
    def all_reduce(
        self,
        input: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        validate_signature: bool = True,
        order: CollectiveOrder | str | None = None,
        spec: CollectiveSpec | None = None,
    ) -> torch.Tensor:
        """Chunked gather-then-fold fixed-tree sum on every rank."""
        self._check_open()
        t0 = time.perf_counter() if self.enable_accounting else 0.0
        local_exc: BaseException | None = None
        resolved_order: CollectiveOrder | None = None
        workspace_budget = self.max_workspace_bytes
        chunk_elements = 0
        payload: tuple[Any, ...] | None = None
        op_label = "all_reduce"

        try:
            if self.strict and not validate_signature:
                raise ValueError(
                    "validate_signature=False is disallowed when strict=True "
                    "(construct with strict=False to opt out of cross-rank handshakes)"
                )
            self._validate_reduction_input(input)
            resolved_order = self._resolve_sum_order(order, spec)
            if spec is not None:
                self._validate_spec(spec, input, CollectiveKind.SUM)
            if out is None:
                out = torch.empty_like(input)
            self._validate_output(out, input, tuple(input.shape))
            workspace_budget = self._effective_workspace_budget(spec)
            if self.world_size > 1 and input.numel() > 0:
                chunk_elements = self._chunk_elements_for(
                    input.element_size(), workspace_budget=workspace_budget
                )
            op_label = f"all_reduce:{resolved_order.value}:ws={workspace_budget}"
            payload = (
                op_label,
                tuple(input.shape),
                str(input.dtype),
                input.numel(),
                input.numel() == 0,
            )
        except Exception as exc:
            local_exc = exc

        if self.world_size == 1:
            if local_exc is not None:
                raise local_exc
            assert resolved_order is not None and out is not None
            if input.numel() > 0 and not _is_exact_inplace(input, out):
                src = input.clone() if _tensors_overlap(input, out) else input
                out.copy_(src)
            if self.enable_accounting:
                self._record_accounting(
                    op_name="all_reduce",
                    order=resolved_order.value,
                    input=input,
                    workspace_bytes=0,
                    chunk_count=1,
                    chunk_elements=input.numel(),
                    transport_time_ms=0.0,
                    collective_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            return out

        with self._lock:
            self._check_open()
            self._exchange_and_check_handshake(
                op_label,
                payload,
                local_exc,
                validate_signature=validate_signature,
            )
            assert resolved_order is not None and out is not None
            if input.numel() == 0:
                if self.enable_accounting:
                    self._record_accounting(
                        op_name="all_reduce",
                        order=resolved_order.value,
                        input=input,
                        workspace_bytes=0,
                        chunk_count=0,
                        chunk_elements=0,
                        transport_time_ms=0.0,
                        collective_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                return out

            needs_snapshot = _tensors_overlap(input, out) and not _is_exact_inplace(input, out)
            src_flat = input.clone().view(-1) if needs_snapshot else input.view(-1)
            out_flat = out.view(-1)
            total_elements = src_flat.numel()
            single_chunk = total_elements <= chunk_elements
            chunk_count = 0
            transport_time_ms = 0.0
            max_ws_used = 0

            for start in range(0, total_elements, chunk_elements):
                if chunk_count > 0:
                    self._sync_compute_stream_before_workspace_reuse()
                end = min(start + chunk_elements, total_elements)
                chunk_in = src_flat[start:end].contiguous()
                t_tr = time.perf_counter() if self.enable_accounting else 0.0
                gathered = self._gather_flat_into_workspace(
                    chunk_in, workspace_budget=workspace_budget
                )
                if self.enable_accounting:
                    transport_time_ms += (time.perf_counter() - t_tr) * 1000.0
                ws_bytes = gathered.numel() * gathered.element_size()
                if ws_bytes > max_ws_used:
                    max_ws_used = ws_bytes
                self._fold_chunk(
                    gathered,
                    out_flat[start:end],
                    resolved_order,
                    allow_native_single_chunk=single_chunk,
                    local_input_for_native=chunk_in if single_chunk else None,
                )
                chunk_count += 1

        if self.enable_accounting:
            self._record_accounting(
                op_name="all_reduce",
                order=resolved_order.value,
                input=input,
                workspace_bytes=max_ws_used,
                chunk_count=chunk_count,
                chunk_elements=min(chunk_elements, total_elements),
                transport_time_ms=transport_time_ms,
                collective_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return out

    @_serialized_on_group
    def reduce_scatter(
        self,
        input: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        validate_signature: bool = True,
        order: CollectiveOrder | str | None = None,
        spec: CollectiveSpec | None = None,
        _count_call: bool = True,
        _already_validated: bool = False,
    ) -> torch.Tensor:
        """Chunked gather-then-fold fixed-tree sum, writing this rank's dim-0 shard."""
        self._check_open()
        t0 = time.perf_counter() if self.enable_accounting else 0.0
        local_exc: BaseException | None = None
        resolved_order: CollectiveOrder | None = None
        workspace_budget = self.max_workspace_bytes
        chunk_elements = 0
        payload: tuple[Any, ...] | None = None
        op_label = "reduce_scatter"

        try:
            if not _already_validated and self.strict and not validate_signature:
                raise ValueError(
                    "validate_signature=False is disallowed when strict=True "
                    "(construct with strict=False to opt out of cross-rank handshakes)"
                )
            self._validate_reduction_input(input)
            if input.dim() == 0:
                raise ValueError("reduce_scatter input must have at least one dimension")
            if input.size(0) % self.world_size != 0:
                raise ValueError(
                    "reduce_scatter input.size(0) must be divisible by "
                    f"world_size={self.world_size}; got {input.size(0)}"
                )
            resolved_order = self._resolve_sum_order(order, spec)
            if spec is not None:
                self._validate_spec(spec, input, CollectiveKind.SUM)
            rows_per_rank = input.size(0) // self.world_size
            output_shape = (rows_per_rank, *input.shape[1:])
            if out is None:
                out = torch.empty(output_shape, dtype=input.dtype, device=input.device)
            self._validate_output(out, input, output_shape)
            workspace_budget = self._effective_workspace_budget(spec)
            if self.world_size > 1 and input.numel() > 0:
                chunk_elements = self._chunk_elements_for(
                    input.element_size(), workspace_budget=workspace_budget
                )
            op_label = f"reduce_scatter:{resolved_order.value}:ws={workspace_budget}"
            payload = (
                op_label,
                tuple(input.shape),
                str(input.dtype),
                input.numel(),
                input.numel() == 0,
            )
        except Exception as exc:
            local_exc = exc

        if self.world_size == 1:
            if local_exc is not None:
                raise local_exc
            assert resolved_order is not None and out is not None
            if input.numel() > 0 and not _is_exact_inplace(input, out):
                src = input.clone() if _tensors_overlap(input, out) else input
                out.copy_(src)
            if self.enable_accounting:
                self._record_accounting(
                    op_name="reduce_scatter",
                    order=resolved_order.value,
                    input=input,
                    workspace_bytes=0,
                    chunk_count=1,
                    chunk_elements=input.numel(),
                    transport_time_ms=0.0,
                    collective_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            return out

        with self._lock:
            self._check_open()
            self._exchange_and_check_handshake(
                op_label,
                payload,
                local_exc,
                validate_signature=validate_signature,
                count_call=_count_call,
                already_validated=_already_validated,
            )
            assert resolved_order is not None and out is not None
            if input.numel() == 0:
                if self.enable_accounting:
                    self._record_accounting(
                        op_name="reduce_scatter",
                        order=resolved_order.value,
                        input=input,
                        workspace_bytes=0,
                        chunk_count=0,
                        chunk_elements=0,
                        transport_time_ms=0.0,
                        collective_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                return out

            src_flat = input.clone().view(-1) if _tensors_overlap(input, out) else input.view(-1)
            out_flat = out.view(-1)
            total_elements = src_flat.numel()
            shard_elements = out_flat.numel()
            my_start = self.rank * shard_elements
            my_end = my_start + shard_elements
            chunk_count = 0
            transport_time_ms = 0.0
            max_ws_used = 0

            for start in range(0, total_elements, chunk_elements):
                if chunk_count > 0:
                    self._sync_compute_stream_before_workspace_reuse()
                end = min(start + chunk_elements, total_elements)
                chunk_in = src_flat[start:end].contiguous()
                t_tr = time.perf_counter() if self.enable_accounting else 0.0
                gathered = self._gather_flat_into_workspace(
                    chunk_in, workspace_budget=workspace_budget
                )
                if self.enable_accounting:
                    transport_time_ms += (time.perf_counter() - t_tr) * 1000.0
                ws_bytes = gathered.numel() * gathered.element_size()
                if ws_bytes > max_ws_used:
                    max_ws_used = ws_bytes

                ov_start = max(start, my_start)
                ov_end = min(end, my_end)
                if ov_start < ov_end:
                    local_sub = gathered[:, ov_start - start : ov_end - start].contiguous()
                    out_sub = out_flat[ov_start - my_start : ov_end - my_start]
                    self._fold_chunk(local_sub, out_sub, resolved_order)
                chunk_count += 1

        if self.enable_accounting:
            self._record_accounting(
                op_name="reduce_scatter",
                order=resolved_order.value,
                input=input,
                workspace_bytes=max_ws_used,
                chunk_count=chunk_count,
                chunk_elements=min(chunk_elements, total_elements),
                transport_time_ms=transport_time_ms,
                collective_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return out

    @_serialized_on_group
    def reduce_scatter_many(
        self,
        inputs: tuple[torch.Tensor, ...] | list[torch.Tensor],
        *,
        outs: tuple[torch.Tensor, ...] | list[torch.Tensor] | None = None,
        validate_signature: bool = True,
        order: CollectiveOrder | str | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Reduce-scatter multiple tensors with atomic cross-rank batch validation."""
        self._check_open()
        local_exc: BaseException | None = None
        inputs_seq: tuple[torch.Tensor, ...] = ()
        outs_seq: tuple[torch.Tensor, ...] | None = None
        resolved_order: CollectiveOrder | None = None
        workspace_budget = self.max_workspace_bytes
        payload: tuple[Any, ...] | None = None
        op_label = "reduce_scatter_many"

        try:
            if self.strict and not validate_signature:
                raise ValueError(
                    "validate_signature=False is disallowed when strict=True "
                    "(construct with strict=False to opt out of cross-rank handshakes)"
                )
            inputs_seq = tuple(inputs)
            if not inputs_seq:
                raise ValueError("reduce_scatter_many requires at least one input")
            if outs is not None:
                outs_seq = tuple(outs)
            resolved_order = self._resolve_sum_order(order, None)
            workspace_budget = self._effective_workspace_budget(None)
            if outs_seq is not None and len(outs_seq) != len(inputs_seq):
                raise ValueError("reduce_scatter_many outs must match the number of inputs")
            for idx, value in enumerate(inputs_seq):
                self._validate_reduction_input(value)
                if value.dim() == 0:
                    raise ValueError("reduce_scatter input must have at least one dimension")
                if value.size(0) % self.world_size != 0:
                    raise ValueError(
                        "reduce_scatter input.size(0) must be divisible by "
                        f"world_size={self.world_size}; got {value.size(0)}"
                    )
                if self.world_size > 1 and value.numel() > 0:
                    self._chunk_elements_for(
                        value.element_size(), workspace_budget=workspace_budget
                    )
                if outs_seq is not None:
                    rows_per_rank = value.size(0) // self.world_size
                    output_shape = (rows_per_rank, *value.shape[1:])
                    self._validate_output(outs_seq[idx], value, output_shape)
            if outs_seq is not None:
                for i in range(len(outs_seq)):
                    for j in range(i + 1, len(outs_seq)):
                        if _tensors_overlap(outs_seq[i], outs_seq[j]):
                            raise ValueError(
                                f"reduce_scatter_many outs[{i}] and outs[{j}] must not overlap"
                            )
            op_label = f"reduce_scatter_many:{resolved_order.value}:ws={workspace_budget}"
            payload = (
                op_label,
                len(inputs_seq),
                tuple((tuple(t.shape), str(t.dtype), t.numel()) for t in inputs_seq),
            )
        except Exception as exc:
            local_exc = exc

        with self._lock:
            self._check_open()
            self._exchange_and_check_handshake(
                op_label,
                payload,
                local_exc,
                validate_signature=validate_signature,
                is_many=True,
            )
        assert resolved_order is not None
        # Clone only inputs whose byte range overlaps a caller-provided output
        # before iteration 0 so writing outs[i] cannot corrupt later inputs[j].
        safe_inputs = (
            tuple(
                inp.clone() if any(_tensors_overlap(inp, out_t) for out_t in outs_seq) else inp
                for inp in inputs_seq
            )
            if outs_seq is not None
            else inputs_seq
        )
        return tuple(
            self.reduce_scatter(
                value,
                out=None if outs_seq is None else outs_seq[idx],
                order=resolved_order,
                _count_call=False,
                _already_validated=True,
            )
            for idx, value in enumerate(safe_inputs)
        )

    @_serialized_on_group
    def all_gather(
        self,
        input: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        validate_signature: bool = True,
        spec: CollectiveSpec | None = None,
        _count_call: bool = True,
        _already_validated: bool = False,
    ) -> torch.Tensor:
        """Bit-exact rank-ordered data movement along dimension 0."""
        self._check_open()
        t0 = time.perf_counter() if self.enable_accounting else 0.0
        local_exc: BaseException | None = None
        payload: tuple[Any, ...] | None = None

        try:
            if not _already_validated and self.strict and not validate_signature:
                raise ValueError(
                    "validate_signature=False is disallowed when strict=True "
                    "(construct with strict=False to opt out of cross-rank handshakes)"
                )
            self._validate_gather_input(input)
            if spec is not None:
                self._validate_spec(spec, input, CollectiveKind.MOVE)
            output_shape = (input.size(0) * self.world_size, *input.shape[1:])
            if out is None:
                out = torch.empty(output_shape, dtype=input.dtype, device=input.device)
            self._validate_output(out, input, output_shape)
            payload = (
                "all_gather",
                tuple(input.shape),
                str(input.dtype),
                input.numel(),
                input.numel() == 0,
            )
        except Exception as exc:
            local_exc = exc

        if self.world_size == 1:
            if local_exc is not None:
                raise local_exc
            assert out is not None
            if input.numel() > 0 and not _is_exact_inplace(input, out):
                src = input.clone() if _tensors_overlap(input, out) else input
                out.copy_(src)
            if self.enable_accounting:
                self._record_accounting(
                    op_name="all_gather",
                    order=CollectiveOrder.RANK_ORDERED_GATHER_V1.value,
                    input=input,
                    workspace_bytes=0,
                    chunk_count=1,
                    chunk_elements=input.numel(),
                    transport_time_ms=0.0,
                    collective_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            return out

        with self._lock:
            self._check_open()
            self._exchange_and_check_handshake(
                "all_gather",
                payload,
                local_exc,
                validate_signature=validate_signature,
                count_call=_count_call,
                already_validated=_already_validated,
            )
            assert out is not None
            if input.numel() == 0:
                if self.enable_accounting:
                    self._record_accounting(
                        op_name="all_gather",
                        order=CollectiveOrder.RANK_ORDERED_GATHER_V1.value,
                        input=input,
                        workspace_bytes=0,
                        chunk_count=0,
                        chunk_elements=0,
                        transport_time_ms=0.0,
                        collective_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                return out
            t_tr = time.perf_counter() if self.enable_accounting else 0.0
            src = input.clone() if _tensors_overlap(input, out) else input
            self._transport_all_gather(src.view(-1), out.view(-1))
            transport_time_ms = (
                (time.perf_counter() - t_tr) * 1000.0 if self.enable_accounting else 0.0
            )

        if self.enable_accounting:
            self._record_accounting(
                op_name="all_gather",
                order=CollectiveOrder.RANK_ORDERED_GATHER_V1.value,
                input=input,
                workspace_bytes=0,
                chunk_count=1,
                chunk_elements=input.numel(),
                transport_time_ms=transport_time_ms,
                collective_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return out

    @_serialized_on_group
    def all_gather_many(
        self,
        inputs: tuple[torch.Tensor, ...] | list[torch.Tensor],
        *,
        outs: tuple[torch.Tensor, ...] | list[torch.Tensor] | None = None,
        validate_signature: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        """Gather several tensors in canonical rank order with atomic batch check."""
        self._check_open()
        local_exc: BaseException | None = None
        inputs_seq: tuple[torch.Tensor, ...] = ()
        outs_seq: tuple[torch.Tensor, ...] | None = None
        payload: tuple[Any, ...] | None = None

        try:
            if self.strict and not validate_signature:
                raise ValueError(
                    "validate_signature=False is disallowed when strict=True "
                    "(construct with strict=False to opt out of cross-rank handshakes)"
                )
            inputs_seq = tuple(inputs)
            if not inputs_seq:
                raise ValueError("all_gather_many requires at least one input")
            if outs is not None:
                outs_seq = tuple(outs)
                if len(outs_seq) != len(inputs_seq):
                    raise ValueError("all_gather_many outs must match the number of inputs")
            for idx, value in enumerate(inputs_seq):
                self._validate_gather_input(value)
                if outs_seq is not None:
                    output_shape = (value.size(0) * self.world_size, *value.shape[1:])
                    self._validate_output(outs_seq[idx], value, output_shape)
            if outs_seq is not None:
                for i in range(len(outs_seq)):
                    for j in range(i + 1, len(outs_seq)):
                        if _tensors_overlap(outs_seq[i], outs_seq[j]):
                            raise ValueError(
                                f"all_gather_many outs[{i}] and outs[{j}] must not overlap"
                            )
            payload = (
                "all_gather_many",
                len(inputs_seq),
                tuple((tuple(t.shape), str(t.dtype), t.numel()) for t in inputs_seq),
            )
        except Exception as exc:
            local_exc = exc

        with self._lock:
            self._check_open()
            self._exchange_and_check_handshake(
                "all_gather_many",
                payload,
                local_exc,
                validate_signature=validate_signature,
                is_many=True,
            )
        safe_inputs = (
            tuple(
                inp.clone() if any(_tensors_overlap(inp, out_t) for out_t in outs_seq) else inp
                for inp in inputs_seq
            )
            if outs_seq is not None
            else inputs_seq
        )
        return tuple(
            self.all_gather(
                value,
                out=None if outs_seq is None else outs_seq[idx],
                _count_call=False,
                _already_validated=True,
            )
            for idx, value in enumerate(safe_inputs)
        )

    @_serialized_on_group
    def all_reduce_order_free(
        self,
        input: torch.Tensor,
        *,
        op: str = "max",
        out: torch.Tensor | None = None,
        validate_signature: bool = True,
        spec: CollectiveSpec | None = None,
    ) -> torch.Tensor:
        """Exact associative reduction (``max``, ``min``, or ``int_sum``)."""
        self._check_open()
        t0 = time.perf_counter() if self.enable_accounting else 0.0
        local_exc: BaseException | None = None
        workspace_budget = self.max_workspace_bytes
        chunk_elements = 0
        payload: tuple[Any, ...] | None = None
        op_label = f"all_reduce_order_free:{op}"

        try:
            if self.strict and not validate_signature:
                raise ValueError(
                    "validate_signature=False is disallowed when strict=True "
                    "(construct with strict=False to opt out of cross-rank handshakes)"
                )
            self._validate_tensor(input)
            if op not in _ORDER_FREE_OPS:
                raise CollectiveContractError(f"op must be one of {_ORDER_FREE_OPS}; got {op!r}")
            if op == "int_sum":
                if input.dtype not in _INT_SUM_DTYPES:
                    raise CollectiveContractError(
                        f"int_sum order-free reduction requires dtype in {_INT_SUM_DTYPES}; "
                        f"got {input.dtype}"
                    )
            elif input.dtype not in (*_REDUCTION_DTYPES, *_INT_SUM_DTYPES):
                raise CollectiveContractError(
                    f"{op} order-free reduction supports fp32/fp16/bf16/int32/int64; "
                    f"got {input.dtype}"
                )
            if spec is not None:
                self._validate_spec(spec, input, CollectiveKind.ORDER_FREE)
            if out is None:
                out = torch.empty_like(input)
            self._validate_output(out, input, tuple(input.shape))
            workspace_budget = self._effective_workspace_budget(spec)
            if self.world_size > 1 and input.numel() > 0:
                chunk_elements = self._chunk_elements_for(
                    input.element_size(), workspace_budget=workspace_budget
                )
            op_label = f"all_reduce_order_free:{op}:ws={workspace_budget}"
            payload = (
                op_label,
                tuple(input.shape),
                str(input.dtype),
                input.numel(),
                input.numel() == 0,
            )
        except Exception as exc:
            local_exc = exc

        if self.world_size == 1:
            if local_exc is not None:
                raise local_exc
            assert out is not None
            if input.numel() > 0 and not _is_exact_inplace(input, out):
                src = input.clone() if _tensors_overlap(input, out) else input
                out.copy_(src)
            if self.enable_accounting:
                self._record_accounting(
                    op_name=f"all_reduce_order_free:{op}",
                    order=CollectiveOrder.EXACT_ORDER_FREE_V1.value,
                    input=input,
                    workspace_bytes=0,
                    chunk_count=1,
                    chunk_elements=input.numel(),
                    transport_time_ms=0.0,
                    collective_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            return out

        with self._lock:
            self._check_open()
            self._exchange_and_check_handshake(
                op_label,
                payload,
                local_exc,
                validate_signature=validate_signature,
            )
            assert out is not None
            if input.numel() == 0:
                if self.enable_accounting:
                    self._record_accounting(
                        op_name=f"all_reduce_order_free:{op}",
                        order=CollectiveOrder.EXACT_ORDER_FREE_V1.value,
                        input=input,
                        workspace_bytes=0,
                        chunk_count=0,
                        chunk_elements=0,
                        transport_time_ms=0.0,
                        collective_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                return out
            needs_snapshot = _tensors_overlap(input, out) and not _is_exact_inplace(input, out)
            src_flat = input.clone().view(-1) if needs_snapshot else input.view(-1)
            out_flat = out.view(-1)
            total_elements = src_flat.numel()
            transport_time_ms = 0.0
            max_ws_used = 0
            chunk_count = 0

            for start in range(0, total_elements, chunk_elements):
                if chunk_count > 0:
                    self._sync_compute_stream_before_workspace_reuse()
                end = min(start + chunk_elements, total_elements)
                t_tr = time.perf_counter() if self.enable_accounting else 0.0
                gathered = self._gather_flat_into_workspace(
                    src_flat[start:end].contiguous(), workspace_budget=workspace_budget
                )
                if self.enable_accounting:
                    transport_time_ms += (time.perf_counter() - t_tr) * 1000.0
                max_ws_used = max(max_ws_used, gathered.numel() * gathered.element_size())
                out_flat[start:end].copy_(_order_free_reduce_dim0(gathered, op))
                chunk_count += 1

        if self.enable_accounting:
            self._record_accounting(
                op_name=f"all_reduce_order_free:{op}",
                order=CollectiveOrder.EXACT_ORDER_FREE_V1.value,
                input=input,
                workspace_bytes=max_ws_used,
                chunk_count=chunk_count,
                chunk_elements=min(chunk_elements, total_elements),
                transport_time_ms=transport_time_ms,
                collective_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return out

    @_serialized_on_group
    def merge_cp_attention_partials(
        self,
        local_out: torch.Tensor,
        local_lse: torch.Tensor,
        global_block_index: int,
        *,
        spec: CollectiveSpec | None = None,
        validate_signature: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather CP rank ``(out, lse)`` partials and merge in ``global_block_index`` order."""
        self._check_open()
        local_exc: BaseException | None = None
        payload: tuple[Any, ...] | None = None

        try:
            if self.strict and not validate_signature:
                raise ValueError(
                    "validate_signature=False is disallowed when strict=True "
                    "(construct with strict=False to opt out of cross-rank handshakes)"
                )
            self._validate_reduction_input(local_out)
            self._validate_tensor(local_lse)
            _validate_cp_partial_shapes(local_out, local_lse, global_block_index)
            if spec is not None:
                self._validate_spec(spec, local_out, CollectiveKind.MERGE)
            payload = (
                "merge_cp_attention_partials",
                tuple(local_out.shape),
                str(local_out.dtype),
                tuple(local_lse.shape),
                str(local_lse.dtype),
            )
        except Exception as exc:
            local_exc = exc

        if self.world_size == 1:
            if local_exc is not None:
                raise local_exc
            return merge_cp_attention_partials_ordered(
                [(global_block_index, local_out, local_lse)],
                output_dtype=local_out.dtype,
            )

        with self._lock:
            self._check_open()
            self._exchange_and_check_handshake(
                "merge_cp_attention_partials",
                payload,
                local_exc,
                validate_signature=validate_signature,
            )

        block_indices: list[int | None] = [None] * self.world_size
        dist.all_gather_object(block_indices, global_block_index, group=self.group)
        if any(idx is None for idx in block_indices):
            raise RuntimeError("failed to exchange CP global_block_index metadata")
        gathered_out = self.all_gather(
            local_out.unsqueeze(0), _count_call=False, _already_validated=True
        )
        gathered_lse = self.all_gather(
            local_lse.unsqueeze(0), _count_call=False, _already_validated=True
        )
        partials = [
            (int(block_indices[r]), gathered_out[r], gathered_lse[r])  # type: ignore[arg-type]
            for r in range(self.world_size)
        ]
        return merge_cp_attention_partials_ordered(partials, output_dtype=local_out.dtype)

    # ------------------------------------------------------------------ #
    # Internal transport & folding
    # ------------------------------------------------------------------ #

    def _effective_workspace_budget(self, spec: CollectiveSpec | None) -> int:
        if spec is not None and spec.max_workspace_bytes is not None:
            return min(self.max_workspace_bytes, spec.max_workspace_bytes)
        return self.max_workspace_bytes

    def _chunk_elements_for(
        self,
        element_size: int,
        *,
        workspace_budget: int | None = None,
    ) -> int:
        """Compute elements per chunk under strict gather workspace budget.

        Minimum feasible gather workspace is ``world_size * element_size``
        (one element per rank).  Fails closed if ``budget`` is smaller.
        """
        budget = self.max_workspace_bytes if workspace_budget is None else workspace_budget
        per_elem_ws = self.world_size * element_size
        chunk_elements = budget // per_elem_ws
        if chunk_elements <= 0:
            raise ValueError(
                f"max_workspace_bytes={budget} is too small for "
                f"world_size={self.world_size} and element_size={element_size} "
                f"(minimum feasible gather workspace is {per_elem_ws} bytes)"
            )
        return chunk_elements

    def _workspace_for(
        self,
        input: torch.Tensor,
        required_elements: int,
        *,
        workspace_budget: int | None = None,
    ) -> torch.Tensor:
        budget = self.max_workspace_bytes if workspace_budget is None else workspace_budget
        required_bytes = required_elements * input.element_size()
        if required_bytes > budget:
            raise ValueError(
                f"internal gather workspace request {required_bytes} exceeds "
                f"max_workspace_bytes={budget}"
            )
        ws = self._workspace
        if ws is None or ws.numel() < required_bytes:
            ws = torch.empty(required_bytes, dtype=torch.uint8, device=self.device)
            self._workspace = ws
        return ws[:required_bytes].view(input.dtype)

    def _sync_compute_stream_before_workspace_reuse(self) -> None:
        """Ensure previous chunk's compute kernel finishes reading _workspace."""
        if self._is_npu:
            torch.npu.current_stream(self.device).synchronize()

    def _gather_flat_into_workspace(
        self,
        chunk_flat: torch.Tensor,
        *,
        workspace_budget: int | None = None,
    ) -> torch.Tensor:
        required = self.world_size * chunk_flat.numel()
        gathered_flat = self._workspace_for(chunk_flat, required, workspace_budget=workspace_budget)
        self._transport_all_gather(chunk_flat, gathered_flat)
        return gathered_flat.reshape(self.world_size, chunk_flat.numel())

    def _transport_all_gather(self, input_flat: torch.Tensor, output_flat: torch.Tensor) -> None:
        if hasattr(dist, "all_gather_into_tensor") and (
            "hccl" in self._dist_backend or "nccl" in self._dist_backend
        ):
            dist.all_gather_into_tensor(output_flat, input_flat, group=self.group)
        else:
            chunks = list(output_flat.reshape(self.world_size, input_flat.numel()).unbind(0))
            dist.all_gather(chunks, input_flat, group=self.group)

    def _fold_chunk(
        self,
        gathered_2d: torch.Tensor,
        out_flat: torch.Tensor,
        order: CollectiveOrder,
        *,
        allow_native_single_chunk: bool = False,
        local_input_for_native: torch.Tensor | None = None,
    ) -> None:
        if (
            allow_native_single_chunk
            and local_input_for_native is not None
            and self._is_npu
            and order is CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1
            and self._ensure_npu_native_extension(
                local_input_for_native.numel() * local_input_for_native.element_size()
            )
            and self._npu_ext is not None
        ):
            self._npu_ext.deterministic_collective_stage(
                self._npu_ext_handle, local_input_for_native
            )
            self._npu_ext.deterministic_collective_reduce(
                self._npu_ext_handle,
                gathered_2d,
                out_flat,
                0,
            )
            return
        reduced = fixed_tree_reduce(gathered_2d, order=order)
        out_flat.copy_(reduced)

    def _resolve_sum_order(
        self,
        order: CollectiveOrder | str | None,
        spec: CollectiveSpec | None,
    ) -> CollectiveOrder:
        if spec is not None:
            resolved = spec.order
            if order is not None and CollectiveOrder(order) is not resolved:
                raise CollectiveContractError(
                    f"explicit order {order!r} conflicts with spec.order {resolved.value!r}"
                )
        elif order is None:
            resolved = self.reduction_order
        else:
            resolved = CollectiveOrder(order)
            if resolved not in (
                CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
                CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
            ):
                raise CollectiveContractError(f"invalid float-sum order: {resolved.value!r}")
        if self.verify_signatures != "always" and resolved is not self.reduction_order:
            raise CollectiveContractError(
                "per-call reduction_order overrides require verify_signatures='always' so all "
                "ranks validate order agreement on every call"
            )
        return resolved

    def _validate_spec(
        self,
        spec: CollectiveSpec,
        input: torch.Tensor,
        expected_kind: CollectiveKind,
    ) -> None:
        if spec.kind is not expected_kind:
            raise CollectiveContractError(
                f"spec.kind={spec.kind.value!r} does not match operation kind "
                f"{expected_kind.value!r}"
            )
        if spec.world_size != self.world_size:
            raise CollectiveContractError(
                f"spec.world_size={spec.world_size} does not match "
                f"group world_size={self.world_size}"
            )
        if spec.max_workspace_bytes is not None and expected_kind in (
            CollectiveKind.SUM,
            CollectiveKind.ORDER_FREE,
        ):
            min_ws = min_gather_workspace_bytes(self.world_size, input.dtype)
            if spec.max_workspace_bytes < min_ws:
                raise ValueError(
                    f"spec.max_workspace_bytes={spec.max_workspace_bytes} is smaller than "
                    f"minimum feasible gather workspace {min_ws} bytes"
                )
        spec.validate_tensors(input, expected_device=self.device)
        self.provenance(spec, message_bytes=input.numel() * input.element_size())

    def _peak_memory_bytes(self) -> int:
        if self._is_npu:
            try:
                return int(torch.npu.max_memory_allocated(self.device))
            except Exception:
                return self.workspace_size_bytes
        return self.workspace_size_bytes

    def _record_accounting(
        self,
        *,
        op_name: str,
        order: str,
        input: torch.Tensor,
        workspace_bytes: int,
        chunk_count: int,
        chunk_elements: int,
        transport_time_ms: float,
        collective_time_ms: float,
    ) -> None:
        if self._accounting is None:
            return
        self._accounting.record_call(
            CollectiveCallRecord(
                op_name=op_name,
                order=order,
                world_size=self.world_size,
                dtype=str(input.dtype),
                numel=int(input.numel()),
                message_bytes=int(input.numel() * input.element_size()),
                gather_workspace_bytes=int(workspace_bytes),
                chunk_count=int(chunk_count),
                chunk_elements=int(chunk_elements),
                transport_time_ms=float(transport_time_ms),
                collective_time_ms=float(collective_time_ms),
                peak_memory_bytes=self._peak_memory_bytes(),
            )
        )

    # ------------------------------------------------------------------ #
    # Validation & lifecycle
    # ------------------------------------------------------------------ #

    def _check_open(self) -> None:
        if getattr(self, "_closed", True):
            raise RuntimeError("deterministic collective is closed")

    def _validate_tensor(self, input: torch.Tensor) -> None:
        if not isinstance(input, torch.Tensor):
            raise TypeError(f"input must be a torch.Tensor, got {type(input)!r}")
        if input.device != self.device:
            raise ValueError(f"input must be on {self.device}, got {input.device}")
        if not input.is_contiguous():
            raise ValueError("input must be contiguous")
        input_bytes = input.numel() * input.element_size()
        if input_bytes > self.max_size_bytes:
            raise ValueError(
                f"input requires {input_bytes} bytes but max_size_bytes={self.max_size_bytes}"
            )

    def _validate_reduction_input(self, input: torch.Tensor) -> None:
        self._validate_tensor(input)
        if input.dtype not in _REDUCTION_DTYPES:
            raise TypeError(
                "deterministic reductions support float32, float16, and bfloat16; "
                f"got {input.dtype}"
            )

    def _validate_gather_input(self, input: torch.Tensor) -> None:
        self._validate_tensor(input)
        if input.dim() == 0:
            raise ValueError("all_gather input must have at least one dimension")

    @staticmethod
    def _validate_output(
        output: torch.Tensor,
        input: torch.Tensor,
        output_shape: tuple[int, ...],
    ) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"out must be a torch.Tensor, got {type(output)!r}")
        if output.device != input.device:
            raise ValueError("out must be on the same device as input")
        if output.dtype != input.dtype:
            raise TypeError("out must have the same dtype as input")
        if tuple(output.shape) != output_shape:
            raise ValueError(f"out must have shape {output_shape}, got {tuple(output.shape)}")
        if not output.is_contiguous():
            raise ValueError("out must be contiguous")
        _validate_writable_out_tensor(output, "out")

    def _exchange_and_check_handshake(
        self,
        op_name: str,
        payload: tuple[Any, ...] | None,
        local_exc: BaseException | None,
        *,
        validate_signature: bool = True,
        count_call: bool = True,
        is_many: bool = False,
        already_validated: bool = False,
    ) -> None:
        """Atomic cross-rank handshake carrying signature payload and local error status.

        Every rank participates in the handshake even when local validation
        failed, then all ranks fail closed together.  This guarantees that a
        unilateral local error cannot leave peers blocked on a stale handshake
        or desynchronize subsequent retries.
        """
        call_idx = self._call_index
        if count_call:
            self._call_index += 1
        should_exchange = (
            self.world_size > 1
            and not already_validated
            and (
                self.strict
                or (
                    validate_signature
                    and (
                        self.verify_signatures == "always"
                        or (self.verify_signatures == "first_call" and call_idx == 0)
                    )
                )
            )
        )
        if not should_exchange:
            if local_exc is not None:
                raise local_exc
            return

        local_error = None if local_exc is None else f"{type(local_exc).__name__}: {local_exc}"
        local_msg = (payload, local_error)
        gathered: list[Any] = [None] * self.world_size
        dist.all_gather_object(gathered, local_msg, group=self.group)

        if local_exc is not None:
            raise local_exc

        peer_errors: list[tuple[int, str]] = []
        peer_payloads: list[Any] = []
        for rank_idx, item in enumerate(gathered):
            if (
                isinstance(item, tuple)
                and len(item) == 2
                and (item[1] is None or isinstance(item[1], str))
            ):
                p_payload, p_err = item
            else:
                p_payload, p_err = item, None
            if p_err is not None:
                peer_errors.append((rank_idx, p_err))
            peer_payloads.append(p_payload)

        if peer_errors:
            detail = "; ".join(f"rank {r}: {err}" for r, err in peer_errors)
            raise ValueError(
                f"collective {op_name} aborted due to peer local validation error: {detail}"
            )
        if any(peer_payload != payload for peer_payload in peer_payloads):
            noun = "tensor sequences" if is_many else "shapes and dtypes"
            raise ValueError(
                f"all ranks must call {op_name} with matching {noun}; got {peer_payloads}"
            )

    def close(self) -> None:
        with self._lock:
            if self._npu_ext is not None and self._npu_ext_handle:
                try:
                    if self._is_npu:
                        torch.npu.synchronize(self.device)
                finally:
                    handle = self._npu_ext_handle
                    self._npu_ext_handle = 0
                    self._npu_ext.deterministic_collective_destroy(handle)
            self._npu_staging = None
            self._workspace = None
            self._call_index = 0
            self._closed = True
            self._handle = 0

    def __enter__(self) -> AscendDeterministicCollective:
        self._check_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ========================================================================== #
# Task 25: HCCL EP Transport Bindings (Send/Recv, All-to-All, Async Events)
# ========================================================================== #


class EPTransportError(RuntimeError):
    """Base fail-closed error for HCCL EP transport bindings."""


class EPTransportCapacityError(EPTransportError):
    """Raised when buffer pool, staging workspace, or in-flight op limits are exceeded."""


class EPTransportUnfinishedAccessError(EPTransportError):
    """Raised when accessing async receive output before completion."""


class EPTransportBufferInUseError(EPTransportError):
    """Raised on premature buffer reuse, release, or aliasing with an in-flight transfer."""


class EPTransportMismatchError(EPTransportError):
    """Raised on cross-rank count-matrix, mode, dtype, shape, tag, or strict mismatch."""


_EP_ERROR_CLASS_MAP: dict[str, type[EPTransportError]] = {
    "EPTransportError": EPTransportError,
    "EPTransportCapacityError": EPTransportCapacityError,
    "EPTransportUnfinishedAccessError": EPTransportUnfinishedAccessError,
    "EPTransportBufferInUseError": EPTransportBufferInUseError,
    "EPTransportMismatchError": EPTransportMismatchError,
}


class EPTransportMode(str, Enum):
    """Wire primitive mode for variable-count EP exchanges."""

    ALL_TO_ALL = "all_to_all"
    P2P = "p2p"


class EPBufferLeaseState(str, Enum):
    """Lifecycle states of an :class:`EPBufferLease`."""

    FREE = "free"
    IN_FLIGHT_SEND = "in_flight_send"
    IN_FLIGHT_RECV = "in_flight_recv"
    READY = "ready"
    RELEASED = "released"


def _require_pos_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise EPTransportError(f"{name} must be a positive integer; got {value!r}")
    return int(value)


def _ep_prefix_sums(counts: Sequence[int]) -> tuple[int, ...]:
    offsets = [0]
    acc = 0
    for c in counts:
        acc += int(c)
        offsets.append(acc)
    return tuple(offsets)


def _spans_overlap(
    a_dev: torch.device,
    a_span: tuple[int, int],
    b_dev: torch.device,
    b_span: tuple[int, int],
) -> bool:
    if a_dev != b_dev:
        return False
    a_start, a_end = a_span
    b_start, b_end = b_span
    if a_start >= a_end or b_start >= b_end:
        return False
    return a_start < b_end and b_start < a_end


class _CPUCompletionEvent:
    """Lightweight completion marker mirroring device Event API on CPU/Gloo."""

    def __init__(self) -> None:
        self._recorded = False

    def record(self, stream: Any = None) -> None:
        del stream
        self._recorded = True

    def query(self) -> bool:
        return self._recorded

    def synchronize(self) -> None:
        return None


def _create_completion_event(device: torch.device) -> Any:
    if device.type == "npu":
        return torch.npu.Event(enable_timing=False)
    if device.type == "cuda":
        return torch.cuda.Event(enable_timing=False)
    return _CPUCompletionEvent()


def _current_device_stream(device: torch.device) -> Any:
    if device.type == "npu":
        return torch.npu.current_stream(device)
    if device.type == "cuda":
        return torch.cuda.current_stream(device)
    return None


def _device_stream_ctx(device: torch.device, stream: Any) -> Any:
    if device.type == "npu":
        return torch.npu.stream(stream)
    if device.type == "cuda":
        return torch.cuda.stream(stream)
    raise EPTransportError(f"device stream context unsupported on {device}")


@dataclass(frozen=True)
class HCCLEPTransportConfig:
    """Immutable configuration for :class:`HCCLEPTransport`."""

    mode: EPTransportMode = EPTransportMode.ALL_TO_ALL
    max_buffer_bytes: int | None = None
    max_inflight_ops: int = 8
    strict: bool = True
    verify_counts: bool = True
    use_dedicated_stream: bool = False
    accounting_history_limit: int = 256

    def __post_init__(self) -> None:
        if not isinstance(self.mode, EPTransportMode):
            try:
                object.__setattr__(self, "mode", EPTransportMode(self.mode))
            except ValueError as exc:
                raise EPTransportError(f"unsupported EPTransportMode: {self.mode!r}") from exc
        if self.max_buffer_bytes is not None:
            if (
                isinstance(self.max_buffer_bytes, bool)
                or not isinstance(self.max_buffer_bytes, int)
                or self.max_buffer_bytes <= 0
            ):
                raise EPTransportCapacityError(
                    "max_buffer_bytes must be a positive integer when provided; "
                    f"got {self.max_buffer_bytes!r}"
                )
        if (
            isinstance(self.max_inflight_ops, bool)
            or not isinstance(self.max_inflight_ops, int)
            or self.max_inflight_ops < 1
        ):
            raise EPTransportCapacityError(
                f"max_inflight_ops must be an integer >= 1; got {self.max_inflight_ops!r}"
            )
        if not isinstance(self.strict, bool):
            raise EPTransportError(f"strict must be a bool; got {self.strict!r}")
        if not isinstance(self.verify_counts, bool):
            raise EPTransportError(f"verify_counts must be a bool; got {self.verify_counts!r}")
        if self.strict and not self.verify_counts:
            raise EPTransportError(
                "strict=True requires verify_counts=True so cross-rank counts are verified "
                "atomically before every transfer"
            )
        if not isinstance(self.use_dedicated_stream, bool):
            raise EPTransportError(
                f"use_dedicated_stream must be a bool; got {self.use_dedicated_stream!r}"
            )
        _require_pos_int("accounting_history_limit", self.accounting_history_limit)


class EPBufferLease:
    """Tracked contiguous buffer lease preventing premature reuse or unfinished access."""

    def __init__(
        self,
        lease_id: int,
        storage: torch.Tensor,
        *,
        pool: EPBufferPool | None = None,
    ) -> None:
        if not isinstance(storage, torch.Tensor) or storage.dtype != torch.uint8:
            raise EPTransportError("EPBufferLease storage must be a contiguous uint8 tensor")
        if storage.dim() != 1 or not storage.is_contiguous():
            raise EPTransportError("EPBufferLease storage must be 1D contiguous")
        self.lease_id = int(lease_id)
        self.capacity_bytes = int(storage.numel())
        self.device = storage.device
        self._storage: torch.Tensor | None = storage
        self._pool = pool
        self._state = EPBufferLeaseState.FREE
        self._owner_transfer_id: int | None = None
        self._active_view: torch.Tensor | None = None
        self._inflight_send_count = 0
        self._release_callbacks: list[Callable[[], None]] = []

    @property
    def state(self) -> EPBufferLeaseState:
        return self._state

    @property
    def owner_transfer_id(self) -> int | None:
        return self._owner_transfer_id

    @property
    def in_flight(self) -> bool:
        return (
            self._state
            in (
                EPBufferLeaseState.IN_FLIGHT_SEND,
                EPBufferLeaseState.IN_FLIGHT_RECV,
            )
            or self._inflight_send_count > 0
        )

    def _pin_in_flight_send(self) -> None:
        if self._state is EPBufferLeaseState.RELEASED or self._storage is None:
            raise EPTransportBufferInUseError(
                f"EPBufferLease {self.lease_id} has already been released"
            )
        self._inflight_send_count += 1

    def _unpin_in_flight_send(self) -> None:
        if self._inflight_send_count > 0:
            self._inflight_send_count -= 1

    def _register_release_callback(self, cb: Callable[[], None]) -> None:
        self._release_callbacks.append(cb)

    def byte_span(self) -> tuple[int, int]:
        if self._storage is None or self.capacity_bytes == 0:
            return (0, 0)
        return _tensor_byte_span(self._storage)

    def view_as(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if self.in_flight:
            raise EPTransportBufferInUseError(
                f"EPBufferLease {self.lease_id} is currently {self._state.value} "
                f"(transfer_id={self._owner_transfer_id})"
            )
        if self._state is EPBufferLeaseState.RELEASED or self._storage is None:
            raise EPTransportBufferInUseError(
                f"EPBufferLease {self.lease_id} has already been released"
            )
        elem_size = torch.empty((), dtype=dtype).element_size()
        numel = 1
        for dim in shape:
            numel *= int(dim)
        req_bytes = numel * elem_size
        if req_bytes > self.capacity_bytes:
            raise EPTransportCapacityError(
                f"EPBufferLease {self.lease_id} capacity {self.capacity_bytes} bytes "
                f"is smaller than required {req_bytes} bytes for shape {shape}, dtype {dtype}"
            )
        if req_bytes == 0:
            return torch.empty(shape, dtype=dtype, device=self.device)
        return self._storage[:req_bytes].view(dtype).reshape(shape)

    @property
    def tensor(self) -> torch.Tensor:
        if self.in_flight:
            raise EPTransportUnfinishedAccessError(
                f"EPBufferLease {self.lease_id} is still {self._state.value}; "
                "wait for transfer completion before reading"
            )
        if self._state is EPBufferLeaseState.RELEASED or self._storage is None:
            raise EPTransportBufferInUseError(
                f"EPBufferLease {self.lease_id} has already been released"
            )
        return self._active_view if self._active_view is not None else self._storage

    def _bind_in_flight(
        self,
        state: EPBufferLeaseState,
        transfer_id: int,
        view: torch.Tensor,
    ) -> None:
        if self._state is not EPBufferLeaseState.FREE:
            raise EPTransportBufferInUseError(
                f"EPBufferLease {self.lease_id} must be FREE to start a transfer; "
                f"got {self._state.value}"
            )
        self._state = state
        self._owner_transfer_id = int(transfer_id)
        self._active_view = view

    def _mark_ready(self) -> None:
        if self._state in (
            EPBufferLeaseState.IN_FLIGHT_SEND,
            EPBufferLeaseState.IN_FLIGHT_RECV,
        ):
            self._state = EPBufferLeaseState.READY

    def release(self) -> None:
        if self.in_flight:
            raise EPTransportBufferInUseError(
                f"cannot release EPBufferLease {self.lease_id} while in flight "
                f"(state={self._state.value}, send_refs={self._inflight_send_count}, "
                f"transfer_id={self._owner_transfer_id})"
            )
        if self._state is EPBufferLeaseState.RELEASED:
            return
        storage = self._storage
        callbacks = list(self._release_callbacks)
        self._release_callbacks.clear()
        self._storage = None
        self._active_view = None
        self._owner_transfer_id = None
        self._state = EPBufferLeaseState.RELEASED
        for cb in callbacks:
            cb()
        if self._pool is not None:
            self._pool._return_lease(self, storage)


class EPBufferPool:
    """Bounded reusable byte-buffer pool with strict lifetime and capacity guards."""

    def __init__(self, device: torch.device | str, max_bytes: int) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise EPTransportCapacityError(
                f"EPBufferPool max_bytes must be a positive integer; got {max_bytes!r}"
            )
        self._device = torch.device(device)
        self._max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._next_lease_id = 1
        self._active_leases: dict[int, EPBufferLease] = {}
        self._free_blocks: list[torch.Tensor] = []
        self._active_bytes = 0
        self._cached_bytes = 0
        self._peak_active_bytes = 0
        self._reused_count = 0
        self._allocated_count = 0

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def active_bytes(self) -> int:
        with self._lock:
            return self._active_bytes

    @property
    def cached_bytes(self) -> int:
        with self._lock:
            return self._cached_bytes

    @property
    def peak_active_bytes(self) -> int:
        with self._lock:
            return self._peak_active_bytes

    @property
    def reused_count(self) -> int:
        with self._lock:
            return self._reused_count

    @property
    def allocated_count(self) -> int:
        with self._lock:
            return self._allocated_count

    def acquire(self, nbytes: int) -> EPBufferLease:
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
            raise EPTransportError(f"nbytes must be a non-negative integer; got {nbytes!r}")
        with self._lock:
            if nbytes == 0:
                storage = torch.empty(0, dtype=torch.uint8, device=self._device)
                lease = EPBufferLease(self._next_lease_id, storage, pool=self)
                self._next_lease_id += 1
                self._active_leases[lease.lease_id] = lease
                return lease

            if self._active_bytes + nbytes > self._max_bytes:
                raise EPTransportCapacityError(
                    f"EPBufferPool capacity exceeded: requested {nbytes} bytes with "
                    f"{self._active_bytes} active bytes (max_bytes={self._max_bytes})"
                )

            best_idx: int | None = None
            best_size: int | None = None
            for idx, block in enumerate(self._free_blocks):
                bsize = int(block.numel())
                if bsize >= nbytes and self._active_bytes + bsize <= self._max_bytes:
                    if best_size is None or bsize < best_size:
                        best_idx = idx
                        best_size = bsize

            if best_idx is not None:
                storage = self._free_blocks.pop(best_idx)
                bsize = int(storage.numel())
                self._cached_bytes -= bsize
                self._reused_count += 1
            else:
                while self._free_blocks and (
                    self._active_bytes + self._cached_bytes + nbytes > self._max_bytes
                ):
                    evicted = self._free_blocks.pop()
                    self._cached_bytes -= int(evicted.numel())
                storage = torch.empty(nbytes, dtype=torch.uint8, device=self._device)
                self._allocated_count += 1

            lease = EPBufferLease(self._next_lease_id, storage, pool=self)
            self._next_lease_id += 1
            self._active_leases[lease.lease_id] = lease
            self._active_bytes += lease.capacity_bytes
            if self._active_bytes > self._peak_active_bytes:
                self._peak_active_bytes = self._active_bytes
            return lease

    def release(self, lease: EPBufferLease) -> None:
        if not isinstance(lease, EPBufferLease):
            raise EPTransportError(f"expected EPBufferLease; got {type(lease)!r}")
        if lease._pool is not self:
            raise EPTransportBufferInUseError(
                f"EPBufferLease {lease.lease_id} does not belong to this EPBufferPool"
            )
        lease.release()

    def _return_lease(self, lease: EPBufferLease, storage: torch.Tensor | None) -> None:
        with self._lock:
            existing = self._active_leases.pop(lease.lease_id, None)
            if existing is None:
                return
            self._active_bytes -= lease.capacity_bytes
            if (
                storage is not None
                and storage.numel() > 0
                and self._active_bytes + self._cached_bytes + int(storage.numel())
                <= self._max_bytes
            ):
                self._free_blocks.append(storage)
                self._cached_bytes += int(storage.numel())

    def _find_overlapping_active_leases(
        self,
        device: torch.device,
        span: tuple[int, int],
    ) -> list[EPBufferLease]:
        if span[0] >= span[1]:
            return []
        with self._lock:
            matched: list[EPBufferLease] = []
            for lease in self._active_leases.values():
                if lease.capacity_bytes > 0 and _spans_overlap(
                    device, span, lease.device, lease.byte_span()
                ):
                    matched.append(lease)
            return matched

    def _has_overlapping_cached_block(
        self,
        device: torch.device,
        span: tuple[int, int],
    ) -> bool:
        if span[0] >= span[1]:
            return False
        with self._lock:
            for block in self._free_blocks:
                if block.numel() > 0 and _spans_overlap(
                    device, span, block.device, _tensor_byte_span(block)
                ):
                    return True
            return False

    def _resolve_recv_buf_lease(self, recv_buf: torch.Tensor) -> EPBufferLease | None:
        """Return the pool lease backing ``recv_buf``, or fail closed on pool aliases.

        Returns ``None`` for external tensors that do not touch pool memory. A view
        contained in one FREE active lease is bound to that lease so the lease cannot be
        released or recycled while the receive is in flight. Overlap with cached free
        blocks, multiple/non-FREE leases, or partial lease overlap is rejected.
        """
        span = _tensor_byte_span(recv_buf)
        if span[0] >= span[1]:
            return None
        device = recv_buf.device
        with self._lock:
            active: list[EPBufferLease] = []
            for lease in self._active_leases.values():
                if lease.capacity_bytes > 0 and _spans_overlap(
                    device, span, lease.device, lease.byte_span()
                ):
                    active.append(lease)
            cached_overlap = any(
                block.numel() > 0
                and _spans_overlap(device, span, block.device, _tensor_byte_span(block))
                for block in self._free_blocks
            )
        if cached_overlap:
            raise EPTransportBufferInUseError(
                "recv_buf aliases cached EPBufferPool storage; pass recv_lease or an "
                "external tensor"
            )
        if not active:
            return None
        if len(active) != 1:
            raise EPTransportBufferInUseError(
                "recv_buf overlaps multiple EPBufferPool leases: "
                f"{[lease.lease_id for lease in active]}"
            )
        lease = active[0]
        if lease.state is not EPBufferLeaseState.FREE:
            raise EPTransportBufferInUseError(
                f"recv_buf aliases EPBufferLease {lease.lease_id} in state "
                f"{lease.state.value}; release it and use recv_lease"
            )
        l_start, l_end = lease.byte_span()
        r_start, r_end = span
        if r_start < l_start or r_end > l_end:
            raise EPTransportBufferInUseError(
                f"recv_buf partially overlaps EPBufferLease {lease.lease_id}; "
                "pass recv_lease instead"
            )
        return lease

    def clear_cache(self) -> None:
        with self._lock:
            self._free_blocks.clear()
            self._cached_bytes = 0

    def close(self) -> None:
        with self._lock:
            inflight = [lid for lid, lease in self._active_leases.items() if lease.in_flight]
            if inflight:
                raise EPTransportBufferInUseError(
                    f"cannot close EPBufferPool with in-flight leases: {inflight}"
                )
            self._free_blocks.clear()
            self._cached_bytes = 0


@dataclass(frozen=True)
class EPTransferRecord:
    """Bounded telemetry entry for one completed EP transfer."""

    transfer_id: int
    mode: str
    send_bytes: int
    recv_bytes: int
    staging_bytes: int
    dtype: str
    trailing_shape: tuple[int, ...]
    sync_ms: float
    tag: str | int | None


@dataclass(frozen=True)
class HCCLEPTransportStats:
    """Point-in-time telemetry snapshot for :class:`HCCLEPTransport`."""

    transfers_launched: int
    transfers_completed: int
    transfers_failed: int
    bytes_sent: int
    bytes_received: int
    active_inflight_ops: int
    active_buffer_bytes: int
    peak_active_buffer_bytes: int
    peak_inflight_ops: int
    total_sync_ms: float
    per_mode_counts: dict[str, int]


class EPTransferHandle:
    """Asynchronous handle guarding receive output and buffer lifetimes until completion."""

    def __init__(
        self,
        *,
        transport: HCCLEPTransport,
        transfer_id: int,
        mode: EPTransportMode,
        send_counts: tuple[int, ...],
        recv_counts: tuple[int, ...],
        dtype: torch.dtype,
        trailing_shape: tuple[int, ...],
        device: torch.device,
        send_bytes: int,
        recv_bytes: int,
        staging_bytes: int,
        tracked_buffer_bytes: int,
        tag: str | int | None,
        recv_tensor: torch.Tensor,
        completion_event: Any,
        comm_stream: Any,
        caller_stream: Any,
        works: list[Any],
        send_refs: list[torch.Tensor],
        staging_refs: list[torch.Tensor],
        recv_lease: EPBufferLease | None = None,
        pinned_send_leases: list[EPBufferLease] | None = None,
        post_wait_fn: Callable[[], None] | None = None,
    ) -> None:
        self._transport = transport
        self.transfer_id = int(transfer_id)
        self.mode = mode
        self.send_counts = send_counts
        self.recv_counts = recv_counts
        self.dtype = dtype
        self.trailing_shape = trailing_shape
        self.device = device
        self.send_bytes = int(send_bytes)
        self.recv_bytes = int(recv_bytes)
        self.staging_bytes = int(staging_bytes)
        self._tracked_buffer_bytes = int(tracked_buffer_bytes)
        self.tag = tag
        self._recv_tensor: torch.Tensor | None = recv_tensor
        self.completion_event = completion_event
        self._comm_stream = comm_stream
        self._caller_stream = caller_stream
        self._wait_stream: Any = None
        self._works = works
        self._send_refs = send_refs
        self._staging_refs = staging_refs
        self._recv_lease = recv_lease
        self._pinned_send_leases: list[EPBufferLease] = (
            list(pinned_send_leases) if pinned_send_leases is not None else []
        )
        self._post_wait_fn = post_wait_fn
        self._event_recorded = False
        self._completed = False
        self._released = False
        self._lock = threading.Lock()
        if self._recv_lease is not None:
            self._recv_lease._register_release_callback(self._on_lease_released)

    def _on_lease_released(self) -> None:
        with self._lock:
            self._released = True
            self._recv_tensor = None
            self._recv_lease = None

    @property
    def output(self) -> torch.Tensor:
        return self.get_output()

    def get_output(self) -> torch.Tensor:
        with self._lock:
            if not self._completed:
                raise EPTransportUnfinishedAccessError(
                    f"transfer {self.transfer_id} is not completed; call wait() before accessing "
                    "output"
                )
            if self._released or self._recv_tensor is None:
                raise EPTransportBufferInUseError(
                    f"transfer {self.transfer_id} output buffer has already been released"
                )
            return self._recv_tensor

    def is_completed(self) -> bool:
        """Return True iff all works and the recorded completion event have finished."""
        with self._lock:
            if self._post_wait_fn is not None:
                return False
            for work in self._works:
                if not (hasattr(work, "is_completed") and bool(work.is_completed())):
                    return False
            if not self._event_recorded:
                return False
            if self.completion_event is not None and hasattr(self.completion_event, "query"):
                try:
                    return bool(self.completion_event.query())
                except Exception:
                    return False
            return self._completed

    def wait(self, stream: Any = None) -> torch.Tensor:
        with self._lock:
            if self._completed:
                if self._released or self._recv_tensor is None:
                    raise EPTransportBufferInUseError(
                        f"transfer {self.transfer_id} output buffer has already been released"
                    )
                if self.device.type in ("npu", "cuda"):
                    target_stream = (
                        stream if stream is not None else _current_device_stream(self.device)
                    )
                    if target_stream is not None and target_stream != self._wait_stream:
                        target_stream.wait_event(self.completion_event)
                        if self._recv_tensor.numel() > 0:
                            self._recv_tensor.record_stream(target_stream)
                return self._recv_tensor

            assert self._recv_tensor is not None
            t0 = time.perf_counter()
            if self.device.type in ("npu", "cuda"):
                wait_stream = (
                    self._comm_stream
                    if self._comm_stream is not None
                    else (
                        self._caller_stream
                        if self._caller_stream is not None
                        else _current_device_stream(self.device)
                    )
                )
                self._wait_stream = wait_stream
                if wait_stream is not None:
                    with _device_stream_ctx(self.device, wait_stream):
                        for work in self._works:
                            work.wait()
                        if self._post_wait_fn is not None:
                            self._post_wait_fn()
                            self._post_wait_fn = None
                        self.completion_event.record(wait_stream)
                        self._event_recorded = True
                else:
                    for work in self._works:
                        work.wait()
                    if self._post_wait_fn is not None:
                        self._post_wait_fn()
                        self._post_wait_fn = None
                    self.completion_event.record()
                    self._event_recorded = True

                target_stream = (
                    stream if stream is not None else _current_device_stream(self.device)
                )
                if target_stream is not None:
                    if target_stream != wait_stream:
                        target_stream.wait_event(self.completion_event)
                        if self._recv_tensor.numel() > 0:
                            self._recv_tensor.record_stream(target_stream)
                else:
                    self.completion_event.synchronize()

                if (
                    self._caller_stream is not None
                    and self._caller_stream != wait_stream
                    and self._caller_stream != target_stream
                ):
                    self._caller_stream.wait_event(self.completion_event)
            else:
                for work in self._works:
                    work.wait()
                if self._post_wait_fn is not None:
                    self._post_wait_fn()
                    self._post_wait_fn = None
                self.completion_event.record()
                self._event_recorded = True

            sync_ms = (time.perf_counter() - t0) * 1000.0
            self._completed = True
            self._works.clear()
            self._send_refs.clear()
            self._staging_refs.clear()
            for send_lease in self._pinned_send_leases:
                send_lease._unpin_in_flight_send()
            self._pinned_send_leases.clear()
            if self._recv_lease is not None:
                self._recv_lease._mark_ready()

            self._transport._complete_transfer(self, sync_ms=sync_ms)
            return self._recv_tensor

    def release(self) -> None:
        with self._lock:
            if not self._completed:
                raise EPTransportBufferInUseError(
                    f"cannot release transfer {self.transfer_id} before wait() completes"
                )
            if self._released:
                return
            lease = self._recv_lease
            if lease is None:
                self._released = True
                self._recv_tensor = None
                return
        # Release outside the handle lock: lease.release() invokes _on_lease_released,
        # which re-enters this handle's lock. On failure (e.g. lease still pinned as an
        # in-flight send), preserve the association so a later release() can retry.
        lease.release()
        with self._lock:
            if not self._released:
                self._released = True
                self._recv_tensor = None
                self._recv_lease = None

    def __enter__(self) -> torch.Tensor:
        return self.wait()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        if self._completed and not self._released:
            self.release()


class HCCLEPTransport:
    """Fail-closed HCCL/Gloo EP transport with send/recv, all-to-all, and buffer safety.

    Implements RL-Kernel issue #563 Task 25 and satisfies Task 24's :class:`EPTransport`
    protocol (:meth:`all_gather_int64` and :meth:`all_to_all_v`).
    """

    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        device: torch.device | str | int | None = None,
        *,
        config: HCCLEPTransportConfig | None = None,
        buffer_pool: EPBufferPool | None = None,
    ) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise EPTransportError("torch.distributed must be initialized before HCCLEPTransport")

        self._group = group if group is not None else dist.group.WORLD
        self._rank = int(dist.get_rank(group=self._group))
        self._world_size = int(dist.get_world_size(group=self._group))
        self._dist_backend = str(dist.get_backend(self._group)).lower()
        self.config = config if config is not None else HCCLEPTransportConfig()
        self._device = self._resolve_device(device)
        self._is_npu = self._device.type == "npu"

        if self._is_npu and "hccl" not in self._dist_backend:
            raise EPTransportError(
                "HCCLEPTransport on NPU requires an HCCL process group; "
                f"got backend {self._dist_backend!r}"
            )
        if buffer_pool is not None:
            if not isinstance(buffer_pool, EPBufferPool):
                raise EPTransportError(
                    f"buffer_pool must be an EPBufferPool; got {type(buffer_pool)!r}"
                )
            if buffer_pool.device != self._device:
                raise EPTransportError(
                    f"buffer_pool device ({buffer_pool.device}) != transport device "
                    f"({self._device})"
                )
        self._buffer_pool = buffer_pool

        self._comm_stream: Any = None
        if self.config.use_dedicated_stream:
            if self._device.type == "npu":
                self._comm_stream = torch.npu.Stream(device=self._device)
            elif self._device.type == "cuda":
                self._comm_stream = torch.cuda.Stream(device=self._device)

        self._lock = threading.Lock()
        self._next_transfer_id = 1
        self._inflight_handles: dict[int, EPTransferHandle] = {}
        self._inflight_send_spans: dict[int, list[tuple[torch.device, tuple[int, int]]]] = {}
        self._inflight_recv_spans: dict[int, list[tuple[torch.device, tuple[int, int]]]] = {}
        self._pending_send_spans: dict[int, list[tuple[torch.device, tuple[int, int]]]] = {}
        self._pending_recv_spans: dict[int, list[tuple[torch.device, tuple[int, int]]]] = {}
        self._reserved_ops = 0
        self._reserved_bytes = 0
        self._poisoned = False
        self._poison_reason: str | None = None
        self._quarantined_ops: list[tuple[Any, ...]] = []
        self._active_buffer_bytes = 0
        self._peak_active_buffer_bytes = 0
        self._peak_inflight_ops = 0
        self._transfers_launched = 0
        self._transfers_completed = 0
        self._transfers_failed = 0
        self._bytes_sent = 0
        self._bytes_received = 0
        self._total_sync_ms = 0.0
        self._per_mode_counts: dict[str, int] = {
            EPTransportMode.ALL_TO_ALL.value: 0,
            EPTransportMode.P2P.value: 0,
        }
        self._history: deque[EPTransferRecord] = deque(maxlen=self.config.accounting_history_limit)

    def _resolve_device(self, device: torch.device | str | int | None) -> torch.device:
        if device is None:
            if "hccl" in self._dist_backend:
                if not _npu_available():
                    raise EPTransportError("HCCL backend requested but torch.npu is unavailable")
                return torch.device("npu", int(torch.npu.current_device()))
            if "nccl" in self._dist_backend and torch.cuda.is_available():
                return torch.device("cuda", int(torch.cuda.current_device()))
            return torch.device("cpu")
        if isinstance(device, int):
            if "hccl" in self._dist_backend:
                if not _npu_available():
                    raise EPTransportError("integer NPU device index requires torch.npu")
                return torch.device("npu", device)
            if "nccl" in self._dist_backend and torch.cuda.is_available():
                return torch.device("cuda", device)
            raise EPTransportError(f"integer device index unsupported for {self._dist_backend!r}")
        normalized = torch.device(device)
        if normalized.type == "npu":
            if not _npu_available():
                raise EPTransportError("NPU device requested but torch.npu is unavailable")
            if normalized.index is None:
                return torch.device("npu", int(torch.npu.current_device()))
        return normalized

    @property
    def backend_id(self) -> str:
        return f"hccl_ep_{self._dist_backend}_{self.config.mode.value}"

    @property
    def group(self) -> dist.ProcessGroup:
        return self._group

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def comm_stream(self) -> Any:
        return self._comm_stream

    @property
    def buffer_pool(self) -> EPBufferPool | None:
        return self._buffer_pool

    @property
    def poisoned(self) -> bool:
        with self._lock:
            return self._poisoned

    def stats(self) -> HCCLEPTransportStats:
        with self._lock:
            return HCCLEPTransportStats(
                transfers_launched=self._transfers_launched,
                transfers_completed=self._transfers_completed,
                transfers_failed=self._transfers_failed,
                bytes_sent=self._bytes_sent,
                bytes_received=self._bytes_received,
                active_inflight_ops=len(self._inflight_handles),
                active_buffer_bytes=self._active_buffer_bytes,
                peak_active_buffer_bytes=self._peak_active_buffer_bytes,
                peak_inflight_ops=self._peak_inflight_ops,
                total_sync_ms=round(self._total_sync_ms, 6),
                per_mode_counts=dict(self._per_mode_counts),
            )

    def overlap_preflight_snapshot(self) -> tuple[bool, str | None, int, int, int, int | None]:
        """Return live transport state under lock for overlap pre-phase validation.

        Returns ``(poisoned, poison_reason, active_ops, active_bytes,
        max_inflight_ops, max_buffer_bytes)``.
        """
        with self._lock:
            active_ops = len(self._inflight_handles) + self._reserved_ops
            active_bytes = self._active_buffer_bytes + self._reserved_bytes
            return (
                self._poisoned,
                self._poison_reason,
                active_ops,
                active_bytes,
                self.config.max_inflight_ops,
                self.config.max_buffer_bytes,
            )

    def _poison_fail_closed(self, reason: str) -> None:
        """Mark transport poisoned so no subsequent collective can reuse a broken state."""
        with self._lock:
            if not self._poisoned:
                self._poisoned = True
                self._poison_reason = reason

    def recent_transfers(self) -> tuple[EPTransferRecord, ...]:
        with self._lock:
            return tuple(self._history)

    # ------------------------------------------------------------------ #
    # Task 24 EPTransport protocol compatibility
    # ------------------------------------------------------------------ #

    def all_gather_object(self, obj: Any) -> list[Any]:
        if self._world_size == 1:
            return [obj]
        with _group_init_state(self._group).init_lock:
            gathered: list[Any] = [None] * self._world_size
            dist.all_gather_object(gathered, obj, group=self._group)
            return gathered

    def all_gather_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        if self._world_size <= 1:
            return self._all_gather_int64_impl(local_vec)
        with _group_init_state(self._group).init_lock:
            return self._all_gather_int64_impl(local_vec)

    def _all_gather_int64_impl(self, local_vec: torch.Tensor) -> torch.Tensor:
        local_exc: EPTransportError | None = None
        src_device: torch.device | None = None
        send: torch.Tensor | None = None
        gathered: list[torch.Tensor] | None = None
        vec_len: int | None = None

        try:
            with self._lock:
                if self._poisoned:
                    raise EPTransportError(f"HCCLEPTransport is poisoned: {self._poison_reason}")
            if not isinstance(local_vec, torch.Tensor):
                raise EPTransportError(
                    f"all_gather_int64 expects a 1D torch.int64 tensor; got {type(local_vec)!r}"
                )
            if local_vec.device.type == "meta":
                raise EPTransportError("all_gather_int64 does not support meta tensors")
            if local_vec.ndim != 1:
                raise EPTransportError(
                    f"all_gather_int64 expects a 1D torch.int64 tensor; got ndim={local_vec.ndim}"
                )
            if local_vec.dtype != torch.int64:
                raise EPTransportError(
                    f"all_gather_int64 expects torch.int64; got {local_vec.dtype}"
                )
            src_device = local_vec.device
            vec_len = int(local_vec.numel())
            with self._lock:
                self._check_inflight_collisions_locked(
                    local_vec, None, None, send_label="all_gather_int64 input"
                )
            send = local_vec.to(device=self._device, dtype=torch.int64).contiguous()
            if self._world_size > 1:
                # Prepare output storage before the cross-rank metadata handshake so a
                # unilateral allocation failure aborts every rank atomically.
                gathered = [torch.empty_like(send) for _ in range(self._world_size)]
        except EPTransportError as exc:
            local_exc = exc
        except Exception as exc:
            local_exc = EPTransportError(str(exc))

        if self._world_size > 1:
            local_msg = (
                self._rank,
                None if local_exc is None else type(local_exc).__name__,
                None if local_exc is None else str(local_exc),
                vec_len,
            )
            gathered_meta: list[Any] = [None] * self._world_size
            dist.all_gather_object(gathered_meta, local_msg, group=self._group)
            if local_exc is not None:
                with self._lock:
                    self._transfers_failed += 1
                raise local_exc
            peer_errors = [
                (int(item[0]), str(item[1]), str(item[2]))
                for item in gathered_meta
                if item[1] is not None
            ]
            if peer_errors:
                with self._lock:
                    self._transfers_failed += 1
                detail = "; ".join(f"rank {r}: {cls}: {msg}" for r, cls, msg in peer_errors)
                err_type = _EP_ERROR_CLASS_MAP.get(peer_errors[0][1], EPTransportError)
                raise err_type(f"all_gather_int64 aborted due to peer error: {detail}")
            lengths = {int(item[3]) for item in gathered_meta}
            if len(lengths) != 1:
                with self._lock:
                    self._transfers_failed += 1
                raise EPTransportMismatchError(
                    f"Cross-rank all_gather_int64 length mismatch: {sorted(lengths)}"
                )
        elif local_exc is not None:
            with self._lock:
                self._transfers_failed += 1
            raise local_exc

        assert send is not None and src_device is not None
        if self._world_size == 1:
            return send.unsqueeze(0).to(device=src_device)
        assert gathered is not None
        dist.all_gather(gathered, send, group=self._group)
        return torch.stack(gathered, dim=0).to(device=src_device)

    @_serialized_on_group
    def all_gather_handshake_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        """Fast fixed-length int64 handshake exchange, returning CPU gathered rows.

        Used by the Task 27 overlap wrapper after its fixed-size EP handshake metadata
        has been validated on every rank. Skips the per-call ``all_gather_object``
        prologue because every rank is contractually sending the same fixed-length
        int64 vector built by ``_make_handshake_vector``.
        """
        with self._lock:
            if self._poisoned:
                raise EPTransportError(f"HCCLEPTransport is poisoned: {self._poison_reason}")
        if (
            not isinstance(local_vec, torch.Tensor)
            or local_vec.ndim != 1
            or local_vec.dtype != torch.int64
            or local_vec.numel() < 1
        ):
            raise EPTransportError("all_gather_handshake_int64 expects a non-empty 1D int64 tensor")
        with self._lock:
            self._check_inflight_collisions_locked(
                local_vec, None, None, send_label="all_gather_int64 input"
            )
        send = local_vec.to(device=self._device, dtype=torch.int64).contiguous()
        if self._world_size == 1:
            return send.unsqueeze(0).to("cpu")
        gathered = [torch.empty_like(send) for _ in range(self._world_size)]
        dist.all_gather(gathered, send, group=self._group)
        return torch.stack(gathered, dim=0).to("cpu")

    def all_to_all_v(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
    ) -> torch.Tensor:
        """Task 24 ``EPTransport.all_to_all_v`` entry point (sync, 0-numel-safe)."""
        src_device = (
            send_buf.device
            if isinstance(send_buf, torch.Tensor) and send_buf.device.type != "meta"
            else self._device
        )
        handle = self._launch_exchange_async(
            send_buf,
            send_counts,
            recv_counts,
            mode=self.config.mode,
            _allow_stage_send=True,
        )
        out = handle.wait()
        return out if out.device == src_device else out.to(device=src_device)

    # ------------------------------------------------------------------ #
    # Public async & sync transfer APIs
    # ------------------------------------------------------------------ #

    def all_to_all_async(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int] | torch.Tensor,
        recv_counts: Sequence[int] | torch.Tensor,
        *,
        recv_buf: torch.Tensor | None = None,
        recv_lease: EPBufferLease | None = None,
        tag: str | int | None = None,
    ) -> EPTransferHandle:
        return self._launch_exchange_async(
            send_buf,
            send_counts,
            recv_counts,
            mode=EPTransportMode.ALL_TO_ALL,
            recv_buf=recv_buf,
            recv_lease=recv_lease,
            tag=tag,
        )

    def all_to_all_async_trusted(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int] | torch.Tensor,
        recv_counts: Sequence[int] | torch.Tensor,
        *,
        pad_all: bool = False,
        recv_buf: torch.Tensor | None = None,
        recv_lease: EPBufferLease | None = None,
        tag: str | int | None = None,
        padded_send_buf: torch.Tensor | None = None,
        padded_recv_buf: torch.Tensor | None = None,
    ) -> EPTransferHandle:
        """Async all-to-all for a caller-validated chunk sequence (Task 27 overlap).

        Skips the per-launch cross-rank metadata and memory-preparation handshakes and
        relies on the caller's fixed-length cross-rank validation (plan/counts/config/
        topology/order/capacity/pre-allocation) performed before submitting the chunk
        sequence. ``pad_all`` must be identical on every rank and True exactly when any
        peer split in this call is zero, so zero-split padding stays globally consistent.
        All ranks must launch the same chunk sequence in the same order. If an unexpected
        local error occurs on ``world_size > 1``, the transport poisons itself fail-closed.
        """
        if not isinstance(pad_all, bool):
            raise EPTransportError(f"pad_all must be a bool; got {pad_all!r}")
        return self._launch_exchange_async(
            send_buf,
            send_counts,
            recv_counts,
            mode=EPTransportMode.ALL_TO_ALL,
            recv_buf=recv_buf,
            recv_lease=recv_lease,
            tag=tag,
            _trusted=True,
            _trusted_pad_all=pad_all,
            _trusted_padded_send=padded_send_buf,
            _trusted_padded_recv=padded_recv_buf,
        )

    def all_to_all(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int] | torch.Tensor,
        recv_counts: Sequence[int] | torch.Tensor,
        *,
        recv_buf: torch.Tensor | None = None,
        recv_lease: EPBufferLease | None = None,
        tag: str | int | None = None,
        stream: Any = None,
    ) -> torch.Tensor:
        handle = self.all_to_all_async(
            send_buf,
            send_counts,
            recv_counts,
            recv_buf=recv_buf,
            recv_lease=recv_lease,
            tag=tag,
        )
        return handle.wait(stream=stream)

    def p2p_exchange_async(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int] | torch.Tensor,
        recv_counts: Sequence[int] | torch.Tensor,
        *,
        recv_buf: torch.Tensor | None = None,
        recv_lease: EPBufferLease | None = None,
        tag: str | int | None = None,
    ) -> EPTransferHandle:
        return self._launch_exchange_async(
            send_buf,
            send_counts,
            recv_counts,
            mode=EPTransportMode.P2P,
            recv_buf=recv_buf,
            recv_lease=recv_lease,
            tag=tag,
        )

    def p2p_exchange(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int] | torch.Tensor,
        recv_counts: Sequence[int] | torch.Tensor,
        *,
        recv_buf: torch.Tensor | None = None,
        recv_lease: EPBufferLease | None = None,
        tag: str | int | None = None,
        stream: Any = None,
    ) -> torch.Tensor:
        handle = self.p2p_exchange_async(
            send_buf,
            send_counts,
            recv_counts,
            recv_buf=recv_buf,
            recv_lease=recv_lease,
            tag=tag,
        )
        return handle.wait(stream=stream)

    def exchange_async(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int] | torch.Tensor,
        recv_counts: Sequence[int] | torch.Tensor,
        *,
        mode: EPTransportMode | str | None = None,
        recv_buf: torch.Tensor | None = None,
        recv_lease: EPBufferLease | None = None,
        tag: str | int | None = None,
    ) -> EPTransferHandle:
        return self._launch_exchange_async(
            send_buf,
            send_counts,
            recv_counts,
            mode=self.config.mode if mode is None else mode,
            recv_buf=recv_buf,
            recv_lease=recv_lease,
            tag=tag,
        )

    def exchange(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int] | torch.Tensor,
        recv_counts: Sequence[int] | torch.Tensor,
        *,
        mode: EPTransportMode | str | None = None,
        recv_buf: torch.Tensor | None = None,
        recv_lease: EPBufferLease | None = None,
        tag: str | int | None = None,
        stream: Any = None,
    ) -> torch.Tensor:
        handle = self.exchange_async(
            send_buf,
            send_counts,
            recv_counts,
            mode=mode,
            recv_buf=recv_buf,
            recv_lease=recv_lease,
            tag=tag,
        )
        return handle.wait(stream=stream)

    # ------------------------------------------------------------------ #
    # Internal validation, atomic handshake, and launch
    # ------------------------------------------------------------------ #

    def _parse_counts(self, name: str, counts: Sequence[int] | torch.Tensor) -> tuple[int, ...]:
        if isinstance(counts, torch.Tensor):
            if counts.ndim != 1 or counts.dtype not in (torch.int32, torch.int64):
                raise EPTransportError(
                    f"{name} tensor must be 1D int32/int64; got shape={tuple(counts.shape)}, "
                    f"dtype={counts.dtype}"
                )
            raw_list = [int(v) for v in counts.detach().to("cpu").tolist()]
        elif isinstance(counts, (str, bytes)) or not isinstance(counts, Sequence):
            raise EPTransportError(f"{name} must be a sequence of ints or 1D int tensor")
        else:
            raw_list = []
            for idx, v in enumerate(counts):
                if isinstance(v, bool) or not isinstance(v, int):
                    raise EPTransportError(
                        f"{name}[{idx}] must be an int (got {type(v).__name__}: {v!r})"
                    )
                raw_list.append(int(v))

        if len(raw_list) != self._world_size:
            raise EPTransportError(
                f"{name} length ({len(raw_list)}) must equal world_size ({self._world_size})"
            )
        if any(v < 0 for v in raw_list):
            raise EPTransportError(f"{name} must be non-negative; got {raw_list}")
        return tuple(raw_list)

    def _check_inflight_collisions_locked(
        self,
        send_buf: torch.Tensor,
        recv_candidate: torch.Tensor | None,
        recv_lease: EPBufferLease | None,
        *,
        send_label: str = "send_buf",
    ) -> None:
        if send_buf.numel() > 0:
            s_span = _tensor_byte_span(send_buf)
            for span_map, label in (
                (self._inflight_recv_spans, "in-flight"),
                (self._pending_recv_spans, "pending"),
            ):
                for tid, spans in span_map.items():
                    for dev, r_span in spans:
                        if _spans_overlap(send_buf.device, s_span, dev, r_span):
                            raise EPTransportBufferInUseError(
                                f"{send_label} overlaps {label} receive buffer of transfer {tid}"
                            )

        recv_check_dev: torch.device | None = None
        recv_check_span: tuple[int, int] | None = None
        if recv_lease is not None and recv_lease.capacity_bytes > 0:
            recv_check_dev = recv_lease.device
            recv_check_span = recv_lease.byte_span()
        elif recv_candidate is not None and recv_candidate.numel() > 0:
            recv_check_dev = recv_candidate.device
            recv_check_span = _tensor_byte_span(recv_candidate)

        if recv_check_dev is not None and recv_check_span is not None:
            for span_map, label, kind in (
                (self._inflight_send_spans, "in-flight", "send"),
                (self._pending_send_spans, "pending", "send"),
                (self._inflight_recv_spans, "in-flight", "receive"),
                (self._pending_recv_spans, "pending", "receive"),
            ):
                for tid, spans in span_map.items():
                    for dev, s_span in spans:
                        if _spans_overlap(recv_check_dev, recv_check_span, dev, s_span):
                            raise EPTransportBufferInUseError(
                                f"recv buffer overlaps {label} {kind} buffer of transfer {tid}"
                            )

    def _launch_exchange_async(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int] | torch.Tensor,
        recv_counts: Sequence[int] | torch.Tensor,
        *,
        mode: EPTransportMode | str,
        recv_buf: torch.Tensor | None = None,
        recv_lease: EPBufferLease | None = None,
        tag: str | int | None = None,
        _allow_stage_send: bool = False,
        _trusted: bool = False,
        _trusted_pad_all: bool = False,
        _trusted_padded_send: torch.Tensor | None = None,
        _trusted_padded_recv: torch.Tensor | None = None,
    ) -> EPTransferHandle:
        if self._world_size <= 1:
            return self._launch_exchange_async_impl(
                send_buf,
                send_counts,
                recv_counts,
                mode=mode,
                recv_buf=recv_buf,
                recv_lease=recv_lease,
                tag=tag,
                _allow_stage_send=_allow_stage_send,
                _trusted=_trusted,
                _trusted_pad_all=_trusted_pad_all,
                _trusted_padded_send=_trusted_padded_send,
                _trusted_padded_recv=_trusted_padded_recv,
            )
        state = _group_init_state(self._group)
        state.init_lock.acquire()
        try:
            order_seq = state.next_seq
            state.next_seq += 1
            return self._launch_exchange_async_impl(
                send_buf,
                send_counts,
                recv_counts,
                mode=mode,
                recv_buf=recv_buf,
                recv_lease=recv_lease,
                tag=tag,
                _allow_stage_send=_allow_stage_send,
                order_seq=order_seq,
                p2p_tags_supported=("gloo" in self._dist_backend),
                _trusted=_trusted,
                _trusted_pad_all=_trusted_pad_all,
                _trusted_padded_send=_trusted_padded_send,
                _trusted_padded_recv=_trusted_padded_recv,
            )
        finally:
            state.init_lock.release()

    def _launch_exchange_async_impl(
        self,
        send_buf: torch.Tensor,
        send_counts: Sequence[int] | torch.Tensor,
        recv_counts: Sequence[int] | torch.Tensor,
        *,
        mode: EPTransportMode | str,
        recv_buf: torch.Tensor | None = None,
        recv_lease: EPBufferLease | None = None,
        tag: str | int | None = None,
        _allow_stage_send: bool = False,
        order_seq: int = 0,
        p2p_tags_supported: bool = False,
        _trusted: bool = False,
        _trusted_pad_all: bool = False,
        _trusted_padded_send: torch.Tensor | None = None,
        _trusted_padded_recv: torch.Tensor | None = None,
    ) -> EPTransferHandle:
        local_exc: EPTransportError | None = None
        resolved_mode: EPTransportMode | None = None
        s_counts: tuple[int, ...] | None = None
        r_counts: tuple[int, ...] | None = None
        trailing_shape: tuple[int, ...] | None = None
        dtype_str: str | None = None
        send_bytes = 0
        recv_bytes = 0
        row_bytes = 0
        safe_tag: str | int | None = None
        reserved_op = False
        reserved_bytes = 0
        transfer_id = -1
        pending_spans_reserved = False
        pinned_send_leases: list[EPBufferLease] = []
        lease_bound = False
        bound_state = False
        tracked_buffer_bytes = 0
        recv_lease_from_recv_buf = False
        input_staging_bytes = 0
        effective_send_buf: torch.Tensor | None = None
        prepared_recv_tensor: torch.Tensor | None = None
        completion_event: Any = None
        caller_stream: Any = None

        def _release_reserved_bytes_locked() -> None:
            nonlocal reserved_bytes
            if reserved_bytes:
                self._reserved_bytes = max(0, self._reserved_bytes - reserved_bytes)
                reserved_bytes = 0

        def _release_reservation_locked() -> None:
            nonlocal reserved_op
            _release_reserved_bytes_locked()
            if reserved_op:
                self._reserved_ops = max(0, self._reserved_ops - 1)
                reserved_op = False

        def _drop_pending_spans_locked() -> None:
            nonlocal pending_spans_reserved
            if pending_spans_reserved and transfer_id >= 0:
                self._pending_send_spans.pop(transfer_id, None)
                self._pending_recv_spans.pop(transfer_id, None)
            pending_spans_reserved = False

        def _rollback_attempt() -> None:
            nonlocal bound_state, lease_bound
            with self._lock:
                _release_reservation_locked()
                _drop_pending_spans_locked()
                if bound_state:
                    self._inflight_send_spans.pop(transfer_id, None)
                    self._inflight_recv_spans.pop(transfer_id, None)
                    self._active_buffer_bytes = max(
                        0, self._active_buffer_bytes - tracked_buffer_bytes
                    )
                if lease_bound and recv_lease is not None:
                    recv_lease._state = EPBufferLeaseState.FREE
                    recv_lease._owner_transfer_id = None
                    recv_lease._active_view = None
                self._transfers_failed += 1
                bound_state = False
                lease_bound = False
            for send_lease in pinned_send_leases:
                send_lease._unpin_in_flight_send()
            pinned_send_leases.clear()

        try:
            with self._lock:
                if self._poisoned:
                    raise EPTransportError(f"HCCLEPTransport is poisoned: {self._poison_reason}")

            if not isinstance(mode, EPTransportMode):
                try:
                    resolved_mode = EPTransportMode(mode)
                except ValueError as exc:
                    raise EPTransportError(f"unsupported EPTransportMode: {mode!r}") from exc
            else:
                resolved_mode = mode

            if tag is not None and type(tag) is not str and type(tag) is not int:
                raise EPTransportError(
                    f"tag must be an exact str, int, or None; got {type(tag).__name__}: {tag!r}"
                )
            safe_tag = tag

            s_counts = self._parse_counts("send_counts", send_counts)
            r_counts = self._parse_counts("recv_counts", recv_counts)
            total_send = sum(s_counts)
            total_recv = sum(r_counts)

            if not isinstance(send_buf, torch.Tensor):
                raise EPTransportError(f"send_buf must be a torch.Tensor; got {type(send_buf)!r}")
            if send_buf.device.type == "meta":
                raise EPTransportError("send_buf cannot be a meta tensor")
            if send_buf.ndim < 1:
                raise EPTransportError("send_buf must have at least 1 dimension")
            if not _allow_stage_send:
                if send_buf.device != self._device:
                    raise EPTransportError(
                        f"send_buf must be on {self._device}; got {send_buf.device}"
                    )
                if not send_buf.is_contiguous():
                    raise EPTransportError("send_buf must be contiguous")
            if int(send_buf.size(0)) != total_send:
                raise EPTransportError(
                    f"send_buf.size(0) ({send_buf.size(0)}) != sum(send_counts) ({total_send})"
                )

            trailing_shape = tuple(int(d) for d in send_buf.shape[1:])
            dtype_str = str(send_buf.dtype)
            trailing_elems = 1
            for d in trailing_shape:
                trailing_elems *= d
            row_bytes = trailing_elems * send_buf.element_size()
            send_bytes = total_send * row_bytes
            recv_bytes = total_recv * row_bytes
            recv_shape = (total_recv, *trailing_shape)
            if _allow_stage_send and (
                send_buf.device != self._device or not send_buf.is_contiguous()
            ):
                input_staging_bytes = send_bytes

            if recv_buf is not None and recv_lease is not None:
                raise EPTransportError("cannot specify both recv_buf and recv_lease")

            if recv_buf is not None:
                if not isinstance(recv_buf, torch.Tensor):
                    raise EPTransportError(
                        f"recv_buf must be a torch.Tensor; got {type(recv_buf)!r}"
                    )
                if recv_buf.device.type == "meta":
                    raise EPTransportError("recv_buf cannot be a meta tensor")
                if recv_buf.device != self._device:
                    raise EPTransportError(
                        f"recv_buf must be on {self._device}; got {recv_buf.device}"
                    )
                if recv_buf.dtype != send_buf.dtype:
                    raise EPTransportError(
                        f"recv_buf dtype ({recv_buf.dtype}) != send_buf dtype ({send_buf.dtype})"
                    )
                if tuple(recv_buf.shape) != recv_shape:
                    raise EPTransportError(
                        f"recv_buf shape {tuple(recv_buf.shape)} != expected {recv_shape}"
                    )
                if not recv_buf.is_contiguous():
                    raise EPTransportError("recv_buf must be contiguous")
                try:
                    _validate_writable_out_tensor(recv_buf, "recv_buf")
                except Exception as exc:
                    raise EPTransportError(str(exc)) from exc
                if _tensors_overlap(send_buf, recv_buf):
                    raise EPTransportBufferInUseError(
                        "send_buf and recv_buf must not overlap in memory"
                    )

            if (
                self._buffer_pool is not None
                and send_buf.numel() > 0
                and self._buffer_pool._has_overlapping_cached_block(
                    send_buf.device, _tensor_byte_span(send_buf)
                )
            ):
                raise EPTransportBufferInUseError(
                    "send_buf aliases cached EPBufferPool storage; pass an active lease "
                    "or an external tensor"
                )

            # Same-pool recv_buf views must not bypass lease isolation: bind the backing
            # FREE lease so it stays in flight until wait/release completes.
            if recv_buf is not None and self._buffer_pool is not None and recv_buf.numel() > 0:
                derived_lease = self._buffer_pool._resolve_recv_buf_lease(recv_buf)
                if derived_lease is not None:
                    recv_lease = derived_lease
                    recv_lease_from_recv_buf = True

            if recv_lease is not None:
                if not isinstance(recv_lease, EPBufferLease):
                    raise EPTransportError(
                        f"recv_lease must be an EPBufferLease; got {type(recv_lease)!r}"
                    )
                if recv_lease.device != self._device:
                    raise EPTransportError(
                        f"recv_lease device ({recv_lease.device}) != transport device "
                        f"({self._device})"
                    )
                if recv_lease.state is not EPBufferLeaseState.FREE or recv_lease.in_flight:
                    raise EPTransportBufferInUseError(
                        f"recv_lease {recv_lease.lease_id} must be FREE; "
                        f"got {recv_lease.state.value}"
                    )
                if recv_lease.capacity_bytes < recv_bytes:
                    raise EPTransportCapacityError(
                        f"recv_lease {recv_lease.lease_id} capacity "
                        f"({recv_lease.capacity_bytes} bytes) < required {recv_bytes} bytes"
                    )
                if send_buf.numel() > 0 and recv_lease.capacity_bytes > 0:
                    if _spans_overlap(
                        send_buf.device,
                        _tensor_byte_span(send_buf),
                        recv_lease.device,
                        recv_lease.byte_span(),
                    ):
                        raise EPTransportBufferInUseError(
                            "send_buf and recv_lease must not overlap in memory"
                        )

            if self._world_size == 1 and s_counts != r_counts:
                raise EPTransportMismatchError(
                    f"world_size=1 requires send_counts == recv_counts; "
                    f"got send_counts={s_counts}, recv_counts={r_counts}"
                )

            with self._lock:
                if self._poisoned:
                    raise EPTransportError(f"HCCLEPTransport is poisoned: {self._poison_reason}")
                if len(self._inflight_handles) + self._reserved_ops >= self.config.max_inflight_ops:
                    raise EPTransportCapacityError(
                        f"max_inflight_ops ({self.config.max_inflight_ops}) exceeded"
                    )
                # Check overlap on ORIGINAL send_buf BEFORE any contiguous/device staging copy.
                self._check_inflight_collisions_locked(send_buf, recv_buf, recv_lease)
                local_active_bytes = self._active_buffer_bytes + self._reserved_bytes
                local_recv_req_bytes = (
                    recv_lease.capacity_bytes if recv_lease is not None else recv_bytes
                )
                local_req_bytes = local_recv_req_bytes + input_staging_bytes
                if (
                    self.config.max_buffer_bytes is not None
                    and local_active_bytes + local_req_bytes > self.config.max_buffer_bytes
                ):
                    raise EPTransportCapacityError(
                        f"max_buffer_bytes ({self.config.max_buffer_bytes}) exceeded: "
                        f"active={local_active_bytes}, requested={local_req_bytes}"
                    )
                transfer_id = self._next_transfer_id
                self._next_transfer_id += 1
                pending_send: list[tuple[torch.device, tuple[int, int]]] = []
                if send_buf.numel() > 0:
                    pending_send.append((send_buf.device, _tensor_byte_span(send_buf)))
                pending_recv: list[tuple[torch.device, tuple[int, int]]] = []
                if recv_lease is not None and recv_lease.capacity_bytes > 0:
                    pending_recv.append((recv_lease.device, recv_lease.byte_span()))
                elif recv_buf is not None and recv_buf.numel() > 0:
                    pending_recv.append((recv_buf.device, _tensor_byte_span(recv_buf)))
                self._pending_send_spans[transfer_id] = pending_send
                self._pending_recv_spans[transfer_id] = pending_recv
                pending_spans_reserved = True
                self._reserved_ops += 1
                self._reserved_bytes += local_req_bytes
                reserved_op = True
                reserved_bytes = local_req_bytes

            # Prepare staged send_buf, recv_lease view/writability, event, and stream
            # BEFORE cross-rank handshake so any unilateral failure aborts all ranks atomically.
            if input_staging_bytes > 0:
                effective_send_buf = send_buf.to(device=self._device).contiguous()
            else:
                effective_send_buf = send_buf

            if recv_lease is not None and not recv_lease_from_recv_buf:
                prepared_recv_tensor = recv_lease.view_as(recv_shape, effective_send_buf.dtype)
                try:
                    _validate_writable_out_tensor(prepared_recv_tensor, "recv_lease")
                except Exception as exc:
                    raise EPTransportError(str(exc)) from exc

            completion_event = _create_completion_event(self._device)
            caller_stream = _current_device_stream(self._device)
        except EPTransportError as exc:
            local_exc = exc
        except Exception as exc:
            local_exc = EPTransportError(str(exc))

        all_send_counts: list[tuple[int, ...]] | None = None
        all_recv_counts: list[tuple[int, ...]] | None = None

        if self._world_size > 1 and not _trusted:
            with self._lock:
                cur_active_bytes = max(
                    0, self._active_buffer_bytes + self._reserved_bytes - reserved_bytes
                )
            cur_recv_req = (
                recv_lease.capacity_bytes if isinstance(recv_lease, EPBufferLease) else recv_bytes
            ) + input_staging_bytes
            local_msg = (
                "meta",
                order_seq,
                self._rank,
                None if local_exc is None else type(local_exc).__name__,
                None if local_exc is None else str(local_exc),
                None if resolved_mode is None else resolved_mode.value,
                bool(self.config.strict),
                safe_tag,
                dtype_str,
                trailing_shape,
                s_counts,
                r_counts,
                self.config.max_buffer_bytes,
                cur_active_bytes,
                cur_recv_req,
                row_bytes,
            )
            gathered: list[Any] = [None] * self._world_size
            try:
                dist.all_gather_object(gathered, local_msg, group=self._group)
            except BaseException:
                _rollback_attempt()
                raise

            meta_mismatch: str | None = None
            for item in gathered:
                if not isinstance(item, (tuple, list)) or len(item) != 16 or item[0] != "meta":
                    meta_mismatch = "malformed or cross-phase metadata handshake envelope"
                    break
                if int(item[1]) != order_seq:
                    meta_mismatch = (
                        f"concurrent initiation order mismatch: local seq {order_seq}, "
                        f"rank {item[2]} seq {item[1]}"
                    )
                    break
            if meta_mismatch is not None:
                _rollback_attempt()
                raise EPTransportMismatchError(meta_mismatch)

            if local_exc is not None:
                _rollback_attempt()
                raise local_exc

            peer_errors: list[tuple[int, str, str]] = []
            for item in gathered:
                r_idx, err_cls, err_msg = item[2], item[3], item[4]
                if err_cls is not None:
                    peer_errors.append((int(r_idx), str(err_cls), str(err_msg)))
            if peer_errors:
                _rollback_attempt()
                detail = "; ".join(f"rank {r}: {cls}: {msg}" for r, cls, msg in peer_errors)
                err_type = _EP_ERROR_CLASS_MAP.get(peer_errors[0][1], EPTransportError)
                raise err_type(f"EP transfer aborted due to peer validation error: {detail}")

            modes = {item[5] for item in gathered}
            if len(modes) != 1:
                _rollback_attempt()
                raise EPTransportMismatchError(f"Cross-rank EP mode mismatch: {sorted(modes)}")

            stricts = {item[6] for item in gathered}
            if len(stricts) != 1:
                _rollback_attempt()
                raise EPTransportMismatchError(
                    f"Cross-rank EP strict config mismatch: {sorted(stricts)}"
                )

            tags = {item[7] for item in gathered}
            if len(tags) != 1:
                _rollback_attempt()
                raise EPTransportMismatchError(f"Cross-rank EP tag mismatch: {list(tags)}")

            dtypes = {item[8] for item in gathered}
            if len(dtypes) != 1:
                _rollback_attempt()
                raise EPTransportMismatchError(f"Cross-rank EP dtype mismatch: {sorted(dtypes)}")

            shapes = {item[9] for item in gathered}
            if len(shapes) != 1:
                _rollback_attempt()
                raise EPTransportMismatchError(
                    f"Cross-rank EP trailing_shape mismatch: {list(shapes)}"
                )

            by_rank = {int(item[2]): item for item in gathered}
            all_send_counts = [tuple(by_rank[r][10]) for r in range(self._world_size)]
            all_recv_counts = [tuple(by_rank[r][11]) for r in range(self._world_size)]
            for src in range(self._world_size):
                for dst in range(self._world_size):
                    if all_send_counts[src][dst] != all_recv_counts[dst][src]:
                        _rollback_attempt()
                        raise EPTransportMismatchError(
                            f"Cross-rank EP count mismatch: rank {src} sends "
                            f"{all_send_counts[src][dst]} to rank {dst}, but rank {dst} "
                            f"expects {all_recv_counts[dst][src]}"
                        )

            global_all_empty = all(sum(row) == 0 for row in all_send_counts)
            global_any_zero = any(c == 0 for row in all_send_counts for c in row)
            cap_failures: list[str] = []
            for r in range(self._world_size):
                r_max_buf = by_rank[r][12]
                if r_max_buf is None:
                    continue
                r_active = int(by_rank[r][13])
                r_recv_req = int(by_rank[r][14])
                r_row_bytes = int(by_rank[r][15])
                r_staging = 0
                if (
                    not global_all_empty
                    and resolved_mode is EPTransportMode.ALL_TO_ALL
                    and global_any_zero
                ):
                    p_s = sum(c if c > 0 else 1 for c in all_send_counts[r])
                    p_r = sum(c if c > 0 else 1 for c in all_recv_counts[r])
                    r_staging = (p_s + p_r) * r_row_bytes
                if r_active + r_recv_req + r_staging > int(r_max_buf):
                    cap_failures.append(
                        f"rank {r}: active={r_active}, requested={r_recv_req + r_staging}, "
                        f"max_buffer_bytes={r_max_buf}"
                    )
            if cap_failures:
                _rollback_attempt()
                raise EPTransportCapacityError(
                    "EP transfer exceeds max_buffer_bytes: " + "; ".join(cap_failures)
                )
        elif local_exc is not None:
            _rollback_attempt()
            if _trusted and self._world_size > 1:
                self._poison_fail_closed(
                    f"trusted launch failed locally without peer sync: {local_exc}"
                )
            raise local_exc

        assert resolved_mode is not None
        assert s_counts is not None
        assert r_counts is not None
        assert trailing_shape is not None
        assert effective_send_buf is not None

        total_recv = sum(r_counts)
        recv_shape = (total_recv, *trailing_shape)
        all_empty = (
            all(sum(row) == 0 for row in all_send_counts)
            if all_send_counts is not None
            else (sum(s_counts) == 0 and total_recv == 0)
        )
        any_zero_split = (
            any(c == 0 for row in all_send_counts for c in row)
            if all_send_counts is not None
            else False
        )
        if _trusted:
            # Caller validated the chunk plan/counts cross-rank and passes pad_all
            # consistently on every rank for this call.
            all_empty = False
            any_zero_split = bool(_trusted_pad_all)
        need_padding = (
            self._world_size > 1
            and not all_empty
            and resolved_mode is EPTransportMode.ALL_TO_ALL
            and any_zero_split
        )
        padded_s_counts: list[int] | None = None
        padded_r_counts: list[int] | None = None
        padding_staging_bytes = 0
        if need_padding:
            padded_s_counts = [c if c > 0 else 1 for c in s_counts]
            padded_r_counts = [c if c > 0 else 1 for c in r_counts]
            padding_staging_bytes = (sum(padded_s_counts) + sum(padded_r_counts)) * row_bytes
        actual_staging_bytes = input_staging_bytes + padding_staging_bytes
        base_recv_req_bytes = recv_lease.capacity_bytes if recv_lease is not None else recv_bytes
        tracked_buffer_bytes = base_recv_req_bytes + actual_staging_bytes

        # Reserve the post-handshake staging bytes before allocating them so concurrent
        # launches cannot oversubscribe max_buffer_bytes.
        prep_exc: EPTransportError | None = None
        with self._lock:
            if padding_staging_bytes > 0:
                self._reserved_bytes += padding_staging_bytes
                reserved_bytes += padding_staging_bytes
            if self.config.max_buffer_bytes is not None:
                own_reserved = reserved_bytes
                other_bytes = max(
                    0, self._active_buffer_bytes + self._reserved_bytes - own_reserved
                )
                if other_bytes + own_reserved > self.config.max_buffer_bytes:
                    prep_exc = EPTransportCapacityError(
                        f"max_buffer_bytes ({self.config.max_buffer_bytes}) exceeded: "
                        f"active={other_bytes}, requested={own_reserved}"
                    )

        send_refs: list[torch.Tensor] = [effective_send_buf]
        if effective_send_buf is not send_buf:
            send_refs.append(send_buf)
        staging_refs: list[torch.Tensor] = []
        post_wait_fn: Callable[[], None] | None = None
        launch_event: Any = None
        recv_tensor: torch.Tensor | None = None
        padded_send: torch.Tensor | None = None
        padded_recv: torch.Tensor | None = None

        if prep_exc is None:
            try:
                if recv_buf is not None:
                    recv_tensor = recv_buf
                elif prepared_recv_tensor is not None:
                    recv_tensor = prepared_recv_tensor
                else:
                    recv_tensor = torch.empty(
                        recv_shape, dtype=effective_send_buf.dtype, device=self._device
                    )

                if need_padding:
                    assert padded_s_counts is not None
                    assert padded_r_counts is not None
                    expected_ps_shape = (sum(padded_s_counts), *trailing_shape)
                    expected_pr_shape = (sum(padded_r_counts), *trailing_shape)
                    if (
                        _trusted_padded_send is not None
                        and tuple(_trusted_padded_send.shape) == expected_ps_shape
                        and _trusted_padded_send.dtype == effective_send_buf.dtype
                        and _trusted_padded_send.device == self._device
                        and _trusted_padded_send.is_contiguous()
                    ):
                        padded_send = _trusted_padded_send
                        padded_send.zero_()
                    else:
                        padded_send = torch.zeros(
                            expected_ps_shape,
                            dtype=effective_send_buf.dtype,
                            device=self._device,
                        )
                    if (
                        _trusted_padded_recv is not None
                        and tuple(_trusted_padded_recv.shape) == expected_pr_shape
                        and _trusted_padded_recv.dtype == effective_send_buf.dtype
                        and _trusted_padded_recv.device == self._device
                        and _trusted_padded_recv.is_contiguous()
                    ):
                        padded_recv = _trusted_padded_recv
                    else:
                        padded_recv = torch.empty(
                            expected_pr_shape,
                            dtype=effective_send_buf.dtype,
                            device=self._device,
                        )
                    src_off = 0
                    pad_off = 0
                    for c, pc in zip(s_counts, padded_s_counts):
                        if c > 0:
                            padded_send[pad_off : pad_off + c].copy_(
                                effective_send_buf[src_off : src_off + c]
                            )
                        src_off += c
                        pad_off += pc
                    staging_refs.extend([padded_send, padded_recv])

                # Pin any pool-owned active lease whose bytes are being sent so it cannot
                # be released or recycled back into EPBufferPool while this transfer is
                # in flight.
                if self._buffer_pool is not None and effective_send_buf.numel() > 0:
                    matched_leases = self._buffer_pool._find_overlapping_active_leases(
                        effective_send_buf.device, _tensor_byte_span(effective_send_buf)
                    )
                    for send_lease in matched_leases:
                        send_lease._pin_in_flight_send()
                        pinned_send_leases.append(send_lease)

                with self._lock:
                    if recv_lease is not None:
                        recv_lease._bind_in_flight(
                            EPBufferLeaseState.IN_FLIGHT_RECV, transfer_id, recv_tensor
                        )
                        lease_bound = True

                if (
                    self._comm_stream is not None
                    and self._device.type in ("npu", "cuda")
                    and caller_stream is not None
                ):
                    launch_event = _create_completion_event(self._device)
            except Exception as exc:
                prep_exc = exc if isinstance(exc, EPTransportError) else EPTransportError(str(exc))

        # Confirm final memory-preparation status across all ranks before submitting any
        # real payload Work. A unilateral allocation failure aborts every rank atomically
        # with no backend Work submitted, so peers neither hang nor lose retryability.
        if self._world_size > 1 and not _trusted:
            prep_msg = (
                "prep",
                order_seq,
                (
                    self._rank,
                    None if prep_exc is None else type(prep_exc).__name__,
                    None if prep_exc is None else str(prep_exc),
                ),
            )
            gathered_prep: list[Any] = [None] * self._world_size
            try:
                dist.all_gather_object(gathered_prep, prep_msg, group=self._group)
            except BaseException:
                _rollback_attempt()
                raise
            prep_mismatch: str | None = None
            for item in gathered_prep:
                if not isinstance(item, (tuple, list)) or len(item) != 3 or item[0] != "prep":
                    prep_mismatch = "malformed or cross-phase memory preparation envelope"
                    break
                if int(item[1]) != order_seq:
                    prep_mismatch = (
                        f"concurrent memory preparation order mismatch: local seq "
                        f"{order_seq}, peer seq {item[1]}"
                    )
                    break
                status = item[2]
                if not isinstance(status, (tuple, list)) or len(status) != 3:
                    prep_mismatch = "malformed memory preparation status"
                    break
                if status[1] is not None and not isinstance(status[2], str):
                    prep_mismatch = "malformed memory preparation error message"
                    break
            if prep_mismatch is not None:
                _rollback_attempt()
                raise EPTransportMismatchError(prep_mismatch)
            peer_prep_errors = [
                (int(item[2][0]), str(item[2][1]), str(item[2][2]))
                for item in gathered_prep
                if item[2][1] is not None
            ]
            if prep_exc is not None or peer_prep_errors:
                _rollback_attempt()
                if prep_exc is not None:
                    raise prep_exc
                detail = "; ".join(f"rank {r}: {cls}: {msg}" for r, cls, msg in peer_prep_errors)
                err_type = _EP_ERROR_CLASS_MAP.get(peer_prep_errors[0][1], EPTransportError)
                raise err_type(
                    f"EP transfer aborted due to peer memory preparation error: {detail}"
                )
        elif prep_exc is not None:
            _rollback_attempt()
            if _trusted and self._world_size > 1:
                self._poison_fail_closed(
                    f"trusted launch memory preparation failed without peer sync: {prep_exc}"
                )
            raise prep_exc

        assert recv_tensor is not None
        if need_padding:
            assert padded_send is not None
            assert padded_recv is not None
            assert padded_r_counts is not None

            def _unpack_padded() -> None:
                if total_recv == 0:
                    return
                dst_off = 0
                p_off = 0
                for c, pc in zip(r_counts, padded_r_counts):
                    if c > 0:
                        recv_tensor[dst_off : dst_off + c].copy_(padded_recv[p_off : p_off + c])
                    dst_off += c
                    p_off += pc

            post_wait_fn = _unpack_padded

        works: list[Any] = []
        p2p_wire_tag: int | None = None
        if resolved_mode is EPTransportMode.P2P and p2p_tags_supported:
            p2p_wire_tag = _P2P_WIRE_TAG_BASE + order_seq

        try:
            with self._lock:
                self._pending_send_spans.pop(transfer_id, None)
                self._pending_recv_spans.pop(transfer_id, None)
                pending_spans_reserved = False
                _release_reserved_bytes_locked()
                send_spans: list[tuple[torch.device, tuple[int, int]]] = []
                if effective_send_buf.numel() > 0:
                    send_spans.append(
                        (effective_send_buf.device, _tensor_byte_span(effective_send_buf))
                    )
                recv_spans: list[tuple[torch.device, tuple[int, int]]] = []
                if recv_tensor.numel() > 0:
                    recv_spans.append((recv_tensor.device, _tensor_byte_span(recv_tensor)))
                elif recv_lease is not None and recv_lease.capacity_bytes > 0:
                    recv_spans.append((recv_lease.device, recv_lease.byte_span()))
                self._inflight_send_spans[transfer_id] = send_spans
                self._inflight_recv_spans[transfer_id] = recv_spans
                self._active_buffer_bytes += tracked_buffer_bytes
                if self._active_buffer_bytes > self._peak_active_buffer_bytes:
                    self._peak_active_buffer_bytes = self._active_buffer_bytes
                bound_state = True

            def _launch_on_stream() -> None:
                assert recv_tensor is not None
                assert effective_send_buf is not None
                if all_empty:
                    return
                if self._world_size == 1:
                    if recv_tensor.numel() > 0:
                        recv_tensor.copy_(effective_send_buf)
                    return

                if resolved_mode is EPTransportMode.ALL_TO_ALL:
                    if not any_zero_split:
                        work = dist.all_to_all_single(
                            recv_tensor,
                            effective_send_buf,
                            output_split_sizes=list(r_counts),
                            input_split_sizes=list(s_counts),
                            group=self._group,
                            async_op=True,
                        )
                        if work is not None:
                            works.append(work)
                    else:
                        assert padded_send is not None
                        assert padded_recv is not None
                        assert padded_s_counts is not None
                        assert padded_r_counts is not None
                        work = dist.all_to_all_single(
                            padded_recv,
                            padded_send,
                            output_split_sizes=list(padded_r_counts),
                            input_split_sizes=list(padded_s_counts),
                            group=self._group,
                            async_op=True,
                        )
                        if work is not None:
                            works.append(work)
                else:
                    # P2P mode: local self-copy + canonical pair-ordered direct isend/irecv.
                    # Direct isend/irecv avoids CANN 9.3.0 / torch_npu 2.10 batch_isend_irecv
                    # silent zero-return bug while staying deadlock-free across all rank pairs.
                    s_offs = _ep_prefix_sums(s_counts)
                    r_offs = _ep_prefix_sums(r_counts)
                    self_cnt = s_counts[self._rank]
                    if self_cnt > 0:
                        recv_tensor[r_offs[self._rank] : r_offs[self._rank + 1]].copy_(
                            effective_send_buf[s_offs[self._rank] : s_offs[self._rank + 1]]
                        )
                    for lo in range(self._world_size):
                        for hi in range(lo + 1, self._world_size):
                            if self._rank == lo:
                                s_cnt = s_counts[hi]
                                r_cnt = r_counts[hi]
                                if s_cnt == 0 and r_cnt == 0:
                                    continue
                                global_hi = dist.get_global_rank(self._group, hi)
                                if s_cnt > 0:
                                    s_slice = effective_send_buf[s_offs[hi] : s_offs[hi + 1]]
                                    send_refs.append(s_slice)
                                    if p2p_wire_tag is not None:
                                        work = dist.isend(
                                            s_slice,
                                            dst=global_hi,
                                            group=self._group,
                                            tag=p2p_wire_tag,
                                        )
                                    else:
                                        work = dist.isend(s_slice, dst=global_hi, group=self._group)
                                    if work is not None:
                                        works.append(work)
                                if r_cnt > 0:
                                    r_slice = recv_tensor[r_offs[hi] : r_offs[hi + 1]]
                                    staging_refs.append(r_slice)
                                    if p2p_wire_tag is not None:
                                        work = dist.irecv(
                                            r_slice,
                                            src=global_hi,
                                            group=self._group,
                                            tag=p2p_wire_tag,
                                        )
                                    else:
                                        work = dist.irecv(r_slice, src=global_hi, group=self._group)
                                    if work is not None:
                                        works.append(work)
                            elif self._rank == hi:
                                r_cnt = r_counts[lo]
                                s_cnt = s_counts[lo]
                                if s_cnt == 0 and r_cnt == 0:
                                    continue
                                global_lo = dist.get_global_rank(self._group, lo)
                                if r_cnt > 0:
                                    r_slice = recv_tensor[r_offs[lo] : r_offs[lo + 1]]
                                    staging_refs.append(r_slice)
                                    if p2p_wire_tag is not None:
                                        work = dist.irecv(
                                            r_slice,
                                            src=global_lo,
                                            group=self._group,
                                            tag=p2p_wire_tag,
                                        )
                                    else:
                                        work = dist.irecv(r_slice, src=global_lo, group=self._group)
                                    if work is not None:
                                        works.append(work)
                                if s_cnt > 0:
                                    s_slice = effective_send_buf[s_offs[lo] : s_offs[lo + 1]]
                                    send_refs.append(s_slice)
                                    if p2p_wire_tag is not None:
                                        work = dist.isend(
                                            s_slice,
                                            dst=global_lo,
                                            group=self._group,
                                            tag=p2p_wire_tag,
                                        )
                                    else:
                                        work = dist.isend(s_slice, dst=global_lo, group=self._group)
                                    if work is not None:
                                        works.append(work)

            if self._comm_stream is not None and self._device.type in ("npu", "cuda"):
                if caller_stream is not None and launch_event is not None:
                    launch_event.record(caller_stream)
                    self._comm_stream.wait_event(launch_event)
                if caller_stream != self._comm_stream:
                    if effective_send_buf.numel() > 0:
                        effective_send_buf.record_stream(self._comm_stream)
                    if recv_tensor.numel() > 0:
                        recv_tensor.record_stream(self._comm_stream)
                with _device_stream_ctx(self._device, self._comm_stream):
                    _launch_on_stream()
            else:
                _launch_on_stream()
        except Exception as exc:
            if bound_state and len(works) > 0:
                with self._lock:
                    _release_reservation_locked()
                    _drop_pending_spans_locked()
                    self._transfers_failed += 1
                    # Partial launch failure: unfinished backend Work handles may still
                    # read/write bound memory. Quarantine spans, leases, and references,
                    # and poison this transport so no memory can be prematurely recycled.
                    self._quarantined_ops.append(
                        (
                            transfer_id,
                            works,
                            send_refs,
                            staging_refs,
                            recv_tensor,
                            recv_lease,
                            pinned_send_leases,
                        )
                    )
                    self._poisoned = True
                    self._poison_reason = (
                        f"partial launch failure after {len(works)} submitted op(s): {exc}"
                    )
            else:
                _rollback_attempt()
                if _trusted and self._world_size > 1:
                    self._poison_fail_closed(
                        f"trusted launch failed unexpectedly without peer sync: {exc}"
                    )
            raise

        assert recv_tensor is not None
        handle = EPTransferHandle(
            transport=self,
            transfer_id=transfer_id,
            mode=resolved_mode,
            send_counts=s_counts,
            recv_counts=r_counts,
            dtype=effective_send_buf.dtype,
            trailing_shape=trailing_shape,
            device=self._device,
            send_bytes=send_bytes,
            recv_bytes=recv_bytes,
            staging_bytes=actual_staging_bytes,
            tracked_buffer_bytes=tracked_buffer_bytes,
            tag=safe_tag,
            recv_tensor=recv_tensor,
            completion_event=completion_event,
            comm_stream=self._comm_stream,
            caller_stream=caller_stream,
            works=works,
            send_refs=send_refs,
            staging_refs=staging_refs,
            recv_lease=recv_lease,
            pinned_send_leases=pinned_send_leases,
            post_wait_fn=post_wait_fn,
        )

        with self._lock:
            self._inflight_handles[transfer_id] = handle
            _release_reservation_locked()
            self._transfers_launched += 1
            self._per_mode_counts[resolved_mode.value] = (
                self._per_mode_counts.get(resolved_mode.value, 0) + 1
            )
            if len(self._inflight_handles) > self._peak_inflight_ops:
                self._peak_inflight_ops = len(self._inflight_handles)

        return handle

    def _complete_transfer(self, handle: EPTransferHandle, *, sync_ms: float) -> None:
        with self._lock:
            self._inflight_handles.pop(handle.transfer_id, None)
            self._inflight_send_spans.pop(handle.transfer_id, None)
            self._inflight_recv_spans.pop(handle.transfer_id, None)
            self._active_buffer_bytes = max(
                0, self._active_buffer_bytes - handle._tracked_buffer_bytes
            )
            self._transfers_completed += 1
            self._bytes_sent += handle.send_bytes
            self._bytes_received += handle.recv_bytes
            self._total_sync_ms += sync_ms
            self._history.append(
                EPTransferRecord(
                    transfer_id=handle.transfer_id,
                    mode=handle.mode.value,
                    send_bytes=handle.send_bytes,
                    recv_bytes=handle.recv_bytes,
                    staging_bytes=handle.staging_bytes,
                    dtype=str(handle.dtype),
                    trailing_shape=handle.trailing_shape,
                    sync_ms=round(sync_ms, 6),
                    tag=handle.tag,
                )
            )


__all__ = [
    "AscendDeterministicCollective",
    "CollectiveAccounting",
    "CollectiveCallRecord",
    "EPBufferLease",
    "EPBufferLeaseState",
    "EPBufferPool",
    "EPTransferHandle",
    "EPTransferRecord",
    "EPTransportBufferInUseError",
    "EPTransportCapacityError",
    "EPTransportError",
    "EPTransportMismatchError",
    "EPTransportMode",
    "EPTransportUnfinishedAccessError",
    "HCCLEPTransport",
    "HCCLEPTransportConfig",
    "HCCLEPTransportStats",
    "fixed_tree_reduce",
    "fixed_tree_reduce_fp32_acc",
    "fixed_tree_reduce_per_add_round",
    "merge_cp_attention_partials_ordered",
]
