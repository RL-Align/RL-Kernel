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

import socket
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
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
_DIRECT_STAGING_MAX_BYTES = 256 * 1024
_REDUCTION_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_INT_SUM_DTYPES = (torch.int32, torch.int64)
_ORDER_FREE_OPS = ("max", "min", "int_sum")
_SIGNATURE_POLICIES = ("always", "first_call", "off")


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
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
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
            f"{name} cannot require grad when grad is enabled during an in-place "
            "collective write"
        )
    if tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(
            f"{name} is an inference-mode tensor and cannot be written outside inference mode"
        )
    if tensor.numel() > 0 and any(
        st == 0 and sz > 1 for st, sz in zip(tensor.stride(), tensor.shape, strict=True)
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
    if out_part.dim() != 4:
        raise CollectiveContractError(
            f"partial out must be 4-D [B, Hq, Sq, D]; got {out_part.dim()}-D "
            f"shape {tuple(out_part.shape)}"
        )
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

        self._lock = threading.RLock()
        self._closed = False
        self._handle = id(self)
        self._workspace: torch.Tensor | None = None
        self._direct_staging: torch.Tensor | None = None
        self._direct_staging_views: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}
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

    def _direct_staging_capacity_bytes(self) -> int:
        """Bound direct staging views by max size, workspace budget, and slot cap."""
        return min(self.max_size_bytes, self.max_workspace_bytes, _DIRECT_STAGING_MAX_BYTES)

    def prepare_direct_staging_views(
        self,
        shapes: Iterable[tuple[int, ...]],
        *,
        dtype: torch.dtype,
    ) -> None:
        """Materialize stable views of the bounded local direct-staging slot."""
        self._check_open()
        if dtype not in _REDUCTION_DTYPES:
            raise TypeError(f"unsupported direct-staging dtype {dtype}")
        element_size = torch.empty((), dtype=dtype).element_size()
        capacity = self._direct_staging_capacity_bytes()
        prepared: list[tuple[tuple[int, ...], int]] = []
        for raw_shape in shapes:
            shape = tuple(int(dim) for dim in raw_shape)
            numel = 1
            for dim in shape:
                if dim < 0:
                    raise ValueError(f"direct-staging dimensions must be non-negative, got {shape}")
                numel *= dim
            size_bytes = numel * element_size
            if size_bytes > capacity:
                continue
            prepared.append((shape, size_bytes))
        if not prepared:
            return
        staging = self._direct_staging
        if staging is None:
            staging = torch.zeros(capacity, dtype=torch.uint8, device=self.device)
            self._direct_staging = staging
        for shape, size_bytes in prepared:
            byte_view = staging.narrow(0, 0, size_bytes)
            self._direct_staging_views[(shape, dtype)] = byte_view.view(dtype).view(shape)

    def direct_staging_view(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Return a pre-bound direct-output view, or ``None`` for an uncaptured shape."""
        return self._direct_staging_views.get((tuple(int(dim) for dim in shape), dtype))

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

            src_flat = (
                input.clone().view(-1) if _tensors_overlap(input, out) else input.view(-1)
            )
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
                    inp.clone()
                    if any(_tensors_overlap(inp, out_t) for out_t in outs_seq)
                    else inp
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
                    inp.clone()
                    if any(_tensors_overlap(inp, out_t) for out_t in outs_seq)
                    else inp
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
        gathered_flat = self._workspace_for(
            chunk_flat, required, workspace_budget=workspace_budget
        )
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
            CollectiveKind.MERGE,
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

        local_error = (
            None if local_exc is None else f"{type(local_exc).__name__}: {local_exc}"
        )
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
            self._direct_staging = None
            self._direct_staging_views.clear()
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


__all__ = [
    "AscendDeterministicCollective",
    "CollectiveAccounting",
    "CollectiveCallRecord",
    "fixed_tree_reduce",
    "fixed_tree_reduce_fp32_acc",
    "fixed_tree_reduce_per_add_round",
    "merge_cp_attention_partials_ordered",
]
