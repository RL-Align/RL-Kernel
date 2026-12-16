# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Multi-rank Ascend TP/CP/EP workload generators, independent oracles, and runner.

Exercises Tasks 23-25 primitives across explicit 2D/3D process-group meshes:
- Task 23 (:class:`AscendDeterministicCollective`): TP ``all_reduce``,
  ``reduce_scatter``, ``all_gather``, and CP attention ``(out, lse)`` merge
  (including both local and combined LSE verification).
- Task 24 (:mod:`rl_engine.distributed.algorithms.expert_parallel`):
  ``EPTopology``, ``build_ep_dispatch_plan``, ``dispatch``,
  ``apply_local_experts``, and ``return_and_combine``.
- Task 25 (:class:`HCCLEPTransport`): variable-count ``all_to_all`` and ``p2p``
  exchanges with 0-numel safety and buffer/sync stats.

Every rank records its full execution provenance, raw-byte tensor digests,
independent-reference accuracy & raw bit-mismatch counts, device-synchronized
per-stage timings, and device-truthful memory/workspace metrics with explicit
scope tags (NPU peak memory via ``torch.npu.max_memory_allocated`` ONLY on NPU;
strictly ``None`` on CPU/Gloo).
"""

from __future__ import annotations

import hashlib
import math
import pickle
import queue
import socket
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.contracts.collectives import (
    CollectiveOrder,
    build_ascend_cp_attention_merge_spec,
    build_ascend_cp_gather_spec,
    build_ascend_tp_sum_spec,
    collect_runtime_library_versions,
    dtype_name_to_torch,
    resolve_cp_merge_accuracy_tolerance,
)
from rl_engine.distributed.algorithms.expert_parallel import (
    EPTopology,
    apply_local_experts,
    build_ep_dispatch_plan,
    dispatch,
    return_and_combine,
)
from rl_engine.distributed.transports.hccl import (
    AscendDeterministicCollective,
    EPTransportMode,
    HCCLEPTransport,
    HCCLEPTransportConfig,
)
from rl_engine.validation.distributed.ascend_topology import (
    REPORT_SCHEMA_VERSION,
    AccuracyMetricsRecord,
    AscendTopologySpec,
    ConfigurationValidationReport,
    ExecutionScope,
    ExtensionStageRecord,
    MemoryMetricsRecord,
    ProcessGroupMesh,
    ProvenanceRecord,
    RankCaseRecord,
    RankGroupMembership,
    RankValidationRecord,
    SkippedConfigurationRecord,
    TensorDigestRecord,
    TopologyValidationError,
    TopologyValidationReport,
    ValidationStatus,
    aggregate_rank_records,
    build_process_group_mesh,
    default_deferred_extension_stages,
)

MOE_WORKLOAD_CASES: tuple[str, ...] = (
    "moe_balanced",
    "moe_severe_skew",
    "moe_empty_expert",
    "moe_empty_rank",
    "moe_all_empty",
)

EXPERT_OPERATOR_ID = (
    "rl_engine.validation.distributed.ascend_runner:deterministic_expert_mixed_affine_v1"
)
DEFAULT_WORKER_TIMEOUT_SECONDS = 120.0
_COLLECTIVE_WORKSPACE_CAP_BYTES = 4096

ExtensionHook = Callable[
    [AscendTopologySpec, ProcessGroupMesh, Sequence[RankValidationRecord]],
    ExtensionStageRecord,
]

_BIT_VIEW_DTYPES: dict[torch.dtype, torch.dtype] = {
    torch.float32: torch.int32,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.int64: torch.int64,
    torch.int32: torch.int32,
    torch.int16: torch.int16,
    torch.uint8: torch.uint8,
    torch.bool: torch.uint8,
}


def _npu_device_count() -> int:
    try:
        import torch_npu  # noqa: F401

        if hasattr(torch, "npu") and torch.npu.is_available():
            return int(torch.npu.device_count())
    except Exception:
        pass
    return 0


def synchronize_device_for_timing(device: torch.device) -> str:
    """Synchronize accelerator streams before/after stage timers; return sync method."""
    if device.type == "npu":
        torch.npu.synchronize(device)
        return "torch.npu.synchronize"
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        return "torch.cuda.synchronize"
    return "cpu_synchronous"


def _timed_call(device: torch.device, fn: Callable[[], Any]) -> tuple[Any, float, str]:
    """Run ``fn`` bracketed by accelerator synchronization and return ``(res, ms, method)``."""
    method = synchronize_device_for_timing(device)
    t0 = time.perf_counter()
    res = fn()
    synchronize_device_for_timing(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res, elapsed_ms, method


def tensor_bit_digest(name: str, tensor: torch.Tensor) -> TensorDigestRecord:
    """Compute a bit-exact SHA-256 digest of ``tensor`` raw bytes on CPU."""
    cpu_contig = tensor.detach().to("cpu").contiguous()
    hasher = hashlib.sha256()
    header = f"{cpu_contig.dtype}:{tuple(cpu_contig.shape)}:".encode("ascii")
    hasher.update(header)
    if cpu_contig.numel() > 0:
        raw_bytes = cpu_contig.view(torch.uint8).numpy().tobytes()
        hasher.update(raw_bytes)
    return TensorDigestRecord(
        name=name,
        shape=tuple(int(d) for d in cpu_contig.shape),
        dtype=str(cpu_contig.dtype).replace("torch.", ""),
        numel=int(cpu_contig.numel()),
        sha256_raw_bytes=hasher.hexdigest(),
    )


def count_raw_bit_mismatches(actual: torch.Tensor, expected: torch.Tensor) -> int:
    """Count exact raw bit-pattern mismatches between two tensors."""
    a_cpu = actual.detach().to("cpu").contiguous()
    e_cpu = expected.detach().to("cpu").contiguous()
    if a_cpu.shape != e_cpu.shape or a_cpu.dtype != e_cpu.dtype:
        raise TopologyValidationError(
            f"bit comparison shape/dtype mismatch: actual=({tuple(a_cpu.shape)}, {a_cpu.dtype}) "
            f"vs expected=({tuple(e_cpu.shape)}, {e_cpu.dtype})"
        )
    if a_cpu.numel() == 0:
        return 0
    view_dtype = _BIT_VIEW_DTYPES.get(a_cpu.dtype)
    if view_dtype is None:
        raise TopologyValidationError(f"unsupported dtype for bit comparison: {a_cpu.dtype}")
    return int((a_cpu.view(view_dtype) != e_cpu.view(view_dtype)).sum().item())


def _safe_max_diff(values: Sequence[float]) -> float:
    """NaN-safe maximum over non-negative diff values (never swallows NaN/Inf as 0.0)."""
    best = 0.0
    for val in values:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return float("inf")
        if f > best:
            best = f
    return best


def count_unexpected_nonfinite(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    allow_matching_neginf: bool = False,
) -> int:
    """Count unexpected NaN/+Inf/-Inf entries in ``actual`` or ``reference``.

    When ``allow_matching_neginf=True`` (for LSE tensors with masked rows), positions
    where BOTH ``actual`` and ``reference`` are ``-inf`` are valid; any ``NaN`` (even
    on both sides), any ``+inf``, or any mismatched ``-inf`` counts as unexpected.
    """
    a64 = actual.detach().to(device="cpu", dtype=torch.float64)
    r64 = reference.detach().to(device="cpu", dtype=torch.float64)
    if a64.shape != r64.shape:
        raise TopologyValidationError(
            f"finiteness comparison shape mismatch: {tuple(a64.shape)} vs {tuple(r64.shape)}"
        )
    if a64.numel() == 0:
        return 0
    nonfinite = (~torch.isfinite(a64)) | (~torch.isfinite(r64))
    if allow_matching_neginf:
        both_neginf = torch.isneginf(a64) & torch.isneginf(r64)
        unexpected = nonfinite & (~both_neginf)
    else:
        unexpected = nonfinite
    return int(unexpected.sum().item())


def compute_accuracy_metrics(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    allow_matching_neginf: bool = False,
) -> tuple[float, float]:
    """Compute ``(max_abs_diff, max_rel_diff)`` in FP64 with fail-closed finiteness check."""
    a64 = actual.detach().to(device="cpu", dtype=torch.float64)
    r64 = reference.detach().to(device="cpu", dtype=torch.float64)
    if a64.shape != r64.shape:
        raise TopologyValidationError(
            f"accuracy comparison shape mismatch: {tuple(a64.shape)} vs {tuple(r64.shape)}"
        )
    if a64.numel() == 0:
        return 0.0, 0.0
    if count_unexpected_nonfinite(a64, r64, allow_matching_neginf=allow_matching_neginf) > 0:
        return float("inf"), float("inf")
    if allow_matching_neginf:
        both_neginf = torch.isneginf(a64) & torch.isneginf(r64)
        abs_diff = torch.where(both_neginf, torch.zeros_like(a64), (a64 - r64).abs())
        denom = torch.where(both_neginf, torch.ones_like(r64), r64.abs().clamp_min(1e-12))
        rel_diff = torch.where(both_neginf, torch.zeros_like(a64), abs_diff / denom)
    else:
        abs_diff = (a64 - r64).abs()
        denom = r64.abs().clamp_min(1e-12)
        rel_diff = abs_diff / denom
    max_abs = float(abs_diff.max().item())
    max_rel = float(rel_diff.max().item())
    if not math.isfinite(max_abs) or not math.isfinite(max_rel):
        return float("inf"), float("inf")
    return max_abs, max_rel


def _independent_contiguous_owner(expert_id: int, num_experts: int, ep_world_size: int) -> int:
    """Independent contiguous expert-owner oracle (does not call EPTopology)."""
    base, rem = divmod(num_experts, ep_world_size)
    offset = 0
    for r in range(ep_world_size):
        count = base + (1 if r < rem else 0)
        if offset <= expert_id < offset + count:
            return r
        offset += count
    raise TopologyValidationError(f"expert_id {expert_id} out of range [0, {num_experts})")


# ---------------------------------------------------------------------------
# Independent single-device / fixed-order mathematical references (no self-check)
# ---------------------------------------------------------------------------


def make_deterministic_expert_fn(
    num_experts: int,
    hidden_dim: int,
    *,
    seed: int = 20260563,
) -> Callable[[int, torch.Tensor], torch.Tensor]:
    """Batch-size-independent per-expert mixed-sign affine transform for EP parity."""
    gen = torch.Generator().manual_seed(seed)
    # Per-expert, per-channel mixed-sign scales and biases (strictly row-independent).
    raw_scales = torch.randn(num_experts, hidden_dim, generator=gen, dtype=torch.float32) * 0.6
    scales = torch.where(raw_scales >= 0, raw_scales + 0.35, raw_scales - 0.35)
    bias = torch.randn(num_experts, hidden_dim, generator=gen, dtype=torch.float32) * 0.25

    def expert_fn(global_eid: int, x: torch.Tensor) -> torch.Tensor:
        s = scales[global_eid].to(device=x.device, dtype=torch.float32)
        b = bias[global_eid].to(device=x.device, dtype=torch.float32)
        return (x.to(torch.float32) * s + b).to(dtype=x.dtype)

    return expert_fn


def _make_audited_expert_fn(
    base_expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    *,
    ep_rank: int,
    ep_world_size: int,
    num_experts: int,
) -> tuple[Callable[[int, torch.Tensor], torch.Tensor], dict[str, Any]]:
    """Wrap expert_fn with independent owner-rank and row-count audit tracking."""
    audit: dict[str, Any] = {
        "expert_operator_id": EXPERT_OPERATOR_ID,
        "executed_expert_ids": [],
        "executed_expert_rows": 0,
        "owner_mismatch_errors": [],
    }

    def audited(global_eid: int, x: torch.Tensor) -> torch.Tensor:
        expected_owner = _independent_contiguous_owner(global_eid, num_experts, ep_world_size)
        if ep_rank != expected_owner:
            msg = (
                f"expert {global_eid} executed on ep_rank={ep_rank}, "
                f"independent expected owner={expected_owner}"
            )
            audit["owner_mismatch_errors"].append(msg)
            raise TopologyValidationError(msg)
        audit["executed_expert_ids"].append(int(global_eid))
        audit["executed_expert_rows"] += int(x.size(0))
        return base_expert_fn(global_eid, x)

    return audited, audit


def independent_moe_forward_reference(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_mask: torch.Tensor,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    *,
    combine_order: str = "expert_id",
) -> torch.Tensor:
    """Standalone single-device MoE oracle (independent of ``expert_parallel.py``)."""
    h_cpu = hidden_states.detach().to("cpu")
    ids_cpu = topk_ids.detach().to("cpu")
    w_cpu = topk_weights.detach().to("cpu")
    m_cpu = valid_mask.detach().to("cpu")
    num_tokens, hidden_dim = int(h_cpu.size(0)), int(h_cpu.size(1))
    top_k = int(ids_cpu.size(1))
    out_dtype = h_cpu.dtype
    if num_tokens == 0:
        return torch.empty((0, hidden_dim), dtype=out_dtype)

    out = torch.empty((num_tokens, hidden_dim), dtype=out_dtype)
    for t in range(num_tokens):
        slots: list[tuple[int, int]] = []
        for k in range(top_k):
            if bool(m_cpu[t, k].item()):
                slots.append((int(ids_cpu[t, k].item()), k))
        if combine_order == "expert_id":
            slots.sort(key=lambda pair: (pair[0], pair[1]))
        acc = torch.zeros((hidden_dim,), dtype=torch.float32)
        tok_row = h_cpu[t : t + 1]
        for eid, k in slots:
            y_e = expert_fn(eid, tok_row).squeeze(0).to(torch.float32)
            w_tk = w_cpu[t, k].to(torch.float32)
            acc = acc + y_e * w_tk
        out[t] = acc.to(dtype=out_dtype)
    return out


def independent_fixed_tree_reduce(
    rank_inputs: torch.Tensor,
    *,
    order: CollectiveOrder | str,
) -> torch.Tensor:
    """Standalone balanced binary-tree reduction oracle (independent of ``hccl.py``)."""
    resolved = CollectiveOrder(order)
    n = int(rank_inputs.size(0))
    if n == 0 or (n & (n - 1)) != 0:
        raise TopologyValidationError(f"fixed-tree oracle requires power-of-two inputs, got {n}")
    wire_dtype = rank_inputs.dtype
    if resolved is CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1:
        level = [rank_inputs[i].clone() for i in range(n)]
        while len(level) > 1:
            next_level: list[torch.Tensor] = []
            for idx in range(0, len(level), 2):
                s = level[idx].to(torch.float32) + level[idx + 1].to(torch.float32)
                next_level.append(s if wire_dtype == torch.float32 else s.to(wire_dtype))
            level = next_level
        return level[0]
    if resolved is CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1:
        level_f32 = [rank_inputs[i].to(torch.float32, copy=True) for i in range(n)]
        while len(level_f32) > 1:
            level_f32 = [
                level_f32[idx] + level_f32[idx + 1] for idx in range(0, len(level_f32), 2)
            ]
        root = level_f32[0]
        return root if wire_dtype == torch.float32 else root.to(wire_dtype)
    raise TopologyValidationError(f"unsupported reduction order: {resolved!r}")


def independent_same_device_cp_merge(
    partials: Sequence[tuple[int, torch.Tensor, torch.Tensor]],
    *,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standalone same-device fixed-order online-softmax CP merge oracle."""
    ordered = sorted(partials, key=lambda item: item[0])
    first_out = ordered[0][1].to(torch.float32)
    first_lse = ordered[0][2].to(torch.float32)
    acc_out = torch.where(
        torch.isneginf(first_lse).unsqueeze(-1), torch.zeros_like(first_out), first_out
    )
    acc_lse = first_lse.clone()

    for _, out_part, lse_part in ordered[1:]:
        cur_out = out_part.to(torch.float32)
        cur_lse = lse_part.to(torch.float32)
        cur_out = torch.where(
            torch.isneginf(cur_lse).unsqueeze(-1), torch.zeros_like(cur_out), cur_out
        )
        merged_lse = torch.logaddexp(acc_lse, cur_lse)
        finite = torch.isfinite(merged_lse)
        w_acc = torch.where(finite, torch.exp(acc_lse - merged_lse), torch.zeros_like(merged_lse))
        w_cur = torch.where(finite, torch.exp(cur_lse - merged_lse), torch.zeros_like(merged_lse))
        acc_out = w_acc.unsqueeze(-1) * acc_out + w_cur.unsqueeze(-1) * cur_out
        acc_lse = merged_lse

    final_out = acc_out if output_dtype == torch.float32 else acc_out.to(output_dtype)
    return final_out, acc_lse


def independent_cpu_fp64_cp_merge(
    partials: Sequence[tuple[int, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standalone CPU FP64 online-softmax CP merge accuracy reference."""
    ordered = sorted(partials, key=lambda item: item[0])
    first_out = ordered[0][1].detach().to(device="cpu", dtype=torch.float64)
    first_lse = ordered[0][2].detach().to(device="cpu", dtype=torch.float64)
    acc_out = torch.where(
        torch.isneginf(first_lse).unsqueeze(-1), torch.zeros_like(first_out), first_out
    )
    acc_lse = first_lse.clone()

    for _, out_part, lse_part in ordered[1:]:
        cur_out = out_part.detach().to(device="cpu", dtype=torch.float64)
        cur_lse = lse_part.detach().to(device="cpu", dtype=torch.float64)
        cur_out = torch.where(
            torch.isneginf(cur_lse).unsqueeze(-1), torch.zeros_like(cur_out), cur_out
        )
        merged_lse = torch.logaddexp(acc_lse, cur_lse)
        finite = torch.isfinite(merged_lse)
        w_acc = torch.where(finite, torch.exp(acc_lse - merged_lse), torch.zeros_like(merged_lse))
        w_cur = torch.where(finite, torch.exp(cur_lse - merged_lse), torch.zeros_like(merged_lse))
        acc_out = w_acc.unsqueeze(-1) * acc_out + w_cur.unsqueeze(-1) * cur_out
        acc_lse = merged_lse

    return acc_out, acc_lse


# ---------------------------------------------------------------------------
# Reusable MoE workload generators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoEWorkloadCase:
    """Deterministic per-rank MoE input tensors for one EP routing scenario."""

    case_name: str
    ep_rank: int
    ep_world_size: int
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    valid_mask: torch.Tensor
    is_empty_edge_case: bool
    active_tokens: int


def _make_mixed_router_weights(
    num_tokens: int,
    top_k: int,
    dtype: torch.dtype,
    gen: torch.Generator,
) -> torch.Tensor:
    """Generate non-uniform, asymmetric mixed-magnitude router weights."""
    if num_tokens == 0:
        return torch.empty((0, top_k), dtype=dtype)
    # Mix sharp softmax-like skew with varied scales so slot order & weighting matter.
    logits = torch.randn(num_tokens, top_k, generator=gen, dtype=torch.float32) * 1.4
    probs = torch.softmax(logits, dim=-1)
    # Apply deterministic per-token non-unit gain in [0.5, 1.75] for mixed magnitudes.
    gains = 0.5 + 1.25 * torch.rand(num_tokens, 1, generator=gen, dtype=torch.float32)
    return (probs * gains).to(dtype)


def build_moe_workload_case(
    case_name: str,
    *,
    ep_rank: int,
    ep_world_size: int,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    dtype: torch.dtype,
    seed: int = 20260563,
) -> MoEWorkloadCase:
    """Build deterministic CPU MoE routing inputs for one EP rank and scenario."""
    if case_name not in MOE_WORKLOAD_CASES:
        raise TopologyValidationError(
            f"unknown MoE workload case {case_name!r}; expected one of {MOE_WORKLOAD_CASES}"
        )

    gen = torch.Generator().manual_seed(seed + ep_rank * 997)
    if case_name == "moe_all_empty":
        num_tokens = 0
    elif case_name == "moe_empty_rank":
        # Rank 0 emits tokens across all experts; ranks > 0 emit 0 tokens (when ep_world_size > 1).
        num_tokens = 6 if (ep_rank == 0 or ep_world_size == 1) else 0
    else:
        num_tokens = 6 + (ep_rank % 4) * 2

    hidden = torch.randn(num_tokens, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
    weights = _make_mixed_router_weights(num_tokens, top_k, dtype, gen)
    valid_mask = torch.ones((num_tokens, top_k), dtype=torch.bool)

    if num_tokens == 0:
        topk_ids = torch.empty((0, top_k), dtype=torch.int64)
    elif case_name == "moe_balanced":
        rows = [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)]
        topk_ids = torch.stack(rows, dim=0).to(torch.int64)
        # Exercise explicit masked-slot exclusion with sentinel expert_id=-1 and
        # extreme poison weight (99.0) so leaking a masked slot immediately fails parity.
        if num_tokens >= 2 and top_k >= 2:
            valid_mask[0, -1] = False
            topk_ids[0, -1] = -1
            weights[0, -1] = torch.tensor(99.0, dtype=dtype)
        if num_tokens >= 3:
            # Fully-masked token row: all slots dropped -> must combine to exact zero.
            valid_mask[-1, :] = False
            topk_ids[-1, :] = -1
            weights[-1, :] = torch.tensor(77.0, dtype=dtype)
    elif case_name == "moe_severe_skew":
        # Route every token on every rank to a single expert (expert 0 on EP rank 0).
        topk_ids = torch.zeros((num_tokens, top_k), dtype=torch.int64)
    elif case_name == "moe_empty_expert":
        # Route strictly to even expert IDs so odd experts receive 0 tokens.
        even_ids = torch.arange(0, num_experts, 2, dtype=torch.int64)
        if even_ids.numel() >= top_k:
            rows = [
                even_ids[torch.randperm(even_ids.numel(), generator=gen)[:top_k]]
                for _ in range(num_tokens)
            ]
            topk_ids = torch.stack(rows, dim=0).to(torch.int64)
        else:
            idx = torch.randint(0, even_ids.numel(), (num_tokens, top_k), generator=gen)
            topk_ids = even_ids[idx]
    elif case_name == "moe_empty_rank":
        rows = [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)]
        topk_ids = torch.stack(rows, dim=0).to(torch.int64)
    else:
        raise TopologyValidationError(f"unhandled MoE workload case {case_name!r}")

    active_tokens = int(valid_mask.any(dim=-1).sum().item()) if num_tokens > 0 else 0
    return MoEWorkloadCase(
        case_name=case_name,
        ep_rank=ep_rank,
        ep_world_size=ep_world_size,
        hidden_states=hidden,
        topk_ids=topk_ids,
        topk_weights=weights,
        valid_mask=valid_mask,
        is_empty_edge_case=(case_name == "moe_all_empty"),
        active_tokens=active_tokens,
    )


# ---------------------------------------------------------------------------
# Memory and per-rank case executors
# ---------------------------------------------------------------------------


def _reset_device_peak_memory(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.reset_peak_memory_stats(device)


def _capture_memory_metrics(
    device: torch.device,
    *,
    transport_peak_buffer_bytes: int | None = None,
    collective_max_workspace_bytes: int | None = None,
    collective_configured_workspace_cap_bytes: int | None = None,
) -> MemoryMetricsRecord:
    transport_scope = (
        "cumulative_ep_transport_tracked_buffer_peak_bytes"
        if transport_peak_buffer_bytes is not None
        else None
    )
    collective_scope = (
        "per_case_collective_gather_workspace_peak_bytes"
        if collective_max_workspace_bytes is not None
        else None
    )
    if device.type == "npu":
        torch.npu.synchronize(device)
        peak_bytes = int(torch.npu.max_memory_allocated(device))
        return MemoryMetricsRecord(
            device_type="npu",
            npu_memory_available=True,
            npu_peak_memory_bytes=peak_bytes,
            npu_peak_memory_scope="per_case_device_peak_allocated",
            transport_peak_buffer_bytes=transport_peak_buffer_bytes,
            transport_buffer_scope=transport_scope,
            collective_max_workspace_bytes=collective_max_workspace_bytes,
            collective_configured_workspace_cap_bytes=collective_configured_workspace_cap_bytes,
            collective_workspace_scope=collective_scope,
        )
    # CPU / Gloo: NEVER misreport NPU peak memory on CPU.
    return MemoryMetricsRecord(
        device_type="cpu",
        npu_memory_available=False,
        npu_peak_memory_bytes=None,
        npu_peak_memory_scope="unavailable_on_cpu_gloo",
        transport_peak_buffer_bytes=transport_peak_buffer_bytes,
        transport_buffer_scope=transport_scope,
        collective_max_workspace_bytes=collective_max_workspace_bytes,
        collective_configured_workspace_cap_bytes=collective_configured_workspace_cap_bytes,
        collective_workspace_scope=collective_scope,
    )


def _run_moe_ep_case(
    *,
    case_name: str,
    topology: AscendTopologySpec,
    membership: RankGroupMembership,
    ep_transport: HCCLEPTransport,
    device: torch.device,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
) -> RankCaseRecord:
    wire_dtype = dtype_name_to_torch(topology.dtype)
    ep_topo = EPTopology.contiguous(
        num_experts=topology.num_experts,
        ep_world_size=topology.ep_size,
        ep_rank=membership.ep_rank,
    )
    workload = build_moe_workload_case(
        case_name,
        ep_rank=membership.ep_rank,
        ep_world_size=topology.ep_size,
        num_experts=topology.num_experts,
        top_k=topology.top_k,
        hidden_dim=topology.hidden_dim,
        dtype=wire_dtype,
        seed=20260563 + membership.dp_rank * 10000 + membership.tp_rank * 100 + membership.cp_rank,
    )
    audited_expert_fn, expert_audit = _make_audited_expert_fn(
        expert_fn,
        ep_rank=membership.ep_rank,
        ep_world_size=topology.ep_size,
        num_experts=topology.num_experts,
    )

    _reset_device_peak_memory(device)
    sync_method = synchronize_device_for_timing(device)
    t_total_start = time.perf_counter()

    h_dev = workload.hidden_states.to(device=device)
    ids_dev = workload.topk_ids.to(device=device)
    w_dev = workload.topk_weights.to(device=device)
    m_dev = workload.valid_mask.to(device=device)

    plan, plan_ms, _ = _timed_call(
        device,
        lambda: build_ep_dispatch_plan(
            ep_topo,
            ids_dev,
            topk_weights=w_dev,
            valid_mask=m_dev,
            hidden_dim=topology.hidden_dim,
            dtype=wire_dtype,
            transport=ep_transport,
        ),
    )
    plan.verify_invariants()

    disp, dispatch_ms, _ = _timed_call(
        device,
        lambda: dispatch(plan, h_dev, transport=ep_transport),
    )

    exp_out, expert_ms, _ = _timed_call(
        device,
        lambda: apply_local_experts(disp, audited_expert_fn),
    )

    out_dev, return_combine_ms, _ = _timed_call(
        device,
        lambda: return_and_combine(
            plan,
            exp_out,
            ids_dev,
            w_dev,
            m_dev,
            transport=ep_transport,
        ),
    )
    synchronize_device_for_timing(device)
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    expected_exec_rows = sum(plan.mappings.local_expert_counts)
    expert_audit_ok = (
        len(expert_audit["owner_mismatch_errors"]) == 0
        and expert_audit["executed_expert_rows"] == expected_exec_rows
    )

    st = ep_transport.stats()
    memory = _capture_memory_metrics(
        device,
        transport_peak_buffer_bytes=int(st.peak_active_buffer_bytes),
    )

    ref_out = independent_moe_forward_reference(
        workload.hidden_states,
        workload.topk_ids,
        workload.topk_weights,
        workload.valid_mask,
        expert_fn,
    )
    out_cpu = out_dev.detach().to("cpu")
    nonfinite_count = count_unexpected_nonfinite(out_cpu, ref_out, allow_matching_neginf=False)
    bit_mismatches = max(count_raw_bit_mismatches(out_cpu, ref_out), nonfinite_count)
    max_abs, max_rel = compute_accuracy_metrics(out_cpu, ref_out, allow_matching_neginf=False)
    accuracy_ok = (
        nonfinite_count == 0
        and math.isfinite(max_abs)
        and ((bit_mismatches == 0) if topology.strict else (max_abs <= 1e-2))
    )
    passed = accuracy_ok and expert_audit_ok
    case_errors: list[str] = []
    if nonfinite_count > 0:
        case_errors.append(f"unexpected non-finite values in moe_output (count={nonfinite_count})")
    if not expert_audit_ok:
        case_errors.append(
            f"expert audit failed: rows={expert_audit['executed_expert_rows']} "
            f"vs expected={expected_exec_rows}"
        )

    masked_slot_count = (
        int((~workload.valid_mask).sum().item()) if workload.valid_mask.numel() else 0
    )
    return RankCaseRecord(
        case_name=case_name,
        category="moe_ep",
        status=ValidationStatus.PASSED.value if passed else ValidationStatus.FAILED.value,
        is_empty_edge_case=workload.is_empty_edge_case,
        active_tokens=workload.active_tokens,
        input_tensors=(
            tensor_bit_digest("hidden_states", workload.hidden_states),
            tensor_bit_digest("topk_ids", workload.topk_ids),
            tensor_bit_digest("topk_weights", workload.topk_weights),
            tensor_bit_digest("valid_mask", workload.valid_mask),
        ),
        output_tensors=(tensor_bit_digest("moe_output", out_cpu),),
        provenance=ProvenanceRecord(
            operator_ids=(
                "rl_engine.distributed.algorithms.expert_parallel:build_ep_dispatch_plan",
                "rl_engine.distributed.algorithms.expert_parallel:dispatch",
                EXPERT_OPERATOR_ID,
                "rl_engine.distributed.algorithms.expert_parallel:return_and_combine",
            ),
            backend_id=ep_transport.backend_id,
            transport_backend_id=ep_transport.backend_id,
            transport_mode=topology.transport_mode,
            contract_ids=(
                f"ep_topology_sig:{ep_topo.signature_hash()}",
                f"ep_plan_fp:{plan.plan_fingerprint()}",
            ),
            fallback_detected=False,
            details={
                "actual_backend": topology.backend,
                "actual_dtype": topology.dtype,
                "actual_hidden_dim": topology.hidden_dim,
                "actual_transport_mode": topology.transport_mode,
                "actual_num_experts": topology.num_experts,
                "actual_top_k": topology.top_k,
                "ep_world_size": topology.ep_size,
                "ep_rank": membership.ep_rank,
                "send_rank_counts": list(plan.mappings.send_rank_counts),
                "recv_rank_counts": list(plan.mappings.recv_rank_counts),
                "local_expert_counts": list(plan.mappings.local_expert_counts),
                "masked_slot_count": masked_slot_count,
                "expert_operator_id": EXPERT_OPERATOR_ID,
                "executed_expert_ids": list(expert_audit["executed_expert_ids"]),
                "executed_expert_rows": int(expert_audit["executed_expert_rows"]),
                "timing_synchronized": True,
                "timing_sync_method": sync_method,
            },
        ),
        accuracy=AccuracyMetricsRecord(
            reference_kind="independent_single_device_moe_forward",
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            bit_mismatches=bit_mismatches,
            accuracy_passed=accuracy_ok,
            accuracy_atol=0.0 if topology.strict else 1e-2,
            accuracy_rtol=0.0 if topology.strict else 1e-2,
            has_unexpected_nonfinite=(nonfinite_count > 0),
            nonfinite_count=nonfinite_count,
        ),
        stage_timings_ms={
            "plan_ms": plan_ms,
            "dispatch_ms": dispatch_ms,
            "expert_ms": expert_ms,
            "return_combine_ms": return_combine_ms,
            "total_ms": total_ms,
        },
        memory=memory,
        error="; ".join(case_errors) if case_errors else None,
    )


def _run_tp_collectives_case(
    *,
    topology: AscendTopologySpec,
    membership: RankGroupMembership,
    tp_coll: AscendDeterministicCollective,
    device: torch.device,
) -> RankCaseRecord:
    wire_dtype = dtype_name_to_torch(topology.dtype)
    order = CollectiveOrder(topology.reduction_order)
    rows_per_rank = 8
    total_rows = rows_per_rank * topology.tp_size
    cols = topology.hidden_dim

    group_seed = 310000 + membership.dp_rank * 1000 + membership.ep_rank * 100 + membership.cp_rank
    gen = torch.Generator().manual_seed(group_seed)
    all_tp_inputs_cpu = torch.randn(
        topology.tp_size, total_rows, cols, generator=gen, dtype=torch.float32
    ).to(wire_dtype)
    local_in_cpu = all_tp_inputs_cpu[membership.tp_rank]
    local_ag_in_cpu = local_in_cpu[:rows_per_rank].contiguous()

    tp_sum_spec = build_ascend_tp_sum_spec(
        site="validation.task28.tp_sum",
        world_size=topology.tp_size,
        wire_dtype=topology.dtype,
        order=order,
        max_workspace_bytes=tp_coll.max_workspace_bytes,
        strict=topology.strict,
    )
    tp_prov = tp_coll.provenance(
        tp_sum_spec,
        message_bytes=local_in_cpu.numel() * local_in_cpu.element_size(),
    )

    tp_coll.accounting.reset()
    _reset_device_peak_memory(device)
    sync_method = synchronize_device_for_timing(device)
    t_start = time.perf_counter()

    local_in_dev = local_in_cpu.to(device=device)
    local_ag_dev = local_ag_in_cpu.to(device=device)

    ar_out_dev, ar_ms, _ = _timed_call(
        device, lambda: tp_coll.all_reduce(local_in_dev, spec=tp_sum_spec)
    )
    rs_out_dev, rs_ms, _ = _timed_call(
        device, lambda: tp_coll.reduce_scatter(local_in_dev, spec=tp_sum_spec)
    )
    ag_out_dev, ag_ms, _ = _timed_call(device, lambda: tp_coll.all_gather(local_ag_dev))
    rs_roundtrip_dev, rs_rt_ms, _ = _timed_call(device, lambda: tp_coll.all_gather(rs_out_dev))
    synchronize_device_for_timing(device)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    acct = tp_coll.accounting.summary()
    memory = _capture_memory_metrics(
        device,
        collective_max_workspace_bytes=int(acct["max_gather_workspace_bytes"]),
        collective_configured_workspace_cap_bytes=int(tp_coll.max_workspace_bytes),
    )

    ref_ar = independent_fixed_tree_reduce(all_tp_inputs_cpu, order=order)
    ref_rs = ref_ar[
        membership.tp_rank * rows_per_rank : (membership.tp_rank + 1) * rows_per_rank
    ].contiguous()
    ref_ag = torch.cat(
        [all_tp_inputs_cpu[r, :rows_per_rank] for r in range(topology.tp_size)], dim=0
    ).contiguous()

    ar_cpu = ar_out_dev.detach().to("cpu")
    rs_cpu = rs_out_dev.detach().to("cpu")
    ag_cpu = ag_out_dev.detach().to("cpu")
    rs_rt_cpu = rs_roundtrip_dev.detach().to("cpu")

    ar_nf = count_unexpected_nonfinite(ar_cpu, ref_ar, allow_matching_neginf=False)
    rs_nf = count_unexpected_nonfinite(rs_cpu, ref_rs, allow_matching_neginf=False)
    ag_nf = count_unexpected_nonfinite(ag_cpu, ref_ag, allow_matching_neginf=False)
    rs_rt_nf = count_unexpected_nonfinite(rs_rt_cpu, ref_ar, allow_matching_neginf=False)
    nonfinite_count = ar_nf + rs_nf + ag_nf + rs_rt_nf

    ar_bits = max(count_raw_bit_mismatches(ar_cpu, ref_ar), ar_nf)
    rs_bits = max(count_raw_bit_mismatches(rs_cpu, ref_rs), rs_nf)
    ag_bits = max(count_raw_bit_mismatches(ag_cpu, ref_ag), ag_nf)
    rs_rt_bits = max(count_raw_bit_mismatches(rs_rt_cpu, ref_ar), rs_rt_nf)
    total_bits = ar_bits + rs_bits + ag_bits + rs_rt_bits

    abs_ar, rel_ar = compute_accuracy_metrics(ar_cpu, ref_ar, allow_matching_neginf=False)
    abs_rs, rel_rs = compute_accuracy_metrics(rs_cpu, ref_rs, allow_matching_neginf=False)
    abs_ag, rel_ag = compute_accuracy_metrics(ag_cpu, ref_ag, allow_matching_neginf=False)
    abs_rt, rel_rt = compute_accuracy_metrics(rs_rt_cpu, ref_ar, allow_matching_neginf=False)
    max_abs = _safe_max_diff((abs_ar, abs_rs, abs_ag, abs_rt))
    max_rel = _safe_max_diff((rel_ar, rel_rs, rel_ag, rel_rt))
    passed = (
        nonfinite_count == 0
        and math.isfinite(max_abs)
        and ((total_bits == 0) if topology.strict else (max_abs <= 1e-2))
    )
    tp_error = (
        f"unexpected non-finite values in tp_collectives (count={nonfinite_count})"
        if nonfinite_count > 0
        else None
    )

    ar_digest = tensor_bit_digest("tp_all_reduce_out", ar_cpu)
    rs_digest = tensor_bit_digest("tp_reduce_scatter_out", rs_cpu)
    ag_digest = tensor_bit_digest("tp_all_gather_out", ag_cpu)
    rs_rt_digest = tensor_bit_digest("tp_rs_roundtrip_out", rs_rt_cpu)

    return RankCaseRecord(
        case_name="tp_collectives",
        category="tp_collective",
        status=ValidationStatus.PASSED.value if passed else ValidationStatus.FAILED.value,
        is_empty_edge_case=False,
        active_tokens=total_rows,
        input_tensors=(tensor_bit_digest("tp_local_input", local_in_cpu),),
        output_tensors=(ar_digest, rs_digest, ag_digest, rs_rt_digest),
        provenance=ProvenanceRecord(
            operator_ids=(
                "rl_engine.distributed.transports.hccl:AscendDeterministicCollective.all_reduce",
                "rl_engine.distributed.transports.hccl:AscendDeterministicCollective.reduce_scatter",
                "rl_engine.distributed.transports.hccl:AscendDeterministicCollective.all_gather",
            ),
            backend_id=tp_prov.selected_backend,
            transport_backend_id=None,
            transport_mode=None,
            contract_ids=(
                f"collective_spec:{tp_sum_spec.fingerprint()}",
                f"reduction_order:{order.value}",
            ),
            fallback_detected=bool(tp_prov.fallback),
            details={
                "actual_backend": topology.backend,
                "actual_dtype": topology.dtype,
                "actual_hidden_dim": topology.hidden_dim,
                "actual_reduction_order": order.value,
                "tp_provenance": tp_prov.to_dict(),
                "timing_synchronized": True,
                "timing_sync_method": sync_method,
            },
        ),
        accuracy=AccuracyMetricsRecord(
            reference_kind="independent_fixed_tree_oracle",
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            bit_mismatches=total_bits,
            accuracy_passed=passed,
            accuracy_atol=0.0 if topology.strict else 1e-2,
            accuracy_rtol=0.0 if topology.strict else 1e-2,
            has_unexpected_nonfinite=(nonfinite_count > 0),
            nonfinite_count=nonfinite_count,
        ),
        stage_timings_ms={
            "all_reduce_ms": ar_ms,
            "reduce_scatter_ms": rs_ms,
            "all_gather_ms": ag_ms,
            "rs_roundtrip_ms": rs_rt_ms,
            "total_ms": total_ms,
        },
        memory=memory,
        collective_digest_checks={
            "tp:all_reduce": ar_digest.sha256_raw_bytes,
            "tp:all_gather": ag_digest.sha256_raw_bytes,
            "tp:rs_roundtrip_all_gather": rs_rt_digest.sha256_raw_bytes,
        },
        error=tp_error,
    )


def _run_cp_merge_case(
    *,
    topology: AscendTopologySpec,
    membership: RankGroupMembership,
    cp_coll: AscendDeterministicCollective,
    device: torch.device,
) -> RankCaseRecord:
    wire_dtype = dtype_name_to_torch(topology.dtype)
    cp_spec = build_ascend_cp_attention_merge_spec(
        site="validation.task28.cp_merge",
        cp_world_size=topology.cp_size,
        wire_dtype=topology.dtype,
        strict=topology.strict,
    )
    cp_gather_spec = build_ascend_cp_gather_spec(
        site="validation.task28.cp_gather",
        world_size=topology.cp_size,
        wire_dtype=topology.dtype,
        strict=topology.strict,
    )
    cp_lse_gather_spec = build_ascend_cp_gather_spec(
        site="validation.task28.cp_local_lse_gather",
        world_size=topology.cp_size,
        wire_dtype="fp32",
        strict=topology.strict,
    )
    cp_tol = resolve_cp_merge_accuracy_tolerance(topology.dtype)
    cp_prov = cp_coll.provenance(cp_spec, message_bytes=1 * 4 * 8 * 16 * 2)

    group_seed = 420000 + membership.dp_rank * 1000 + membership.ep_rank * 100 + membership.tp_rank
    all_partials_cpu: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for r in range(topology.cp_size):
        gen = torch.Generator().manual_seed(group_seed + r * 31)
        r_out = torch.randn(1, 4, 8, 16, generator=gen, dtype=torch.float32).to(wire_dtype)
        r_lse = torch.randn(1, 4, 8, generator=gen, dtype=torch.float32)
        if r == 0:
            # Exercise masked (-inf LSE) sanitization on query row 0.
            r_lse[:, :, 0] = float("-inf")
        blk_idx = topology.cp_size - 1 - r
        all_partials_cpu.append((blk_idx, r_out, r_lse))

    local_blk, local_out_cpu, local_lse_cpu = all_partials_cpu[membership.cp_rank]

    cp_coll.accounting.reset()
    _reset_device_peak_memory(device)
    sync_method = synchronize_device_for_timing(device)
    t_start = time.perf_counter()

    local_out_dev = local_out_cpu.to(device=device)
    local_lse_dev = local_lse_cpu.to(device=device)

    gathered_out, gather_out_ms, _ = _timed_call(
        device, lambda: cp_coll.all_gather(local_out_dev.unsqueeze(0), spec=cp_gather_spec)
    )
    gathered_lse, gather_lse_ms, _ = _timed_call(
        device, lambda: cp_coll.all_gather(local_lse_dev.unsqueeze(0), spec=cp_lse_gather_spec)
    )
    (merged_out_dev, merged_lse_dev), merge_ms, _ = _timed_call(
        device,
        lambda: cp_coll.merge_cp_attention_partials(
            local_out_dev,
            local_lse_dev,
            global_block_index=local_blk,
            spec=cp_spec,
        ),
    )
    (repeat_out_dev, repeat_lse_dev), repeat_ms, _ = _timed_call(
        device,
        lambda: cp_coll.merge_cp_attention_partials(
            local_out_dev,
            local_lse_dev,
            global_block_index=local_blk,
            spec=cp_spec,
        ),
    )
    synchronize_device_for_timing(device)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    acct = cp_coll.accounting.summary()
    memory = _capture_memory_metrics(
        device,
        collective_max_workspace_bytes=int(acct["max_gather_workspace_bytes"]),
        collective_configured_workspace_cap_bytes=int(cp_coll.max_workspace_bytes),
    )

    # Axis 1 (Invariance, bitwise): local out + local LSE gather, same-device merge, repeat call.
    transport_out_bits = sum(
        count_raw_bit_mismatches(gathered_out[r], all_partials_cpu[r][1])
        for r in range(topology.cp_size)
    )
    transport_lse_bits = sum(
        count_raw_bit_mismatches(gathered_lse[r], all_partials_cpu[r][2])
        for r in range(topology.cp_size)
    )
    all_partials_dev = [
        (blk, o.to(device=device), lse.to(device=device))
        for blk, o, lse in all_partials_cpu
    ]
    same_dev_out, same_dev_lse = independent_same_device_cp_merge(
        all_partials_dev, output_dtype=wire_dtype
    )
    same_dev_bits = count_raw_bit_mismatches(
        merged_out_dev, same_dev_out
    ) + count_raw_bit_mismatches(merged_lse_dev, same_dev_lse)
    repeat_bits = count_raw_bit_mismatches(
        merged_out_dev, repeat_out_dev
    ) + count_raw_bit_mismatches(merged_lse_dev, repeat_lse_dev)
    total_bits = transport_out_bits + transport_lse_bits + same_dev_bits + repeat_bits

    # Axis 2 (Accuracy): local LSE exactness + primary & repeated merged out/LSE vs FP64.
    gathered_lse_cpu = gathered_lse.detach().to("cpu")
    gathered_out_cpu = gathered_out.detach().to("cpu")
    fp64_out, fp64_lse = independent_cpu_fp64_cp_merge(all_partials_cpu)
    merged_out_cpu = merged_out_dev.detach().to("cpu")
    merged_lse_cpu = merged_lse_dev.detach().to("cpu")
    repeat_out_cpu = repeat_out_dev.detach().to("cpu")
    repeat_lse_cpu = repeat_lse_dev.detach().to("cpu")

    cp_nonfinite_count = (
        sum(
            count_unexpected_nonfinite(
                gathered_out_cpu[r], all_partials_cpu[r][1], allow_matching_neginf=False
            )
            + count_unexpected_nonfinite(
                gathered_lse_cpu[r], all_partials_cpu[r][2], allow_matching_neginf=True
            )
            for r in range(topology.cp_size)
        )
        + count_unexpected_nonfinite(merged_out_cpu, fp64_out, allow_matching_neginf=False)
        + count_unexpected_nonfinite(merged_lse_cpu, fp64_lse, allow_matching_neginf=True)
        + count_unexpected_nonfinite(repeat_out_cpu, fp64_out, allow_matching_neginf=False)
        + count_unexpected_nonfinite(repeat_lse_cpu, fp64_lse, allow_matching_neginf=True)
        + count_unexpected_nonfinite(repeat_out_cpu, merged_out_cpu, allow_matching_neginf=False)
        + count_unexpected_nonfinite(repeat_lse_cpu, merged_lse_cpu, allow_matching_neginf=True)
    )
    total_bits = max(total_bits, cp_nonfinite_count)

    local_lse_diffs = [
        compute_accuracy_metrics(
            gathered_lse_cpu[r], all_partials_cpu[r][2], allow_matching_neginf=True
        )
        for r in range(topology.cp_size)
    ]
    local_out_diffs = [
        compute_accuracy_metrics(
            gathered_out_cpu[r], all_partials_cpu[r][1], allow_matching_neginf=False
        )
        for r in range(topology.cp_size)
    ]
    abs_out, rel_out = compute_accuracy_metrics(
        merged_out_cpu, fp64_out, allow_matching_neginf=False
    )
    abs_lse, rel_lse = compute_accuracy_metrics(
        merged_lse_cpu, fp64_lse, allow_matching_neginf=True
    )
    abs_rep_out, rel_rep_out = compute_accuracy_metrics(
        repeat_out_cpu, fp64_out, allow_matching_neginf=False
    )
    abs_rep_lse, rel_rep_lse = compute_accuracy_metrics(
        repeat_lse_cpu, fp64_lse, allow_matching_neginf=True
    )
    abs_rep_vs_m_out, rel_rep_vs_m_out = compute_accuracy_metrics(
        repeat_out_cpu, merged_out_cpu, allow_matching_neginf=False
    )
    abs_rep_vs_m_lse, rel_rep_vs_m_lse = compute_accuracy_metrics(
        repeat_lse_cpu, merged_lse_cpu, allow_matching_neginf=True
    )
    max_abs = _safe_max_diff(
        [
            abs_out,
            abs_lse,
            abs_rep_out,
            abs_rep_lse,
            abs_rep_vs_m_out,
            abs_rep_vs_m_lse,
            *(d[0] for d in local_lse_diffs),
            *(d[0] for d in local_out_diffs),
        ]
    )
    max_rel = _safe_max_diff(
        [
            rel_out,
            rel_lse,
            rel_rep_out,
            rel_rep_lse,
            rel_rep_vs_m_out,
            rel_rep_vs_m_lse,
            *(d[1] for d in local_lse_diffs),
            *(d[1] for d in local_out_diffs),
        ]
    )

    def _lse_allclose(actual_lse: torch.Tensor, ref_lse: torch.Tensor) -> bool:
        a64 = actual_lse.to(torch.float64)
        both_neginf = torch.isneginf(a64) & torch.isneginf(ref_lse)
        safe_a = torch.where(both_neginf, torch.zeros_like(ref_lse), a64)
        safe_r = torch.where(both_neginf, torch.zeros_like(ref_lse), ref_lse)
        return bool(torch.allclose(safe_a, safe_r, atol=cp_tol.lse_atol, rtol=cp_tol.lse_rtol))

    out_close = bool(
        torch.allclose(
            merged_out_cpu.to(torch.float64),
            fp64_out,
            atol=cp_tol.out_atol,
            rtol=cp_tol.out_rtol,
        )
    )
    repeat_out_close = bool(
        torch.allclose(
            repeat_out_cpu.to(torch.float64),
            fp64_out,
            atol=cp_tol.out_atol,
            rtol=cp_tol.out_rtol,
        )
    )
    lse_close = _lse_allclose(merged_lse_cpu, fp64_lse)
    repeat_lse_close = _lse_allclose(repeat_lse_cpu, fp64_lse)
    local_lse_exact = transport_lse_bits == 0
    accuracy_passed = (
        cp_nonfinite_count == 0
        and math.isfinite(max_abs)
        and out_close
        and repeat_out_close
        and lse_close
        and repeat_lse_close
        and local_lse_exact
    )
    passed = accuracy_passed and (total_bits == 0 if topology.strict else True)
    cp_error = (
        f"unexpected non-finite values in cp_attention_merge (count={cp_nonfinite_count})"
        if cp_nonfinite_count > 0
        else None
    )

    out_digest = tensor_bit_digest("cp_merged_out", merged_out_cpu)
    lse_digest = tensor_bit_digest("cp_merged_lse", merged_lse_cpu)
    local_lse_gathered_digest = tensor_bit_digest("cp_gathered_local_lse", gathered_lse_cpu)

    return RankCaseRecord(
        case_name="cp_attention_merge",
        category="cp_merge",
        status=ValidationStatus.PASSED.value if passed else ValidationStatus.FAILED.value,
        is_empty_edge_case=False,
        active_tokens=int(merged_out_cpu.size(2)),
        input_tensors=(
            tensor_bit_digest("cp_local_out", local_out_cpu),
            tensor_bit_digest("cp_local_lse", local_lse_cpu),
        ),
        output_tensors=(out_digest, lse_digest, local_lse_gathered_digest),
        provenance=ProvenanceRecord(
            operator_ids=(
                "rl_engine.distributed.transports.hccl:"
                "AscendDeterministicCollective.all_gather",
                "rl_engine.distributed.transports.hccl:"
                "AscendDeterministicCollective.merge_cp_attention_partials",
            ),
            backend_id=cp_prov.selected_backend,
            transport_backend_id=None,
            transport_mode=None,
            contract_ids=(
                f"cp_merge_spec:{cp_spec.fingerprint()}",
                f"cp_gather_spec:{cp_gather_spec.fingerprint()}",
                f"cp_local_lse_gather_spec:{cp_lse_gather_spec.fingerprint()}",
            ),
            fallback_detected=bool(cp_prov.fallback),
            details={
                "actual_backend": topology.backend,
                "actual_dtype": topology.dtype,
                "actual_hidden_dim": topology.hidden_dim,
                "cp_provenance": cp_prov.to_dict(),
                "cp_tolerance": cp_tol.to_dict(),
                "local_lse_transport_bit_mismatches": transport_lse_bits,
                "timing_synchronized": True,
                "timing_sync_method": sync_method,
            },
        ),
        accuracy=AccuracyMetricsRecord(
            reference_kind="independent_same_device_cp_merge+local_lse+cpu_fp64_accuracy",
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            bit_mismatches=total_bits,
            accuracy_passed=accuracy_passed,
            accuracy_atol=cp_tol.out_atol,
            accuracy_rtol=cp_tol.out_rtol,
            has_unexpected_nonfinite=(cp_nonfinite_count > 0),
            nonfinite_count=cp_nonfinite_count,
        ),
        stage_timings_ms={
            "gather_out_ms": gather_out_ms,
            "gather_lse_ms": gather_lse_ms,
            "merge_ms": merge_ms,
            "repeat_ms": repeat_ms,
            "total_ms": total_ms,
        },
        memory=memory,
        collective_digest_checks={
            "cp:merged_out": out_digest.sha256_raw_bytes,
            "cp:merged_lse": lse_digest.sha256_raw_bytes,
            "cp:gathered_local_lse": local_lse_gathered_digest.sha256_raw_bytes,
        },
        error=cp_error,
    )


def _build_combined_stage_inputs(
    *,
    mesh: ProcessGroupMesh,
    target_rank: int,
    wire_dtype: torch.dtype,
    num_tokens: int,
) -> tuple[
    list[tuple[int, torch.Tensor, torch.Tensor]],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Deterministically build CP partials, mixed weights, and masked MoE routing."""
    topo = mesh.topology
    mem = mesh.rank_membership(target_rank)
    cp_seed = 550000 + mem.dp_rank * 10000 + mem.ep_rank * 100 + mem.tp_rank
    partials: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for cp_i in range(topo.cp_size):
        g = torch.Generator().manual_seed(cp_seed + cp_i * 19)
        part_out = torch.randn(
            1, 1, num_tokens, topo.hidden_dim, generator=g, dtype=torch.float32
        ).to(wire_dtype)
        part_lse = torch.randn(1, 1, num_tokens, generator=g, dtype=torch.float32)
        if cp_i == 0 and num_tokens >= 2:
            # Exercise masked (-inf LSE) sanitization in the combined pipeline too.
            part_lse[:, :, 0] = float("-inf")
        partials.append((topo.cp_size - 1 - cp_i, part_out, part_lse))

    route_gen = torch.Generator().manual_seed(660000 + target_rank * 73)
    rows = [
        torch.randperm(topo.num_experts, generator=route_gen)[: topo.top_k]
        for _ in range(num_tokens)
    ]
    topk_ids = torch.stack(rows, dim=0).to(torch.int64)
    weights = _make_mixed_router_weights(num_tokens, topo.top_k, wire_dtype, route_gen)
    valid_mask = torch.ones((num_tokens, topo.top_k), dtype=torch.bool)
    if num_tokens >= 2 and topo.top_k >= 2:
        # Masked slot with sentinel -1 and poison weight 88.0.
        valid_mask[0, -1] = False
        topk_ids[0, -1] = -1
        weights[0, -1] = torch.tensor(88.0, dtype=wire_dtype)
    return partials, topk_ids, weights, valid_mask


def _run_combined_tp_cp_ep_case(
    *,
    topology: AscendTopologySpec,
    mesh: ProcessGroupMesh,
    membership: RankGroupMembership,
    tp_coll: AscendDeterministicCollective,
    cp_coll: AscendDeterministicCollective,
    ep_transport: HCCLEPTransport,
    device: torch.device,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
) -> RankCaseRecord:
    """Exercise combined CP merge -> MoE EP dispatch/return -> TP collectives."""
    wire_dtype = dtype_name_to_torch(topology.dtype)
    order = CollectiveOrder(topology.reduction_order)
    num_tokens = max(4, topology.tp_size * 2)
    cp_tol = resolve_cp_merge_accuracy_tolerance(topology.dtype)

    local_partials_cpu, topk_ids_cpu, weights_cpu, mask_cpu = _build_combined_stage_inputs(
        mesh=mesh,
        target_rank=membership.global_rank,
        wire_dtype=wire_dtype,
        num_tokens=num_tokens,
    )
    local_blk, local_cp_out_cpu, local_cp_lse_cpu = local_partials_cpu[membership.cp_rank]

    cp_spec = build_ascend_cp_attention_merge_spec(
        site="validation.task28.combined.cp_merge",
        cp_world_size=topology.cp_size,
        wire_dtype=topology.dtype,
        strict=topology.strict,
    )
    cp_lse_gather_spec = build_ascend_cp_gather_spec(
        site="validation.task28.combined.cp_local_lse_gather",
        world_size=topology.cp_size,
        wire_dtype="fp32",
        strict=topology.strict,
    )
    tp_spec = build_ascend_tp_sum_spec(
        site="validation.task28.combined.tp_sum",
        world_size=topology.tp_size,
        wire_dtype=topology.dtype,
        order=order,
        max_workspace_bytes=tp_coll.max_workspace_bytes,
        strict=topology.strict,
    )
    tp_prov = tp_coll.provenance(
        tp_spec,
        message_bytes=num_tokens * topology.hidden_dim * local_cp_out_cpu.element_size(),
    )
    cp_prov = cp_coll.provenance(
        cp_spec,
        message_bytes=num_tokens * topology.hidden_dim * local_cp_out_cpu.element_size(),
    )

    ep_topo = EPTopology.contiguous(
        num_experts=topology.num_experts,
        ep_world_size=topology.ep_size,
        ep_rank=membership.ep_rank,
    )
    audited_expert_fn, expert_audit = _make_audited_expert_fn(
        expert_fn,
        ep_rank=membership.ep_rank,
        ep_world_size=topology.ep_size,
        num_experts=topology.num_experts,
    )

    tp_coll.accounting.reset()
    cp_coll.accounting.reset()
    _reset_device_peak_memory(device)
    sync_method = synchronize_device_for_timing(device)
    t_start = time.perf_counter()

    # Stage 1: CP local LSE gather + CP attention merge on cp_group
    local_cp_out_dev = local_cp_out_cpu.to(device=device)
    local_cp_lse_dev = local_cp_lse_cpu.to(device=device)
    gathered_local_lse_dev, cp_lse_gather_ms, _ = _timed_call(
        device,
        lambda: cp_coll.all_gather(local_cp_lse_dev.unsqueeze(0), spec=cp_lse_gather_spec),
    )
    (cp_out_dev, cp_lse_dev), cp_ms, _ = _timed_call(
        device,
        lambda: cp_coll.merge_cp_attention_partials(
            local_cp_out_dev,
            local_cp_lse_dev,
            global_block_index=local_blk,
            spec=cp_spec,
        ),
    )

    # Stage 2: MoE EP dispatch -> local experts -> return & combine on ep_group
    ids_dev = topk_ids_cpu.to(device=device)
    w_dev = weights_cpu.to(device=device)
    m_dev = mask_cpu.to(device=device)

    def _run_ep_stage() -> tuple[Any, torch.Tensor]:
        ep_plan_inner = build_ep_dispatch_plan(
            ep_topo,
            ids_dev,
            topk_weights=w_dev,
            valid_mask=m_dev,
            hidden_dim=topology.hidden_dim,
            dtype=wire_dtype,
            transport=ep_transport,
        )
        ep_plan_inner.verify_invariants()
        ep_in_dev = cp_out_dev.reshape(num_tokens, topology.hidden_dim).contiguous()
        ep_disp = dispatch(ep_plan_inner, ep_in_dev, transport=ep_transport)
        ep_exp = apply_local_experts(ep_disp, audited_expert_fn)
        ep_out_inner = return_and_combine(
            ep_plan_inner, ep_exp, ids_dev, w_dev, m_dev, transport=ep_transport
        )
        return ep_plan_inner, ep_out_inner

    (ep_plan, ep_out_dev), ep_ms, _ = _timed_call(device, _run_ep_stage)

    # Stage 3: TP deterministic all_reduce + reduce_scatter + all_gather on tp_group
    def _run_tp_stage() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ar = tp_coll.all_reduce(ep_out_dev, spec=tp_spec)
        rs = tp_coll.reduce_scatter(ep_out_dev, spec=tp_spec)
        ag = tp_coll.all_gather(rs)
        return ar, rs, ag

    (tp_ar_dev, tp_rs_dev, tp_ag_dev), tp_ms, _ = _timed_call(device, _run_tp_stage)
    synchronize_device_for_timing(device)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    expected_exec_rows = sum(ep_plan.mappings.local_expert_counts)
    expert_audit_ok = (
        len(expert_audit["owner_mismatch_errors"]) == 0
        and expert_audit["executed_expert_rows"] == expected_exec_rows
    )

    st = ep_transport.stats()
    tp_acct = tp_coll.accounting.summary()
    cp_acct = cp_coll.accounting.summary()
    max_coll_ws = max(
        int(tp_acct["max_gather_workspace_bytes"]),
        int(cp_acct["max_gather_workspace_bytes"]),
    )
    memory = _capture_memory_metrics(
        device,
        transport_peak_buffer_bytes=int(st.peak_active_buffer_bytes),
        collective_max_workspace_bytes=max_coll_ws,
        collective_configured_workspace_cap_bytes=max(
            int(tp_coll.max_workspace_bytes), int(cp_coll.max_workspace_bytes)
        ),
    )

    # Independent single-device fixed-order reference for every peer in this rank's TP group.
    tp_peer_ep_refs: list[torch.Tensor] = []
    ref_local_cp_out: torch.Tensor | None = None
    ref_local_cp_lse: torch.Tensor | None = None
    ref_local_ep_out: torch.Tensor | None = None
    for peer_rank in membership.tp_group_ranks:
        p_partials, p_ids, p_w, p_m = _build_combined_stage_inputs(
            mesh=mesh,
            target_rank=peer_rank,
            wire_dtype=wire_dtype,
            num_tokens=num_tokens,
        )
        p_partials_dev = [
            (blk, o.to(device=device), lse.to(device=device))
            for blk, o, lse in p_partials
        ]
        p_cp_out, p_cp_lse = independent_same_device_cp_merge(
            p_partials_dev, output_dtype=wire_dtype
        )
        p_ep_out = independent_moe_forward_reference(
            p_cp_out.detach().to("cpu").reshape(num_tokens, topology.hidden_dim),
            p_ids,
            p_w,
            p_m,
            expert_fn,
        )
        tp_peer_ep_refs.append(p_ep_out)
        if peer_rank == membership.global_rank:
            ref_local_cp_out = p_cp_out.detach().to("cpu")
            ref_local_cp_lse = p_cp_lse.detach().to("cpu")
            ref_local_ep_out = p_ep_out

    assert ref_local_cp_out is not None
    assert ref_local_cp_lse is not None
    assert ref_local_ep_out is not None

    ref_tp_ar = independent_fixed_tree_reduce(torch.stack(tp_peer_ep_refs, dim=0), order=order)
    rows_per_tp = num_tokens // topology.tp_size
    ref_tp_rs = ref_tp_ar[
        membership.tp_rank * rows_per_tp : (membership.tp_rank + 1) * rows_per_tp
    ].contiguous()
    ref_tp_ag = ref_tp_ar.contiguous()

    gathered_local_lse_cpu = gathered_local_lse_dev.detach().to("cpu")
    cp_out_cpu = cp_out_dev.detach().to("cpu")
    cp_lse_cpu = cp_lse_dev.detach().to("cpu")
    ep_out_cpu = ep_out_dev.detach().to("cpu")
    tp_ar_cpu = tp_ar_dev.detach().to("cpu")
    tp_rs_cpu = tp_rs_dev.detach().to("cpu")
    tp_ag_cpu = tp_ag_dev.detach().to("cpu")

    # Local LSE + combined LSE + CP out + EP out + TP AR/RS/AG bit-mismatch counts.
    local_lse_bits = sum(
        count_raw_bit_mismatches(gathered_local_lse_cpu[r], local_partials_cpu[r][2])
        for r in range(topology.cp_size)
    )
    rs_vs_ar_bits = count_raw_bit_mismatches(tp_ag_cpu, tp_ar_cpu)
    fp64_cp_out, fp64_cp_lse = independent_cpu_fp64_cp_merge(local_partials_cpu)
    comb_nonfinite_count = (
        sum(
            count_unexpected_nonfinite(
                gathered_local_lse_cpu[r], local_partials_cpu[r][2], allow_matching_neginf=True
            )
            for r in range(topology.cp_size)
        )
        + count_unexpected_nonfinite(cp_out_cpu, ref_local_cp_out, allow_matching_neginf=False)
        + count_unexpected_nonfinite(cp_lse_cpu, ref_local_cp_lse, allow_matching_neginf=True)
        + count_unexpected_nonfinite(cp_out_cpu, fp64_cp_out, allow_matching_neginf=False)
        + count_unexpected_nonfinite(cp_lse_cpu, fp64_cp_lse, allow_matching_neginf=True)
        + count_unexpected_nonfinite(ep_out_cpu, ref_local_ep_out, allow_matching_neginf=False)
        + count_unexpected_nonfinite(tp_ar_cpu, ref_tp_ar, allow_matching_neginf=False)
        + count_unexpected_nonfinite(tp_rs_cpu, ref_tp_rs, allow_matching_neginf=False)
        + count_unexpected_nonfinite(tp_ag_cpu, ref_tp_ag, allow_matching_neginf=False)
    )
    bit_mismatches = max(
        local_lse_bits
        + count_raw_bit_mismatches(cp_out_cpu, ref_local_cp_out)
        + count_raw_bit_mismatches(cp_lse_cpu, ref_local_cp_lse)
        + count_raw_bit_mismatches(ep_out_cpu, ref_local_ep_out)
        + count_raw_bit_mismatches(tp_ar_cpu, ref_tp_ar)
        + count_raw_bit_mismatches(tp_rs_cpu, ref_tp_rs)
        + count_raw_bit_mismatches(tp_ag_cpu, ref_tp_ag)
        + rs_vs_ar_bits,
        comb_nonfinite_count,
    )

    # Accuracy metrics explicitly include BOTH local LSE and combined LSE!
    local_lse_diffs = [
        compute_accuracy_metrics(
            gathered_local_lse_cpu[r], local_partials_cpu[r][2], allow_matching_neginf=True
        )
        for r in range(topology.cp_size)
    ]
    diffs = [
        *local_lse_diffs,
        compute_accuracy_metrics(cp_out_cpu, ref_local_cp_out, allow_matching_neginf=False),
        compute_accuracy_metrics(cp_lse_cpu, ref_local_cp_lse, allow_matching_neginf=True),
        compute_accuracy_metrics(cp_out_cpu, fp64_cp_out, allow_matching_neginf=False),
        compute_accuracy_metrics(cp_lse_cpu, fp64_cp_lse, allow_matching_neginf=True),
        compute_accuracy_metrics(ep_out_cpu, ref_local_ep_out, allow_matching_neginf=False),
        compute_accuracy_metrics(tp_ar_cpu, ref_tp_ar, allow_matching_neginf=False),
        compute_accuracy_metrics(tp_rs_cpu, ref_tp_rs, allow_matching_neginf=False),
        compute_accuracy_metrics(tp_ag_cpu, ref_tp_ag, allow_matching_neginf=False),
    ]
    max_abs = _safe_max_diff([d[0] for d in diffs])
    max_rel = _safe_max_diff([d[1] for d in diffs])

    cp_lse_ref_abs, _ = compute_accuracy_metrics(
        cp_lse_cpu, ref_local_cp_lse, allow_matching_neginf=True
    )
    cp_out_ref_abs, _ = compute_accuracy_metrics(
        cp_out_cpu, ref_local_cp_out, allow_matching_neginf=False
    )
    non_cp_max_abs = _safe_max_diff(
        [
            compute_accuracy_metrics(ep_out_cpu, ref_local_ep_out, allow_matching_neginf=False)[0],
            compute_accuracy_metrics(tp_ar_cpu, ref_tp_ar, allow_matching_neginf=False)[0],
            compute_accuracy_metrics(tp_rs_cpu, ref_tp_rs, allow_matching_neginf=False)[0],
            compute_accuracy_metrics(tp_ag_cpu, ref_tp_ag, allow_matching_neginf=False)[0],
            *(d[0] for d in local_lse_diffs),
        ]
    )
    both_neginf_lse = torch.isneginf(cp_lse_cpu.to(torch.float64)) & torch.isneginf(fp64_cp_lse)
    safe_lse_a = torch.where(
        both_neginf_lse, torch.zeros_like(fp64_cp_lse), cp_lse_cpu.to(torch.float64)
    )
    safe_lse_r = torch.where(both_neginf_lse, torch.zeros_like(fp64_cp_lse), fp64_cp_lse)
    cp_accuracy_ok = (
        comb_nonfinite_count == 0
        and math.isfinite(max_abs)
        and bool(
            torch.allclose(
                cp_out_cpu.to(torch.float64),
                fp64_cp_out,
                atol=cp_tol.out_atol,
                rtol=cp_tol.out_rtol,
            )
        )
        and bool(
            torch.allclose(safe_lse_a, safe_lse_r, atol=cp_tol.lse_atol, rtol=cp_tol.lse_rtol)
        )
        and cp_lse_ref_abs <= cp_tol.lse_atol
        and cp_out_ref_abs <= cp_tol.out_atol
    )
    non_strict_ok = cp_accuracy_ok and math.isfinite(non_cp_max_abs) and non_cp_max_abs <= 1e-2
    accuracy_ok = (bit_mismatches == 0 and cp_accuracy_ok) if topology.strict else non_strict_ok
    passed = accuracy_ok and expert_audit_ok
    comb_errors: list[str] = []
    if comb_nonfinite_count > 0:
        comb_errors.append(
            f"unexpected non-finite values in combined_tp_cp_ep_pipeline "
            f"(count={comb_nonfinite_count})"
        )
    if not expert_audit_ok:
        comb_errors.append(
            f"expert audit failed: rows={expert_audit['executed_expert_rows']} "
            f"vs expected={expected_exec_rows}"
        )

    cp_out_digest = tensor_bit_digest("combined_cp_out", cp_out_cpu)
    cp_lse_digest = tensor_bit_digest("combined_cp_lse", cp_lse_cpu)
    cp_local_lse_digest = tensor_bit_digest(
        "combined_cp_gathered_local_lse", gathered_local_lse_cpu
    )
    ep_out_digest = tensor_bit_digest("combined_ep_out", ep_out_cpu)
    tp_ar_digest = tensor_bit_digest("combined_tp_all_reduce", tp_ar_cpu)
    tp_rs_digest = tensor_bit_digest("combined_tp_reduce_scatter", tp_rs_cpu)
    tp_ag_digest = tensor_bit_digest("combined_tp_all_gather", tp_ag_cpu)

    masked_slot_count = int((~mask_cpu).sum().item())
    return RankCaseRecord(
        case_name="combined_tp_cp_ep_pipeline",
        category="combined_tp_cp_ep",
        status=ValidationStatus.PASSED.value if passed else ValidationStatus.FAILED.value,
        is_empty_edge_case=False,
        active_tokens=int(mask_cpu.any(dim=-1).sum().item()),
        input_tensors=(
            tensor_bit_digest("combined_cp_local_out", local_cp_out_cpu),
            tensor_bit_digest("combined_cp_local_lse", local_cp_lse_cpu),
            tensor_bit_digest("combined_topk_ids", topk_ids_cpu),
            tensor_bit_digest("combined_topk_weights", weights_cpu),
            tensor_bit_digest("combined_valid_mask", mask_cpu),
        ),
        output_tensors=(
            cp_out_digest,
            cp_lse_digest,
            cp_local_lse_digest,
            ep_out_digest,
            tp_ar_digest,
            tp_rs_digest,
            tp_ag_digest,
        ),
        provenance=ProvenanceRecord(
            operator_ids=(
                "rl_engine.distributed.transports.hccl:"
                "AscendDeterministicCollective.merge_cp_attention_partials",
                "rl_engine.distributed.algorithms.expert_parallel:dispatch",
                EXPERT_OPERATOR_ID,
                "rl_engine.distributed.algorithms.expert_parallel:return_and_combine",
                "rl_engine.distributed.transports.hccl:AscendDeterministicCollective.all_reduce",
                "rl_engine.distributed.transports.hccl:AscendDeterministicCollective.reduce_scatter",
                "rl_engine.distributed.transports.hccl:AscendDeterministicCollective.all_gather",
            ),
            backend_id=tp_prov.selected_backend,
            transport_backend_id=ep_transport.backend_id,
            transport_mode=topology.transport_mode,
            contract_ids=(
                f"cp_spec:{cp_spec.fingerprint()}",
                f"cp_local_lse_gather_spec:{cp_lse_gather_spec.fingerprint()}",
                f"ep_plan_fp:{ep_plan.plan_fingerprint()}",
                f"tp_spec:{tp_spec.fingerprint()}",
                f"reduction_order:{order.value}",
            ),
            fallback_detected=bool(tp_prov.fallback or cp_prov.fallback),
            details={
                "actual_backend": topology.backend,
                "actual_dtype": topology.dtype,
                "actual_hidden_dim": topology.hidden_dim,
                "actual_transport_mode": topology.transport_mode,
                "actual_num_experts": topology.num_experts,
                "actual_top_k": topology.top_k,
                "actual_reduction_order": order.value,
                "mesh_layout": topology.mesh_layout,
                "tp_group_ranks": list(membership.tp_group_ranks),
                "cp_group_ranks": list(membership.cp_group_ranks),
                "ep_group_ranks": list(membership.ep_group_ranks),
                "masked_slot_count": masked_slot_count,
                "local_lse_transport_bit_mismatches": local_lse_bits,
                "expert_operator_id": EXPERT_OPERATOR_ID,
                "executed_expert_ids": list(expert_audit["executed_expert_ids"]),
                "executed_expert_rows": int(expert_audit["executed_expert_rows"]),
                "timing_synchronized": True,
                "timing_sync_method": sync_method,
            },
        ),
        accuracy=AccuracyMetricsRecord(
            reference_kind="independent_single_device_tp_cp_ep_pipeline+local_and_combined_lse",
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            bit_mismatches=bit_mismatches,
            accuracy_passed=accuracy_ok,
            accuracy_atol=cp_tol.out_atol,
            accuracy_rtol=cp_tol.out_rtol,
            has_unexpected_nonfinite=(comb_nonfinite_count > 0),
            nonfinite_count=comb_nonfinite_count,
        ),
        stage_timings_ms={
            "cp_lse_gather_ms": cp_lse_gather_ms,
            "cp_merge_ms": cp_ms,
            "ep_moe_ms": ep_ms,
            "tp_collectives_ms": tp_ms,
            "total_ms": total_ms,
        },
        memory=memory,
        collective_digest_checks={
            "cp:combined_cp_out": cp_out_digest.sha256_raw_bytes,
            "cp:combined_cp_lse": cp_lse_digest.sha256_raw_bytes,
            "cp:combined_local_lse": cp_local_lse_digest.sha256_raw_bytes,
            "tp:combined_all_reduce": tp_ar_digest.sha256_raw_bytes,
            "tp:combined_all_gather": tp_ag_digest.sha256_raw_bytes,
        },
        error="; ".join(comb_errors) if comb_errors else None,
    )


def _create_mesh_process_groups(
    mesh: ProcessGroupMesh,
    global_rank: int,
) -> tuple[dist.ProcessGroup, dist.ProcessGroup, dist.ProcessGroup]:
    """Create all TP/CP/EP subgroups collectively in identical order on every rank."""
    my_tp: dist.ProcessGroup | None = None
    my_cp: dist.ProcessGroup | None = None
    my_ep: dist.ProcessGroup | None = None

    for grp_ranks in mesh.tp_groups:
        pg = dist.new_group(ranks=list(grp_ranks))
        if global_rank in grp_ranks:
            my_tp = pg
    for grp_ranks in mesh.cp_groups:
        pg = dist.new_group(ranks=list(grp_ranks))
        if global_rank in grp_ranks:
            my_cp = pg
    for grp_ranks in mesh.ep_groups:
        pg = dist.new_group(ranks=list(grp_ranks))
        if global_rank in grp_ranks:
            my_ep = pg

    if my_tp is None or my_cp is None or my_ep is None:
        raise TopologyValidationError(
            f"rank {global_rank} missing subgroup handle after mesh creation"
        )
    return my_tp, my_cp, my_ep


def _execute_rank_workload(
    topology: AscendTopologySpec,
    mesh: ProcessGroupMesh,
    global_rank: int,
    device: torch.device,
) -> RankValidationRecord:
    """Run all Task 28 cases on one initialized rank and return its complete record."""
    synchronize_device_for_timing(device)
    rank_t0 = time.perf_counter()
    membership = mesh.rank_membership(global_rank)
    hostname = socket.gethostname()
    use_npu = device.type == "npu"

    tp_group, cp_group, ep_group = _create_mesh_process_groups(mesh, global_rank)
    expert_fn = make_deterministic_expert_fn(topology.num_experts, topology.hidden_dim)

    cases: list[RankCaseRecord] = []
    rank_errors: list[str] = []

    ep_cfg = HCCLEPTransportConfig(
        mode=EPTransportMode(topology.transport_mode),
        strict=topology.strict,
        verify_counts=True,
        use_dedicated_stream=use_npu,
    )
    ep_transport = HCCLEPTransport(group=ep_group, device=device, config=ep_cfg)

    with (
        AscendDeterministicCollective(
            group=tp_group,
            device=device,
            max_size_bytes=16 * 1024 * 1024,
            max_workspace_bytes=_COLLECTIVE_WORKSPACE_CAP_BYTES,
            reduction_order=topology.reduction_order,
            strict=topology.strict,
            allow_cpu_simulation=not use_npu,
            require_single_node=(topology.num_nodes == 1),
            enable_accounting=True,
            config_name=f"{topology.name}:tp",
            tp_world_size=topology.tp_size,
            cp_world_size=topology.cp_size,
        ) as tp_coll,
        AscendDeterministicCollective(
            group=cp_group,
            device=device,
            max_size_bytes=16 * 1024 * 1024,
            max_workspace_bytes=_COLLECTIVE_WORKSPACE_CAP_BYTES,
            reduction_order=topology.reduction_order,
            strict=topology.strict,
            allow_cpu_simulation=not use_npu,
            require_single_node=(topology.num_nodes == 1),
            enable_accounting=True,
            config_name=f"{topology.name}:cp",
            tp_world_size=topology.tp_size,
            cp_world_size=topology.cp_size,
        ) as cp_coll,
    ):
        for moe_case_name in MOE_WORKLOAD_CASES:
            case_rec = _run_moe_ep_case(
                case_name=moe_case_name,
                topology=topology,
                membership=membership,
                ep_transport=ep_transport,
                device=device,
                expert_fn=expert_fn,
            )
            cases.append(case_rec)
            if case_rec.status != ValidationStatus.PASSED.value:
                rank_errors.append(
                    f"case {moe_case_name} failed: "
                    f"bit_mismatches={case_rec.accuracy.bit_mismatches}"
                )

        tp_rec = _run_tp_collectives_case(
            topology=topology,
            membership=membership,
            tp_coll=tp_coll,
            device=device,
        )
        cases.append(tp_rec)
        if tp_rec.status != ValidationStatus.PASSED.value:
            rank_errors.append(
                f"case tp_collectives failed: bit_mismatches={tp_rec.accuracy.bit_mismatches}"
            )

        cp_rec = _run_cp_merge_case(
            topology=topology,
            membership=membership,
            cp_coll=cp_coll,
            device=device,
        )
        cases.append(cp_rec)
        if cp_rec.status != ValidationStatus.PASSED.value:
            rank_errors.append(
                f"case cp_attention_merge failed: bit_mismatches={cp_rec.accuracy.bit_mismatches}"
            )

        comb_rec = _run_combined_tp_cp_ep_case(
            topology=topology,
            mesh=mesh,
            membership=membership,
            tp_coll=tp_coll,
            cp_coll=cp_coll,
            ep_transport=ep_transport,
            device=device,
            expert_fn=expert_fn,
        )
        cases.append(comb_rec)
        if comb_rec.status != ValidationStatus.PASSED.value:
            rank_errors.append(
                "case combined_tp_cp_ep_pipeline failed: "
                f"bit_mismatches={comb_rec.accuracy.bit_mismatches}, "
                f"max_abs={comb_rec.accuracy.max_abs_diff}"
            )

    dist.barrier()
    synchronize_device_for_timing(device)
    wall_ms = (time.perf_counter() - rank_t0) * 1000.0
    return RankValidationRecord(
        global_rank=global_rank,
        hostname=hostname,
        device=str(device),
        membership=membership,
        cases=tuple(cases),
        rank_passed=(len(rank_errors) == 0),
        rank_errors=tuple(rank_errors),
        rank_wall_time_ms=wall_ms,
    )


def _resolve_extension_stages(
    topology: AscendTopologySpec,
    mesh: ProcessGroupMesh,
    rank_records: Sequence[RankValidationRecord],
    extension_hooks: Mapping[str, ExtensionHook] | None,
) -> tuple[ExtensionStageRecord, ...]:
    by_id: dict[str, ExtensionStageRecord] = {
        st.stage_id: st for st in default_deferred_extension_stages()
    }
    if extension_hooks:
        for stage_id, hook in extension_hooks.items():
            res = hook(topology, mesh, rank_records)
            if not isinstance(res, ExtensionStageRecord):
                raise TopologyValidationError(
                    f"extension hook {stage_id!r} must return an ExtensionStageRecord"
                )
            by_id[res.stage_id] = res
    return tuple(by_id.values())


def run_in_initialized_process_group(
    topology: AscendTopologySpec,
    *,
    device: torch.device | None = None,
    extension_hooks: Mapping[str, ExtensionHook] | None = None,
) -> ConfigurationValidationReport:
    """Run Task 28 validation inside an already-initialized distributed world (e.g. torchrun)."""
    if not dist.is_available() or not dist.is_initialized():
        raise TopologyValidationError(
            "torch.distributed must be initialized before run_in_initialized_process_group"
        )
    actual_ws = int(dist.get_world_size())
    actual_rank = int(dist.get_rank())
    actual_backend = str(dist.get_backend()).lower()
    if actual_ws != topology.world_size:
        raise TopologyValidationError(
            f"initialized world_size ({actual_ws}) != topology.world_size ({topology.world_size})"
        )
    if topology.backend not in actual_backend:
        raise TopologyValidationError(
            f"initialized backend ({actual_backend!r}) does not match "
            f"topology.backend ({topology.backend!r})"
        )

    mesh = build_process_group_mesh(topology)
    mem = mesh.rank_membership(actual_rank)
    if device is None:
        if topology.backend == "hccl":
            import torch_npu  # noqa: F401

            torch.npu.set_device(mem.local_rank)
            resolved_device = torch.device("npu", mem.local_rank)
        else:
            resolved_device = torch.device("cpu")
    else:
        resolved_device = torch.device(device)

    local_rec = _execute_rank_workload(topology, mesh, actual_rank, resolved_device)
    gathered: list[RankValidationRecord | None] = [None] * topology.world_size
    dist.all_gather_object(gathered, local_rec)
    complete = [r for r in gathered if r is not None]
    stages = _resolve_extension_stages(topology, mesh, complete, extension_hooks)
    return aggregate_rank_records(
        topology,
        complete,
        strict=topology.strict,
        extension_stages=stages,
    )


def _write_rank_record_file(result_dir: str, rank: int, record: RankValidationRecord) -> str:
    """Write a rank record atomically to disk so children never stall on pipe buffers."""
    final_path = Path(result_dir) / f"rank_{rank}.pkl"
    tmp_path = Path(result_dir) / f"rank_{rank}.pkl.tmp"
    with tmp_path.open("wb") as fh:
        pickle.dump(record, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(final_path)
    return str(final_path)


def _mp_spawn_worker(
    rank: int,
    topology_dict: dict[str, Any],
    init_method: str,
    result_dir: str,
    result_queue: Any,
) -> None:
    topology = AscendTopologySpec.from_dict(topology_dict)
    mesh = build_process_group_mesh(topology)
    membership = mesh.rank_membership(rank)

    device = torch.device("cpu")
    initialized = False
    try:
        if topology.backend == "hccl":
            import torch_npu  # noqa: F401

            torch.npu.set_device(membership.local_rank)
            device = torch.device("npu", membership.local_rank)

        dist.init_process_group(
            backend=topology.backend,
            init_method=init_method,
            rank=rank,
            world_size=topology.world_size,
            timeout=timedelta(minutes=3),
        )
        initialized = True
        rec = _execute_rank_workload(topology, mesh, rank, device)
    except Exception as exc:
        rec = RankValidationRecord(
            global_rank=rank,
            hostname=socket.gethostname(),
            device=str(device),
            membership=membership,
            cases=(),
            rank_passed=False,
            rank_errors=(f"{type(exc).__name__}: {exc}",),
            rank_wall_time_ms=0.0,
        )
    finally:
        if initialized:
            dist.destroy_process_group()

    record_path = _write_rank_record_file(result_dir, rank, rec)
    result_queue.put((rank, record_path, bool(rec.rank_passed)))


def _terminate_and_cleanup_processes(processes: Sequence[Any], grace_seconds: float = 1.0) -> None:
    """Deterministically terminate and reap any surviving worker child processes."""
    for proc in processes:
        if proc.is_alive():
            try:
                proc.terminate()
            except Exception:
                pass
    deadline = time.monotonic() + grace_seconds
    for proc in processes:
        remaining = max(0.0, deadline - time.monotonic())
        proc.join(timeout=remaining)
    for proc in processes:
        if proc.is_alive():
            try:
                proc.kill()
            except Exception:
                pass
            proc.join(timeout=1.0)


def _drain_result_queue(
    result_queue: Any,
    collected_paths: dict[int, str],
    failed_ranks: set[int],
    *,
    poll_timeout: float,
) -> None:
    while True:
        try:
            item = result_queue.get(timeout=poll_timeout)
        except queue.Empty:
            break
        if isinstance(item, tuple) and len(item) >= 2:
            rank_idx = int(item[0])
            collected_paths[rank_idx] = str(item[1])
            if len(item) >= 3 and not bool(item[2]):
                failed_ranks.add(rank_idx)
        poll_timeout = 0.0


def run_single_topology_validation(
    topology: AscendTopologySpec,
    *,
    extension_hooks: Mapping[str, ExtensionHook] | None = None,
    timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
    _worker_fn: Callable[..., None] = _mp_spawn_worker,
) -> ConfigurationValidationReport:
    """Spawn local multi-rank workers, drain results concurrently, and aggregate all ranks.

    Workers persist their full :class:`RankValidationRecord` to a temporary directory and
    send only a tiny ``(rank, path)`` notification over ``multiprocessing.Queue`` while the
    parent drains the queue concurrently with child execution. This eliminates OS pipe-buffer
    deadlocks on large world sizes (e.g. ``world_size=8``) and enforces a bounded timeout
    with deterministic child termination and cleanup.
    """
    if topology.num_nodes != 1:
        raise TopologyValidationError(
            f"run_single_topology_validation spawns local single-node processes only "
            f"(got num_nodes={topology.num_nodes}); use run_in_initialized_process_group "
            "under a multi-node launcher (e.g. torchrun) for multi_node_npu"
        )
    if topology.backend == "hccl":
        npus = _npu_device_count()
        if npus < topology.world_size:
            raise TopologyValidationError(
                f"HCCL topology requires {topology.world_size} Ascend NPUs, found {npus}"
            )
    if timeout_seconds <= 0:
        raise TopologyValidationError(f"timeout_seconds must be > 0; got {timeout_seconds!r}")

    mesh = build_process_group_mesh(topology)
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    collected_paths: dict[int, str] = {}
    failed_ranks: set[int] = set()
    timed_out_ranks: list[int] = []
    crashed_ranks: dict[int, int] = {}

    with tempfile.TemporaryDirectory(prefix="task28_topo_") as result_dir:
        store_file = Path(result_dir) / "dist_filestore"
        init_method = f"file://{store_file}"
        spawn_ctx = mp.spawn(
            _worker_fn,
            args=(topology.to_dict(), init_method, result_dir, result_queue),
            nprocs=topology.world_size,
            join=False,
        )
        assert spawn_ctx is not None
        processes = list(spawn_ctx.processes)
        deadline = time.monotonic() + float(timeout_seconds)
        peer_abort_deadline: float | None = None

        try:
            while True:
                _drain_result_queue(result_queue, collected_paths, failed_ranks, poll_timeout=0.05)
                all_done = all(not p.is_alive() for p in processes)
                if all_done:
                    _drain_result_queue(
                        result_queue, collected_paths, failed_ranks, poll_timeout=0.01
                    )
                    break

                # If any rank failed or crashed early, give peers a short grace period to
                # report their own errors cleanly before terminating orphaned waiters.
                any_crashed = any(
                    not p.is_alive() and p.exitcode not in (0, None) for p in processes
                )
                if (failed_ranks or any_crashed) and peer_abort_deadline is None:
                    peer_abort_deadline = min(deadline, time.monotonic() + 3.0)

                effective_deadline = (
                    peer_abort_deadline if peer_abort_deadline is not None else deadline
                )
                if time.monotonic() >= effective_deadline:
                    timed_out_ranks = [
                        r for r, p in enumerate(processes) if p.is_alive()
                    ]
                    _terminate_and_cleanup_processes(processes)
                    _drain_result_queue(
                        result_queue, collected_paths, failed_ranks, poll_timeout=0.01
                    )
                    break

            for r, p in enumerate(processes):
                p.join(timeout=1.0)
                if p.exitcode not in (0, None) and r not in timed_out_ranks:
                    crashed_ranks[r] = int(p.exitcode)
        finally:
            _terminate_and_cleanup_processes(processes, grace_seconds=0.2)
            result_queue.close()
            if timed_out_ranks or crashed_ranks:
                result_queue.cancel_join_thread()
            else:
                result_queue.join_thread()

        rank_records: list[RankValidationRecord] = []
        for r in range(topology.world_size):
            path_str = collected_paths.get(r)
            if path_str is None:
                fallback_path = Path(result_dir) / f"rank_{r}.pkl"
                if fallback_path.exists():
                    path_str = str(fallback_path)
            if path_str is not None and Path(path_str).exists():
                with Path(path_str).open("rb") as fh:
                    rank_records.append(pickle.load(fh))
            elif r in timed_out_ranks:
                rank_records.append(
                    RankValidationRecord(
                        global_rank=r,
                        hostname=socket.gethostname(),
                        device="cpu" if topology.backend == "gloo" else f"npu:{r}",
                        membership=mesh.rank_membership(r),
                        cases=(),
                        rank_passed=False,
                        rank_errors=(
                            f"worker rank {r} timed out after {timeout_seconds:.2f}s "
                            "and was terminated",
                        ),
                        rank_wall_time_ms=float(timeout_seconds) * 1000.0,
                    )
                )
            elif r in crashed_ranks:
                rank_records.append(
                    RankValidationRecord(
                        global_rank=r,
                        hostname=socket.gethostname(),
                        device="cpu" if topology.backend == "gloo" else f"npu:{r}",
                        membership=mesh.rank_membership(r),
                        cases=(),
                        rank_passed=False,
                        rank_errors=(
                            f"worker rank {r} exited abnormally with exitcode={crashed_ranks[r]}",
                        ),
                        rank_wall_time_ms=0.0,
                    )
                )

    stages = _resolve_extension_stages(topology, mesh, rank_records, extension_hooks)
    return aggregate_rank_records(
        topology,
        rank_records,
        strict=topology.strict,
        extension_stages=stages,
    )


def _classify_unexecutable_reason(
    spec: AscendTopologySpec,
    *,
    requested_backend: str,
    available_world_size: int,
    available_num_nodes: int,
    available_npus: int,
) -> tuple[ValidationStatus, str] | None:
    """Return ``(status, reason)`` if ``spec`` cannot execute via the local single-node runner."""
    if spec.execution_scope is ExecutionScope.MULTI_NODE_NPU or spec.num_nodes != 1:
        if available_num_nodes < spec.num_nodes or requested_backend != "hccl":
            return (
                ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE,
                f"multi-node NPU topology ({spec.num_nodes}x{spec.devices_per_node} HCCL) "
                f"not available on local {requested_backend} host "
                f"(num_nodes={available_num_nodes})",
            )
        return (
            ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE,
            f"multi-node NPU topology ({spec.num_nodes}x{spec.devices_per_node} HCCL) "
            f"cannot be spawned by local single-node runner (num_nodes={spec.num_nodes}); "
            "use run_in_initialized_process_group under a multi-node launcher (e.g. torchrun)",
        )
    if spec.backend == "hccl":
        if requested_backend != "hccl":
            return (
                ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE,
                "real Ascend NPU/HCCL topology not executed during CPU/Gloo simulation run",
            )
        if available_npus < spec.world_size:
            return (
                ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE,
                f"requires {spec.world_size} Ascend NPUs with torch_npu, found {available_npus}",
            )
    if spec.backend != requested_backend:
        return (
            ValidationStatus.NOT_RUN,
            f"topology backend {spec.backend!r} != requested backend {requested_backend!r}",
        )
    if spec.world_size > available_world_size:
        return (
            ValidationStatus.NOT_RUN,
            f"topology world_size={spec.world_size} exceeds requested "
            f"world_size={available_world_size}",
        )
    return None


def run_ascend_topology_validation(
    topologies: Sequence[AscendTopologySpec],
    *,
    requested_backend: str = "gloo",
    requested_world_size: int = 4,
    available_num_nodes: int = 1,
    strict: bool = True,
    extension_hooks: Mapping[str, ExtensionHook] | None = None,
    timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
) -> TopologyValidationReport:
    """Execute eligible topologies and emit a strict non-generalizing validation report.

    When ``strict=True``, strict enforcement is propagated to every executed topology spec
    (overriding any ``strict=False`` preset entries) so report strictness, execution
    strictness, aggregation, and pass/fail status can never diverge.
    """
    if not topologies:
        raise TopologyValidationError("topologies must be non-empty")

    norm_backend = str(requested_backend).strip().lower()
    effective_strict = bool(strict)
    available_npus = _npu_device_count() if norm_backend == "hccl" else 0

    validated: list[ConfigurationValidationReport] = []
    failed: list[ConfigurationValidationReport] = []
    skipped: list[SkippedConfigurationRecord] = []

    for raw_spec in topologies:
        # Unify strictness: strict=True always enforces strict mode on every spec.
        spec = (
            replace(raw_spec, strict=True)
            if effective_strict and not raw_spec.strict
            else raw_spec
        )
        skip_info = _classify_unexecutable_reason(
            spec,
            requested_backend=norm_backend,
            available_world_size=requested_world_size,
            available_num_nodes=available_num_nodes,
            available_npus=available_npus,
        )
        if skip_info is not None:
            status, reason = skip_info
            skipped.append(SkippedConfigurationRecord(topology=spec, status=status, reason=reason))
            continue

        cfg_report = run_single_topology_validation(
            spec,
            extension_hooks=extension_hooks,
            timeout_seconds=timeout_seconds,
        )
        if cfg_report.passed:
            validated.append(cfg_report)
        else:
            failed.append(cfg_report)

    return TopologyValidationReport(
        schema_version=REPORT_SCHEMA_VERSION,
        execution_host=socket.gethostname(),
        requested_backend=norm_backend,
        requested_world_size=requested_world_size,
        strict=effective_strict,
        validated_configurations=tuple(validated),
        failed_configurations=tuple(failed),
        unvalidated_or_skipped_configurations=tuple(skipped),
        library_versions=collect_runtime_library_versions(),
    )


__all__ = [
    "DEFAULT_WORKER_TIMEOUT_SECONDS",
    "EXPERT_OPERATOR_ID",
    "ExtensionHook",
    "MOE_WORKLOAD_CASES",
    "MoEWorkloadCase",
    "build_moe_workload_case",
    "compute_accuracy_metrics",
    "count_raw_bit_mismatches",
    "count_unexpected_nonfinite",
    "independent_cpu_fp64_cp_merge",
    "independent_fixed_tree_reduce",
    "independent_moe_forward_reference",
    "independent_same_device_cp_merge",
    "make_deterministic_expert_fn",
    "run_ascend_topology_validation",
    "run_in_initialized_process_group",
    "run_single_topology_validation",
    "synchronize_device_for_timing",
    "tensor_bit_digest",
]
