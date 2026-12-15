# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Multi-rank Ascend TP/CP/EP workload generators, independent oracles, and runner.

Exercises Tasks 23-25 primitives across explicit 2D/3D process-group meshes:
- Task 23 (:class:`AscendDeterministicCollective`): TP ``all_reduce``,
  ``reduce_scatter``, ``all_gather``, and CP attention ``(out, lse)`` merge.
- Task 24 (:mod:`rl_engine.distributed.algorithms.expert_parallel`):
  ``EPTopology``, ``build_ep_dispatch_plan``, ``dispatch``,
  ``apply_local_experts``, and ``return_and_combine``.
- Task 25 (:class:`HCCLEPTransport`): variable-count ``all_to_all`` and ``p2p``
  exchanges with 0-numel safety and buffer/sync stats.

Every rank records its full execution provenance, raw-byte tensor digests,
independent-reference accuracy & raw bit-mismatch counts, per-stage timings,
and device-truthful memory metrics (NPU peak memory via
``torch.npu.max_memory_allocated`` ONLY on NPU; strictly ``None`` on CPU/Gloo).
"""

from __future__ import annotations

import hashlib
import os
import queue
import socket
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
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


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _npu_device_count() -> int:
    try:
        import torch_npu  # noqa: F401

        if hasattr(torch, "npu") and torch.npu.is_available():
            return int(torch.npu.device_count())
    except Exception:
        pass
    return 0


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


def compute_accuracy_metrics(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    """Compute ``(max_abs_diff, max_rel_diff)`` in FP64 against an independent reference."""
    a64 = actual.detach().to(device="cpu", dtype=torch.float64)
    r64 = reference.detach().to(device="cpu", dtype=torch.float64)
    if a64.shape != r64.shape:
        raise TopologyValidationError(
            f"accuracy comparison shape mismatch: {tuple(a64.shape)} vs {tuple(r64.shape)}"
        )
    if a64.numel() == 0:
        return 0.0, 0.0
    # Treat matching -inf/-inf (e.g. masked LSE rows) as exact zero diff.
    both_neginf = torch.isneginf(a64) & torch.isneginf(r64)
    abs_diff = torch.where(both_neginf, torch.zeros_like(a64), (a64 - r64).abs())
    max_abs = float(abs_diff.max().item())
    denom = torch.where(both_neginf, torch.ones_like(r64), r64.abs().clamp_min(1e-12))
    rel_diff = torch.where(both_neginf, torch.zeros_like(a64), abs_diff / denom)
    max_rel = float(rel_diff.max().item())
    return max_abs, max_rel


# ---------------------------------------------------------------------------
# Independent single-device / fixed-order mathematical references (no self-check)
# ---------------------------------------------------------------------------


def make_deterministic_expert_fn(
    num_experts: int,
    hidden_dim: int,
    *,
    seed: int = 20260563,
) -> Callable[[int, torch.Tensor], torch.Tensor]:
    """Batch-size-independent per-expert affine transform for deterministic EP parity."""
    gen = torch.Generator().manual_seed(seed)
    scales = torch.linspace(0.55, 1.45, num_experts, dtype=torch.float32).unsqueeze(-1)
    bias = torch.randn(num_experts, hidden_dim, generator=gen, dtype=torch.float32) * 0.2

    def expert_fn(global_eid: int, x: torch.Tensor) -> torch.Tensor:
        s = scales[global_eid].to(device=x.device, dtype=torch.float32)
        b = bias[global_eid].to(device=x.device, dtype=torch.float32)
        return (x.to(torch.float32) * s + b).to(dtype=x.dtype)

    return expert_fn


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
    weights = torch.rand(num_tokens, top_k, generator=gen, dtype=torch.float32) + 0.1
    weights = (weights / weights.sum(dim=-1, keepdim=True)).to(dtype)
    valid_mask = torch.ones((num_tokens, top_k), dtype=torch.bool)

    if num_tokens == 0:
        topk_ids = torch.empty((0, top_k), dtype=torch.int64)
    elif case_name == "moe_balanced":
        rows = [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)]
        topk_ids = torch.stack(rows, dim=0).to(torch.int64)
        if num_tokens >= 2 and top_k >= 2:
            valid_mask[0, -1] = False
            topk_ids[0, -1] = -1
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
) -> MemoryMetricsRecord:
    if device.type == "npu":
        torch.npu.synchronize(device)
        peak_bytes = int(torch.npu.max_memory_allocated(device))
        return MemoryMetricsRecord(
            device_type="npu",
            npu_memory_available=True,
            npu_peak_memory_bytes=peak_bytes,
            transport_peak_buffer_bytes=transport_peak_buffer_bytes,
            collective_max_workspace_bytes=collective_max_workspace_bytes,
        )
    # CPU / Gloo: NEVER misreport NPU peak memory on CPU.
    return MemoryMetricsRecord(
        device_type="cpu",
        npu_memory_available=False,
        npu_peak_memory_bytes=None,
        transport_peak_buffer_bytes=transport_peak_buffer_bytes,
        collective_max_workspace_bytes=collective_max_workspace_bytes,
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

    _reset_device_peak_memory(device)
    t_total_start = time.perf_counter()

    h_dev = workload.hidden_states.to(device=device)
    ids_dev = workload.topk_ids.to(device=device)
    w_dev = workload.topk_weights.to(device=device)
    m_dev = workload.valid_mask.to(device=device)

    t0 = time.perf_counter()
    plan = build_ep_dispatch_plan(
        ep_topo,
        ids_dev,
        topk_weights=w_dev,
        valid_mask=m_dev,
        hidden_dim=topology.hidden_dim,
        dtype=wire_dtype,
        transport=ep_transport,
    )
    plan.verify_invariants()
    plan_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    disp = dispatch(plan, h_dev, transport=ep_transport)
    dispatch_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    exp_out = apply_local_experts(disp, expert_fn)
    expert_ms = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    out_dev = return_and_combine(
        plan,
        exp_out,
        ids_dev,
        w_dev,
        m_dev,
        transport=ep_transport,
    )
    return_combine_ms = (time.perf_counter() - t3) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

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
    bit_mismatches = count_raw_bit_mismatches(out_cpu, ref_out)
    max_abs, max_rel = compute_accuracy_metrics(out_cpu, ref_out)
    passed = (bit_mismatches == 0) if topology.strict else (max_abs <= 1e-2)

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
        ),
        output_tensors=(tensor_bit_digest("moe_output", out_cpu),),
        provenance=ProvenanceRecord(
            operator_ids=(
                "rl_engine.distributed.algorithms.expert_parallel:build_ep_dispatch_plan",
                "rl_engine.distributed.algorithms.expert_parallel:dispatch",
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
                "ep_world_size": topology.ep_size,
                "ep_rank": membership.ep_rank,
                "send_rank_counts": list(plan.mappings.send_rank_counts),
                "recv_rank_counts": list(plan.mappings.recv_rank_counts),
                "local_expert_counts": list(plan.mappings.local_expert_counts),
            },
        ),
        accuracy=AccuracyMetricsRecord(
            reference_kind="independent_single_device_moe_forward",
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            bit_mismatches=bit_mismatches,
            accuracy_passed=passed,
            accuracy_atol=0.0 if topology.strict else 1e-2,
            accuracy_rtol=0.0 if topology.strict else 1e-2,
        ),
        stage_timings_ms={
            "plan_ms": plan_ms,
            "dispatch_ms": dispatch_ms,
            "expert_ms": expert_ms,
            "return_combine_ms": return_combine_ms,
            "total_ms": total_ms,
        },
        memory=memory,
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

    # Deterministic inputs across the TP subgroup keyed by (dp, ep, cp).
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

    _reset_device_peak_memory(device)
    t_start = time.perf_counter()

    local_in_dev = local_in_cpu.to(device=device)
    local_ag_dev = local_ag_in_cpu.to(device=device)

    t0 = time.perf_counter()
    ar_out_dev = tp_coll.all_reduce(local_in_dev, spec=tp_sum_spec)
    ar_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    rs_out_dev = tp_coll.reduce_scatter(local_in_dev, spec=tp_sum_spec)
    rs_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    ag_out_dev = tp_coll.all_gather(local_ag_dev)
    ag_ms = (time.perf_counter() - t2) * 1000.0
    total_ms = (time.perf_counter() - t_start) * 1000.0

    acct = tp_coll.accounting.summary()
    memory = _capture_memory_metrics(
        device,
        collective_max_workspace_bytes=int(acct["max_gather_workspace_bytes"]),
    )

    # Independent oracles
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

    ar_bits = count_raw_bit_mismatches(ar_cpu, ref_ar)
    rs_bits = count_raw_bit_mismatches(rs_cpu, ref_rs)
    ag_bits = count_raw_bit_mismatches(ag_cpu, ref_ag)
    total_bits = ar_bits + rs_bits + ag_bits

    abs_ar, rel_ar = compute_accuracy_metrics(ar_cpu, ref_ar)
    abs_rs, rel_rs = compute_accuracy_metrics(rs_cpu, ref_rs)
    abs_ag, rel_ag = compute_accuracy_metrics(ag_cpu, ref_ag)
    max_abs = max(abs_ar, abs_rs, abs_ag)
    max_rel = max(rel_ar, rel_rs, rel_ag)
    passed = (total_bits == 0) if topology.strict else (max_abs <= 1e-2)

    ar_digest = tensor_bit_digest("tp_all_reduce_out", ar_cpu)
    rs_digest = tensor_bit_digest("tp_reduce_scatter_out", rs_cpu)
    ag_digest = tensor_bit_digest("tp_all_gather_out", ag_cpu)

    return RankCaseRecord(
        case_name="tp_collectives",
        category="tp_collective",
        status=ValidationStatus.PASSED.value if passed else ValidationStatus.FAILED.value,
        is_empty_edge_case=False,
        active_tokens=total_rows,
        input_tensors=(tensor_bit_digest("tp_local_input", local_in_cpu),),
        output_tensors=(ar_digest, rs_digest, ag_digest),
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
            details={"tp_provenance": tp_prov.to_dict()},
        ),
        accuracy=AccuracyMetricsRecord(
            reference_kind="independent_fixed_tree_oracle",
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            bit_mismatches=total_bits,
            accuracy_passed=passed,
            accuracy_atol=0.0 if topology.strict else 1e-2,
            accuracy_rtol=0.0 if topology.strict else 1e-2,
        ),
        stage_timings_ms={
            "all_reduce_ms": ar_ms,
            "reduce_scatter_ms": rs_ms,
            "all_gather_ms": ag_ms,
            "total_ms": total_ms,
        },
        memory=memory,
        collective_digest_checks={
            "tp:all_reduce": ar_digest.sha256_raw_bytes,
            "tp:all_gather": ag_digest.sha256_raw_bytes,
        },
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
        # Assign reversed global block index to verify canonical ordering.
        blk_idx = topology.cp_size - 1 - r
        all_partials_cpu.append((blk_idx, r_out, r_lse))

    local_blk, local_out_cpu, local_lse_cpu = all_partials_cpu[membership.cp_rank]

    _reset_device_peak_memory(device)
    t_start = time.perf_counter()

    local_out_dev = local_out_cpu.to(device=device)
    local_lse_dev = local_lse_cpu.to(device=device)

    t0 = time.perf_counter()
    gathered_out = cp_coll.all_gather(local_out_dev.unsqueeze(0), spec=cp_gather_spec)
    gather_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    merged_out_dev, merged_lse_dev = cp_coll.merge_cp_attention_partials(
        local_out_dev,
        local_lse_dev,
        global_block_index=local_blk,
        spec=cp_spec,
    )
    merge_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    repeat_out_dev, repeat_lse_dev = cp_coll.merge_cp_attention_partials(
        local_out_dev,
        local_lse_dev,
        global_block_index=local_blk,
        spec=cp_spec,
    )
    repeat_ms = (time.perf_counter() - t2) * 1000.0
    total_ms = (time.perf_counter() - t_start) * 1000.0

    acct = cp_coll.accounting.summary()
    memory = _capture_memory_metrics(
        device,
        collective_max_workspace_bytes=int(acct["max_gather_workspace_bytes"]),
    )

    # Axis 1 (Invariance, bitwise): transport gather + same-device oracle + repeat call.
    transport_bits = sum(
        count_raw_bit_mismatches(gathered_out[r], all_partials_cpu[r][1])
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
    total_bits = transport_bits + same_dev_bits + repeat_bits

    # Axis 2 (Accuracy): independent CPU FP64 reference vs contract tolerances.
    fp64_out, fp64_lse = independent_cpu_fp64_cp_merge(all_partials_cpu)
    merged_out_cpu = merged_out_dev.detach().to("cpu")
    merged_lse_cpu = merged_lse_dev.detach().to("cpu")
    abs_out, rel_out = compute_accuracy_metrics(merged_out_cpu, fp64_out)
    abs_lse, rel_lse = compute_accuracy_metrics(merged_lse_cpu, fp64_lse)
    out_close = bool(
        torch.allclose(
            merged_out_cpu.to(torch.float64),
            fp64_out,
            atol=cp_tol.out_atol,
            rtol=cp_tol.out_rtol,
        )
    )
    both_neginf_lse = torch.isneginf(merged_lse_cpu.to(torch.float64)) & torch.isneginf(fp64_lse)
    safe_lse_a = torch.where(
        both_neginf_lse, torch.zeros_like(fp64_lse), merged_lse_cpu.to(torch.float64)
    )
    safe_lse_r = torch.where(both_neginf_lse, torch.zeros_like(fp64_lse), fp64_lse)
    lse_close = bool(
        torch.allclose(safe_lse_a, safe_lse_r, atol=cp_tol.lse_atol, rtol=cp_tol.lse_rtol)
    )
    accuracy_passed = out_close and lse_close
    passed = accuracy_passed and (total_bits == 0 if topology.strict else True)

    out_digest = tensor_bit_digest("cp_merged_out", merged_out_cpu)
    lse_digest = tensor_bit_digest("cp_merged_lse", merged_lse_cpu)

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
        output_tensors=(out_digest, lse_digest),
        provenance=ProvenanceRecord(
            operator_ids=(
                "rl_engine.distributed.transports.hccl:"
                "AscendDeterministicCollective.merge_cp_attention_partials",
            ),
            backend_id=cp_prov.selected_backend,
            transport_backend_id=None,
            transport_mode=None,
            contract_ids=(
                f"cp_merge_spec:{cp_spec.fingerprint()}",
                f"cp_gather_spec:{cp_gather_spec.fingerprint()}",
            ),
            fallback_detected=bool(cp_prov.fallback),
            details={"cp_provenance": cp_prov.to_dict(), "cp_tolerance": cp_tol.to_dict()},
        ),
        accuracy=AccuracyMetricsRecord(
            reference_kind="independent_same_device_cp_merge+cpu_fp64_accuracy",
            max_abs_diff=max(abs_out, abs_lse),
            max_rel_diff=max(rel_out, rel_lse),
            bit_mismatches=total_bits,
            accuracy_passed=accuracy_passed,
            accuracy_atol=cp_tol.out_atol,
            accuracy_rtol=cp_tol.out_rtol,
        ),
        stage_timings_ms={
            "gather_ms": gather_ms,
            "merge_ms": merge_ms,
            "repeat_ms": repeat_ms,
            "total_ms": total_ms,
        },
        memory=memory,
        collective_digest_checks={
            "cp:merged_out": out_digest.sha256_raw_bytes,
            "cp:merged_lse": lse_digest.sha256_raw_bytes,
        },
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
    """Deterministically build CP partials and MoE routing for ``target_rank``."""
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
        partials.append((topo.cp_size - 1 - cp_i, part_out, part_lse))

    # Routing for this rank's tokens after CP attention merge.
    route_gen = torch.Generator().manual_seed(660000 + target_rank * 73)
    rows = [
        torch.randperm(topo.num_experts, generator=route_gen)[: topo.top_k]
        for _ in range(num_tokens)
    ]
    topk_ids = torch.stack(rows, dim=0).to(torch.int64)
    weights = torch.rand(num_tokens, topo.top_k, generator=route_gen, dtype=torch.float32) + 0.1
    weights = (weights / weights.sum(dim=-1, keepdim=True)).to(wire_dtype)
    valid_mask = torch.ones((num_tokens, topo.top_k), dtype=torch.bool)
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

    _reset_device_peak_memory(device)
    t_start = time.perf_counter()

    # Stage 1: CP attention merge on cp_group
    t0 = time.perf_counter()
    cp_out_dev, cp_lse_dev = cp_coll.merge_cp_attention_partials(
        local_cp_out_cpu.to(device=device),
        local_cp_lse_cpu.to(device=device),
        global_block_index=local_blk,
        spec=cp_spec,
    )
    cp_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 2: MoE EP dispatch -> local experts -> return & combine on ep_group
    t1 = time.perf_counter()
    ids_dev = topk_ids_cpu.to(device=device)
    w_dev = weights_cpu.to(device=device)
    m_dev = mask_cpu.to(device=device)
    ep_plan = build_ep_dispatch_plan(
        ep_topo,
        ids_dev,
        topk_weights=w_dev,
        valid_mask=m_dev,
        hidden_dim=topology.hidden_dim,
        dtype=wire_dtype,
        transport=ep_transport,
    )
    ep_plan.verify_invariants()
    ep_in_dev = cp_out_dev.reshape(num_tokens, topology.hidden_dim).contiguous()
    ep_disp = dispatch(ep_plan, ep_in_dev, transport=ep_transport)
    ep_exp = apply_local_experts(ep_disp, expert_fn)
    ep_out_dev = return_and_combine(
        ep_plan, ep_exp, ids_dev, w_dev, m_dev, transport=ep_transport
    )
    ep_ms = (time.perf_counter() - t1) * 1000.0

    # Stage 3: TP deterministic all_reduce + reduce_scatter + all_gather on tp_group
    t2 = time.perf_counter()
    tp_ar_dev = tp_coll.all_reduce(ep_out_dev, spec=tp_spec)
    tp_rs_dev = tp_coll.reduce_scatter(ep_out_dev, spec=tp_spec)
    tp_ag_dev = tp_coll.all_gather(tp_rs_dev)
    tp_ms = (time.perf_counter() - t2) * 1000.0
    total_ms = (time.perf_counter() - t_start) * 1000.0

    st = ep_transport.stats()
    tp_acct = tp_coll.accounting.summary()
    memory = _capture_memory_metrics(
        device,
        transport_peak_buffer_bytes=int(st.peak_active_buffer_bytes),
        collective_max_workspace_bytes=int(tp_acct["max_gather_workspace_bytes"]),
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

    cp_out_cpu = cp_out_dev.detach().to("cpu")
    cp_lse_cpu = cp_lse_dev.detach().to("cpu")
    ep_out_cpu = ep_out_dev.detach().to("cpu")
    tp_ar_cpu = tp_ar_dev.detach().to("cpu")
    tp_rs_cpu = tp_rs_dev.detach().to("cpu")
    tp_ag_cpu = tp_ag_dev.detach().to("cpu")

    bit_mismatches = (
        count_raw_bit_mismatches(cp_out_cpu, ref_local_cp_out)
        + count_raw_bit_mismatches(cp_lse_cpu, ref_local_cp_lse)
        + count_raw_bit_mismatches(ep_out_cpu, ref_local_ep_out)
        + count_raw_bit_mismatches(tp_ar_cpu, ref_tp_ar)
        + count_raw_bit_mismatches(tp_rs_cpu, ref_tp_rs)
        + count_raw_bit_mismatches(tp_ag_cpu, ref_tp_ag)
    )
    diffs = [
        compute_accuracy_metrics(cp_out_cpu, ref_local_cp_out),
        compute_accuracy_metrics(ep_out_cpu, ref_local_ep_out),
        compute_accuracy_metrics(tp_ar_cpu, ref_tp_ar),
        compute_accuracy_metrics(tp_rs_cpu, ref_tp_rs),
        compute_accuracy_metrics(tp_ag_cpu, ref_tp_ag),
    ]
    max_abs = max(d[0] for d in diffs)
    max_rel = max(d[1] for d in diffs)
    passed = (bit_mismatches == 0) if topology.strict else (max_abs <= 1e-2)

    cp_out_digest = tensor_bit_digest("combined_cp_out", cp_out_cpu)
    cp_lse_digest = tensor_bit_digest("combined_cp_lse", cp_lse_cpu)
    ep_out_digest = tensor_bit_digest("combined_ep_out", ep_out_cpu)
    tp_ar_digest = tensor_bit_digest("combined_tp_all_reduce", tp_ar_cpu)
    tp_ag_digest = tensor_bit_digest("combined_tp_all_gather", tp_ag_cpu)

    return RankCaseRecord(
        case_name="combined_tp_cp_ep_pipeline",
        category="combined_tp_cp_ep",
        status=ValidationStatus.PASSED.value if passed else ValidationStatus.FAILED.value,
        is_empty_edge_case=False,
        active_tokens=num_tokens,
        input_tensors=(
            tensor_bit_digest("combined_cp_local_out", local_cp_out_cpu),
            tensor_bit_digest("combined_topk_ids", topk_ids_cpu),
        ),
        output_tensors=(cp_out_digest, ep_out_digest, tp_ar_digest, tp_ag_digest),
        provenance=ProvenanceRecord(
            operator_ids=(
                "rl_engine.distributed.transports.hccl:"
                "AscendDeterministicCollective.merge_cp_attention_partials",
                "rl_engine.distributed.algorithms.expert_parallel:dispatch",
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
                f"ep_plan_fp:{ep_plan.plan_fingerprint()}",
                f"tp_spec:{tp_spec.fingerprint()}",
            ),
            fallback_detected=bool(tp_prov.fallback or cp_prov.fallback),
            details={
                "mesh_layout": topology.mesh_layout,
                "tp_group_ranks": list(membership.tp_group_ranks),
                "cp_group_ranks": list(membership.cp_group_ranks),
                "ep_group_ranks": list(membership.ep_group_ranks),
            },
        ),
        accuracy=AccuracyMetricsRecord(
            reference_kind="independent_single_device_tp_cp_ep_pipeline",
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            bit_mismatches=bit_mismatches,
            accuracy_passed=passed,
            accuracy_atol=0.0 if topology.strict else 1e-2,
            accuracy_rtol=0.0 if topology.strict else 1e-2,
        ),
        stage_timings_ms={
            "cp_merge_ms": cp_ms,
            "ep_moe_ms": ep_ms,
            "tp_collectives_ms": tp_ms,
            "total_ms": total_ms,
        },
        memory=memory,
        collective_digest_checks={
            "cp:combined_cp_out": cp_out_digest.sha256_raw_bytes,
            "cp:combined_cp_lse": cp_lse_digest.sha256_raw_bytes,
            "tp:combined_all_reduce": tp_ar_digest.sha256_raw_bytes,
            "tp:combined_all_gather": tp_ag_digest.sha256_raw_bytes,
        },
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
            max_workspace_bytes=4096,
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
            max_workspace_bytes=4096,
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
                f"bit_mismatches={comb_rec.accuracy.bit_mismatches}"
            )

    dist.barrier()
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


def _mp_spawn_worker(
    rank: int,
    topology_dict: dict[str, Any],
    port: int,
    result_queue: Any,
) -> None:
    topology = AscendTopologySpec.from_dict(topology_dict)
    mesh = build_process_group_mesh(topology)
    membership = mesh.rank_membership(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)

    device = torch.device("cpu")
    initialized = False
    try:
        if topology.backend == "hccl":
            import torch_npu  # noqa: F401

            torch.npu.set_device(membership.local_rank)
            device = torch.device("npu", membership.local_rank)

        dist.init_process_group(
            backend=topology.backend,
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=topology.world_size,
            timeout=timedelta(minutes=3),
        )
        initialized = True
        rec = _execute_rank_workload(topology, mesh, rank, device)
        result_queue.put(rec)
    except Exception as exc:
        err_rec = RankValidationRecord(
            global_rank=rank,
            hostname=socket.gethostname(),
            device=str(device),
            membership=membership,
            cases=(),
            rank_passed=False,
            rank_errors=(f"{type(exc).__name__}: {exc}",),
            rank_wall_time_ms=0.0,
        )
        result_queue.put(err_rec)
    finally:
        if initialized:
            dist.destroy_process_group()


def run_single_topology_validation(
    topology: AscendTopologySpec,
    *,
    extension_hooks: Mapping[str, ExtensionHook] | None = None,
) -> ConfigurationValidationReport:
    """Spawn local multi-rank workers for one single-node topology and aggregate all ranks."""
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

    mesh = build_process_group_mesh(topology)
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    mp.spawn(
        _mp_spawn_worker,
        args=(topology.to_dict(), port, result_queue),
        nprocs=topology.world_size,
        join=True,
    )

    rank_records: list[RankValidationRecord] = []
    for _ in range(topology.world_size):
        try:
            rank_records.append(result_queue.get(timeout=15))
        except queue.Empty:
            break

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
    """Return ``(status, reason)`` if ``spec`` cannot execute on this host/run."""
    if spec.execution_scope is ExecutionScope.MULTI_NODE_NPU:
        if available_num_nodes < spec.num_nodes or requested_backend != "hccl":
            return (
                ValidationStatus.SKIPPED_HARDWARE_UNAVAILABLE,
                f"multi-node NPU topology ({spec.num_nodes}x{spec.devices_per_node} HCCL) "
                f"not available on local {requested_backend} host "
                f"(num_nodes={available_num_nodes})",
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
) -> TopologyValidationReport:
    """Execute eligible topologies and emit a strict non-generalizing validation report."""
    if not topologies:
        raise TopologyValidationError("topologies must be non-empty")

    norm_backend = str(requested_backend).strip().lower()
    available_npus = _npu_device_count() if norm_backend == "hccl" else 0

    validated: list[ConfigurationValidationReport] = []
    failed: list[ConfigurationValidationReport] = []
    skipped: list[SkippedConfigurationRecord] = []

    for spec in topologies:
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

        cfg_report = run_single_topology_validation(spec, extension_hooks=extension_hooks)
        if cfg_report.passed:
            validated.append(cfg_report)
        else:
            failed.append(cfg_report)

    return TopologyValidationReport(
        schema_version=REPORT_SCHEMA_VERSION,
        execution_host=socket.gethostname(),
        requested_backend=norm_backend,
        requested_world_size=requested_world_size,
        strict=strict,
        validated_configurations=tuple(validated),
        failed_configurations=tuple(failed),
        unvalidated_or_skipped_configurations=tuple(skipped),
        library_versions=collect_runtime_library_versions(),
    )


__all__ = [
    "ExtensionHook",
    "MOE_WORKLOAD_CASES",
    "MoEWorkloadCase",
    "build_moe_workload_case",
    "compute_accuracy_metrics",
    "count_raw_bit_mismatches",
    "independent_cpu_fp64_cp_merge",
    "independent_fixed_tree_reduce",
    "independent_moe_forward_reference",
    "independent_same_device_cp_merge",
    "make_deterministic_expert_fn",
    "run_ascend_topology_validation",
    "run_in_initialized_process_group",
    "run_single_topology_validation",
    "tensor_bit_digest",
]
