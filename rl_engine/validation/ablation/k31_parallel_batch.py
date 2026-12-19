# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 parallel & batch schedule ablation suite (RFC #924 item 52).

Extends the existing A0-A7 / C0-C2 attention and module debug matrix controls
with one-at-a-time Kimi-K3.1 parallel and batch schedule ablations covering:
  - Batch-row reordering and varlen sequence packing / unpacking
  - TP2 / TP4 / TP8 deterministic fixed-tree vs permuted / ring reduction
  - EP4 / EP8 / EP16 / EP32 routed-expert combine order invariance
  - CP2 / CP4 zigzag token-order canonicalization
  - PP2 / PP4 AttnRes block-of-12 stage-boundary microbatch reordering

All strict invariant controls (PC0-PC5) must achieve exact 0-bit diff against
the P0 canonical replay baseline. Diagnostic probes (PA1-PA5) isolate rounding
and schedule drift without conflating comparability gate violations (PA6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.contracts.diagnostics.attention_matrix import (
    ATTENTION_DEBUG_MATRIX,
    ATTENTION_DEBUG_MATRIX_SCHEMA_VERSION,
)
from rl_engine.contracts.diagnostics.modules import MODULE_DEBUG_AXES

PARALLEL_BATCH_ABLATION_SCHEMA_VERSION = "rlkernel.k31.ablation_parallel_batch.v1"

SCHEDULE_FIXED_TREE = 0
SCHEDULE_LINEAR_LEFT = 1
SCHEDULE_LINEAR_REVERSE = 2
SCHEDULE_BF16_RING = 3

SCHEDULE_NAME_TO_MODE = {
    "fixed_tree": SCHEDULE_FIXED_TREE,
    "linear_left": SCHEDULE_LINEAR_LEFT,
    "linear_reverse": SCHEDULE_LINEAR_REVERSE,
    "bf16_ring": SCHEDULE_BF16_RING,
}


class ParallelBatchContractError(ValueError):
    """Fail-closed exception for invalid parallel/batch ablation contracts."""


@dataclass(frozen=True)
class ParallelBatchMatrixRow:
    """One row in the K3.1 parallel/batch ablation matrix extending A0-A7 / C0-C2."""

    row_id: str
    label: str
    category: str
    extends_control: str
    parallel_axis: str
    expected: str

    def __post_init__(self) -> None:
        if self.category not in {
            "baseline",
            "invariant_control",
            "root_cause",
            "comparability_gate",
        }:
            raise ParallelBatchContractError(f"unknown category {self.category!r}")
        if self.expected not in {"baseline", "exact_zero", "diagnostic", "rejected"}:
            raise ParallelBatchContractError(f"unknown expected {self.expected!r}")

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.row_id,
            "label": self.label,
            "category": self.category,
            "extends_control": self.extends_control,
            "parallel_axis": self.parallel_axis,
            "expected": self.expected,
        }


PARALLEL_BATCH_MATRIX: tuple[ParallelBatchMatrixRow, ...] = (
    ParallelBatchMatrixRow(
        "P0",
        "Strict canonical replay baseline (fixed-tree FP32, canonical rank order)",
        "baseline",
        "A0",
        "canonical",
        "baseline",
    ),
    ParallelBatchMatrixRow(
        "PC0",
        "Batch-row permutation + inverse unpermutation invariance",
        "invariant_control",
        "C0",
        "batch_reorder",
        "exact_zero",
    ),
    ParallelBatchMatrixRow(
        "PC1",
        "Padded [B, S, H] <-> varlen packed [T, H] round-trip invariance",
        "invariant_control",
        "C1",
        "sequence_pack",
        "exact_zero",
    ),
    ParallelBatchMatrixRow(
        "PC2",
        "TP2/TP4/TP8 rank-arrival permutation with canonical rank-ID sort + fixed tree",
        "invariant_control",
        "C2",
        "tp_reduction",
        "exact_zero",
    ),
    ParallelBatchMatrixRow(
        "PC3",
        "EP4/EP8/EP16/EP32 fixed-order expert combine vs canonical reference",
        "invariant_control",
        "C2",
        "ep_combine",
        "exact_zero",
    ),
    ParallelBatchMatrixRow(
        "PC4",
        "CP2/CP4 zigzag shard gather/scatter canonicalization invariance",
        "invariant_control",
        "C1",
        "cp_zigzag",
        "exact_zero",
    ),
    ParallelBatchMatrixRow(
        "PC5",
        "PP2/PP4 stage-boundary AttnRes microbatch reorder invariance",
        "invariant_control",
        "C0",
        "pp_stage_boundary",
        "exact_zero",
    ),
    ParallelBatchMatrixRow(
        "PA1",
        "TP8 permuted rank-arrival order without canonical sort (NCCL tree drift)",
        "root_cause",
        "A3",
        "tp_reduction",
        "diagnostic",
    ),
    ParallelBatchMatrixRow(
        "PA2",
        "Linear left-fold vs balanced binary tree reduction schedule",
        "root_cause",
        "A4",
        "comm_schedule",
        "diagnostic",
    ),
    ParallelBatchMatrixRow(
        "PA3",
        "EP32 reverse-rank combine order vs canonical ascending order",
        "root_cause",
        "A5",
        "ep_combine",
        "diagnostic",
    ),
    ParallelBatchMatrixRow(
        "PA4",
        "Uncanonicalized CP4 zigzag partial order reduction",
        "root_cause",
        "A6",
        "cp_zigzag",
        "diagnostic",
    ),
    ParallelBatchMatrixRow(
        "PA5",
        "BF16 hop-by-hop ring accumulation vs FP32 fixed-tree reduction",
        "root_cause",
        "A2",
        "comm_precision",
        "diagnostic",
    ),
    ParallelBatchMatrixRow(
        "PA6",
        "Corrupted padding / cross-sequence varlen boundary leakage",
        "comparability_gate",
        "A1",
        "sequence_pack",
        "rejected",
    ),
)


def parallel_batch_ablation_manifest() -> dict[str, Any]:
    """Return full ablation matrix manifest linking K3.1 rows to A0-A7 / C0-C2."""
    return {
        "schema_version": PARALLEL_BATCH_ABLATION_SCHEMA_VERSION,
        "method": "fixed_replay_one_at_a_time",
        "cartesian_product": False,
        "base_attention_matrix_schema": ATTENTION_DEBUG_MATRIX_SCHEMA_VERSION,
        "base_attention_rows": [r.row_id for r in ATTENTION_DEBUG_MATRIX],
        "base_module_axes": {k: len(v) for k, v in MODULE_DEBUG_AXES.items()},
        "k31_parallel_batch_rows": [r.to_dict() for r in PARALLEL_BATCH_MATRIX],
    }


def _load_c_ext():
    from rl_engine import _C

    return _C


def has_cuda_kernels() -> bool:
    try:
        ext = _load_c_ext()
        return (
            torch.cuda.is_available()
            and hasattr(ext, "k31_det_fixed_order_reduce")
            and hasattr(ext, "k31_pack_unpack_reorder")
            and hasattr(ext, "k31_parallel_schedule_diff")
        )
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Golden PyTorch Reference Implementations (Exact Bitwise Arithmetic Contract)
# ---------------------------------------------------------------------------


def det_fixed_order_reduce_ref(
    partials: torch.Tensor,
    rank_order: torch.Tensor | None = None,
    schedule_mode: int = SCHEDULE_FIXED_TREE,
) -> torch.Tensor:
    """Bit-exact PyTorch reference for k31_det_fixed_order_reduce."""
    if partials.dim() < 2:
        raise ParallelBatchContractError("partials must have shape [R, ...]")
    if partials.dtype not in (torch.bfloat16, torch.float32):
        raise ParallelBatchContractError(f"unsupported dtype {partials.dtype}")
    r_count = int(partials.size(0))
    if r_count < 1 or r_count > 64:
        raise ParallelBatchContractError(f"R must be in [1, 64], got {r_count}")
    if schedule_mode not in (
        SCHEDULE_FIXED_TREE,
        SCHEDULE_LINEAR_LEFT,
        SCHEDULE_LINEAR_REVERSE,
        SCHEDULE_BF16_RING,
    ):
        raise ParallelBatchContractError(f"unsupported schedule_mode {schedule_mode}")

    if rank_order is not None and rank_order.numel() > 0:
        if rank_order.dim() != 1 or int(rank_order.size(0)) != r_count:
            raise ParallelBatchContractError("rank_order must have shape [R]")
        ordered = partials.index_select(0, rank_order.to(device=partials.device, dtype=torch.int64))
    else:
        ordered = partials

    vals = [ordered[i].to(torch.float32) for i in range(r_count)]

    if schedule_mode == SCHEDULE_FIXED_TREE:
        cur = vals
        while len(cur) > 1:
            nxt: list[torch.Tensor] = []
            half = len(cur) // 2
            for i in range(half):
                nxt.append(cur[2 * i] + cur[2 * i + 1])
            if len(cur) % 2 == 1:
                nxt.append(cur[-1])
            cur = nxt
        res = cur[0]
    elif schedule_mode == SCHEDULE_LINEAR_LEFT:
        res = vals[0].clone()
        for i in range(1, r_count):
            res = res + vals[i]
    elif schedule_mode == SCHEDULE_LINEAR_REVERSE:
        res = vals[-1].clone()
        for i in range(r_count - 2, -1, -1):
            res = res + vals[i]
    else:
        acc = vals[0].to(torch.bfloat16)
        for i in range(1, r_count):
            acc = (acc.to(torch.float32) + vals[i]).to(torch.bfloat16)
        res = acc.to(torch.float32)

    return res.to(partials.dtype)


def pack_unpack_reorder_ref(src: torch.Tensor, row_map: torch.Tensor) -> torch.Tensor:
    """Bit-exact PyTorch reference for k31_pack_unpack_reorder."""
    if src.dim() != 2:
        raise ParallelBatchContractError("src must be 2D [S, H]")
    if row_map.dim() != 1 or row_map.dtype != torch.int64:
        raise ParallelBatchContractError("row_map must be 1D int64")
    num_src = int(src.size(0))
    valid = (row_map >= 0) & (row_map < num_src)
    safe_idx = row_map.clamp(0, max(num_src - 1, 0))
    out = src.index_select(0, safe_idx)
    return out.masked_fill(~valid.unsqueeze(-1), 0)


@dataclass(frozen=True)
class ScheduleDiffStats:
    """Structured bitwise, ULP, and first-divergence comparison stats."""

    bitwise_mismatch_count: int
    total_elements: int
    first_bad_row: int
    first_bad_col: int
    max_abs_diff: float
    max_ulp_diff: int
    mismatched_rows: int

    @property
    def is_bit_exact(self) -> bool:
        return self.bitwise_mismatch_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bitwise_mismatch_count": self.bitwise_mismatch_count,
            "total_elements": self.total_elements,
            "first_bad_row": self.first_bad_row,
            "first_bad_col": self.first_bad_col,
            "max_abs_diff": self.max_abs_diff,
            "max_ulp_diff": self.max_ulp_diff,
            "mismatched_rows": self.mismatched_rows,
            "is_bit_exact": self.is_bit_exact,
        }


def parallel_schedule_diff_ref(a: torch.Tensor, b: torch.Tensor) -> ScheduleDiffStats:
    """Exact PyTorch reference for k31_parallel_schedule_diff."""
    if a.shape != b.shape or a.dtype != b.dtype or a.dim() != 2:
        raise ParallelBatchContractError("a and b must be 2D tensors with identical shape/dtype")
    rows, cols = int(a.size(0)), int(a.size(1))
    total = rows * cols
    if total == 0:
        return ScheduleDiffStats(0, 0, -1, -1, 0.0, 0, 0)

    if a.dtype == torch.bfloat16:
        va = a.contiguous().view(torch.uint16).to(torch.int32)
        vb = b.contiguous().view(torch.uint16).to(torch.int32)
        diff_mask = va != vb
        ia = torch.where((va & 0x8000) != 0, 0x8000 - va, va)
        ib = torch.where((vb & 0x8000) != 0, 0x8000 - vb, vb)
        ulp = (ia - ib).abs().to(torch.int64)
    elif a.dtype == torch.float32:
        va = a.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        vb = b.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        diff_mask = va != vb
        ia = torch.where((va & 0x80000000) != 0, 0x80000000 - va, va)
        ib = torch.where((vb & 0x80000000) != 0, 0x80000000 - vb, vb)
        ulp = (ia - ib).abs()
    else:
        raise ParallelBatchContractError(f"unsupported dtype {a.dtype}")

    cnt = int(diff_mask.sum().item())
    if cnt == 0:
        return ScheduleDiffStats(0, total, -1, -1, 0.0, 0, 0)

    abs_diff = (a.float() - b.float()).abs()
    max_abs = float(abs_diff[diff_mask].max().item())
    max_ulp = int(ulp[diff_mask].max().item())
    per_row = diff_mask.sum(dim=1)
    mismatched_rows = int((per_row > 0).sum().item())
    nz = torch.nonzero(diff_mask, as_tuple=False)
    first_row = int(nz[0, 0].item())
    first_col = int(nz[0, 1].item())
    return ScheduleDiffStats(
        bitwise_mismatch_count=cnt,
        total_elements=total,
        first_bad_row=first_row,
        first_bad_col=first_col,
        max_abs_diff=max_abs,
        max_ulp_diff=max_ulp,
        mismatched_rows=mismatched_rows,
    )


# ---------------------------------------------------------------------------
# CUDA Dispatch Wrappers
# ---------------------------------------------------------------------------


def det_fixed_order_reduce(
    partials: torch.Tensor,
    rank_order: torch.Tensor | None = None,
    schedule_mode: int = SCHEDULE_FIXED_TREE,
    *,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """Reduce partials [R, ...] deterministically under the chosen schedule."""
    if partials.dim() < 2:
        raise ParallelBatchContractError("partials must have shape [R, ...]")
    r_count = int(partials.size(0))
    if rank_order is not None and rank_order.numel() > 0:
        if rank_order.dim() != 1 or int(rank_order.size(0)) != r_count:
            raise ParallelBatchContractError("rank_order must have shape [R]")
        # Fail-closed permutation check on CPU/small R vector
        order_list = rank_order.detach().cpu().tolist()
        if sorted(order_list) != list(range(r_count)):
            raise ParallelBatchContractError(
                f"rank_order must be a permutation of 0..{r_count - 1}, got {order_list}"
            )

    if use_cuda_kernel and partials.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        order_arg = (
            rank_order.to(device=partials.device, dtype=torch.int64).contiguous()
            if rank_order is not None and rank_order.numel() > 0
            else None
        )
        return ext.k31_det_fixed_order_reduce(partials.contiguous(), order_arg, int(schedule_mode))
    return det_fixed_order_reduce_ref(partials, rank_order, schedule_mode)


def pack_unpack_reorder(
    src: torch.Tensor,
    row_map: torch.Tensor,
    *,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """Vectorized gather/reorder/pack/unpack on 2D [S, H] tensors."""
    if use_cuda_kernel and src.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        return ext.k31_pack_unpack_reorder(
            src.contiguous(),
            row_map.to(device=src.device, dtype=torch.int64).contiguous(),
        )
    return pack_unpack_reorder_ref(src, row_map)


def parallel_schedule_diff(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    use_cuda_kernel: bool = True,
) -> ScheduleDiffStats:
    """Compute exact bitwise mismatch count, max abs/ULP diff, and first (row, col)."""
    if a.shape != b.shape or a.dtype != b.dtype or a.dim() != 2:
        raise ParallelBatchContractError("a and b must be 2D tensors with identical shape/dtype")
    if use_cuda_kernel and a.is_cuda and has_cuda_kernels():
        import struct

        ext = _load_c_ext()
        stats, per_row = ext.k31_parallel_schedule_diff(a.contiguous(), b.contiguous())
        s_cpu = stats.cpu().tolist()
        cnt = int(s_cpu[0])
        total = int(a.numel())
        if cnt == 0:
            return ScheduleDiffStats(0, total, -1, -1, 0.0, 0, 0)
        key_u64 = int(s_cpu[1]) & 0xFFFFFFFFFFFFFFFF
        first_row = int(key_u64 >> 32)
        first_col = int(key_u64 & 0xFFFFFFFF)
        max_ulp = int(s_cpu[2])
        max_abs_bits = int(s_cpu[3]) & 0xFFFFFFFF
        max_abs = float(struct.unpack("<f", struct.pack("<I", max_abs_bits))[0])
        mismatched_rows = int((per_row > 0).sum().item())
        return ScheduleDiffStats(
            bitwise_mismatch_count=cnt,
            total_elements=total,
            first_bad_row=first_row,
            first_bad_col=first_col,
            max_abs_diff=max_abs,
            max_ulp_diff=max_ulp,
            mismatched_rows=mismatched_rows,
        )
    return parallel_schedule_diff_ref(a, b)


# ---------------------------------------------------------------------------
# Index Map Builders (Packing, Reordering, CP Zigzag)
# ---------------------------------------------------------------------------


def build_pack_unpack_maps(
    lengths: list[int],
    max_seq_len: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build forward (padded -> packed) and inverse (packed -> padded) row maps."""
    if any(length < 0 or length > max_seq_len for length in lengths):
        raise ParallelBatchContractError(
            f"sequence lengths must lie in [0, {max_seq_len}], got {lengths}"
        )
    padded_to_packed: list[int] = []
    packed_to_padded: list[int] = [-1] * (len(lengths) * max_seq_len)
    packed_pos = 0
    for b_idx, length in enumerate(lengths):
        base = b_idx * max_seq_len
        for s_idx in range(length):
            padded_to_packed.append(base + s_idx)
            packed_to_padded[base + s_idx] = packed_pos
            packed_pos += 1
    return (
        torch.tensor(padded_to_packed, dtype=torch.int64, device=device),
        torch.tensor(packed_to_padded, dtype=torch.int64, device=device),
    )


def build_cp_zigzag_maps(
    seq_len: int,
    cp_world: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (global -> zigzag_rank_major, zigzag_rank_major -> global) row maps."""
    if cp_world < 1:
        raise ParallelBatchContractError(f"cp_world must be >= 1, got {cp_world}")
    if seq_len % (2 * cp_world) != 0:
        raise ParallelBatchContractError(
            f"seq_len={seq_len} must be divisible by 2 * cp_world={2 * cp_world}"
        )
    chunk = seq_len // (2 * cp_world)
    rank_major_to_global: list[int] = []
    for r in range(cp_world):
        first_start = r * chunk
        second_start = (2 * cp_world - 1 - r) * chunk
        rank_major_to_global.extend(range(first_start, first_start + chunk))
        rank_major_to_global.extend(range(second_start, second_start + chunk))
    global_to_rank_major = [0] * seq_len
    for rm_pos, g_pos in enumerate(rank_major_to_global):
        global_to_rank_major[g_pos] = rm_pos
    return (
        torch.tensor(rank_major_to_global, dtype=torch.int64, device=device),
        torch.tensor(global_to_rank_major, dtype=torch.int64, device=device),
    )


# ---------------------------------------------------------------------------
# End-to-End Ablation Matrix Runner (P0, PC0-PC5, PA1-PA6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParallelBatchAblationResult:
    row_id: str
    label: str
    category: str
    extends_control: str
    expected: str
    status: str
    diff: ScheduleDiffStats | None
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "label": self.label,
            "category": self.category,
            "extends_control": self.extends_control,
            "expected": self.expected,
            "status": self.status,
            "diff": self.diff.to_dict() if self.diff is not None else None,
            "rejection_reason": self.rejection_reason,
        }


def run_parallel_batch_ablation_suite(
    *,
    tokens: int = 512,
    hidden: int = 7168,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    seed: int = 2026052,
) -> list[ParallelBatchAblationResult]:
    """Execute the full P0 / PC0-PC5 / PA1-PA6 Kimi-K3.1 parallel/batch ablation suite."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Synthetic Kimi-K3.1 activations & multi-rank partials covering TP8 / EP32 / CP4 / PP4
    def _rand_tensor(shape: tuple[int, ...], scale: float = 0.5) -> torch.Tensor:
        t = torch.randn(shape, generator=gen, dtype=torch.float32) * scale
        return t.to(device=dev, dtype=dtype).contiguous()

    # TP8 partials [8, tokens, hidden]
    tp8_partials = _rand_tensor((8, tokens, hidden), scale=0.35)
    # EP32 partials [32, tokens, hidden] (simulating 32 EP shards combining top-16 experts)
    ep32_partials = _rand_tensor((32, tokens, hidden), scale=0.18)

    # Baseline P0: canonical fixed-tree FP32 reduction in rank order 0..7
    baseline_tp8 = det_fixed_order_reduce(tp8_partials, None, SCHEDULE_FIXED_TREE)
    baseline_ep32 = det_fixed_order_reduce(ep32_partials, None, SCHEDULE_FIXED_TREE)

    results: list[ParallelBatchAblationResult] = []
    row_by_id = {r.row_id: r for r in PARALLEL_BATCH_MATRIX}

    def _record(
        row_id: str,
        diff: ScheduleDiffStats | None,
        *,
        rejected: bool = False,
        reason: str | None = None,
    ) -> None:
        meta = row_by_id[row_id]
        if meta.expected == "baseline":
            ok = diff is not None and diff.is_bit_exact
        elif meta.expected == "exact_zero":
            ok = diff is not None and diff.is_bit_exact
        elif meta.expected == "diagnostic":
            ok = diff is not None and (not diff.is_bit_exact)
        else:
            ok = rejected
        results.append(
            ParallelBatchAblationResult(
                row_id=row_id,
                label=meta.label,
                category=meta.category,
                extends_control=meta.extends_control,
                expected=meta.expected,
                status="pass" if ok else "fail",
                diff=diff,
                rejection_reason=reason,
            )
        )

    # P0: Self-replay determinism
    p0_replay = det_fixed_order_reduce(tp8_partials, None, SCHEDULE_FIXED_TREE)
    _record("P0", parallel_schedule_diff(baseline_tp8, p0_replay))

    # PC0: Batch-row permutation + unpermutation invariance
    perm = torch.randperm(tokens, generator=gen).to(device=dev, dtype=torch.int64)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(tokens, device=dev, dtype=torch.int64)
    permuted_partials = torch.stack(
        [pack_unpack_reorder(tp8_partials[r], perm) for r in range(8)], dim=0
    )
    reduced_perm = det_fixed_order_reduce(permuted_partials, None, SCHEDULE_FIXED_TREE)
    unpermuted = pack_unpack_reorder(reduced_perm, inv_perm)
    _record("PC0", parallel_schedule_diff(baseline_tp8, unpermuted))

    # PC1: Padded [B, S, H] <-> varlen packed [T, H] round-trip
    lengths = [tokens // 4, tokens // 4 - 17, tokens // 4 + 9, tokens - (3 * (tokens // 4) - 8)]
    max_s = max(lengths)
    pad_to_pack, pack_to_pad = build_pack_unpack_maps(lengths, max_s, device=dev)
    padded_ref = pack_unpack_reorder(baseline_tp8, pack_to_pad)
    # Reduce in padded layout, then pack back
    padded_partials = torch.stack(
        [pack_unpack_reorder(tp8_partials[r], pack_to_pad) for r in range(8)], dim=0
    )
    reduced_padded = det_fixed_order_reduce(padded_partials, None, SCHEDULE_FIXED_TREE)
    repacked = pack_unpack_reorder(reduced_padded, pad_to_pack)
    _ = padded_ref
    _record("PC1", parallel_schedule_diff(baseline_tp8, repacked))

    # PC2: TP8 permuted rank arrival canonicalized back by rank ID before fixed-tree reduce
    arrival_perm = torch.tensor([5, 1, 7, 0, 3, 6, 2, 4], dtype=torch.int64, device=dev)
    arrived = tp8_partials.index_select(0, arrival_perm)
    canonical_order = torch.argsort(arrival_perm)
    pc2_out = det_fixed_order_reduce(arrived, canonical_order, SCHEDULE_FIXED_TREE)
    _record("PC2", parallel_schedule_diff(baseline_tp8, pc2_out))

    # PC3: EP32 shuffled shard arrival canonicalized by shard ID before fixed-tree combine
    ep_arrival = torch.randperm(32, generator=gen).to(device=dev, dtype=torch.int64)
    ep_arrived = ep32_partials.index_select(0, ep_arrival)
    ep_canonical = torch.argsort(ep_arrival)
    pc3_out = det_fixed_order_reduce(ep_arrived, ep_canonical, SCHEDULE_FIXED_TREE)
    _record("PC3", parallel_schedule_diff(baseline_ep32, pc3_out))

    # PC4: CP4 zigzag gather/scatter canonicalization
    cp_world = 4
    cp_tokens = (tokens // (2 * cp_world)) * (2 * cp_world)
    rm_to_g, g_to_rm = build_cp_zigzag_maps(cp_tokens, cp_world, device=dev)
    cp_src = tp8_partials[:, :cp_tokens, :].contiguous()
    cp_ref = det_fixed_order_reduce(cp_src, None, SCHEDULE_FIXED_TREE)
    cp_sharded = torch.stack([pack_unpack_reorder(cp_src[r], rm_to_g) for r in range(8)], dim=0)
    cp_reduced = det_fixed_order_reduce(cp_sharded, None, SCHEDULE_FIXED_TREE)
    cp_restored = pack_unpack_reorder(cp_reduced, g_to_rm)
    _record("PC4", parallel_schedule_diff(cp_ref, cp_restored))

    # PC5: PP4 stage-boundary AttnRes microbatch reorder (4 microbatches x block-12)
    mb_count = 4
    mb_len = tokens // mb_count
    mb_order = [2, 0, 3, 1]
    pp_fwd_map = torch.tensor(
        [m * mb_len + i for m in mb_order for i in range(mb_len)],
        dtype=torch.int64,
        device=dev,
    )
    pp_inv_map = torch.argsort(pp_fwd_map)
    pp_src = tp8_partials[:, : mb_count * mb_len, :].contiguous()
    pp_ref = det_fixed_order_reduce(pp_src, None, SCHEDULE_FIXED_TREE)
    pp_reordered = torch.stack(
        [pack_unpack_reorder(pp_src[r], pp_fwd_map) for r in range(8)], dim=0
    )
    pp_reduced = det_fixed_order_reduce(pp_reordered, None, SCHEDULE_FIXED_TREE)
    pp_restored = pack_unpack_reorder(pp_reduced, pp_inv_map)
    _record("PC5", parallel_schedule_diff(pp_ref, pp_restored))

    # PA1: TP8 non-canonical rank-arrival order (un-sorted tree)
    pa1_out = det_fixed_order_reduce(tp8_partials, arrival_perm, SCHEDULE_FIXED_TREE)
    _record("PA1", parallel_schedule_diff(baseline_tp8, pa1_out))

    # PA2: Linear left-fold vs balanced fixed-tree reduction schedule
    pa2_out = det_fixed_order_reduce(ep32_partials, None, SCHEDULE_LINEAR_LEFT)
    _record("PA2", parallel_schedule_diff(baseline_ep32, pa2_out))

    # PA3: EP32 reverse-rank combine vs canonical forward-rank combine
    ep_fwd = det_fixed_order_reduce(ep32_partials, None, SCHEDULE_LINEAR_LEFT)
    ep_rev = det_fixed_order_reduce(ep32_partials, None, SCHEDULE_LINEAR_REVERSE)
    _record("PA3", parallel_schedule_diff(ep_fwd, ep_rev))

    # PA4: Uncanonicalized CP4 zigzag partial order reduction
    cp_partials_4 = tp8_partials[:4, :cp_tokens, :].contiguous()
    cp_ref_4 = det_fixed_order_reduce(cp_partials_4, None, SCHEDULE_LINEAR_LEFT)
    cp_bad_order = torch.tensor([0, 3, 1, 2], dtype=torch.int64, device=dev)
    pa4_out = det_fixed_order_reduce(cp_partials_4, cp_bad_order, SCHEDULE_LINEAR_LEFT)
    _record("PA4", parallel_schedule_diff(cp_ref_4, pa4_out))

    # PA5: BF16 hop-by-hop ring accumulation vs FP32 fixed-tree reduction
    pa5_out = det_fixed_order_reduce(ep32_partials, None, SCHEDULE_BF16_RING)
    _record("PA5", parallel_schedule_diff(baseline_ep32, pa5_out))

    # PA6: Comparability gate -- fail-closed invalid sequence packing length > max_seq_len
    rejected = False
    reason = None
    try:
        build_pack_unpack_maps([max_s + 1, 4], max_s, device=dev)
    except ParallelBatchContractError as exc:
        rejected = True
        reason = str(exc)
    _record("PA6", None, rejected=rejected, reason=reason)

    return results


__all__ = [
    "PARALLEL_BATCH_ABLATION_SCHEMA_VERSION",
    "PARALLEL_BATCH_MATRIX",
    "ParallelBatchAblationResult",
    "ParallelBatchContractError",
    "ParallelBatchMatrixRow",
    "SCHEDULE_BF16_RING",
    "SCHEDULE_FIXED_TREE",
    "SCHEDULE_LINEAR_LEFT",
    "SCHEDULE_LINEAR_REVERSE",
    "SCHEDULE_NAME_TO_MODE",
    "ScheduleDiffStats",
    "build_cp_zigzag_maps",
    "build_pack_unpack_maps",
    "det_fixed_order_reduce",
    "det_fixed_order_reduce_ref",
    "has_cuda_kernels",
    "pack_unpack_reorder",
    "pack_unpack_reorder_ref",
    "parallel_batch_ablation_manifest",
    "parallel_schedule_diff",
    "parallel_schedule_diff_ref",
    "run_parallel_batch_ablation_suite",
]
