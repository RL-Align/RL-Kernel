# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 CP2/CP4/CP8 DSA global index mapping, exact top-2048 merge & KDA handoff
(RFC #924 item 34).

Provides bit-exact deterministic CUDA kernels and reference contracts for:
  1. CP zigzag / global-packed varlen coordinate mapping (matching
     rl_engine.distributed.algorithms.canonical_cp.packed_gather_indices).
  2. Cross-CP exact top-K (K <= 2048) DSA index merge with strict total order
     (score desc, global_key_id asc), causal window gating, and zero atomics.
  3. KDA recurrent state partition & associative prefix handoff across CP shards
     so CP=2/4/8 matches unsharded CP=1 bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_engine.distributed.algorithms.canonical_cp import packed_gather_indices

K31_DSA_INDEX_TOPK = 2048
K31_KDA_NUM_HEADS = 96
K31_KDA_HEAD_DIM = 128


class CPDSAContractError(ValueError):
    """Fail-closed exception for invalid CP DSA index / KDA state handoff contracts."""


def _load_c_ext():
    from rl_engine import _C

    return _C


def has_cuda_kernels() -> bool:
    try:
        ext = _load_c_ext()
        return (
            torch.cuda.is_available()
            and hasattr(ext, "k31_cp_zigzag_index_map")
            and hasattr(ext, "k31_cp_exact_topk_merge")
            and hasattr(ext, "k31_cp_kda_state_handoff")
        )
    except Exception:
        return False


@dataclass(frozen=True)
class CPZigzagShardMap:
    """Coordinate map for one CP rank on a packed multi-sequence batch."""

    cp_world: int
    cp_rank: int
    global_token_ids: torch.Tensor
    seq_ids: torch.Tensor
    pos_in_seq: torch.Tensor
    canonical_gather_idx: torch.Tensor


# ---------------------------------------------------------------------------
# Golden PyTorch References
# ---------------------------------------------------------------------------


def cp_zigzag_index_map_ref(
    cu_seqlens: torch.Tensor,
    cp_world: int,
    cp_rank: int,
) -> CPZigzagShardMap:
    """Exact reference for CP zigzag varlen mapping matching canonical_cp."""
    if cu_seqlens.dim() != 1 or cu_seqlens.size(0) < 2:
        raise CPDSAContractError("cu_seqlens must be 1D with length >= 2")
    if cp_world < 1:
        raise CPDSAContractError(f"cp_world must be >= 1, got {cp_world}")
    if cp_rank < 0 or cp_rank >= cp_world:
        raise CPDSAContractError(f"cp_rank={cp_rank} out of range for cp_world={cp_world}")

    cu = cu_seqlens.detach().cpu().tolist()
    if cu[0] != 0:
        raise CPDSAContractError(f"cu_seqlens[0] must be 0, got {cu[0]}")
    lengths = [cu[i + 1] - cu[i] for i in range(len(cu) - 1)]
    if any(length < 0 for length in lengths):
        raise CPDSAContractError("cu_seqlens must be non-decreasing")

    g_ids: list[int] = []
    s_ids: list[int] = []
    p_ids: list[int] = []
    local_rows = 0
    for b_idx, seq_len in enumerate(lengths):
        seq_start = cu[b_idx]
        if cp_world == 1:
            for pos in range(seq_len):
                g_ids.append(seq_start + pos)
                s_ids.append(b_idx)
                p_ids.append(pos)
            local_rows += seq_len
        else:
            width = (seq_len + 2 * cp_world - 1) // (2 * cp_world)
            for within in range(2 * width):
                if within < width:
                    pos = cp_rank * width + within
                else:
                    pos = (2 * cp_world - 1 - cp_rank) * width + (within - width)
                if 0 <= pos < seq_len:
                    g_ids.append(seq_start + pos)
                    s_ids.append(b_idx)
                    p_ids.append(pos)
                else:
                    g_ids.append(-1)
                    s_ids.append(-1)
                    p_ids.append(-1)
            local_rows += 2 * width

    gather_list = packed_gather_indices(lengths, local_rows, cp_world)
    dev = cu_seqlens.device
    return CPZigzagShardMap(
        cp_world=cp_world,
        cp_rank=cp_rank,
        global_token_ids=torch.tensor(g_ids, dtype=torch.int64, device=dev),
        seq_ids=torch.tensor(s_ids, dtype=torch.int32, device=dev),
        pos_in_seq=torch.tensor(p_ids, dtype=torch.int32, device=dev),
        canonical_gather_idx=torch.tensor(gather_list, dtype=torch.int64, device=dev),
    )


def cp_exact_topk_merge_ref(
    cand_scores: torch.Tensor,
    cand_global_ids: torch.Tensor,
    top_k: int,
    valid_min_id: torch.Tensor | None = None,
    valid_max_id: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact total-order (score desc, global_id asc) top-K merge reference."""
    if cand_scores.dim() != 2 or cand_global_ids.dim() != 2:
        raise CPDSAContractError("cand_scores and cand_global_ids must be 2D [Q, M]")
    if cand_scores.shape != cand_global_ids.shape:
        raise CPDSAContractError("cand_scores and cand_global_ids shapes must match")
    if top_k < 1 or top_k > 2048:
        raise CPDSAContractError(f"top_k must be in [1, 2048], got {top_k}")

    q_cnt, _ = cand_scores.shape
    sc_cpu = cand_scores.detach().to(torch.float32).cpu().tolist()
    id_cpu = cand_global_ids.detach().to(torch.int64).cpu().tolist()
    lo_cpu = (
        valid_min_id.detach().to(torch.int64).cpu().tolist()
        if valid_min_id is not None and valid_min_id.numel() > 0
        else [0] * q_cnt
    )
    hi_cpu = (
        valid_max_id.detach().to(torch.int64).cpu().tolist()
        if valid_max_id is not None and valid_max_id.numel() > 0
        else [(1 << 31) - 1] * q_cnt
    )

    out_scores: list[list[float]] = []
    out_ids: list[list[int]] = []
    for q in range(q_cnt):
        lo = lo_cpu[q]
        hi = hi_cpu[q]
        valid_pairs: list[tuple[float, int]] = []
        for s_val, g_id in zip(sc_cpu[q], id_cpu[q], strict=True):
            if g_id < lo or g_id > hi or g_id < 0 or (s_val != s_val) or s_val == float("-inf"):
                continue
            valid_pairs.append((s_val, g_id))
        # Total order: score descending, global_id ascending
        valid_pairs.sort(key=lambda pair: (-pair[0], pair[1]))
        row_s = [float("-inf")] * top_k
        row_i = [-1] * top_k
        for idx, (s_val, g_id) in enumerate(valid_pairs[:top_k]):
            row_s[idx] = 0.0 if s_val == 0.0 else s_val  # canonicalize signed-zero ties
            row_i[idx] = g_id
        out_scores.append(row_s)
        out_ids.append(row_i)

    dev = cand_scores.device
    return (
        torch.tensor(out_scores, dtype=torch.float32, device=dev),
        torch.tensor(out_ids, dtype=torch.int64, device=dev),
    )


def cp_kda_state_handoff_ref(
    chunk_decay: torch.Tensor,
    chunk_state: torch.Tensor,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 sequential prefix handoff across CP KDA shards."""
    if chunk_decay.dim() != 4 or chunk_state.dim() != 5:
        raise CPDSAContractError("chunk_decay must be [CP,B,H,Dk] and chunk_state [CP,B,H,Dk,Dv]")
    if tuple(chunk_decay.shape) != tuple(chunk_state.shape[:4]):
        raise CPDSAContractError("chunk_decay and chunk_state leading dims must match")

    cp_world = int(chunk_state.size(0))
    decay = chunk_decay.to(torch.float32)
    state_b = chunk_state.to(torch.float32)
    cur = (
        init_state.to(torch.float32).clone()
        if init_state is not None and init_state.numel() > 0
        else torch.zeros(state_b.shape[1:], dtype=torch.float32, device=state_b.device)
    )
    shard_inits: list[torch.Tensor] = []
    for r in range(cp_world):
        shard_inits.append(cur.clone())
        cur = decay[r].unsqueeze(-1) * cur + state_b[r]
    return torch.stack(shard_inits, dim=0), cur


# ---------------------------------------------------------------------------
# CUDA Dispatch Wrappers
# ---------------------------------------------------------------------------


def cp_zigzag_index_map(
    cu_seqlens: torch.Tensor,
    cp_world: int,
    cp_rank: int,
    *,
    use_cuda_kernel: bool = True,
) -> CPZigzagShardMap:
    """Build zigzag CP coordinate map and canonical gather indices."""
    if cp_world < 1 or cp_rank < 0 or cp_rank >= cp_world:
        raise CPDSAContractError(f"invalid cp_world={cp_world}, cp_rank={cp_rank}")
    if use_cuda_kernel and cu_seqlens.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        g_ids, s_ids, p_ids, gather_idx = ext.k31_cp_zigzag_index_map(
            cu_seqlens.to(torch.int64).contiguous(), int(cp_world), int(cp_rank)
        )
        return CPZigzagShardMap(
            cp_world=cp_world,
            cp_rank=cp_rank,
            global_token_ids=g_ids,
            seq_ids=s_ids,
            pos_in_seq=p_ids,
            canonical_gather_idx=gather_idx,
        )
    return cp_zigzag_index_map_ref(cu_seqlens, cp_world, cp_rank)


def cp_exact_topk_merge(
    cand_scores: torch.Tensor,
    cand_global_ids: torch.Tensor,
    top_k: int = K31_DSA_INDEX_TOPK,
    valid_min_id: torch.Tensor | None = None,
    valid_max_id: torch.Tensor | None = None,
    *,
    use_cuda_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic zero-atomic cross-CP exact top-K DSA merge."""
    if top_k < 1 or top_k > 2048:
        raise CPDSAContractError(f"top_k must be in [1, 2048], got {top_k}")
    if use_cuda_kernel and cand_scores.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        min_arg = (
            valid_min_id.to(device=cand_scores.device, dtype=torch.int64).contiguous()
            if valid_min_id is not None and valid_min_id.numel() > 0
            else None
        )
        max_arg = (
            valid_max_id.to(device=cand_scores.device, dtype=torch.int64).contiguous()
            if valid_max_id is not None and valid_max_id.numel() > 0
            else None
        )
        out_s, out_i = ext.k31_cp_exact_topk_merge(
            cand_scores.to(torch.float32).contiguous(),
            cand_global_ids.to(torch.int64).contiguous(),
            int(top_k),
            min_arg,
            max_arg,
        )
        return out_s, out_i
    return cp_exact_topk_merge_ref(cand_scores, cand_global_ids, top_k, valid_min_id, valid_max_id)


def cp_kda_state_handoff(
    chunk_decay: torch.Tensor,
    chunk_state: torch.Tensor,
    init_state: torch.Tensor | None = None,
    *,
    use_cuda_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic FP32 KDA recurrent state partition prefix handoff across CP shards."""
    if chunk_decay.dim() != 4 or chunk_state.dim() != 5:
        raise CPDSAContractError("chunk_decay must be [CP,B,H,Dk] and chunk_state [CP,B,H,Dk,Dv]")
    if use_cuda_kernel and chunk_state.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        init_arg = (
            init_state.to(device=chunk_state.device, dtype=torch.float32).contiguous()
            if init_state is not None and init_state.numel() > 0
            else None
        )
        shard_inits, final_state = ext.k31_cp_kda_state_handoff(
            chunk_decay.to(torch.float32).contiguous(),
            chunk_state.to(torch.float32).contiguous(),
            init_arg,
        )
        return shard_inits, final_state
    return cp_kda_state_handoff_ref(chunk_decay, chunk_state, init_state)


# ---------------------------------------------------------------------------
# Multi-CP Numerical Equivalence Simulation (Single-H20 CP1 == CP2 == CP4 == CP8)
# ---------------------------------------------------------------------------


def simulate_cp_dsa_topk_equivalence(
    full_scores: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cp_world: int,
    top_k: int = K31_DSA_INDEX_TOPK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate CP-sharded local top-K + exact cross-CP merge on a single GPU.

    1. Shards global keys across `cp_world` zigzag ranks using `cp_zigzag_index_map`.
    2. Each CP rank independently computes its local top-K candidates with causal bounds.
    3. Merges all `cp_world` local top-K lists via `cp_exact_topk_merge`.
    Result must be bit-identical to unsharded `cp_world=1` global top-K!
    """
    dev = full_scores.device
    num_queries, total_tokens = full_scores.shape
    cu = cu_seqlens.detach().cpu().tolist()

    # Build per-query [seq_start, query_global_id] causal window
    q_min = torch.empty((num_queries,), dtype=torch.int64, device=dev)
    q_max = torch.empty((num_queries,), dtype=torch.int64, device=dev)
    for b_idx in range(len(cu) - 1):
        s0, s1 = cu[b_idx], cu[b_idx + 1]
        for g in range(s0, min(s1, num_queries)):
            q_min[g] = s0
            q_max[g] = g

    local_scores_list: list[torch.Tensor] = []
    local_ids_list: list[torch.Tensor] = []

    for r in range(cp_world):
        smap = cp_zigzag_index_map(cu_seqlens, cp_world, r)
        g_ids = smap.global_token_ids
        valid_mask = g_ids >= 0
        safe_g = g_ids.clamp(min=0)
        # Gather this rank's columns of full_scores
        rank_scores = full_scores.index_select(1, safe_g)
        rank_scores = rank_scores.masked_fill(~valid_mask.unsqueeze(0), float("-inf"))
        rank_ids = g_ids.unsqueeze(0).expand(num_queries, -1).contiguous()
        local_k = min(top_k, int(g_ids.numel()))
        ls, li = cp_exact_topk_merge(rank_scores, rank_ids, local_k, q_min, q_max)
        local_scores_list.append(ls)
        local_ids_list.append(li)

    merged_cand_scores = torch.cat(local_scores_list, dim=1).contiguous()
    merged_cand_ids = torch.cat(local_ids_list, dim=1).contiguous()
    return cp_exact_topk_merge(merged_cand_scores, merged_cand_ids, top_k, q_min, q_max)


__all__ = [
    "CPDSAContractError",
    "CPZigzagShardMap",
    "K31_DSA_INDEX_TOPK",
    "K31_KDA_HEAD_DIM",
    "K31_KDA_NUM_HEADS",
    "cp_exact_topk_merge",
    "cp_exact_topk_merge_ref",
    "cp_kda_state_handoff",
    "cp_kda_state_handoff_ref",
    "cp_zigzag_index_map",
    "cp_zigzag_index_map_ref",
    "has_cuda_kernels",
    "simulate_cp_dsa_topk_equivalence",
]
