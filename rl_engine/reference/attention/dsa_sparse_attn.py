# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch FP32/FP64 mathematical references for Kimi-K3.1 DSA sparse attention forward.

Provides three independent reference constructions with TF32 and autocast explicitly disabled
(WS1 numerical precision standard §3.1):
  1. ``dsa_sparse_attn_gather_reference``: canonical ascending index sort + exact gather of
     selected latent KV rows + FP32/FP64 scaled dot-product sparse attention.
  2. ``dsa_sparse_attn_masked_reference``: explicit dense score matrix over all KV tokens with
     every non-selected key masked to ``-inf`` (verifies sparse gather == masked dense).
  3. ``dsa_unabsorbed_mla_masked_reference``: unabsorbed explicit masked MLA expanding
     ``W_kc`` and ``W_vc`` on reduced fixtures (verifies absorbed scale ``192**-0.5`` and
     ``d_qk=576`` / ``d_v=512`` equivalence).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
from torch import Tensor

from rl_engine.contracts.operators.dsa_sparse_attn import (
    DSA_SPARSE_INDEX_ALIGN,
    DSA_SPARSE_INT32_MAX,
    DSASparseAttnContract,
    align_topk_width,
    is_flat_paged_bf16,
    normalize_paged_kv,
)

_INT32_SENTINEL = DSA_SPARSE_INT32_MAX


@contextmanager
def _exact_fp_context(device: torch.device) -> Iterator[None]:
    """Disable TF32 and autocast so reference arithmetic runs strictly in compute_dtype."""
    prev_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def canonicalize_indices_reference(
    indices: Tensor,
    *,
    seq_starts: Tensor | None = None,
    align: int = DSA_SPARSE_INDEX_ALIGN,
    check_indices: bool = True,
    max_kv_len: int | None = None,
    row_bounds: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sort valid indices strictly ascending per row, pad ``-1`` tail to multiple of ``align``.

    Args:
        indices: ``int32 [T_q, K]`` with ``-1`` sentinel for invalid/padding slots.
        seq_starts: optional ``int32 [T_q]`` added to valid entries *after* ascending sort.
        align: pad output width up to a multiple of ``align`` (128 for SM90 FlashMLA).
        check_indices: reject ``idx < -1``, duplicates, and out-of-range entries.
        max_kv_len: optional global upper bound on post-offset indices (``< max_kv_len``).
        row_bounds: optional per-row upper bound ``int32 [T_q]`` on pre-offset indices.

    Returns:
        ``(canonical_indices int32 [T_q, 1, K_pad], topk_lengths int32 [T_q])``.
    """
    if indices.ndim != 2 or indices.dtype != torch.int32:
        raise ValueError(
            f"indices must be 2-D int32 [T_q, K], got {tuple(indices.shape)} {indices.dtype}"
        )
    t_q, k_width = indices.shape
    if k_width <= 0:
        raise ValueError(f"indices width must be positive, got {k_width}")
    k_pad = align_topk_width(k_width, align)
    device = indices.device

    if t_q == 0:
        return (
            torch.empty((0, 1, k_pad), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
        )

    if check_indices and bool((indices < -1).any()):
        raise ValueError("indices must not contain values smaller than -1")

    valid_mask = indices >= 0
    lengths = valid_mask.sum(dim=1, dtype=torch.int32)

    # Sort using int64 sentinel strictly larger than any int32 so even INT32_MAX stays distinct.
    big = 1 << 33
    keys = torch.where(valid_mask, indices.to(torch.int64), big)
    sorted_keys = torch.sort(keys, dim=1, stable=True).values

    if check_indices:
        if k_width > 1:
            adj_valid = (sorted_keys[:, 1:] < big) & (sorted_keys[:, :-1] < big)
            if bool((adj_valid & (sorted_keys[:, 1:] == sorted_keys[:, :-1])).any()):
                raise ValueError("indices contain duplicate valid key positions within a query row")
        if row_bounds is not None:
            bounds64 = row_bounds.to(device=device, dtype=torch.int64)[:, None]
            if bool(((sorted_keys < big) & (sorted_keys >= bounds64)).any()):
                raise ValueError("indices contain entries >= per-row upper bound")

    valid_sorted = sorted_keys < big
    if seq_starts is not None:
        if seq_starts.shape != (t_q,) or seq_starts.dtype != torch.int32:
            raise ValueError(
                f"seq_starts must be int32 [{t_q}], "
                f"got {tuple(seq_starts.shape)} {seq_starts.dtype}"
            )
        if check_indices and bool((seq_starts < 0).any()):
            raise ValueError("seq_starts must be non-negative")
        mapped = torch.where(valid_sorted, sorted_keys + seq_starts.to(torch.int64)[:, None], -1)
    else:
        mapped = torch.where(valid_sorted, sorted_keys, -1)

    if check_indices and max_kv_len is not None:
        if bool((mapped >= max_kv_len).any()):
            raise ValueError(f"canonical indices exceed max_kv_len={max_kv_len}")
        if bool((mapped > _INT32_SENTINEL).any()):
            raise ValueError("canonical indices overflow int32")

    out = torch.full((t_q, k_pad), -1, dtype=torch.int32, device=device)
    out[:, :k_width] = mapped.to(torch.int32)
    return out.unsqueeze(1), lengths


def map_paged_slots_reference(
    canonical_logical_ids: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    block_size: int,
    *,
    total_slots: int | None = None,
    check_indices: bool = True,
) -> Tensor:
    """Translate canonical logical indices ``[T_q, 1, K_pad]`` into physical flat KV slots.

    Preserves the exact canonical logical order of every query row; ``-1`` padding stays ``-1``.
    """
    if canonical_logical_ids.ndim != 3 or canonical_logical_ids.shape[1] != 1:
        raise ValueError(
            f"canonical_logical_ids must have shape [T_q, 1, K_pad], "
            f"got {tuple(canonical_logical_ids.shape)}"
        )
    ids = canonical_logical_ids[:, 0, :]
    t_q, _ = ids.shape
    if t_q == 0:
        return canonical_logical_ids.clone()

    valid = ids >= 0
    max_blocks = block_table.shape[1]
    blk_idx = torch.where(valid, ids.to(torch.int64) // block_size, 0)
    blk_off = torch.where(valid, ids.to(torch.int64) % block_size, 0)
    if check_indices and bool((valid & (blk_idx >= max_blocks)).any()):
        raise ValueError(
            f"logical key index exceeds block_table capacity ({max_blocks * block_size})"
        )

    req = token_req.to(torch.int64)[:, None]
    phys_blk = block_table[req, blk_idx].to(torch.int64)
    if check_indices and bool((valid & (phys_blk < 0)).any()):
        raise ValueError("block_table contains negative physical block id for a valid key")

    slots = phys_blk * block_size + blk_off
    if check_indices and total_slots is not None:
        if bool((valid & ((slots < 0) | (slots >= total_slots))).any()):
            raise ValueError(f"translated physical slot out of bounds [0, {total_slots})")
    if check_indices and bool((valid & (slots > _INT32_SENTINEL)).any()):
        raise ValueError("translated physical slot overflows int32")

    out = torch.where(valid, slots, -1).to(torch.int32)
    return out.unsqueeze(1)


def paged_gather_kv_reference(
    kv_cache: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    canonical_logical_ids: Tensor,
    *,
    check_indices: bool = True,
) -> tuple[Tensor, Tensor]:
    """Exact bit-copy gather from arbitrary-stride paged BF16 KV into a compact workspace.

    Args:
        kv_cache: ``[num_blocks, block_size, (1,) D_qk]`` with arbitrary inter-block strides.
        block_table: ``int32 [R, max_blocks]``.
        token_req: ``int32/int64 [T_q]``.
        canonical_logical_ids: ``int32 [T_q, 1, K_pad]`` (ascending valid positions then ``-1``).

    Returns:
        ``(workspace [T_q * K_pad, 1, D_qk], compact_indices int32 [T_q, 1, K_pad])``.
    """
    d_qk = kv_cache.shape[-1]
    kv4 = normalize_paged_kv(kv_cache, d_qk)
    num_blocks, block_size, _, _ = kv4.shape
    ids = canonical_logical_ids[:, 0, :]
    t_q, k_pad = ids.shape
    device = kv4.device

    total_rows = t_q * k_pad
    if total_rows == 0:
        return (
            torch.empty((0, 1, d_qk), dtype=kv4.dtype, device=device),
            torch.empty((t_q, 1, k_pad), dtype=torch.int32, device=device),
        )
    if total_rows > _INT32_SENTINEL:
        raise ValueError(f"compact workspace rows {total_rows} exceed int32 max")

    valid = ids >= 0
    max_blocks = block_table.shape[1]
    blk_idx = torch.where(valid, ids.to(torch.int64) // block_size, 0)
    blk_off = torch.where(valid, ids.to(torch.int64) % block_size, 0)
    if check_indices and bool((valid & (blk_idx >= max_blocks)).any()):
        raise ValueError("logical key index exceeds block_table width")

    req = token_req.to(torch.int64)[:, None]
    phys_blk = block_table[req, blk_idx].to(torch.int64)
    if check_indices and bool((valid & ((phys_blk < 0) | (phys_blk >= num_blocks))).any()):
        raise ValueError(f"block_table physical block out of range [0, {num_blocks})")

    safe_blk = torch.where(valid, phys_blk, 0)
    safe_off = torch.where(valid, blk_off, 0)
    gathered = kv4[safe_blk, safe_off, 0, :]  # [T_q, K_pad, D_qk]
    zero_row = torch.zeros((), dtype=kv4.dtype, device=device)
    gathered = torch.where(valid.unsqueeze(-1), gathered, zero_row)
    workspace = gathered.reshape(total_rows, 1, d_qk).contiguous()

    row_offsets = torch.arange(total_rows, dtype=torch.int32, device=device).view(t_q, k_pad)
    neg_one = torch.tensor(-1, dtype=torch.int32, device=device)
    compact_indices = torch.where(valid, row_offsets, neg_one)
    return workspace, compact_indices.unsqueeze(1)


def _dsa_sparse_attn_from_canonical_reference(
    q: Tensor,
    kv3: Tensor,
    canonical_indices: Tensor,
    lengths: Tensor,
    *,
    contract: DSASparseAttnContract,
    compute_dtype: torch.dtype = torch.float32,
    output_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run FP32/FP64 sparse attention directly from already-canonicalized indices."""
    t_q, heads, _ = q.shape
    s_kv = kv3.shape[0]
    d_v = contract.d_v
    scale = contract.resolved_softmax_scale
    target_dtype = q.dtype if output_dtype is None else output_dtype

    if t_q == 0 or s_kv == 0:
        return (
            torch.zeros((t_q, heads, d_v), dtype=target_dtype, device=q.device),
            torch.full((t_q, heads), float("inf"), dtype=torch.float32, device=q.device),
            torch.full((t_q, heads), float("-inf"), dtype=torch.float32, device=q.device),
        )

    idx2d = canonical_indices[:, 0, :]  # [T_q, K_pad]
    valid = idx2d >= 0
    safe_idx = idx2d.clamp(min=0).to(torch.int64)

    with _exact_fp_context(q.device):
        q_f = q.to(compute_dtype)
        kv_flat = kv3[:, 0, :].to(compute_dtype)
        out_f = torch.zeros((t_q, heads, d_v), dtype=compute_dtype, device=q.device)
        lse_f = torch.full((t_q, heads), float("inf"), dtype=compute_dtype, device=q.device)
        max_f = torch.full((t_q, heads), float("-inf"), dtype=compute_dtype, device=q.device)

        # Process queries in bounded row chunks so long sequences do not OOM on [T_q, K, 576].
        chunk = 64
        for start in range(0, t_q, chunk):
            end = min(start + chunk, t_q)
            sub_valid = valid[start:end]  # [C, K_pad]
            sub_idx = safe_idx[start:end]  # [C, K_pad]
            sub_len = lengths[start:end]  # [C]
            has_any = sub_len > 0

            k_sel = kv_flat[sub_idx]  # [C, K_pad, D_qk]
            v_sel = k_sel[..., :d_v]  # [C, K_pad, D_v]
            # [C, H, D_qk] @ [C, D_qk, K_pad] -> [C, H, K_pad]
            logits = torch.bmm(q_f[start:end], k_sel.transpose(1, 2)) * scale
            logits = logits.masked_fill(~sub_valid.unsqueeze(1), float("-inf"))

            row_max = logits.max(dim=-1).values  # [C, H]
            safe_max = torch.where(has_any[:, None], row_max, torch.zeros_like(row_max))
            exp_scores = torch.exp(logits - safe_max.unsqueeze(-1))
            exp_scores = torch.where(
                sub_valid.unsqueeze(1), exp_scores, torch.zeros_like(exp_scores)
            )
            sum_exp = exp_scores.sum(dim=-1)  # [C, H]

            probs = torch.where(
                has_any[:, None, None],
                exp_scores / sum_exp.clamp(min=torch.finfo(compute_dtype).tiny).unsqueeze(-1),
                torch.zeros_like(exp_scores),
            )
            sub_out = torch.bmm(probs, v_sel)  # [C, H, D_v]
            sub_lse = torch.where(
                has_any[:, None],
                safe_max + torch.log(sum_exp.clamp(min=torch.finfo(compute_dtype).tiny)),
                torch.full_like(row_max, float("inf")),
            )
            sub_max = torch.where(
                has_any[:, None],
                row_max,
                torch.full_like(row_max, float("-inf")),
            )
            out_f[start:end] = torch.where(
                has_any[:, None, None], sub_out, torch.zeros_like(sub_out)
            )
            lse_f[start:end] = sub_lse
            max_f[start:end] = sub_max

    return out_f.to(target_dtype), lse_f.to(torch.float32), max_f.to(torch.float32)


def dsa_sparse_attn_gather_reference(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_starts: Tensor | None = None,
    compute_dtype: torch.dtype = torch.float32,
    output_dtype: torch.dtype | None = None,
    check_indices: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Explicit-gather sparse MLA forward reference in FP32 or FP64 (TF32/autocast off).

    Returns ``(out [T_q, H, d_v], lse FP32 [T_q, H], max_logits FP32 [T_q, H])``.
    Empty query rows (``topk_length == 0``) yield zero output, ``lse = +inf``, and
    ``max_logits = -inf``, matching SM90 FlashMLA and cuDNN backward conventions.
    """
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"compute_dtype must be float32 or float64, got {compute_dtype}")
    kv3 = contract.validate_packed(
        q, kv, indices, seq_starts=seq_starts, check_indices=check_indices
    )
    canonical, lengths = canonicalize_indices_reference(
        indices,
        seq_starts=seq_starts,
        align=DSA_SPARSE_INDEX_ALIGN,
        check_indices=check_indices,
        max_kv_len=kv3.shape[0],
    )
    return _dsa_sparse_attn_from_canonical_reference(
        q,
        kv3,
        canonical,
        lengths,
        contract=contract,
        compute_dtype=compute_dtype,
        output_dtype=output_dtype,
    )


def dsa_sparse_attn_paged_reference(
    q: Tensor,
    kv_cache: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    local_indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_lens: Tensor | None = None,
    gather_mode: str = "auto",
    compute_dtype: torch.dtype = torch.float32,
    output_dtype: torch.dtype | None = None,
    check_indices: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, str, Tensor | None, Tensor | None]:
    """Paged sparse MLA forward reference preserving ascending logical key order.

    Returns ``(out, lse, max_logits, canonical_indices, topk_lengths, gather_mode_actual,
    workspace, compact_indices)``.
    """
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"compute_dtype must be float32 or float64, got {compute_dtype}")
    kv4 = contract.validate_paged(
        q,
        kv_cache,
        block_table,
        token_req,
        local_indices,
        seq_lens=seq_lens,
        gather_mode=gather_mode,
        check_indices=check_indices,
    )
    num_blocks, block_size, _, d_qk = kv4.shape
    total_slots = num_blocks * block_size
    row_bounds = seq_lens[token_req.long()] if (seq_lens is not None and q.shape[0] > 0) else None
    canonical_logical, lengths = canonicalize_indices_reference(
        local_indices,
        align=DSA_SPARSE_INDEX_ALIGN,
        check_indices=check_indices,
        row_bounds=row_bounds,
    )

    if gather_mode == "auto":
        eligible, _ = is_flat_paged_bf16(kv4, d_qk)
        actual_mode = "zero_copy" if eligible else "explicit_gather"
    else:
        actual_mode = gather_mode

    if actual_mode == "zero_copy":
        flat_kv = kv4.view(total_slots, 1, d_qk)
        phys_slots = map_paged_slots_reference(
            canonical_logical,
            block_table,
            token_req,
            block_size,
            total_slots=total_slots,
            check_indices=check_indices,
        )
        out, lse, max_logits = _dsa_sparse_attn_from_canonical_reference(
            q,
            flat_kv,
            phys_slots,
            lengths,
            contract=contract,
            compute_dtype=compute_dtype,
            output_dtype=output_dtype,
        )
        return out, lse, max_logits, phys_slots, lengths, actual_mode, None, None

    workspace, compact_indices = paged_gather_kv_reference(
        kv4,
        block_table,
        token_req,
        canonical_logical,
        check_indices=check_indices,
    )
    out, lse, max_logits = _dsa_sparse_attn_from_canonical_reference(
        q,
        workspace,
        compact_indices,
        lengths,
        contract=contract,
        compute_dtype=compute_dtype,
        output_dtype=output_dtype,
    )
    return (
        out,
        lse,
        max_logits,
        canonical_logical,
        lengths,
        actual_mode,
        workspace,
        compact_indices,
    )


def dsa_sparse_attn_masked_reference(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_starts: Tensor | None = None,
    compute_dtype: torch.dtype = torch.float32,
    output_dtype: torch.dtype | None = None,
    check_indices: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Explicit masked dense attention reference on reduced fixtures.

    Computes the full ``[T_q, H, S_kv]`` attention logit matrix over all KV tokens, masks
    every key NOT present in ``indices[t]`` to ``-inf``, and performs dense softmax + ``@ V``.
    """
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"compute_dtype must be float32 or float64, got {compute_dtype}")
    kv3 = contract.validate_packed(
        q, kv, indices, seq_starts=seq_starts, check_indices=check_indices
    )
    canonical, lengths = canonicalize_indices_reference(
        indices,
        seq_starts=seq_starts,
        align=DSA_SPARSE_INDEX_ALIGN,
        check_indices=check_indices,
        max_kv_len=kv3.shape[0],
    )
    t_q, heads, _ = q.shape
    s_kv = kv3.shape[0]
    d_v = contract.d_v
    scale = contract.resolved_softmax_scale
    target_dtype = q.dtype if output_dtype is None else output_dtype

    if t_q == 0:
        return (
            torch.empty((0, heads, d_v), dtype=target_dtype, device=q.device),
            torch.empty((0, heads), dtype=torch.float32, device=q.device),
            torch.empty((0, heads), dtype=torch.float32, device=q.device),
        )

    idx2d = canonical[:, 0, :]
    valid = idx2d >= 0
    keep_mask = torch.zeros((t_q, s_kv), dtype=torch.bool, device=q.device)
    if s_kv > 0 and bool(valid.any()):
        row_ids = torch.arange(t_q, device=q.device)[:, None].expand_as(idx2d)
        keep_mask[row_ids[valid], idx2d[valid].to(torch.int64)] = True

    has_any = lengths > 0
    with _exact_fp_context(q.device):
        q_f = q.to(compute_dtype)  # [T_q, H, D_qk]
        k_f = kv3[:, 0, :].to(compute_dtype)  # [S_kv, D_qk]
        v_f = k_f[:, :d_v]  # [S_kv, D_v]

        logits = torch.einsum("thd,sd->ths", q_f, k_f) * scale  # [T_q, H, S_kv]
        logits = logits.masked_fill(~keep_mask.unsqueeze(1), float("-inf"))

        if s_kv == 0:
            out_f = torch.zeros((t_q, heads, d_v), dtype=compute_dtype, device=q.device)
            lse_f = torch.full((t_q, heads), float("inf"), dtype=compute_dtype, device=q.device)
            max_f = torch.full((t_q, heads), float("-inf"), dtype=compute_dtype, device=q.device)
        else:
            row_max = logits.max(dim=-1).values
            safe_max = torch.where(has_any[:, None], row_max, torch.zeros_like(row_max))
            exp_scores = torch.exp(logits - safe_max.unsqueeze(-1))
            exp_scores = torch.where(
                keep_mask.unsqueeze(1), exp_scores, torch.zeros_like(exp_scores)
            )
            sum_exp = exp_scores.sum(dim=-1)
            probs = torch.where(
                has_any[:, None, None],
                exp_scores / sum_exp.clamp(min=torch.finfo(compute_dtype).tiny).unsqueeze(-1),
                torch.zeros_like(exp_scores),
            )
            out_f = torch.einsum("ths,sd->thd", probs, v_f)
            out_f = torch.where(has_any[:, None, None], out_f, torch.zeros_like(out_f))
            lse_f = torch.where(
                has_any[:, None],
                safe_max + torch.log(sum_exp.clamp(min=torch.finfo(compute_dtype).tiny)),
                torch.full_like(row_max, float("inf")),
            )
            max_f = torch.where(
                has_any[:, None],
                row_max,
                torch.full_like(row_max, float("-inf")),
            )

    return out_f.to(target_dtype), lse_f.to(torch.float32), max_f.to(torch.float32)


def dsa_unabsorbed_mla_masked_reference(
    q_nope: Tensor,
    q_extra: Tensor,
    c_kv: Tensor,
    k_extra: Tensor,
    w_kc: Tensor,
    w_vc: Tensor,
    indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_starts: Tensor | None = None,
    compute_dtype: torch.dtype = torch.float64,
    check_indices: bool = True,
) -> tuple[Tensor, Tensor]:
    """Unabsorbed explicit masked MLA reference on reduced fixtures.

    Expands ``K_nope = c_kv @ W_kc^T`` and ``V = c_kv @ W_vc^T`` per head, forms full
    keys ``[K_nope, K_extra]``, applies the exact sparse index mask, and runs dense
    scaled dot-product attention with ``contract.resolved_softmax_scale`` (``192**-0.5``).

    Args:
        q_nope: ``[T_q, H, qk_nope_head_dim]`` (128).
        q_extra: ``[T_q, H, qk_extra_head_dim]`` (64, unrotated).
        c_kv: ``[S_kv, kv_lora_rank]`` (512, after ``kv_a_layernorm``).
        k_extra: ``[S_kv, qk_extra_head_dim]`` (64, unrotated).
        w_kc: ``[H, qk_nope_head_dim, kv_lora_rank]``.
        w_vc: ``[H, v_head_dim, kv_lora_rank]``.
        indices: ``int32 [T_q, K]`` (``-1`` padded).

    Returns:
        ``(out_heads [T_q, H, v_head_dim] in compute_dtype, lse FP32 [T_q, H])``.
    """
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"compute_dtype must be float32 or float64, got {compute_dtype}")
    t_q, heads, d_nope = q_nope.shape
    s_kv = c_kv.shape[0]
    if heads != contract.num_heads or d_nope != contract.qk_nope_head_dim:
        raise ValueError(
            f"q_nope shape {tuple(q_nope.shape)} incompatible with contract "
            f"[T_q, {contract.num_heads}, {contract.qk_nope_head_dim}]"
        )
    if q_extra.shape != (t_q, heads, contract.qk_extra_head_dim):
        raise ValueError(f"q_extra shape {tuple(q_extra.shape)} mismatch")
    if c_kv.shape != (s_kv, contract.kv_lora_rank):
        raise ValueError(f"c_kv shape {tuple(c_kv.shape)} mismatch")
    if k_extra.shape != (s_kv, contract.qk_extra_head_dim):
        raise ValueError(f"k_extra shape {tuple(k_extra.shape)} mismatch")
    if w_kc.shape != (heads, contract.qk_nope_head_dim, contract.kv_lora_rank):
        raise ValueError(f"w_kc shape {tuple(w_kc.shape)} mismatch")
    if w_vc.ndim != 3 or w_vc.shape[0] != heads or w_vc.shape[2] != contract.kv_lora_rank:
        raise ValueError(f"w_vc shape {tuple(w_vc.shape)} mismatch")

    canonical, lengths = canonicalize_indices_reference(
        indices,
        seq_starts=seq_starts,
        align=DSA_SPARSE_INDEX_ALIGN,
        check_indices=check_indices,
        max_kv_len=s_kv,
    )
    idx2d = canonical[:, 0, :]
    valid = idx2d >= 0
    keep_mask = torch.zeros((t_q, s_kv), dtype=torch.bool, device=q_nope.device)
    if s_kv > 0 and t_q > 0 and bool(valid.any()):
        row_ids = torch.arange(t_q, device=q_nope.device)[:, None].expand_as(idx2d)
        keep_mask[row_ids[valid], idx2d[valid].to(torch.int64)] = True

    has_any = lengths > 0
    scale = contract.resolved_softmax_scale
    v_dim = w_vc.shape[1]

    with _exact_fp_context(q_nope.device):
        qn = q_nope.to(compute_dtype)
        qe = q_extra.to(compute_dtype)
        ckv = c_kv.to(compute_dtype)
        ke = k_extra.to(compute_dtype)
        wkc = w_kc.to(compute_dtype)
        wvc = w_vc.to(compute_dtype)

        # K_nope[s, h, d] = sum_m c_kv[s, m] * w_kc[h, d, m]
        k_nope = torch.einsum("sm,hdm->shd", ckv, wkc)
        v_full = torch.einsum("sm,hdm->shd", ckv, wvc)

        logits = (
            torch.einsum("thd,shd->ths", qn, k_nope) + torch.einsum("thd,sd->ths", qe, ke)
        ) * scale
        logits = logits.masked_fill(~keep_mask.unsqueeze(1), float("-inf"))

        if s_kv == 0 or t_q == 0:
            out_f = torch.zeros((t_q, heads, v_dim), dtype=compute_dtype, device=q_nope.device)
            lse_f = torch.full(
                (t_q, heads), float("inf"), dtype=compute_dtype, device=q_nope.device
            )
        else:
            row_max = logits.max(dim=-1).values
            safe_max = torch.where(has_any[:, None], row_max, torch.zeros_like(row_max))
            exp_scores = torch.exp(logits - safe_max.unsqueeze(-1))
            exp_scores = torch.where(
                keep_mask.unsqueeze(1), exp_scores, torch.zeros_like(exp_scores)
            )
            sum_exp = exp_scores.sum(dim=-1)
            probs = torch.where(
                has_any[:, None, None],
                exp_scores / sum_exp.clamp(min=torch.finfo(compute_dtype).tiny).unsqueeze(-1),
                torch.zeros_like(exp_scores),
            )
            out_f = torch.einsum("ths,shd->thd", probs, v_full)
            out_f = torch.where(has_any[:, None, None], out_f, torch.zeros_like(out_f))
            lse_f = torch.where(
                has_any[:, None],
                safe_max + torch.log(sum_exp.clamp(min=torch.finfo(compute_dtype).tiny)),
                torch.full_like(row_max, float("inf")),
            )

    return out_f, lse_f.to(torch.float32)


__all__ = [
    "canonicalize_indices_reference",
    "dsa_sparse_attn_gather_reference",
    "dsa_sparse_attn_masked_reference",
    "dsa_sparse_attn_paged_reference",
    "dsa_unabsorbed_mla_masked_reference",
    "map_paged_slots_reference",
    "paged_gather_kv_reference",
]
