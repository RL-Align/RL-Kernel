# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Frozen Kimi-K3.1 DSA projections, cache, scoring, and exact top-2048 handoff."""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.cuda.attention.dsa_indexer import (
    BACKEND_ID,
    cuda_op,
    linear_cuda,
    scores_cuda,
)
from rl_engine.contracts.operators.dsa_indexer import (
    FP8_CACHE_PROFILE,
    HEAD_DIM,
    NUM_HEADS,
    PAGE_SIZE,
    DSAIndexerContract,
    packed_causal_ranges,
    validate_fp8_cache,
    validate_row_ranges,
)

_DEFAULT_CONTRACT = DSAIndexerContract.kimi_k31()
_FP8_CONTRACT = DSAIndexerContract.kimi_k31(profile=FP8_CACHE_PROFILE)


def dsa_indexer_provenance(
    contract: DSAIndexerContract = _DEFAULT_CONTRACT,
) -> dict[str, str | int]:
    """Return the CUDA execution fields to persist and compare across both model runtimes."""
    return {
        "profile": contract.profile,
        "scorer": BACKEND_ID,
        "qk_dtype": str(contract.qk_dtype),
        "selector": contract.selector,
        "top_k": contract.index_topk,
        "tie_rule": "larger_index",
        "index_rope_dim": contract.index_rope_dim,
    }


def _check(
    tensor: Tensor, name: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> None:
    if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device:
        raise ValueError(f"{name} must be {dtype} {shape} on {device}")


@torch.no_grad()
def dsa_indexer_project(
    q_lora: Tensor,
    hidden: Tensor,
    wq_b: Tensor,
    wk: Tensor,
    k_norm_weight: Tensor,
    k_norm_bias: Tensor,
    weights_proj: Tensor,
    *,
    contract: DSAIndexerContract = _DEFAULT_CONTRACT,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return detached BF16 `(index_q, index_k, raw_gate)` for either profile."""
    tokens = q_lora.size(0) if q_lora.ndim else 0
    device = q_lora.device
    for name, tensor, shape in (
        ("q_lora", q_lora, (tokens, contract.q_lora_rank)),
        ("hidden", hidden, (tokens, contract.hidden_size)),
        ("wq_b", wq_b, (NUM_HEADS * HEAD_DIM, contract.q_lora_rank)),
        ("wk", wk, (HEAD_DIM, contract.hidden_size)),
        ("k_norm.weight", k_norm_weight, (HEAD_DIM,)),
        ("k_norm.bias", k_norm_bias, (HEAD_DIM,)),
        ("weights_proj", weights_proj, (NUM_HEADS, contract.hidden_size)),
    ):
        _check(tensor, name, shape, torch.bfloat16, device)
    normalize = cuda_op(q_lora, "layer_norm")
    if tokens == 0:
        return (
            q_lora.new_empty((0, NUM_HEADS, HEAD_DIM)),
            hidden.new_empty((0, HEAD_DIM)),
            hidden.new_empty((0, NUM_HEADS)),
        )

    q_input = q_lora.detach().contiguous()
    k_input = hidden.detach().contiguous()
    with torch.autocast(device_type="cuda", enabled=False):
        index_q = linear_cuda(q_input, wq_b.detach().contiguous()).view(tokens, NUM_HEADS, HEAD_DIM)
        k_raw = linear_cuda(k_input, wk.detach().contiguous())
        index_k = normalize(
            k_raw, k_norm_weight.detach().contiguous(), k_norm_bias.detach().contiguous()
        )
        raw_gate = linear_cuda(k_input, weights_proj.detach().contiguous())
    return index_q, index_k, raw_gate


@torch.no_grad()
def dsa_indexer_weights_bf16(raw_gate: Tensor) -> Tensor:
    """Scale BF16 gates for Profile A and return FP32 weights."""
    if raw_gate.ndim != 2 or raw_gate.size(1) != NUM_HEADS or raw_gate.dtype != torch.bfloat16:
        raise ValueError("raw_gate must be BF16 [T, 32]")
    return raw_gate.detach().float() * 0.015625


def _require_fp8(contract: DSAIndexerContract) -> None:
    if contract.profile != FP8_CACHE_PROFILE:
        raise ValueError("FP8 cache operations require the dsa-indexer-fp8-cache-v1 profile")


@torch.no_grad()
def dsa_indexer_quantize_q_and_gate_fp8(
    index_q: Tensor, raw_gate: Tensor, *, contract: DSAIndexerContract = _FP8_CONTRACT
) -> tuple[Tensor, Tensor, Tensor]:
    """Return `(q_fp8, q_scale, weights_fp8)` with strict division and BF16 gate rounding."""
    _require_fp8(contract)
    tokens = index_q.size(0) if index_q.ndim else 0
    _check(index_q, "index_q", (tokens, NUM_HEADS, HEAD_DIM), torch.bfloat16, index_q.device)
    _check(raw_gate, "raw_gate", (tokens, NUM_HEADS), torch.bfloat16, index_q.device)
    quantize = cuda_op(index_q, "quantize_q")
    q_fp8, scale, weights = quantize(index_q.contiguous(), raw_gate.contiguous())
    return q_fp8, scale, weights


def _check_bf16_key(index_k: Tensor) -> None:
    if index_k.ndim != 2 or index_k.size(1) != HEAD_DIM or index_k.dtype != torch.bfloat16:
        raise ValueError("index_k must be BF16 [T, 128]")


@torch.no_grad()
def dsa_indexer_quantize_k_fp8(
    index_k: Tensor, *, contract: DSAIndexerContract = _FP8_CONTRACT
) -> tuple[Tensor, Tensor]:
    """Return contiguous E4M3FN keys and FP32 scales from BF16 index keys."""
    _require_fp8(contract)
    _check_bf16_key(index_k)
    k_fp8, scale = cuda_op(index_k, "quantize_k")(index_k.contiguous())
    return k_fp8, scale


@torch.no_grad()
def dsa_indexer_store_k_fp8(
    index_k: Tensor,
    buf: Tensor,
    loc: Tensor,
    *,
    page_size: int = PAGE_SIZE,
    contract: DSAIndexerContract = _FP8_CONTRACT,
    check: bool = True,
) -> None:
    """Quantize BF16 keys directly into the given distinct physical cache slots in place."""
    _require_fp8(contract)
    _check_bf16_key(index_k)
    validate_fp8_cache(buf, page_size)
    if buf.device != index_k.device:
        raise ValueError("index_k and buf must be on the same device")
    if (
        loc.shape != (index_k.size(0),)
        or loc.device != index_k.device
        or loc.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("loc must be an int32 or int64 vector on the key device")
    if type(check) is not bool:
        raise TypeError("check must be a bool")
    if not check and (
        loc.dtype != torch.int64 or not loc.is_contiguous() or not index_k.is_contiguous()
    ):
        raise ValueError("check=False requires contiguous index_k and contiguous int64 loc")
    if check and bool(((loc < 0) | (loc >= buf.size(0) * page_size)).any()):
        raise ValueError("loc must name in-range physical cache slots")
    if check and loc.unique().numel() != loc.numel():
        raise ValueError("loc must name distinct physical cache slots")
    cuda_op(index_k, "store_k")(
        index_k.contiguous(), buf, loc.to(torch.int64).contiguous(), page_size
    )
    torch.autograd.graph.increment_version(buf)


def _check_query(q: Tensor, weights: Tensor, contract: DSAIndexerContract) -> int:
    rows = q.size(0) if q.ndim else 0
    _check(q, "q", (rows, NUM_HEADS, HEAD_DIM), contract.qk_dtype, q.device)
    _check(weights, "weights", (rows, NUM_HEADS), torch.float32, q.device)
    return rows


@torch.no_grad()
def dsa_indexer_scores_prefill(
    q: Tensor,
    keys: Tensor,
    weights: Tensor,
    row_starts: Tensor | None = None,
    row_ends: Tensor | None = None,
    *,
    cu_seqlens: Tensor | None = None,
    query_start: int = 0,
    k_scale: Tensor | None = None,
    contract: DSAIndexerContract = _DEFAULT_CONTRACT,
) -> Tensor:
    """Score packed or contiguous keys, filling columns outside the exact ranges with -inf."""
    rows = _check_query(q, weights, contract)
    width = keys.size(0) if keys.ndim else 0
    _check(keys, "keys", (width, HEAD_DIM), contract.qk_dtype, q.device)
    if contract.profile == FP8_CACHE_PROFILE:
        if k_scale is None:
            raise ValueError("Profile B requires FP32 k_scale")
        _check(k_scale, "k_scale", (width,), torch.float32, q.device)
        if not bool((torch.isfinite(k_scale) & (k_scale > 0)).all()):
            raise ValueError("k_scale must be finite and strictly positive")
    elif k_scale is not None:
        raise ValueError("Profile A has no k_scale")

    if cu_seqlens is not None:
        if row_starts is not None or row_ends is not None:
            raise ValueError("provide cu_seqlens or explicit row ranges")
        starts, ends = packed_causal_ranges(
            cu_seqlens, rows=rows, width=width, device=q.device, query_start=query_start
        )
    else:
        if row_starts is None or row_ends is None or query_start != 0:
            raise ValueError("explicit scoring requires both row ranges and no query_start")
        starts, ends = validate_row_ranges(
            row_starts, row_ends, rows=rows, width=width, device=q.device
        )
    return scores_cuda(
        q, keys, weights, k_scale, starts, ends, width=width, profile=contract.profile
    )


@torch.no_grad()
def dsa_indexer_scores_decode(
    q: Tensor,
    cache: Tensor,
    weights: Tensor,
    block_table: Tensor,
    context_lens: Tensor,
    *,
    page_size: int = PAGE_SIZE,
    max_context_len: int | None = None,
    check: bool = True,
    zero_starts: Tensor | None = None,
    out: Tensor | None = None,
    contract: DSAIndexerContract = _DEFAULT_CONTRACT,
) -> Tensor:
    """Score logical history `[0, context_lens[r])` through per-row physical page mappings."""
    rows = _check_query(q, weights, contract)
    if contract.profile == FP8_CACHE_PROFILE:
        validate_fp8_cache(cache, page_size)
        if cache.device != q.device:
            raise ValueError("FP8 cache must be on the query device")
    else:
        if type(page_size) is not int or page_size <= 0:
            raise ValueError("page_size must be a positive integer")
        pages = cache.size(0) if cache.ndim else 0
        _check(cache, "cache", (pages, page_size, HEAD_DIM), torch.bfloat16, q.device)
    if (
        block_table.ndim != 2
        or block_table.size(0) != rows
        or block_table.dtype not in (torch.int32, torch.int64)
        or block_table.device != q.device
    ):
        raise ValueError("block_table must be int32 or int64 [R, max_pages] on the query device")
    if (
        context_lens.shape != (rows,)
        or context_lens.dtype not in (torch.int32, torch.int64)
        or context_lens.device != q.device
    ):
        raise ValueError("context_lens must be int32 or int64 [R] on the query device")

    if type(check) is not bool:
        raise TypeError("check must be a bool")
    if check:
        longest = int(context_lens.max().item()) if rows else 0
        width = longest if max_context_len is None else max_context_len
        if type(width) is not int or width < longest or longest > block_table.size(1) * page_size:
            raise ValueError("context_lens must fit within the output width and block table")
        if zero_starts is None:
            zero_starts = torch.zeros_like(context_lens)
        elif bool((zero_starts != 0).any()):
            raise ValueError("zero_starts must contain only zeros")
    else:
        if type(max_context_len) is not int or zero_starts is None:
            raise ValueError("check=False requires max_context_len and zero_starts")
        width = max_context_len
        if block_table.dtype != torch.int32 or not block_table.is_contiguous():
            raise ValueError("check=False requires a contiguous int32 block_table")
        if not q.is_contiguous() or not weights.is_contiguous():
            raise ValueError("check=False requires contiguous q and weights")
        if contract.profile != FP8_CACHE_PROFILE and not cache.is_contiguous():
            raise ValueError("check=False requires a contiguous BF16 cache")
    starts, ends = validate_row_ranges(
        zero_starts, context_lens, rows=rows, width=width, device=q.device, check=check
    )
    if check:
        page_positions = torch.arange(block_table.size(1), device=q.device) * page_size
        used_pages = page_positions < ends[:, None]
        bad_page = (block_table < 0) | (block_table >= cache.size(0))
        if bool((used_pages & bad_page).any()):
            raise ValueError("block_table must name in-range physical pages for each visible key")
    if out is not None:
        _check(out, "out", (rows, width), torch.float32, q.device)
        if not out.is_contiguous() or out.requires_grad:
            raise ValueError("score out must be contiguous and detached")
    return scores_cuda(
        q,
        cache,
        weights,
        None,
        starts,
        ends,
        width=width,
        profile=contract.profile,
        block_table=block_table.to(torch.int32).contiguous(),
        page_size=page_size,
        out=out,
    )


@torch.no_grad()
def dsa_indexer_topk(
    scores: Tensor,
    row_starts: Tensor,
    row_ends: Tensor,
    *,
    contract: DSAIndexerContract = _DEFAULT_CONTRACT,
    check: bool = True,
    out: Tensor | None = None,
) -> Tensor:
    """Pass exact ranges to the pinned selector. Trusted callers must guarantee valid bounds."""
    if scores.ndim != 2 or scores.dtype != torch.float32:
        raise ValueError("scores must be FP32 [R, W]")
    starts, ends = validate_row_ranges(
        row_starts,
        row_ends,
        rows=scores.size(0),
        width=scores.size(1),
        device=scores.device,
        check=check,
    )
    if out is not None:
        _check(out, "out", (scores.size(0), contract.index_topk), torch.int32, scores.device)
        if out.stride(1) != 1 or (out.size(0) > 1 and out.stride(0) < out.size(1)):
            raise ValueError("top-k out requires distinct rows with unit column stride")
        if any(torch._C._overlaps(out, src) for src in (scores, starts, ends)):
            raise ValueError("top-k out must use separate storage from inputs")
    use_cuda = scores.is_cuda and torch.version.hip is None
    if contract.selector == "item16":
        from rl_engine.ops.attention.dsa_topk import DSATopKContract, dsa_topk_select

        return dsa_topk_select(
            scores,
            starts,
            ends,
            contract=DSATopKContract(top_k=contract.index_topk, tie_rule="larger_index"),
            impl="cuda" if use_cuda else "golden",
            check_ranges=False,
            out=out,
        )
    if use_cuda:
        from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda

        return stable_topk_per_row_cuda(scores, starts, ends, top_k=contract.index_topk, out=out)
    from rl_engine.kernels.ops.pytorch.topk import stable_topk_per_row

    result = stable_topk_per_row(scores, starts, ends, top_k=contract.index_topk)
    return result if out is None else out.copy_(result)
