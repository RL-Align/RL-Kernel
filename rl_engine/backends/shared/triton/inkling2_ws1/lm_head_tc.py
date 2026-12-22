# SPDX-License-Identifier: Apache-2.0
"""INK-32 fused tensor-core LM head + softcap + selected logprob (strict ARITH=v3).

The FP32 ``[T, vocab]`` logits are never materialized.

Forward, one program per (row block, global vocab tile):

* the vocabulary is cut into ``NUM_TILES = 64`` fixed global tiles (INK-40's
  layout: 3141 columns each for the 201024-row checkpoint); a program walks
  its tile in ``BLOCK_N`` sub-tiles, in column order;
* each sub-tile is ``hidden[rows] @ weight[cols].T`` with BF16 tensor-core
  MMA and FP32 accumulation over K in ``BLOCK_K`` steps, in order (the
  arithmetic of the moe-kernels dense GEMM that ``fast_linear`` runs for FP32
  outputs: no split-K, no autotune, nothing chosen from the row count);
* the softcap ``cap * tanh(raw / cap)`` uses the same rounded operations as
  PyTorch's eager expression; columns at or past the valid vocabulary are
  excluded;
* per row it keeps an online ``(max, sumexp)`` and the target's capped logit,
  and writes one ``(max, sumexp, target)`` triple per tile.

A merge kernel then folds the 64 triples of each row in tile order into
``lse`` and ``logp = target - lse``. A row's result therefore depends only on
that row: not on the row count, the batch, or the launch.

Backward recomputes the logits chunk by chunk (fixed chunks of
``CHUNK_TILES`` global tiles), writes the BF16 logit gradient of the chunk
(the FP32-output linear's gradient is rounded to BF16 first, as in Miles),
and runs two tensor-core GEMMs on the moe-kernels dense TMA backend
(``rl_engine.backends.shared.triton.moe.inkling2_moe``): ``dH += G @ W_chunk``
(``grouped_gemm``, row independent, FP32 chunk results added in order) and
``dW_chunk = G^T @ H`` (``grouped_wgrad``: fixed row chunks reduced in order,
then summed in chunk order). No atomics.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.inkling2._common import tree_sum_rows
from rl_engine.backends.shared.triton.moe import inkling2_moe as _moe

from ._common import require_cuda
from .softcap_logprob import _inv, _softcap, _softcap_grad

NUM_TILES = 64
CHUNK_TILES = 4
BLOCK_M = 128
BLOCK_N = 128
BLOCK_K = 64
NUM_WARPS = 8
NUM_STAGES = 3
KERNEL_ID = (
    "rl_engine.triton.inkling2_ws1.lm_head_tc"
    f"[bf16-mma,fp32-acc,bm{BLOCK_M}-bn{BLOCK_N}-bk{BLOCK_K},sequential-k,"
    f"{NUM_TILES}-global-tiles,online-lse,tile-order-merge;"
    f"bwd=chunk{CHUNK_TILES}-tiles,bf16-dlogits,dH-chunks-in-order;"
    f"bwd-gemms={_moe.ARITHMETIC_CONTRACT}]"
)


@triton.jit
def _logit_tile(
    H,
    W,
    rows,
    cols,
    row_mask,
    col_mask,
    K,
    stride_h,
    stride_w,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """``H[rows] @ W[cols].T`` in FP32, BF16 MMA, K in ``BK`` steps in order."""
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    h_ptrs = H + rows.to(tl.int64)[:, None] * stride_h + offs_k[None, :]
    w_ptrs = W + cols.to(tl.int64)[None, :] * stride_w + offs_k[:, None]
    for k0 in range(0, K, BK):
        kmask = (k0 + offs_k) < K
        a = tl.load(h_ptrs, mask=row_mask[:, None] & kmask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=kmask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        h_ptrs += BK
        w_ptrs += BK
    return acc


@triton.jit(do_not_specialize=["T"])
def _lm_head_stats_kernel(
    H,
    W,
    TGT,
    MAX,
    SUM,
    ZT,
    PC,
    T,
    K,
    real_vocab,
    tile_width,
    stride_h,
    stride_w,
    cap,
    inv_cap,
    ignore_index: tl.constexpr,
    NT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    WITH_ENTROPY: tl.constexpr,
):
    pid_m = tl.program_id(0)
    tile = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    row_mask = rows < T
    target = tl.load(TGT + rows, mask=row_mask, other=ignore_index).to(tl.int64)
    col_begin = tile * tile_width
    col_end = tl.minimum(col_begin + tile_width, real_vocab)
    m = tl.full((BM,), float("-inf"), dtype=tl.float32)
    s = tl.zeros((BM,), dtype=tl.float32)
    z = tl.zeros((BM,), dtype=tl.float32)
    pc = tl.zeros((BM,), dtype=tl.float32)
    for n0 in range(col_begin, col_end, BN):
        cols = n0 + tl.arange(0, BN)
        col_mask = cols < col_end
        raw = _logit_tile(H, W, rows, cols, row_mask, col_mask, K, stride_h, stride_w, BM, BN, BK)
        capped = tl.where(col_mask[None, :], _softcap(raw, cap, inv_cap), float("-inf"))
        # The last sub-tile overhangs into the next tile: only this tile's columns count.
        hit = (cols[None, :] == target[:, None]) & col_mask[None, :]
        z += tl.sum(tl.where(hit, capped, 0.0), axis=1)
        new_m = tl.maximum(m, tl.max(capped, axis=1))
        safe_m = tl.where(new_m == float("-inf"), 0.0, new_m)
        if WITH_ENTROPY:
            # Same (max, sumexp) arithmetic as below, plus sum(exp(c - m) * c) for the entropy.
            scale = tl.exp(m - safe_m)
            e = tl.exp(capped - safe_m[:, None])
            s = s * scale + tl.sum(e, axis=1)
            pc = pc * scale + tl.sum(tl.where(col_mask[None, :], e * capped, 0.0), axis=1)
        else:
            s = s * tl.exp(m - safe_m) + tl.sum(tl.exp(capped - safe_m[:, None]), axis=1)
        m = new_m
    out = rows.to(tl.int64) * NT + tile
    tl.store(MAX + out, m, mask=row_mask)
    tl.store(SUM + out, s, mask=row_mask)
    tl.store(ZT + out, z, mask=row_mask)
    if WITH_ENTROPY:
        tl.store(PC + out, pc, mask=row_mask)


@triton.jit(do_not_specialize=["T"])
def _lm_head_merge_kernel(
    MAX,
    SUM,
    ZT,
    PC,
    TGT,
    OUT,
    LSE,
    ENT,
    T,
    ignore_index: tl.constexpr,
    NT: tl.constexpr,
    BR: tl.constexpr,
    WITH_ENTROPY: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    row_mask = rows < T
    base = rows.to(tl.int64) * NT
    big = tl.full((BR,), float("-inf"), dtype=tl.float32)
    for j in tl.static_range(NT):
        big = tl.maximum(big, tl.load(MAX + base + j, mask=row_mask, other=float("-inf")))
    safe = tl.where(big == float("-inf"), 0.0, big)
    total = tl.zeros((BR,), dtype=tl.float32)
    z = tl.zeros((BR,), dtype=tl.float32)
    pc = tl.zeros((BR,), dtype=tl.float32)
    for j in tl.static_range(NT):
        mj = tl.load(MAX + base + j, mask=row_mask, other=float("-inf"))
        sj = tl.load(SUM + base + j, mask=row_mask, other=0.0)
        if WITH_ENTROPY:
            scale = tl.exp(mj - safe)
            total = total + sj * scale
            pc = pc + tl.load(PC + base + j, mask=row_mask, other=0.0) * scale
        else:
            total = total + sj * tl.exp(mj - safe)
        z = z + tl.load(ZT + base + j, mask=row_mask, other=0.0)
    lse = big + tl.log(total)
    target = tl.load(TGT + rows, mask=row_mask, other=ignore_index)
    out = tl.where(target == ignore_index, 0.0, z - lse)
    tl.store(OUT + rows, out, mask=row_mask)
    tl.store(LSE + rows, lse, mask=row_mask)
    if WITH_ENTROPY:
        # H = lse - sum_v p_v c_v, with sum_v p_v c_v = pc / total (both relative to the row max).
        tl.store(ENT + rows, lse - pc / total, mask=row_mask)


@triton.jit(do_not_specialize=["T"])
def _lm_head_dlogits_kernel(
    H,
    W,
    TGT,
    LSE,
    GOUT,
    G,
    T,
    K,
    real_vocab,
    chunk_begin,
    chunk_width,
    stride_h,
    stride_w,
    stride_g,
    cap,
    inv_cap,
    ignore_index: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    local = tl.program_id(1) * BN + tl.arange(0, BN)
    cols = chunk_begin + local
    row_mask = rows < T
    in_chunk = local < chunk_width
    col_mask = in_chunk & (cols < real_vocab)
    raw = _logit_tile(H, W, rows, cols, row_mask, col_mask, K, stride_h, stride_w, BM, BN, BK)
    capped = _softcap(raw, cap, inv_cap)
    target = tl.load(TGT + rows, mask=row_mask, other=ignore_index).to(tl.int64)
    lse = tl.load(LSE + rows, mask=row_mask, other=0.0)
    gout = tl.load(GOUT + rows, mask=row_mask, other=0.0)
    p = tl.exp(capped - lse[:, None])
    onehot = tl.where(cols[None, :] == target[:, None], 1.0, 0.0)
    grad = gout[:, None] * (onehot - p)
    keep = col_mask[None, :] & (target != ignore_index)[:, None] & row_mask[:, None]
    grad = tl.where(keep, _softcap_grad(grad, raw, cap, inv_cap), 0.0)
    tl.store(
        G + rows.to(tl.int64)[:, None] * stride_g + local[None, :],
        grad.to(G.dtype.element_ty),
        mask=row_mask[:, None] & in_chunk[None, :],
    )


@triton.jit(do_not_specialize=["M", "N", "K"])
def _mm_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    ACCUMULATE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """``C (+)= A @ B``: BF16 MMA, FP32 accumulation, whole K in order, no split-K."""
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m64 = offs_m.to(tl.int64)
    k64 = offs_k.to(tl.int64)
    a_ptrs = A + m64[:, None] * stride_am + k64[None, :] * stride_ak
    b_ptrs = B + k64[:, None] * stride_bk + offs_n.to(tl.int64)[None, :] * stride_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kmask = (k0 + offs_k) < K
        a = tl.load(a_ptrs, mask=(offs_m < M)[:, None] & kmask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=kmask[:, None] & (offs_n < N)[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk
    mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    c_ptrs = C + m64[:, None] * stride_cm + offs_n[None, :]
    if ACCUMULATE:
        acc = tl.load(c_ptrs, mask=mask, other=0.0) + acc
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask)


def _mm(a, b, c, *, accumulate: bool) -> None:
    m, k = a.shape
    n = b.shape[1]
    if m == 0 or n == 0:
        return
    grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N))
    _mm_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        ACCUMULATE=accumulate,
        BM=BLOCK_M,
        BN=BLOCK_N,
        BK=BLOCK_K,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )


# The kernels below split ``lm_head_forward`` for an engine that needs the full logits to
# sample from anyway: ``lse`` comes from those logits before the target is known, and the
# target's logit from a second, tiny GEMM after sampling. ``tl.sum`` follows the register
# layout, so the row statistics add the exponentials explicitly in the order of the
# [128, 128] tile of ``_lm_head_stats_kernel``, read from the kernel Triton 3.8 compiles.
SPLIT_HEAD_TRITON = "3.8."
LSE_BLOCK_M = 4  # no GEMM here, and the sum order is explicit: any tile gives the same bits
LSE_NUM_WARPS = 4


@triton.jit
def _sum_columns(x, BM: tl.constexpr):
    """``tl.sum(x, 1)`` of a [BM, 128] tile in the order of the compiled [128, 128] tile.

    A thread there holds 64 consecutive columns: adjacent-pair trees over the even and over
    the odd columns, then even + odd, then the two halves of the tile.
    """
    y = tl.permute(tl.reshape(x, [BM, 2, 32, 2]), (0, 1, 3, 2))
    y = tree_sum_rows(tl.reshape(y, [BM * 4, 32]), BM * 4, 32)  # [row, half, parity]
    return tree_sum_rows(tl.reshape(y, [BM, 4]), BM, 4)


@triton.jit(do_not_specialize=["T"])
def _lm_head_row_stats_kernel(
    RAW, CAPPED, MAX, SUM, T, real_vocab, vocab, tile_width, stride_raw, stride_out, cap, inv_cap,
    NT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    """Softcap the raw FP32 logits into ``CAPPED`` (``-inf`` past the valid vocabulary) and
    keep the per-tile ``(max, sumexp)`` of ``_lm_head_stats_kernel``."""
    tile = tl.program_id(1)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    row_mask = rows < T
    r64 = rows.to(tl.int64)[:, None]
    col_begin = tile * tile_width
    tile_end = tl.minimum(col_begin + tile_width, vocab)
    col_end = tl.minimum(tile_end, real_vocab)
    m = tl.full((BM,), float("-inf"), dtype=tl.float32)
    s = tl.zeros((BM,), dtype=tl.float32)
    for n0 in range(col_begin, tile_end, BN):
        cols = n0 + tl.arange(0, BN)
        col_mask = cols < col_end
        raw = tl.load(
            RAW + r64 * stride_raw + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        )
        capped = tl.where(col_mask[None, :], _softcap(raw, cap, inv_cap), float("-inf"))
        tl.store(
            CAPPED + r64 * stride_out + cols[None, :],
            capped,
            mask=row_mask[:, None] & (cols < tile_end)[None, :],
        )
        if n0 < col_end:  # the sub-tiles _lm_head_stats_kernel visits
            new_m = tl.maximum(m, tl.max(capped, axis=1))
            safe_m = tl.where(new_m == float("-inf"), 0.0, new_m)
            s = s * tl.exp(m - safe_m) + _sum_columns(tl.exp(capped - safe_m[:, None]), BM)
            m = new_m
    out = rows.to(tl.int64) * NT + tile
    tl.store(MAX + out, m, mask=row_mask)
    tl.store(SUM + out, s, mask=row_mask)


@triton.jit(do_not_specialize=["T"])
def _lm_head_lse_kernel(MAX, SUM, LSE, T, NT: tl.constexpr, BR: tl.constexpr):
    """The ``lse`` of ``_lm_head_merge_kernel``: the same fold over the tiles, in tile order."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    row_mask = rows < T
    base = rows.to(tl.int64) * NT
    big = tl.full((BR,), float("-inf"), dtype=tl.float32)
    for j in tl.static_range(NT):
        big = tl.maximum(big, tl.load(MAX + base + j, mask=row_mask, other=float("-inf")))
    safe = tl.where(big == float("-inf"), 0.0, big)
    total = tl.zeros((BR,), dtype=tl.float32)
    for j in tl.static_range(NT):
        mj = tl.load(MAX + base + j, mask=row_mask, other=float("-inf"))
        sj = tl.load(SUM + base + j, mask=row_mask, other=0.0)
        total = total + sj * tl.exp(mj - safe)
    tl.store(LSE + rows, big + tl.log(total), mask=row_mask)


@triton.jit(do_not_specialize=["T"])
def _lm_head_target_kernel(
    RAW, LSE, TGT, OUT, T, stride_raw, cap, inv_cap, ignore_index: tl.constexpr, BR: tl.constexpr
):  # fmt: skip
    """``softcap(RAW[t, t]) - LSE[t]``, 0 for an ignored target."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    row_mask = rows < T
    raw = tl.load(RAW + rows.to(tl.int64) * (stride_raw + 1), mask=row_mask, other=0.0)
    lse = tl.load(LSE + rows, mask=row_mask, other=0.0)
    target = tl.load(TGT + rows, mask=row_mask, other=ignore_index)
    logp = _softcap(raw, cap, inv_cap) - lse
    tl.store(OUT + rows, tl.where(target == ignore_index, 0.0, logp), mask=row_mask)


def lm_head_logits_lse(
    raw: torch.Tensor, vocab: int, real_vocab: int, cap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(softcapped logits [T, vocab], lse [T])`` of raw FP32 logits ``[T, real_vocab]``.

    Columns at or past ``real_vocab`` are ``-inf``. ``lse`` has the bits of
    :func:`lm_head_forward` for the same hidden rows and a ``[vocab, H]`` table.
    """
    require_cuda(raw)
    tokens = raw.shape[0]
    logits = torch.empty((tokens, vocab), device=raw.device, dtype=torch.float32)
    lse = torch.empty(tokens, device=raw.device, dtype=torch.float32)
    if tokens == 0:
        return logits, lse
    stats = torch.empty((2, tokens, NUM_TILES), device=raw.device, dtype=torch.float32)
    _lm_head_row_stats_kernel[(triton.cdiv(tokens, LSE_BLOCK_M), NUM_TILES)](
        raw, logits, stats[0], stats[1], tokens, real_vocab, vocab, tile_width(vocab),
        raw.stride(0), logits.stride(0), cap, _inv(cap),
        NT=NUM_TILES, BM=LSE_BLOCK_M, BN=BLOCK_N, num_warps=LSE_NUM_WARPS,
    )  # fmt: skip
    _lm_head_lse_kernel[(triton.cdiv(tokens, 32),)](
        stats[0], stats[1], lse, tokens, NT=NUM_TILES, BR=32, num_warps=4
    )
    return logits, lse


def lm_head_target_logprob(
    raw: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor, cap: float, ignore_index: int
) -> torch.Tensor:
    """``logp [T]`` from ``lse`` and the square ``raw[i, j] = hidden[i] @ W[targets[j]]``."""
    require_cuda(raw, lse, targets)
    out = torch.empty_like(lse)
    if out.numel():
        _lm_head_target_kernel[(triton.cdiv(out.numel(), 64),)](
            raw, lse, targets, out, out.numel(), raw.stride(0), cap, _inv(cap),
            ignore_index=ignore_index, BR=64, num_warps=4,
        )  # fmt: skip
    return out


def tile_width(vocab_rows: int) -> int:
    return triton.cdiv(vocab_rows, NUM_TILES)


def lm_head_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    real_vocab: int,
    cap: float,
    ignore_index: int,
    *,
    with_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return ``(logp [T], lse [T], entropy [T] or None)`` FP32.

    ``weight`` is the stored ``[V, H]`` table. The entropy of the capped
    distribution comes from one more per-tile statistic, ``sum exp(c - m) * c``,
    merged in the same tile order; ``logp`` and ``lse`` have the same bits
    with or without it.
    """
    require_cuda(hidden, weight, targets)
    tokens, k = hidden.shape
    out = torch.empty(tokens, device=hidden.device, dtype=torch.float32)
    lse = torch.empty_like(out)
    entropy = torch.empty_like(out) if with_entropy else None
    if tokens == 0:
        return out, lse, entropy
    stats = torch.empty(
        (4 if with_entropy else 3, tokens, NUM_TILES), device=hidden.device, dtype=torch.float32
    )
    pc = stats[3] if with_entropy else stats[2]
    _lm_head_stats_kernel[(triton.cdiv(tokens, BLOCK_M), NUM_TILES)](
        hidden,
        weight,
        targets,
        stats[0],
        stats[1],
        stats[2],
        pc,
        tokens,
        k,
        real_vocab,
        tile_width(weight.shape[0]),
        hidden.stride(0),
        weight.stride(0),
        cap,
        _inv(cap),
        ignore_index=ignore_index,
        NT=NUM_TILES,
        BM=BLOCK_M,
        BN=BLOCK_N,
        BK=BLOCK_K,
        WITH_ENTROPY=with_entropy,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )
    _lm_head_merge_kernel[(triton.cdiv(tokens, 128),)](
        stats[0],
        stats[1],
        stats[2],
        pc,
        targets,
        out,
        lse,
        entropy if entropy is not None else lse,
        tokens,
        ignore_index=ignore_index,
        NT=NUM_TILES,
        BR=128,
        WITH_ENTROPY=with_entropy,
        num_warps=4,
    )
    return out, lse, entropy


def lm_head_backward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    real_vocab: int,
    cap: float,
    ignore_index: int,
    *,
    need_hidden: bool = True,
    need_weight: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``(d_hidden [T, H] in hidden.dtype, d_weight [V, H] in weight.dtype)``; padded rows get 0."""
    tokens, k = hidden.shape
    vocab = weight.shape[0]
    width = tile_width(vocab) * CHUNK_TILES
    stride_g = triton.cdiv(width, 16) * 16
    g = torch.empty((tokens, stride_g), device=hidden.device, dtype=torch.bfloat16)
    d_hidden = torch.zeros((tokens, k), device=hidden.device, dtype=torch.float32)
    d_weight = (
        torch.empty((vocab, k), device=hidden.device, dtype=weight.dtype) if need_weight else None
    )
    inv_cap = _inv(cap)
    for begin in range(0, vocab, width):
        cw = min(width, vocab - begin)
        if tokens:
            _lm_head_dlogits_kernel[(triton.cdiv(tokens, BLOCK_M), triton.cdiv(cw, BLOCK_N))](
                hidden,
                weight,
                targets,
                lse,
                grad_out,
                g,
                tokens,
                k,
                real_vocab,
                begin,
                cw,
                hidden.stride(0),
                weight.stride(0),
                stride_g,
                cap,
                inv_cap,
                ignore_index=ignore_index,
                BM=BLOCK_M,
                BN=BLOCK_N,
                BK=BLOCK_K,
                num_warps=NUM_WARPS,
                num_stages=NUM_STAGES,
            )
        g_chunk = g[:, :cw]
        w_chunk = weight[begin : begin + cw]
        if need_hidden and tokens:
            # dH += G @ W_chunk: moe dense TMA GEMM, row independent; chunks added in order.
            d_hidden += _moe.grouped_gemm(
                g_chunk,
                w_chunk.unsqueeze(0),
                None,
                tokens,
                weight_layout="kn",
                out_dtype=torch.float32,
            )
        if need_weight:
            assert d_weight is not None
            d_chunk = d_weight[begin : begin + cw]
            if tokens:
                # dW_chunk = G^T @ H: moe dense TMA weight gradient (fixed row chunks in order).
                d_chunk.copy_(_moe.grouped_wgrad(g_chunk, hidden, None, out_dtype=weight.dtype)[0])
            else:
                d_chunk.zero_()
    return (d_hidden.to(hidden.dtype) if need_hidden else None), d_weight


def materialized_logits(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``hidden @ weight.T`` in FP32 with the same MMA tile (tests and diagnostics)."""
    out = torch.empty((hidden.shape[0], weight.shape[0]), device=hidden.device, dtype=torch.float32)
    _mm(hidden, weight.t(), out, accumulate=False)
    return out


__all__ = [
    "BLOCK_K",
    "BLOCK_M",
    "BLOCK_N",
    "CHUNK_TILES",
    "KERNEL_ID",
    "NUM_TILES",
    "lm_head_backward",
    "lm_head_forward",
    "materialized_logits",
    "tile_width",
]
