# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4 QSA complete-block compression and strict forward scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

QSA_INDEXER_NUM_HEADS = 4
QSA_INDEXER_NUM_KV_HEADS = 1
QSA_INDEXER_HEAD_DIM = 128
QSA_INDEXER_COMPRESS_RATIO = 4
QSA_INDEXER_BLOCK_TOPK = 512
QSA_INDEXER_TOKEN_BUDGET = 2048
QSA_INDEXER_VLLM_PR_COMMIT = "90d317c06a31765c1ab8326ac1afe60533be01a4"
QSAIndexerProfile = Literal["bf16", "fp8"]
_DTYPES = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}


def qsa_indexer_score_provenance(
    backend: Literal["pytorch", "cuda"], profile: QSAIndexerProfile
) -> dict[str, object]:
    """Describe an available strict backend. A profiler trace establishes actual launches."""
    if backend not in ("cuda", "pytorch") or profile not in _DTYPES:
        raise ValueError("unknown QSA backend or profile")
    if backend == "cuda":
        # Keep the golden importable on machines without the NVIDIA extension.
        from rl_engine.kernels.ops.cuda.indexer.qsa_indexer import _extension

        _extension()
    return dict(
        requested_backend=backend,
        actual_backend=backend,
        evidence_kind="backend_capability",
        kernel_id=f"qwen4_qsa_indexer_score_{backend}_{profile}",
        profile=profile,
        accumulator_dtype="float32",
        reduction_tree="pairwise_binary_tree_128",
        fallback=False,
    )


def assert_fp32_bits_equal(actual: Tensor, expected: Tensor) -> None:
    assert actual.shape == expected.shape and actual.device == expected.device
    assert actual.dtype == expected.dtype == torch.float32
    nan = expected.isnan()
    assert torch.equal(actual.isnan(), nan), "different NaN masks"
    lhs = actual.resolve_neg().view(torch.int32)
    rhs = expected.resolve_neg().view(torch.int32)
    assert (lhs[nan] == 0x7FC00000).all(), "noncanonical NaN in actual"
    assert (rhs[nan] == 0x7FC00000).all(), "noncanonical NaN in expected"
    assert torch.equal(lhs, rhs)


def qsa_visible_blocks(positions: Tensor, compress_ratio: int = 4) -> Tensor:
    """Count complete groups through each logical token index (-1 denotes padding)."""
    if (
        compress_ratio != 4
        or positions.ndim != 1
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected 1D integer logical positions and compress_ratio=4")
    # Avoid overflow at the largest representable position.
    counts = (positions // 4 + (positions % 4 == 3)).clamp_min(0)
    if positions.dtype == torch.int64 and (counts > torch.iinfo(torch.int32).max).any():
        raise ValueError("visible block count exceeds int32 capacity")
    return counts.int()


@dataclass
class QsaCompressState:
    """Per-request unfinished group and the rotary coordinates of its first token."""

    tail_keys: Tensor
    tail_len: Tensor
    tail_first_pos: Tensor


def _tensor(t: Tensor, name: str, shape: tuple[int, ...], dtype: torch.dtype, device) -> None:
    if t.shape != shape or t.dtype != dtype or t.device != device:
        raise ValueError(f"{name} must be {dtype} {shape} on {device}")


def _offsets(cu: Tensor, n: int, name: str) -> None:
    if cu[0].item() != 0 or cu[-1].item() != n or (cu[1:] < cu[:-1]).any():
        raise ValueError(f"{name} must be nondecreasing from zero to {n}")


def _mean4(groups: Tensor) -> Tensor:
    a, b, c, d = groups.float().unbind(1)
    return ((((a + b) + c) + d) * 0.25).bfloat16()


def _prepare_compression(
    raw: Tensor,
    cu: Tensor,
    positions: Tensor | None,
    state: QsaCompressState | None,
) -> tuple[Tensor, Tensor, list[int], list[int]]:
    if raw.ndim != 3 or raw.shape[1:] != (1, 128) or raw.dtype != torch.bfloat16:
        raise ValueError("raw_keys must be BF16 [tokens, 1, 128]")
    if cu.ndim != 1 or cu.numel() < 1:
        raise ValueError("token_cu_seqlens must contain at least the starting offset")
    n = cu.numel() - 1
    dev = raw.device
    _tensor(cu, "token_cu_seqlens", (n + 1,), torch.int32, dev)
    # new_tensor() cannot inherit a lazy Negative dispatch key for output offsets.
    cu = cu.resolve_neg()
    _offsets(cu, len(raw), "token_cu_seqlens")
    offsets = cu.tolist()
    if positions is None:
        if state is not None:
            raise ValueError("chunked compression requires explicit positions")
        seq = torch.repeat_interleave(cu[:-1], cu.diff().long(), output_size=len(raw))
        positions = torch.arange(len(raw), device=dev) - seq
    if positions.shape not in ((len(raw),), (len(raw), 3)):
        raise ValueError("positions must have shape [tokens] or [tokens, 3]")
    _tensor(positions, "positions", tuple(positions.shape), torch.int64, dev)
    pos_shape = (n, *positions.shape[1:])
    lengths = [0] * n
    if state is not None:
        _tensor(state.tail_keys, "tail_keys", (n, 3, 1, 128), raw.dtype, dev)
        _tensor(state.tail_len, "tail_len", (n,), torch.int32, dev)
        _tensor(state.tail_first_pos, "tail_first_pos", pos_shape, positions.dtype, dev)
        lengths = state.tail_len.tolist()
        if any(v < 0 or v > 3 for v in lengths):
            raise ValueError("tail_len must be in [0, 3]")

    return cu, positions, offsets, lengths


def _compress(
    raw: Tensor, cu: Tensor, positions: Tensor | None, state: QsaCompressState | None
) -> tuple[Tensor, Tensor, Tensor, QsaCompressState]:
    cu, positions, offsets, lengths = _prepare_compression(raw, cu, positions, state)
    next_keys = raw.new_zeros((len(lengths), 3, 1, 128))
    next_pos = positions.new_zeros((len(lengths), *positions.shape[1:]))
    groups, first_positions = [], []
    block_offsets, next_lengths = [0], []
    for seq_id, pending in enumerate(lengths):
        begin, end = offsets[seq_id : seq_id + 2]
        keys = raw[begin:end]
        pos = positions[begin:end]
        if pending and state is not None:
            keys = torch.cat((state.tail_keys[seq_id, :pending], keys))
            # Only offset zero of the old tail can ever supply a first position.
            pos = torch.cat(
                (
                    state.tail_first_pos[seq_id : seq_id + 1].expand(pending, *positions.shape[1:]),
                    pos,
                )
            )
        count, tail = divmod(len(keys), 4)
        groups.append(keys[: count * 4].reshape(count, 4, 1, 128))
        first_positions.append(pos[: count * 4 : 4])
        if tail:
            next_keys[seq_id, :tail] = keys[count * 4 :]
            next_pos[seq_id] = pos[count * 4]
        block_offsets.append(block_offsets[-1] + count)
        next_lengths.append(tail)
    pooled = _mean4(torch.cat(groups)) if groups else raw[:0]
    first = torch.cat(first_positions) if first_positions else positions[:0]
    return (
        pooled,
        cu.new_tensor(block_offsets),
        first,
        QsaCompressState(next_keys, cu.new_tensor(next_lengths), next_pos),
    )


def qsa_compress_keys_mean4(
    raw_keys: Tensor, token_cu_seqlens: Tensor, positions: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    return _compress(raw_keys, token_cu_seqlens, positions, None)[:3]


def qsa_compress_keys_mean4_step(
    raw_keys: Tensor, token_cu_seqlens: Tensor, positions: Tensor, state: QsaCompressState
) -> tuple[Tensor, Tensor, Tensor, QsaCompressState]:
    if state is None:
        raise ValueError("chunked compression requires a QsaCompressState")
    return _compress(raw_keys, token_cu_seqlens, positions, state)


def _check_inputs(q, k, vis, profile, width, validate):
    if type(validate) is not bool:
        raise ValueError("validate must be a boolean")
    if q.ndim != 3 or q.shape[1:] != (4, 128):
        raise ValueError("q must have shape [tokens, 4, 128]")
    if profile not in _DTYPES or q.dtype != _DTYPES[profile] or k.dtype != q.dtype:
        raise ValueError("q and keys must both match the requested scoring profile")
    if k.device != q.device:
        raise ValueError("q and keys must be on the same device")
    _tensor(vis, "visible_blocks", (len(q),), torch.int32, q.device)
    if width is None and not validate:
        raise ValueError("validate=False requires a fixed logits_width")
    if width is not None and (type(width) is not int or width < 0):
        raise ValueError("logits_width must be a nonnegative integer")


def _above_limit(values: Tensor, limit: int) -> Tensor:
    # PyTorch converts a Python bound to the int32 tensor dtype before comparing.
    # All larger bounds admit every int32 value. Avoid widening whole page tables.
    return values > min(limit, torch.iinfo(torch.int32).max)


def _visible_width(counts, seq, vis, width) -> int:
    if ((vis < 0) | (vis > counts[seq])).any():
        raise ValueError("visible_blocks exceeds the request's logical bounds")
    if width is None:
        return int(counts.max().item()) if counts.numel() else 0
    if _above_limit(vis, width).any():
        raise ValueError("visible_blocks exceeds logits_width")
    return width


def _packed_seq(cu, tokens):
    return torch.searchsorted(
        cu[1:].contiguous(), torch.arange(tokens, device=cu.device, dtype=cu.dtype), right=True
    )


def _packed_width(q, k, qcu, kcu, vis, width, profile, validate) -> int:
    _check_inputs(q, k, vis, profile, width, validate)
    if k.ndim not in (2, 3) or k.shape[1:] not in ((128,), (1, 128)):
        raise ValueError("packed keys must have shape [blocks, (1,) 128]")
    if qcu.ndim != 1 or not qcu.numel():
        raise ValueError("query_cu_seqlens must contain at least the starting offset")
    _tensor(qcu, "query_cu_seqlens", (qcu.numel(),), torch.int32, q.device)
    _tensor(kcu, "key_block_cu_seqlens", tuple(qcu.shape), torch.int32, q.device)
    if qcu.numel() == 1 and (len(q) or len(k)):
        raise ValueError("nonempty packed inputs require at least one request")
    if not validate:
        return width
    _offsets(qcu, len(q), "query_cu_seqlens")
    _offsets(kcu, len(k), "key_block_cu_seqlens")
    return _visible_width(kcu.diff(), _packed_seq(qcu, len(q)), vis, width)


def validate_qsa_packed_metadata(
    q,
    k_compressed,
    query_cu_seqlens,
    key_block_cu_seqlens,
    visible_blocks,
    *,
    logits_width=None,
    profile="bf16",
) -> int:
    """Validate this snapshot and return the resolved output width."""
    return _packed_width(
        q,
        k_compressed,
        query_cu_seqlens,
        key_block_cu_seqlens,
        visible_blocks,
        logits_width,
        profile,
        True,
    )


def _paged_width(q, k, pages, counts, seq, vis, width, profile, validate) -> int:
    _check_inputs(q, k, vis, profile, width, validate)
    if k.ndim != 4 or k.shape[2:] != (1, 128) or k.shape[1] < 1:
        raise ValueError("k_cache must have shape [pages, positive page_size, 1, 128]")
    if k.stride(0) < 0 or k.stride(1) < 0 or k.stride(-1) < 0:
        raise ValueError("k_cache requires nonnegative page, block, and element strides")
    if pages.ndim != 2:
        raise ValueError("page_table must have shape [num_seqs, max_pages]")
    _tensor(pages, "page_table", tuple(pages.shape), torch.int32, q.device)
    _tensor(counts, "seq_num_blocks", (len(pages),), torch.int32, q.device)
    _tensor(seq, "token_to_seq", (len(q),), torch.int32, q.device)
    if not len(pages) and len(q):
        raise ValueError("nonempty paged queries require at least one request")
    if not validate:
        return width
    if ((seq < 0) | _above_limit(seq, len(pages) - 1)).any():
        raise ValueError("token_to_seq out of range")
    if ((counts < 0) | _above_limit(counts, pages.shape[1] * k.shape[1])).any():
        raise ValueError("seq_num_blocks exceeds page table capacity")
    # Empty requests end at slot -1. Multiplying each slot by a large page size
    # could overflow even int64 for a zero-stride cache view.
    last_slot = (counts.long() - 1) // k.shape[1]
    live = torch.arange(pages.shape[1], device=q.device) <= last_slot[:, None]
    if (live & ((pages < 0) | _above_limit(pages, len(k) - 1))).any():
        raise ValueError("invalid live physical page ID")
    return _visible_width(counts, seq.long(), vis, width)


def validate_qsa_paged_metadata(
    q,
    k_cache,
    page_table,
    seq_num_blocks,
    token_to_seq,
    visible_blocks,
    *,
    logits_width=None,
    profile="bf16",
) -> int:
    """Validate live page IDs and logical prefix sizes before installing a snapshot."""
    return _paged_width(
        q,
        k_cache,
        page_table,
        seq_num_blocks,
        token_to_seq,
        visible_blocks,
        logits_width,
        profile,
        True,
    )


def _to_fp32(x: Tensor) -> Tensor:
    if x.dtype == torch.float8_e4m3fn and x.is_neg():
        # Decode the stored FP8 values before applying the lazy sign.
        return -torch._neg_view(x).float()
    return x.float()


def pairwise_binary_tree_128(q: Tensor, k: Tensor) -> Tensor:
    """Dot products along the last dimension, pairing adjacent children at every level."""
    if q.shape[-1] != 128 or k.shape[-1] != 128:
        raise ValueError("the QSA reduction tree requires 128 leaves")
    p = _to_fp32(q) * _to_fp32(k)
    for _ in range(7):
        p = p[..., 0::2] + p[..., 1::2]
    return p.squeeze(-1)


def _sum_heads(dots: Tensor) -> Tensor:
    r = torch.where(dots <= 0, 0.0, dots)
    score = ((r[..., 0] + r[..., 1]) + r[..., 2]) + r[..., 3]
    return torch.where(score.isnan(), float("nan"), score)


def _score(q, num_keys, vis, width, select_keys):
    out = torch.full((len(q), width), -torch.inf, device=q.device, dtype=torch.float32)
    if not out.numel() or not num_keys:
        return out
    qf = _to_fp32(q)
    # Bound the temporary [rows, columns, heads, dim] product for long prefill.
    for c in range(0, width, 8192):
        cols = torch.arange(c, min(c + 8192, width), device=q.device)
        rows_per_tile = max(1, 65536 // len(cols))
        for i in range(0, len(q), rows_per_tile):
            rows = slice(i, min(i + rows_per_tile, len(q)))
            selected = select_keys(rows, cols)
            result = _sum_heads(pairwise_binary_tree_128(qf[rows, None], selected.unsqueeze(-2)))
            out[rows, c : c + len(cols)] = result.masked_fill(cols >= vis[rows, None], -torch.inf)
    return out


@torch.no_grad()
def qsa_indexer_score_packed(
    q: Tensor,
    k_compressed: Tensor,
    query_cu_seqlens: Tensor,
    key_block_cu_seqlens: Tensor,
    visible_blocks: Tensor,
    *,
    logits_width: int | None = None,
    profile: QSAIndexerProfile = "bf16",
    validate: bool = True,
) -> Tensor:
    width = _packed_width(
        q,
        k_compressed,
        query_cu_seqlens,
        key_block_cu_seqlens,
        visible_blocks,
        logits_width,
        profile,
        validate,
    )
    seq = _packed_seq(query_cu_seqlens, len(q))
    starts = key_block_cu_seqlens[seq]
    keys = k_compressed.view(-1, 128)
    if width and len(q):
        keys = _to_fp32(keys)

    def select_keys(rows, cols):
        return keys[(starts[rows, None] + cols).clamp(0, len(keys) - 1)]

    return _score(q, len(keys), visible_blocks, width, select_keys)


@torch.no_grad()
def qsa_indexer_score_paged(
    q: Tensor,
    k_cache: Tensor,
    page_table: Tensor,
    seq_num_blocks: Tensor,
    token_to_seq: Tensor,
    visible_blocks: Tensor,
    *,
    logits_width: int | None = None,
    profile: QSAIndexerProfile = "bf16",
    validate: bool = True,
) -> Tensor:
    width = _paged_width(
        q,
        k_cache,
        page_table,
        seq_num_blocks,
        token_to_seq,
        visible_blocks,
        logits_width,
        profile,
        validate,
    )
    page_size = k_cache.shape[1]
    if page_table.shape[1] == 0:
        # q.new_full would resolve the lazy sign using unsupported FP8 negation.
        return torch.full((len(q), width), -torch.inf, dtype=torch.float32, device=q.device)

    # Byte indexing also works on backends without advanced indexing for E4M3FN.
    keys = k_cache[:, :, 0, :]
    # Advanced indexing can resolve the negative bit on the entire cache.
    # Read the stored values first and negate only the gathered tile.
    negate = keys.is_neg()
    if negate:
        keys = torch._neg_view(keys)
    if keys.dtype == torch.float8_e4m3fn:
        keys = keys.view(torch.uint8)

    def select_keys(rows, cols):
        slots = (cols // page_size).clamp_max(page_table.shape[1] - 1)
        physical = page_table[token_to_seq[rows, None].long(), slots].long()
        selected = keys[physical.clamp(0, len(keys) - 1), cols % page_size].view(q.dtype)
        return -selected.float() if negate else selected

    return _score(q, len(keys), visible_blocks, width, select_keys)


class QsaIndexerScoreOp:
    """PyTorch pairwise-tree golden. The default call uses packed inputs."""

    __call__ = staticmethod(qsa_indexer_score_packed)
    packed = staticmethod(qsa_indexer_score_packed)
    paged = staticmethod(qsa_indexer_score_paged)

    def provenance(self, profile: QSAIndexerProfile = "bf16") -> dict[str, object]:
        return qsa_indexer_score_provenance("pytorch", profile)
