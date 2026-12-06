# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Qwen4 QSA block scoring and complete-group compression."""

from __future__ import annotations

import importlib

import torch
from torch import Tensor
from torch.version import hip as torch_hip

from rl_engine.kernels.ops.pytorch.indexer.qsa_indexer import (
    QsaCompressState,
    QSAIndexerProfile,
    _packed_width,
    _paged_width,
    _prepare_compression,
    qsa_indexer_score_provenance,
)
from rl_engine.kernels.ops.pytorch.indexer.qsa_indexer import (
    validate_qsa_packed_metadata as validate_qsa_packed_metadata,
)
from rl_engine.kernels.ops.pytorch.indexer.qsa_indexer import (
    validate_qsa_paged_metadata as validate_qsa_paged_metadata,
)


def _extension():
    if torch_hip is not None or not torch.cuda.is_available():
        raise RuntimeError("QSA CUDA scoring requires NVIDIA CUDA")
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError("Build the QSA CUDA extension first") from exc
    for symbol in ("qsa_score_packed", "qsa_score_paged", "qsa_compress_mean4"):
        if not hasattr(ext, symbol):
            raise RuntimeError(f"rl_engine._C lacks {symbol}; rebuild the CUDA extension")
    return ext


def _require_cuda(x: Tensor) -> None:
    if not x.is_cuda:
        raise ValueError("expected QSA operands on CUDA")


def _compress_cuda(
    raw: Tensor, cu: Tensor, positions: Tensor | None, state: QsaCompressState | None
):
    _require_cuda(raw)
    positions, offsets, tails = _prepare_compression(raw, cu, positions, state)
    n = len(tails)
    if state is None:
        state = QsaCompressState(
            raw.new_empty((n, 3, 1, 128)),
            cu.new_zeros((n,)),
            positions.new_empty((n, *positions.shape[1:])),
        )
    block_offsets, next_lengths = [0], []
    for seq, tail in enumerate(tails):
        count, remainder = divmod(offsets[seq + 1] - offsets[seq] + tail, 4)
        block_offsets.append(block_offsets[-1] + count)
        next_lengths.append(remainder)
    bcu = cu.new_tensor(block_offsets)
    pooled, first, next_keys, next_pos = _extension().qsa_compress_mean4(
        raw.contiguous(),
        cu.contiguous(),
        positions.contiguous(),
        state.tail_keys.contiguous(),
        state.tail_len.contiguous(),
        state.tail_first_pos.contiguous(),
        bcu,
        block_offsets[-1],
    )
    return pooled, bcu, first, QsaCompressState(next_keys, cu.new_tensor(next_lengths), next_pos)


def qsa_compress_keys_mean4_cuda(
    raw_keys: Tensor, token_cu_seqlens: Tensor, positions: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    return _compress_cuda(raw_keys, token_cu_seqlens, positions, None)[:3]


def qsa_compress_keys_mean4_step_cuda(
    raw_keys: Tensor, token_cu_seqlens: Tensor, positions: Tensor, state: QsaCompressState
) -> tuple[Tensor, Tensor, Tensor, QsaCompressState]:
    if state is None:
        raise ValueError("chunked compression requires a QsaCompressState")
    return _compress_cuda(raw_keys, token_cu_seqlens, positions, state)


def qsa_indexer_score_packed_cuda(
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
    _require_cuda(q)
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
    return _extension().qsa_score_packed(
        q.contiguous(),
        k_compressed.contiguous(),
        query_cu_seqlens.contiguous(),
        key_block_cu_seqlens.contiguous(),
        visible_blocks.contiguous(),
        width,
    )


def qsa_indexer_score_paged_cuda(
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
    _require_cuda(q)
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
    return _extension().qsa_score_paged(
        q.contiguous(),
        k_cache.contiguous(),
        page_table.contiguous(),
        seq_num_blocks.contiguous(),
        token_to_seq.contiguous(),
        visible_blocks.contiguous(),
        width,
    )


class QsaIndexerScoreCudaOp:
    """Strict native backend. Both layouts and compression must be available."""

    def __init__(self) -> None:
        _extension()

    __call__ = staticmethod(qsa_indexer_score_packed_cuda)
    packed = staticmethod(qsa_indexer_score_packed_cuda)
    paged = staticmethod(qsa_indexer_score_paged_cuda)

    def provenance(self, profile: QSAIndexerProfile = "bf16") -> dict[str, object]:
        return qsa_indexer_score_provenance("cuda", profile)
