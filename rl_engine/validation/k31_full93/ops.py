# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict operator set for the full 93-layer chain on Blackwell (RFC #924 item 29).

:class:`~rl_engine.validation.k31_chain.chain.StrictOps` (items 27/28) binds three operators that
only exist on SM90: the cuBLASLt no-split-K dense GEMM, the DeepGEMM FP8 indexer logits and the
``fused_linear_logp_sm90`` LM head. :class:`PortableStrictOps` replaces exactly those three and
keeps every other operator (KDA recurrence and short conv, AttnRes mix and history, SiTU-GLU,
router, DSA top-2048, hybrid cache, sparse attention, RMSNorm) unchanged:

* ``linear``: ``rl_engine._C.det_gemm_fwd_rhs_transposed``, the midpoint K-tree GEMM of item 31
  (32-wide FP32 leaves, BF16 tree nodes). ``K > 32768`` (dense ``down_proj``, K = 33792) is split
  into the canonical power-of-two K chunks of item 31 and merged with the same fixed tree
  (``k31_tp_matrix.canonical_row_parallel_gemm``), so these bits are the TP1 bits of the item 31
  contract. Every output element depends only on its own row and the weight: M-invariant.
* ``dsa_logits``: the DeepGEMM ``fp8_mqa_logits`` formula on the same FP8 payload,
  ``sum_h w_h * relu((q8_h . k8) * k_scale)``, evaluated in FP32 with fixed reduction trees (exact
  FP8 products, :func:`~rl_engine.validation.k31_chain.ops.tree_sum` over the 128 dims and the 32
  heads). Each ``(query, key)`` logit is a pure function of that query row and that key row, so
  the packed train table and the paged rollout history give the same bits.
* ``lm_logp``: det-GEMM BF16 logits, then the WS2 ``CudaVocabParallelLogprobOp`` (64 global vocab
  tiles, FP32 LSE merge in tile order) at TP1, in row chunks (row-invariant).

These bits are a Blackwell qualification of their own; they are never compared with the SM90
contract of items 27/28.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from rl_engine.validation.k31_chain.boundaries import BoundaryMeta
from rl_engine.validation.k31_chain.chain import StrictOps
from rl_engine.validation.k31_chain.ops import tree_sum

#: det_gemm TMA kernel limits (item 31): 32-wide K leaves, tree depth 10.
K_TREE_LEAF = 32
DET_GEMM_TMA_MAX_K = K_TREE_LEAF * (1 << 10)
#: finest TP the item-31 canonical chunking supports
CANONICAL_TP = 8
LOGP_ROW_CHUNK = 1024
VOCAB_TILES = 64

GEMM_ID = "rlk_k31_det_gemm_midpoint_ktree"
GEMM_PROFILE = "bf16_leaf_det_tree(leaf=32,fp32_in_leaf,bf16_nodes,midpoint)+canonical_k_chunks"
INDEXER_ID = "rlk_k31_indexer_fp8_payload_tree_fp32"
INDEXER_PROFILE = "sum_h(w_h*relu(tree128(q8*k8)*k_scale)) tree32 fp32"
LOGP_ID = "rlk_cuda_strict_vocab_parallel_logp_ws2"
LOGP_PROFILE = "det_gemm_bf16_logits+global_64_tile_lse_fp32"


def canonical_k_chunks(k: int) -> int:
    """Fewest power-of-two K chunks that keep every chunk on the TMA route (item 31)."""
    chunks = 1
    while k // chunks > DET_GEMM_TMA_MAX_K:
        chunks *= 2
    if chunks > CANONICAL_TP or k % (chunks * K_TREE_LEAF):
        raise ValueError(f"K={k} has no canonical chunking within {CANONICAL_TP}")
    return chunks


def fixed_tree(parts: list) -> Tensor:
    """Rank-ordered balanced tree, FP32 add + output-dtype rounding at each node (item 31)."""
    level = list(parts)
    while len(level) > 1:
        level = [
            (level[i].float() + level[i + 1].float()).to(level[i].dtype)
            for i in range(0, len(level), 2)
        ]
    return level[0]


def det_tree_linear(x: Tensor, w: Tensor) -> Tensor:
    """``x [M, K] @ w[N, K]^T`` (BF16) through the det_gemm K-tree, canonical K chunks."""
    from rl_engine.backends.extension import _C

    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError("det_tree_linear takes BF16 activations and weights")
    x = x.contiguous()
    if x.shape[0] == 0:
        return x.new_empty((0, w.shape[0]))
    chunks = canonical_k_chunks(x.shape[1])
    if chunks == 1:
        return _C.det_gemm_fwd_rhs_transposed(x, w)
    width = x.shape[1] // chunks
    parts = [
        _C.det_gemm_fwd_rhs_transposed(
            x[:, i * width : (i + 1) * width].contiguous(),
            w[:, i * width : (i + 1) * width].contiguous(),
        )
        for i in range(chunks)
    ]
    return fixed_tree(parts)


def indexer_logits_tree(
    q8: Tensor,
    w_eff: Tensor,
    k8: Tensor,
    k_scale: Tensor,
    ks: Tensor,
    ke: Tensor,
    row_chunk: int = 8,
) -> Tensor:
    """``logits[t, s] = sum_h w_eff[t, h] * relu((q8[t, h] . k8[s]) * k_scale[s])`` (FP32).

    ``q8 [T, H, D]`` / ``k8 [S, D]`` FP8 e4m3, ``w_eff [T, H]`` and ``k_scale [S]`` FP32,
    ``ks/ke [T]`` the valid key range of each row; entries outside it are ``-inf``. Products of
    two e4m3 values are exact in FP32; the D and H reductions are fixed pairwise trees. Only the
    columns inside a row chunk's ``[min ks, max ke)`` are evaluated (the others are ``-inf``).
    """
    t, h, d = q8.shape
    s = k8.shape[0]
    out = torch.full((t, s), float("-inf"), dtype=torch.float32, device=q8.device)
    if t == 0 or s == 0:
        return out
    kf = k8.float()
    ksc = k_scale.float()
    ks_h, ke_h = ks.tolist(), ke.tolist()
    cols = torch.arange(s, device=q8.device)
    for i in range(0, t, row_chunk):
        j = min(t, i + row_chunk)
        lo, hi = int(min(ks_h[i:j])), int(max(ke_h[i:j]))
        if hi <= lo:
            continue
        q = q8[i:j].float()  # [c, H, D]
        prod = q[:, :, None, :] * kf[None, None, lo:hi, :]  # [c, H, S', D]
        dots = tree_sum(prod, -1) * ksc[None, None, lo:hi]  # [c, H, S']
        sc = torch.relu(dots) * w_eff[i:j, :, None].float()
        blk = tree_sum(sc, 1)  # [c, S']
        valid = (cols[None, lo:hi] >= ks[i:j, None]) & (cols[None, lo:hi] < ke[i:j, None])
        out[i:j, lo:hi] = blk.masked_fill(~valid, float("-inf"))
    return out


def selected_logp_tp1(hidden: Tensor, weight: Tensor, targets: Tensor) -> Tuple[Tensor, Tensor]:
    """Selected-token logp and LSE (FP32) through det-GEMM logits and the WS2 vocab op at TP1."""
    from rl_engine.backends.cuda.logprob.vocab_parallel_logp import CudaVocabParallelLogprobOp
    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )

    vocab = weight.shape[0]
    t = hidden.shape[0]
    logp = torch.empty(t, dtype=torch.float32, device=hidden.device)
    lse = torch.empty(t, dtype=torch.float32, device=hidden.device)
    op = CudaVocabParallelLogprobOp()
    for i in range(0, t, LOGP_ROW_CHUNK):
        j = min(t, i + LOGP_ROW_CHUNK)
        logits = det_tree_linear(hidden[i:j], weight)
        n = j - i
        contract = LogprobContract(
            role=LogprobRole.TRAIN,
            dtype=LogprobDType.BF16,
            mask=MaskSpec(num_tokens=n, active_mask=(True,) * n),
            sharding=ShardingSpec(
                tp_rank=0,
                tp_world_size=1,
                vocab_shard_bounds=((0, vocab),),
                real_vocab_size=vocab,
                padded_vocab_size=vocab,
            ),
            reduction=ReductionSpec(),
        )
        with torch.no_grad():
            lp, ls = op.apply(
                logits, targets[i:j], contract=contract, tp_group=None, num_vocab_tiles=VOCAB_TILES
            )
        logp[i:j], lse[i:j] = lp.float(), ls.float()
    return logp, lse


class PortableStrictOps(StrictOps):
    """Items 27/28 strict contract with the three SM90-only operators replaced (see module)."""

    name = "strict_portable"

    def meta(self, op: str) -> BoundaryMeta:
        if op == "linear":
            return BoundaryMeta(GEMM_ID, GEMM_PROFILE)
        if op == "indexer":
            return BoundaryMeta(INDEXER_ID, INDEXER_PROFILE)
        if op == "lmhead":
            return BoundaryMeta(LOGP_ID, LOGP_PROFILE)
        return super().meta(op)

    def linear(self, x: Tensor, w: Tensor) -> Tensor:
        return det_tree_linear(x, w)

    def dsa_logits(self, q8, w_eff, k8, ksc, ks, ke) -> Tensor:
        return indexer_logits_tree(q8, w_eff, k8, ksc, ks, ke)

    def lm_logp(self, hidden: Tensor, weight: Tensor, targets: Tensor) -> Tuple[Tensor, Tensor]:
        return selected_logp_tp1(hidden, weight, targets)


# --- negative controls (one operator changed on the ROLLOUT side; first drift must localize) ---


class C1CublasGemm(PortableStrictOps):
    """C1: default cuBLAS ``F.linear`` for every dense projection (batch-shape dependent)."""

    name = "C1_cublas_gemm"
    rollout_only = True

    def meta(self, op):
        if op == "linear":
            return BoundaryMeta("native_cublas_linear", "cublas_default")
        return super().meta(op)

    def linear(self, x, w):
        import torch.nn.functional as F

        return F.linear(x.contiguous(), w)


class C2ArrivalCombine(PortableStrictOps):
    """C2: MoE combine in expert-id (arrival) order instead of router-rank order (item 27 A4)."""

    name = "C2_arrival_combine"

    def combine(self, out, w, ids):
        order = torch.argsort(ids, dim=1)
        o = out.gather(1, order.unsqueeze(-1).expand(-1, -1, out.shape[-1]))
        ww = w.gather(1, order)
        acc = o[:, 0].float() * ww[:, 0:1]
        for s in range(1, o.shape[1]):
            acc = acc + o[:, s].float() * ww[:, s : s + 1]
        return acc.to(out.dtype)


CONTROLS = {"C1": C1CublasGemm, "C2": C2ArrivalCombine}

__all__ = [
    "CONTROLS",
    "C1CublasGemm",
    "C2ArrivalCombine",
    "PortableStrictOps",
    "canonical_k_chunks",
    "det_tree_linear",
    "indexer_logits_tree",
    "selected_logp_tp1",
]
