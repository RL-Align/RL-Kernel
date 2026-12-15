# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 deterministic vision soft-token merge (RFC #924 item 59).

Contract: ``docs/contracts/vision_merge_mask.md`` and
``rl_engine.contracts.operators.k31_vision_merge``.
Two layouts share one deterministic row-gather kernel
(``csrc/cuda/multimodal/k31_vision_merge.cu``):

* HF padded layout: ``hf_merge_layout`` re-derives the index math of the public
  ``_merge_input_ids_with_image_features`` (indices only), ``merge_vision_embeddings`` runs the
  kernel; outputs equal ``rl_engine.reference.multimodal.k31_hf_merge`` bit for bit.
* Packed varlen layout (trainer): ``expand_placeholders`` / ``pack_batch`` expand each
  placeholder to its soft-token run, ``merge_packed`` injects the features.

The stand-in for the (separate item 58) MoonViT encoder is the caller's feature tensor: this
module only consumes ``[sum_i N_i, H]`` features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from rl_engine.contracts.operators.k31_vision_merge import (
    K31VisionMergeContract,
    K31VisionMergeError,
)

_SYMBOLS = ("k31_vision_merge_forward", "k31_vision_merge_backward")
_DEFAULT = K31VisionMergeContract()


# ------------------------------------------------------------------------------ expansion (packed)
@dataclass
class ExpandedSequence:
    """One request after placeholder expansion (CPU tensors)."""

    input_ids: Tensor  # int64 [T']
    image_ids: Tensor  # int32 [T'], image ordinal within the request, -1 for text
    feature_idx: Tensor  # int32 [T'], feature row (request-local, in order), -1 for text
    num_features: int


def soft_token_counts(
    image_grids: Tensor | Sequence[Sequence[int]], contract: K31VisionMergeContract = _DEFAULT
) -> list[int]:
    """Soft tokens per image from ``grid_thws`` rows ``(t, h, w)``."""
    rows = (
        image_grids.tolist() if isinstance(image_grids, Tensor) else [list(g) for g in image_grids]
    )
    return [contract.soft_token_count(tuple(r)) for r in rows]


def expand_placeholders(
    input_ids: Tensor,
    image_grids: Tensor | Sequence[Sequence[int]],
    contract: K31VisionMergeContract = _DEFAULT,
    *,
    feature_offset: int = 0,
    already_expanded: bool = False,
) -> ExpandedSequence:
    """Expand each ``<|media_pad|>`` to its soft-token run.

    ``already_expanded=False`` (the processor output): exactly one placeholder per image, in
    image order. ``already_expanded=True``: ``input_ids`` carry the runs already; the run lengths
    must equal the per-image counts in order and every run must be contiguous. A mismatch of
    the number of placeholders / runs and images fails closed.
    """
    if input_ids.dim() != 1:
        raise K31VisionMergeError("input_ids must be a 1-D request")
    ids = input_ids.detach().cpu().to(torch.int64)
    counts = soft_token_counts(image_grids, contract)
    pos = (ids == contract.placeholder_token_id).nonzero().flatten()
    n_img = len(counts)
    if not already_expanded:
        if pos.numel() != n_img:
            raise K31VisionMergeError(
                f"{pos.numel()} placeholder tokens but {n_img} images (one placeholder per image)"
            )
        reps = torch.ones_like(ids)
        if n_img:
            reps[pos] = torch.tensor(counts, dtype=torch.int64)
        out_ids = ids.repeat_interleave(reps)
    else:
        if pos.numel() != sum(counts):
            raise K31VisionMergeError(
                f"{pos.numel()} placeholder slots but the grids need {sum(counts)} soft tokens"
            )
        out_ids = ids
    total = sum(counts)
    image_ids = torch.full((out_ids.numel(),), -1, dtype=torch.int32)
    feature_idx = torch.full((out_ids.numel(),), -1, dtype=torch.int32)
    if total:
        if already_expanded:
            tgt = pos
        else:
            extra = torch.tensor(counts, dtype=torch.int64) - 1
            starts = pos + (torch.cumsum(extra, 0) - extra)
            cum = torch.cumsum(torch.tensor(counts, dtype=torch.int64), 0) - torch.tensor(counts)
            within = torch.arange(total) - torch.repeat_interleave(cum, torch.tensor(counts))
            tgt = torch.repeat_interleave(starts, torch.tensor(counts)) + within
        img_of = torch.repeat_interleave(
            torch.arange(n_img, dtype=torch.int32), torch.tensor(counts)
        )
        if already_expanded:
            # soft tokens of one image must be contiguous slots
            first = torch.cumsum(torch.tensor(counts), 0) - torch.tensor(counts)
            for i, c in enumerate(counts):
                run = tgt[first[i] : first[i] + c]
                if c and not torch.equal(run - run[0], torch.arange(c)):
                    raise K31VisionMergeError(f"soft tokens of image {i} are not contiguous")
        image_ids[tgt] = img_of
        feature_idx[tgt] = (feature_offset + torch.arange(total)).to(torch.int32)
    return ExpandedSequence(out_ids, image_ids, feature_idx, total)


@dataclass
class PackedVisionBatch:
    """Packed varlen trainer batch with global feature indices (CPU tensors)."""

    input_ids: Tensor  # int64 [T]
    cu_seqlens: Tensor  # int32 [B+1]
    image_ids: Tensor  # int32 [T], global image ordinal, -1 text
    feature_idx: Tensor  # int32 [T], global feature row, -1 text
    position_ids: Tensor  # int32 [T]
    src_map: Tensor  # int32 [T], identity on text rows, T + feature row on soft tokens
    num_features: int
    num_images: int

    @property
    def total_tokens(self) -> int:
        """Packed token count ``T``."""
        return int(self.input_ids.numel())


def pack_batch(
    samples: Sequence[Tensor],
    grids: Sequence[Tensor | Sequence[Sequence[int]]],
    contract: K31VisionMergeContract = _DEFAULT,
    *,
    position_rule: str = "sequential",
) -> PackedVisionBatch:
    """Expand and pack requests; features are consumed in (request, image) order."""
    if len(samples) != len(grids):
        raise K31VisionMergeError("samples and grids must have the same length")
    seqs, off, img_off = [], 0, 0
    for ids, g in zip(samples, grids, strict=True):
        e = expand_placeholders(ids, g, contract, feature_offset=off)
        seqs.append(e)
        off += e.num_features
    lens = [int(s.input_ids.numel()) for s in seqs]
    cu = torch.zeros(len(seqs) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(torch.tensor(lens, dtype=torch.int64), 0).to(torch.int32)
    ids = torch.cat([s.input_ids for s in seqs]) if seqs else torch.zeros(0, dtype=torch.int64)
    img_ids = []
    for s in seqs:
        m = s.image_ids.clone()
        m[m >= 0] += img_off
        img_ids.append(m)
        img_off += int(s.image_ids.max().item()) + 1 if s.num_features else 0
    image_ids = torch.cat(img_ids) if img_ids else torch.zeros(0, dtype=torch.int32)
    fidx = torch.cat([s.feature_idx for s in seqs]) if seqs else torch.zeros(0, dtype=torch.int32)
    T = int(ids.numel())
    ar = torch.arange(T, dtype=torch.int32)
    src_map = torch.where(fidx >= 0, T + fidx, ar).to(torch.int32)
    pos = packed_position_ids(cu, image_ids, position_rule)
    return PackedVisionBatch(ids, cu, image_ids, fidx, pos, src_map, off, img_off)


def packed_position_ids(
    cu_seqlens: Tensor, image_ids: Tensor | None = None, rule: str = "sequential"
) -> Tensor:
    """Per-sample position ids ``0..len-1`` (the contract rule: soft tokens advance by one).

    ``rule="restart_per_image"`` is a NON-contract rule kept only as a negative control: the
    soft tokens of each image get ``0..N-1`` instead of their sequence position.
    """
    cu = cu_seqlens.to(torch.int64)
    T = int(cu[-1].item())
    seq = torch.repeat_interleave(torch.arange(len(cu) - 1), cu[1:] - cu[:-1])
    pos = torch.arange(T, dtype=torch.int64) - cu[:-1][seq]
    if rule == "restart_per_image":
        if image_ids is None:
            raise K31VisionMergeError("restart_per_image needs image_ids")
        t = torch.arange(T)
        is_img = image_ids >= 0
        first = torch.zeros(T, dtype=torch.int64)
        for i in image_ids[is_img].unique().tolist():
            idx = (image_ids == i).nonzero().flatten()
            first[idx] = idx[0]
        pos = torch.where(is_img, t - first, pos)
    elif rule != "sequential":
        raise K31VisionMergeError(f"unknown position rule {rule!r}")
    return pos.to(torch.int32)


def varlen_layout(lengths: Sequence[int]) -> tuple[Tensor, Tensor, int]:
    """``(cu_seqlens int32 [B+1], seq_ids int32 [T], max_seqlen)`` for packed varlen attention."""
    ln = torch.tensor(list(lengths), dtype=torch.int64)
    cu = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(ln, 0).to(torch.int32)
    seq = torch.repeat_interleave(torch.arange(len(lengths), dtype=torch.int32), ln)
    return cu, seq, int(ln.max().item()) if len(lengths) else 0


def dense_attention_mask(cu_seqlens: Tensor) -> Tensor:
    """Bool ``[T, T]`` golden: causal inside each request, nothing across requests.

    Soft tokens are ordinary causal tokens (contract); this is the mask a packed varlen causal
    kernel with ``cu_seqlens`` realizes. Small ``T`` only (tests / harness).
    """
    cu = cu_seqlens.to(torch.int64)
    T = int(cu[-1].item())
    seq = torch.repeat_interleave(torch.arange(len(cu) - 1), cu[1:] - cu[:-1])
    ar = torch.arange(T)
    return (seq[:, None] == seq[None, :]) & (ar[None, :] <= ar[:, None])


# ------------------------------------------------------------------------------ HF padded layout
@dataclass
class MergeLayout:
    """Index-only result of the HF merge (all on the input device)."""

    src_map: Tensor  # int32 [B * L] over [text rows (B*S) ; feature rows], -1 = zero row
    attention_mask: Tensor  # [B, L]
    position_ids: Tensor  # int64 [B, L]
    labels: Tensor | None  # [B, L]
    max_embed_dim: int
    left_padding: bool
    n_text: int
    n_features: int


def hf_merge_layout(
    input_ids: Tensor,
    attention_mask: Tensor,
    feature_lengths: Sequence[int],
    labels: Tensor | None = None,
    contract: K31VisionMergeContract = _DEFAULT,
) -> MergeLayout:
    """Index math of ``_merge_input_ids_with_image_features`` (modeling_kimi_k3.py l.958-1090).

    Same operations as the reference, applied to source-row indices instead of embeddings, so the
    gather of ``src_map`` reproduces the reference embedding bit for bit.
    """
    n_img = int((input_ids == contract.placeholder_token_id).sum().item())
    if n_img != len(feature_lengths):
        raise K31VisionMergeError(
            f"{n_img} placeholder tokens but {len(feature_lengths)} image feature groups"
        )
    dev = input_ids.device
    B, S = input_ids.shape
    left_padding = not bool(torch.sum(input_ids[:, -1] == contract.pad_token_id))
    occ = torch.ones_like(input_ids.flatten())
    if n_img:
        occ[input_ids.flatten() == contract.placeholder_token_id] = torch.tensor(
            list(feature_lengths), dtype=torch.long, device=dev
        )
    occ = occ.reshape(input_ids.shape)
    L = int(occ.sum(-1).max().item())
    if L < S:
        raise K31VisionMergeError(f"max embedding dim {L} < sequence length {S}")
    b_idx, s_idx = torch.where(input_ids != contract.placeholder_token_id)
    new_pos = torch.cumsum(occ, -1) - 1
    nb_pad = L - 1 - new_pos[:, -1]
    if left_padding:
        new_pos += nb_pad[:, None]
    text_to = new_pos[b_idx, s_idx]

    n_text = B * S
    n_feat = int(sum(feature_lengths))
    src = torch.full((B, L), -1, dtype=torch.int64, device=dev)
    fmask = torch.zeros(B, L, dtype=attention_mask.dtype, device=dev)
    src[b_idx, text_to] = b_idx * S + s_idx
    fmask[b_idx, text_to] = attention_mask[b_idx, s_idx]
    final_labels = None
    if labels is not None:
        final_labels = torch.full((B, L), contract.ignore_index, dtype=input_ids.dtype, device=dev)
        final_labels[b_idx, text_to] = labels[b_idx, s_idx]
    img = torch.full((B, L), True, dtype=torch.bool, device=dev)
    img[b_idx, text_to] = False
    img &= img.cumsum(-1) - 1 >= nb_pad[:, None]
    if int(img.sum().item()) != n_feat:
        raise K31VisionMergeError(
            f"{int(img.sum().item())} soft-token slots but {n_feat} image features"
        )
    src[img] = n_text + torch.arange(n_feat, dtype=torch.int64, device=dev)
    fmask |= img
    pos = (fmask.cumsum(-1) - 1).masked_fill_(fmask == 0, 1)
    b_pad, s_pad = torch.where(input_ids == contract.pad_token_id)
    src[b_pad, new_pos[b_pad, s_pad]] = -1
    return MergeLayout(
        src.flatten().to(torch.int32), fmask, pos, final_labels, L, left_padding, n_text, n_feat
    )


# ------------------------------------------------------------------------------ gather op
def _extension():
    from rl_engine.backends.extension import _C

    if _C is None or any(not hasattr(_C, s) for s in _SYMBOLS):
        raise RuntimeError("rl_engine._C lacks k31_vision_merge_*; rebuild the CUDA extension")
    return _C


def validate_src_map(
    src_map: Tensor, n_text: int, n_features: int, *, complete: bool = True
) -> None:
    """Fail closed unless the map is in range and injective (and covers every feature row).

    Injective on the non-negative entries means every source row feeds at most one output row:
    the backward then writes each grad row exactly once. ``complete`` also requires every
    feature row to be injected (a feature without a slot is a count mismatch). One host sync.
    """
    if src_map.dtype != torch.int32 or src_map.dim() != 1:
        raise K31VisionMergeError("src_map must be a 1-D int32 tensor")
    used = src_map[src_map >= 0]
    lo = src_map.min() if src_map.numel() else torch.zeros((), dtype=torch.int32)
    hi = used.max() if used.numel() else torch.full((), -1, dtype=torch.int32)
    s = torch.sort(used).values
    dup = (s[1:] == s[:-1]).any() if s.numel() > 1 else torch.zeros((), dtype=torch.bool)
    feats = int((used >= n_text).sum().item()) if complete else 0
    lo_i, hi_i, dup_i = int(lo.item()), int(hi.item()), bool(dup.item())
    if lo_i < -1 or hi_i >= n_text + n_features:
        raise K31VisionMergeError("src_map entry out of range")
    if dup_i:
        raise K31VisionMergeError("src_map is not injective (a source row is used twice)")
    if complete and feats != n_features:
        raise K31VisionMergeError(f"{feats} soft-token slots but {n_features} feature rows")


def inverse_maps(src_map: Tensor, n_text: int, n_features: int) -> tuple[Tensor, Tensor]:
    """Inverse of an injective map: the output row each text / feature source row fed (or -1)."""
    inv = torch.full((n_text + n_features,), -1, dtype=torch.int32, device=src_map.device)
    dst = (src_map >= 0).nonzero().flatten()
    inv[src_map[dst].long()] = dst.to(torch.int32)  # unique indices: exactly one writer per row
    return inv[:n_text].contiguous(), inv[n_text:].contiguous()


def merge_rows_golden(text_rows: Tensor, vision_feats: Tensor, src_map: Tensor) -> Tensor:
    """Torch golden of the forward gather (pure indexing, no arithmetic)."""
    src = torch.cat([text_rows, vision_feats], dim=0)
    out = src.index_select(0, src_map.clamp(min=0).long())
    return out.masked_fill((src_map < 0)[:, None], 0)


def merge_rows_backward_golden(
    grad_out: Tensor, src_map: Tensor, n_text: int, n_features: int
) -> tuple[Tensor, Tensor]:
    """Torch golden backward: each used source row receives its output row, others get zero."""
    g = torch.zeros(
        n_text + n_features, grad_out.shape[1], dtype=grad_out.dtype, device=grad_out.device
    )
    dst = (src_map >= 0).nonzero().flatten()
    g[src_map[dst].long()] = grad_out[dst]
    return g[:n_text], g[n_text:]


class _MergeRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, text_rows, vision_feats, src_map, backend):
        ctx.save_for_backward(src_map)
        ctx.n = (text_rows.shape[0], vision_feats.shape[0], backend)
        if backend == "cuda":
            return _extension().k31_vision_merge_forward(text_rows, vision_feats, src_map)
        return merge_rows_golden(text_rows, vision_feats, src_map)

    @staticmethod
    def backward(ctx, grad_out):
        (src_map,) = ctx.saved_tensors
        n_text, n_feat, backend = ctx.n
        grad_out = grad_out.contiguous()
        if backend == "cuda":
            inv_t, inv_f = inverse_maps(src_map, n_text, n_feat)
            gt, gf = _extension().k31_vision_merge_backward(grad_out, inv_t, inv_f)
        else:
            gt, gf = merge_rows_backward_golden(grad_out, src_map, n_text, n_feat)
        return gt, gf, None, None


def _backend(backend: str, x: Tensor) -> str:
    if backend == "auto":
        try:
            _extension()
            return "cuda" if x.is_cuda else "torch"
        except RuntimeError:
            return "torch"
    if backend not in ("cuda", "torch"):
        raise ValueError("backend must be 'auto', 'cuda' or 'torch'")
    return backend


def merge_rows(
    text_rows: Tensor,
    vision_feats: Tensor,
    src_map: Tensor,
    *,
    backend: str = "auto",
    validate: bool = True,
    complete: bool = True,
) -> Tensor:
    """``out[r]`` = text row / feature row / zero as given by ``src_map`` (see the .cu header).

    ``text_rows [N, H]`` and ``vision_feats [F, H]`` must share dtype (no implicit cast);
    ``src_map`` is int32 on the same device. ``validate`` checks range and injectivity (a host
    sync; the trainer validates its CPU-built map once instead); ``complete`` additionally requires
    every feature row to be injected, disable it only for a chunk / prefix-cache slice.
    """
    if text_rows.dtype != vision_feats.dtype or text_rows.shape[1] != vision_feats.shape[1]:
        raise K31VisionMergeError("text rows and vision features must share dtype and hidden size")
    if validate:
        validate_src_map(src_map, text_rows.shape[0], vision_feats.shape[0], complete=complete)
    return _MergeRows.apply(
        text_rows.contiguous(), vision_feats.contiguous(), src_map, _backend(backend, text_rows)
    )


def merge_packed(
    text_embeds: Tensor,
    batch: PackedVisionBatch,
    vision_feats: Tensor,
    *,
    backend: str = "auto",
    validate: bool = True,
) -> Tensor:
    """Packed trainer merge: ``text_embeds [T, H]`` (lookup of the expanded ids) -> ``[T, H]``."""
    if text_embeds.shape[0] != batch.total_tokens:
        raise K31VisionMergeError("text_embeds rows != packed token count")
    if vision_feats.shape[0] != batch.num_features:
        raise K31VisionMergeError(
            f"{vision_feats.shape[0]} feature rows but the grids need {batch.num_features}"
        )
    m = batch.src_map.to(text_embeds.device)
    return merge_rows(text_embeds, vision_feats, m, backend=backend, validate=validate)


def merge_vision_embeddings(
    inputs_embeds: Tensor,
    input_ids: Tensor,
    attention_mask: Tensor,
    image_features: Sequence[Tensor],
    labels: Tensor | None = None,
    contract: K31VisionMergeContract = _DEFAULT,
    *,
    backend: str = "auto",
    validate: bool = True,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
    """Drop-in for the public HF merge: ``(embeds [B, L, H], mask, labels, position_ids)``.

    ``inputs_embeds`` is cast to the feature dtype first (modeling_kimi_k3.py l.1157); the merged
    result equals ``hf_merge_input_ids_with_image_features`` bit for bit.
    """
    feats = (
        torch.cat([f.to(inputs_embeds.device) for f in image_features], dim=0)
        if image_features
        else inputs_embeds.new_empty((0, inputs_embeds.shape[-1]))
    )
    lengths = [int(f.shape[0]) for f in image_features]
    layout = hf_merge_layout(
        input_ids, attention_mask.to(input_ids.device), lengths, labels, contract
    )
    B, S, H = inputs_embeds.shape
    rows = inputs_embeds.to(feats.dtype).reshape(B * S, H)
    out = merge_rows(
        rows, feats, layout.src_map.to(rows.device), backend=backend, validate=validate
    )
    return (
        out.reshape(B, layout.max_embed_dim, H),
        layout.attention_mask.to(rows.device),
        layout.labels,
        layout.position_ids.to(rows.device),
    )
