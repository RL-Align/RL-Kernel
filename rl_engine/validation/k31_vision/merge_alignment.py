# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 train/rollout vision-merge alignment harness (RFC #924 item 59).

Rows follow ``rl_engine.contracts.diagnostics.k31_vision_merge``. The "rollout" side is the
public HF merge (``rl_engine.ops.multimodal.k31_vision_merge.merge_vision_embeddings``, batch of
one request, the HF padded layout); the "trainer" side is the packed varlen merge. The vision
features are a deterministic STAND-IN (a seeded FP32 linear projector 1024 -> hidden): the
MoonViT-V2 encoder is a separate item (58) and is not implemented here. The same feature bytes
are fed to both sides, as the contract requires.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from rl_engine.contracts.diagnostics.k31_vision_merge import K31_VISION_MERGE_ROWS
from rl_engine.contracts.operators.k31_vision_merge import (
    K31VisionMergeContract,
    K31VisionMergeError,
)
from rl_engine.ops.multimodal.k31_vision_merge import (
    dense_attention_mask,
    expand_placeholders,
    merge_packed,
    merge_rows,
    merge_vision_embeddings,
    pack_batch,
    packed_position_ids,
    soft_token_counts,
)
from rl_engine.reference.multimodal.k31_hf_merge import hf_merge_input_ids_with_image_features

CONTRACT = K31VisionMergeContract()
VOCAB = 2048


def bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality (shape, dtype and every byte)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


@dataclass(eq=False)
class Request:
    """One request: text ids with one placeholder per image and the image pixel sizes."""

    ids: torch.Tensor
    sizes: list[tuple[int, int]]
    keys: list[int]
    grids: list[tuple[int, int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.grids = [CONTRACT.grid_thw(w, h) for (w, h) in self.sizes]


def make_requests(seed: int = 0) -> list[Request]:
    """Mixed requests: no image, image first / last, consecutive images, odd sizes, 1 token."""
    g = torch.Generator().manual_seed(seed)
    P = CONTRACT.placeholder_token_id

    def text(n: int) -> list[int]:
        return torch.randint(0, VOCAB, (n,), generator=g).tolist()

    spec = [
        ([*text(5)], []),
        ([P, *text(4)], [(56, 56)]),
        ([*text(3), P, *text(2), P, *text(1)], [(100, 50), (28, 84)]),
        ([*text(2), P, P, *text(3)], [(29, 29), (56, 28)]),  # consecutive, pad-up rounding
        ([*text(4), P], [(224, 112)]),
        ([*text(1)], []),
        ([P, *text(2), P], [(1, 1), (84, 56)]),
    ]
    reqs = []
    key = 0
    for ids, sizes in spec:
        keys = list(range(key, key + len(sizes)))
        key += len(sizes)
        reqs.append(Request(torch.tensor(ids, dtype=torch.int64), sizes, keys))
    return reqs


class StandIn:
    """Embedding table and deterministic stand-in projector (item 58 encoder not implemented)."""

    def __init__(self, device: str, hidden: int = CONTRACT.hidden_size, seed: int = 0):
        g = torch.Generator().manual_seed(1234 + seed)
        self.device = device
        self.hidden = hidden
        self.table = (
            (torch.randn(VOCAB + 4, hidden, generator=g) * 0.02).to(torch.bfloat16).to(device)
        )
        self.proj = (torch.randn(1024, hidden, generator=g) / 32.0).to(device)
        self._cache: dict[tuple[int, int], torch.Tensor] = {}

    def features_fp32(self, key: int, n: int) -> torch.Tensor:
        """FP32 projector output for image ``key`` (``n`` soft tokens)."""
        k = (key, n)
        if k not in self._cache:
            g = torch.Generator().manual_seed(77 + key)
            x = torch.randn(n, 1024, generator=g).to(self.device)
            self._cache[k] = torch.matmul(x, self.proj)
        return self._cache[k]

    def features(self, key: int, n: int) -> torch.Tensor:
        """The contract feature tensor: the FP32 projector output rounded once to BF16."""
        return self.features_fp32(key, n).to(torch.bfloat16)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Embedding lookup (placeholder / pad ids map to the spare rows)."""
        return self.table[ids.clamp(max=VOCAB + 3).to(self.device)]


def request_features(si: StandIn, r: Request) -> list[torch.Tensor]:
    counts = soft_token_counts(r.grids)
    return [si.features(k, n) for k, n in zip(r.keys, counts, strict=True)]


def rollout_prefill(si: StandIn, r: Request):
    """Rollout side: the HF merge transcription, batch of one request."""
    ids = r.ids[None].to(si.device)
    mask = torch.ones_like(ids)
    emb = si.embed(ids)
    feats = request_features(si, r)
    if not feats:
        return emb[0], torch.arange(ids.shape[1], device=si.device), mask[0]
    # the faithful transcription of the public HF merge (independent of our kernel path)
    out, m, _, pos = hf_merge_input_ids_with_image_features(
        feats, emb.to(feats[0].dtype), ids, mask
    )
    return out[0], pos[0], m[0]


def trainer_pack(si: StandIn, reqs: list[Request], backend: str = "cuda"):
    """Trainer side: packed varlen merge."""
    batch = pack_batch([r.ids for r in reqs], [r.grids for r in reqs])
    feats = [f for r in reqs for f in request_features(si, r)]
    vf = (
        torch.cat(feats)
        if feats
        else torch.zeros(0, si.hidden, dtype=torch.bfloat16, device=si.device)
    )
    text = si.embed(batch.input_ids)
    out = merge_packed(text, batch, vf, backend=backend)
    return out, batch, vf, text


def _row(row_id: str, checks: dict[str, bool], detail: dict[str, Any]) -> dict[str, Any]:
    spec = next(r for r in K31_VISION_MERGE_ROWS if r.row_id == row_id)
    ok = all(checks.values())
    passed = ok if spec.expected == "bitwise_zero" else ok  # drift rows: checks are "detected"
    return {**spec.to_dict(), "checks": checks, "passed": passed, "detail": detail}


# ------------------------------------------------------------------------------------------- rows
def row_a0(si: StandIn, reqs: list[Request]) -> dict[str, Any]:
    out, batch, vf, text = trainer_pack(si, reqs)
    cu = batch.cu_seqlens.tolist()
    emb_ok = pos_ok = mask_ok = chunk_ok = prefix_ok = True
    dense = dense_attention_mask(batch.cu_seqlens)
    n_chunks = 0
    for i, r in enumerate(reqs):
        a, b = cu[i], cu[i + 1]
        r_emb, r_pos, r_mask = rollout_prefill(si, r)
        emb_ok &= bytes_equal(out[a:b], r_emb)
        pos_ok &= bool((batch.position_ids[a:b].to(torch.int64) == r_pos.cpu()).all())
        mask_ok &= not bool(dense[a:b, :a].any() or dense[a:b, b:].any())
        sub = dense[a:b, a:b]
        causal = torch.tril(torch.ones(b - a, b - a, dtype=torch.bool))
        mask_ok &= bool((r_mask == 1).all()) and bool(torch.equal(sub, causal))
        # chunked prefill: chunk sizes 1, 2, 3 and 5 split image runs at every offset
        for c in (1, 2, 3, 5):
            pieces = []
            for s in range(a, b, c):
                e = min(s + c, b)
                m = batch.src_map[s:e].to(si.device)
                pieces.append(merge_rows(text, vf, m, complete=False))
                n_chunks += 1
                pos_ok &= bool(
                    (batch.position_ids[s:e] == torch.arange(s - a, e - a, dtype=torch.int32)).all()
                )
            chunk_ok &= bytes_equal(torch.cat(pieces), out[a:b])
        # prefix-cache hit: the first K tokens come from cache; only the suffix is merged
        if b - a > 2:
            for K in {1, (b - a) // 2, b - a - 1}:
                m = batch.src_map[a + K : b].to(si.device)
                suf = merge_rows(text, vf, m, complete=False)
                prefix_ok &= bytes_equal(suf, r_emb[K:]) and bytes_equal(suf, out[a + K : b])
    # HF padded multi-request batch (left padding) equals the packed trainer batch
    hf_ok = hf_padded_equals_packed(si, reqs, out, batch)
    checks = {
        "embeddings_bitwise_vs_rollout": emb_ok,
        "position_ids_identical": pos_ok,
        "attention_mask_identical": mask_ok,
        "chunked_prefill_bitwise": chunk_ok,
        "prefix_cache_hit_bitwise": prefix_ok,
        "hf_padded_batch_vs_packed": hf_ok,
    }
    return _row(
        "A0", checks, {"requests": len(reqs), "tokens": batch.total_tokens, "chunks": n_chunks}
    )


def hf_padded_equals_packed(si, reqs, packed_out, batch) -> bool:
    """HF-padded batch of the image requests (left padded) == the packed rows of those requests."""
    sel = [i for i, r in enumerate(reqs) if r.sizes]
    seqs = [reqs[i].ids for i in sel]
    S = max(len(s) for s in seqs)
    pad = CONTRACT.pad_token_id
    ids = torch.full((len(seqs), S), pad, dtype=torch.int64)
    mask = torch.zeros(len(seqs), S, dtype=torch.int64)
    for j, s in enumerate(seqs):  # left padding
        ids[j, S - len(s) :] = s
        mask[j, S - len(s) :] = 1
    ids, mask = ids.to(si.device), mask.to(si.device)
    feats = [f for i in sel for f in request_features(si, reqs[i])]
    emb = si.embed(ids)
    out, m, _, pos = merge_vision_embeddings(emb, ids, mask, feats, backend="cuda")
    cu = batch.cu_seqlens.tolist()
    ok = True
    for j, i in enumerate(sel):
        valid = m[j].bool()
        ok &= bytes_equal(out[j][valid], packed_out[cu[i] : cu[i + 1]])
        ok &= bool(
            (pos[j][valid].cpu() == batch.position_ids[cu[i] : cu[i + 1]].to(torch.int64)).all()
        )
    return bool(ok)


def row_a1(si: StandIn, reqs: list[Request]) -> dict[str, Any]:
    """masked_scatter with image feature groups concatenated in the wrong image order."""
    sel = [r for r in reqs if len(r.sizes) >= 2][0]
    ex = expand_placeholders(sel.ids, sel.grids)
    ids = ex.input_ids.to(si.device)
    text = si.embed(ids)
    mask = (ids == CONTRACT.placeholder_token_id)[:, None]
    groups = request_features(si, sel)
    right = text.masked_scatter(mask, torch.cat(groups))
    wrong = text.masked_scatter(mask, torch.cat(groups[::-1]))
    batch = pack_batch([sel.ids], [sel.grids])
    ours = merge_packed(si.embed(batch.input_ids), batch, torch.cat(groups), backend="cuda")
    checks = {
        "masked_scatter_in_order_equals_kernel": bytes_equal(right, ours),
        "wrong_order_detected": not bytes_equal(wrong, ours),
    }
    return _row("A1", checks, {"images": len(groups)})


def row_a2(si: StandIn, reqs: list[Request]) -> dict[str, Any]:
    """Off-by-one soft-token count: floor(size/28) instead of the processor's pad-up grid."""
    sel = [r for r in reqs if r.sizes and any(w % 28 or h % 28 for w, h in r.sizes)][0]
    wrong_grids = [(1, 2 * (h // 28), 2 * (w // 28)) for (w, h) in sel.sizes]
    right = pack_batch([sel.ids], [sel.grids])
    detected_count = []
    feats = torch.cat(request_features(si, sel))
    fail_closed = False
    try:
        wrong = pack_batch([sel.ids], [wrong_grids])
        detected_count.append(wrong.total_tokens != right.total_tokens)
        merge_packed(si.embed(wrong.input_ids), wrong, feats, backend="cuda")
    except K31VisionMergeError:
        fail_closed = True
    except ValueError:
        fail_closed = True
    checks = {
        "count_differs_from_contract": bool(detected_count and detected_count[0]),
        "feature_count_mismatch_fails_closed": fail_closed,
    }
    return _row("A2", checks, {"contract_tokens": right.total_tokens})


def row_a3(si: StandIn, reqs: list[Request]) -> dict[str, Any]:
    sel = [r for r in reqs if r.sizes][1:3]
    batch = pack_batch([r.ids for r in sel], [r.grids for r in sel])
    wrong = packed_position_ids(batch.cu_seqlens, batch.image_ids, "restart_per_image")
    hf = [rollout_prefill(si, r)[1].cpu().to(torch.int32) for r in sel]
    checks = {
        "restart_rule_differs_from_contract": not torch.equal(wrong, batch.position_ids),
        "contract_rule_equals_rollout": torch.equal(batch.position_ids, torch.cat(hf)),
    }
    return _row("A3", checks, {})


def row_a4(si: StandIn, reqs: list[Request]) -> dict[str, Any]:
    sel = [r for r in reqs if r.sizes][1]
    batch = pack_batch([sel.ids], [sel.grids])
    counts = soft_token_counts(sel.grids)
    f32 = torch.cat([si.features_fp32(k, n) for k, n in zip(sel.keys, counts, strict=True)])
    bf = f32.to(torch.bfloat16)
    text = si.embed(batch.input_ids)
    ref = merge_packed(text, batch, bf, backend="cuda")
    wrong = merge_rows(text.float(), f32, batch.src_map.to(si.device), backend="cuda")
    rejected = False
    try:
        merge_rows(text, f32, batch.src_map.to(si.device), backend="cuda")
    except K31VisionMergeError:
        rejected = True
    checks = {
        "fp32_injection_differs": not bytes_equal(wrong, ref.float()),
        "mixed_dtype_rejected": rejected,
    }
    return _row("A4", checks, {"max_abs_diff": float((wrong - ref.float()).abs().max())})


def _own_rows(out, batch, i):
    cu = batch.cu_seqlens.tolist()
    return out[cu[i] : cu[i + 1]]


def row_c0(si: StandIn, reqs: list[Request]) -> dict[str, Any]:
    ok = True
    n = 0
    for i, r in enumerate(reqs):
        solo, sb, _, _ = trainer_pack(si, [r])
        for lo, hi in ((0, len(reqs)), (0, i + 1), (i, len(reqs))):
            sub = reqs[lo:hi]
            if r not in sub:
                continue
            out, batch, _, _ = trainer_pack(si, sub)
            ok &= bytes_equal(_own_rows(out, batch, sub.index(r)), solo)
            n += 1
    return _row("C0", {"packed_vs_solo_bitwise": ok}, {"compositions": n})


def row_c1(si: StandIn, reqs: list[Request]) -> dict[str, Any]:
    base, bb, _, _ = trainer_pack(si, reqs)
    ok = True
    g = torch.Generator().manual_seed(5)
    perms = [list(reversed(range(len(reqs)))), torch.randperm(len(reqs), generator=g).tolist()]
    for perm in perms:
        sub = [reqs[j] for j in perm]
        out, b, _, _ = trainer_pack(si, sub)
        for k, j in enumerate(perm):
            ok &= bytes_equal(_own_rows(out, b, k), _own_rows(base, bb, j))
    return _row("C1", {"reordered_bitwise": ok}, {"permutations": len(perms)})


def row_c2(si: StandIn, reqs: list[Request]) -> dict[str, Any]:
    first, batch, vf, text = trainer_pack(si, reqs)
    fwd_ok = all(bytes_equal(trainer_pack(si, reqs)[0], first) for _ in range(5))
    g = torch.randn_like(first.float()).to(torch.bfloat16)
    grads = []
    for _ in range(3):
        t = text.detach().clone().requires_grad_(True)
        f = vf.detach().clone().requires_grad_(True)
        merge_packed(t, batch, f, backend="cuda").backward(g)
        grads.append((t.grad, f.grad))
    bwd_ok = all(bytes_equal(a[0], grads[0][0]) and bytes_equal(a[1], grads[0][1]) for a in grads)
    gold = trainer_pack(si, reqs, backend="torch")[0]
    return _row(
        "C2",
        {
            "forward_5x_bitwise": fwd_ok,
            "backward_3x_bitwise": bwd_ok,
            "kernel_equals_golden": bytes_equal(gold, first),
        },
        {},
    )


ROW_FUNCS: dict[str, Callable] = {
    "A0": row_a0,
    "A1": row_a1,
    "A2": row_a2,
    "A3": row_a3,
    "A4": row_a4,
    "C0": row_c0,
    "C1": row_c1,
    "C2": row_c2,
}


def run_alignment(device: str = "cuda", hidden: int = CONTRACT.hidden_size, seed: int = 0):
    """Run every row; ``all_passed`` is true when baseline/controls are bitwise zero and every
    injected defect is detected."""
    si = StandIn(device, hidden, seed)
    reqs = make_requests(seed)
    rows = [ROW_FUNCS[r.row_id](si, reqs) for r in K31_VISION_MERGE_ROWS]
    return {"rows": rows, "all_passed": all(r["passed"] for r in rows)}
