# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA top-k train/rollout ablation harness (RFC #924 item 47).

One factor at a time against a fixed replay (the #230 taxonomy). The *training* path is the
packed causal prefill of whole sequences; the *rollout* path is chunked prefill on a contiguous
K slice followed by token-by-token decode from a paged cache, on the same tokens.

Stand-ins, not the operators of items 15/17/18: indexer scores come from the repo's DeepGEMM FP8
MQA logits (``indexer_logits_prefill`` / ``indexer_logits_decode``) and the BF16/FP32 matmul
reference below; sparse attention is a simple fixed-order FP32 reference. Selection is the
strict ``stable_topk`` (item 16). See docs/contracts/dsa_topk_ablation.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch import Tensor

from rl_engine.contracts.operators.dsa_topk import DSATopKContract, validate_cu_seqlens
from rl_engine.ops.attention.dsa_topk import (
    dsa_topk_decode,
    dsa_topk_prefill,
    dsa_topk_select,
    sort_indices_ascending,
    to_global_indices,
)

PAGED_BLOCK = 64
FP8_MAX = 448.0
ROW_IDS = ("A0", "A1", "A2", "A3a", "A3b", "A4", "C0", "C1", "C2")
DEFAULT_LAYOUTS: dict[str, tuple[int, ...]] = {
    "long": (8192,),
    "packed": (3000, 1500, 2600, 1092),
}


@dataclass(frozen=True)
class AblationConfig:
    """Fixture and replay settings. Defaults are the Kimi-K3.1 indexer (32 x 128, top-2048)."""

    layouts: dict[str, tuple[int, ...]] = field(default_factory=lambda: dict(DEFAULT_LAYOUTS))
    top_k: int = 2048
    heads: int = 32
    head_dim: int = 128
    hidden: int = 256  # width of the stand-in K projection input
    chunk: int = 1536  # rollout prefill chunk (queries) and recompute chunk (rows)
    decode_frac: float = 0.25  # last share of every sequence is decoded token by token
    relevant_frac: float = 0.3  # share of keys any head fires on; the rest score exactly 0
    attn_heads: int = 2
    attn_dim: int = 128
    seed: int = 0

    def validate(self) -> None:
        if not self.layouts:
            raise ValueError("at least one layout is required")
        for name, lengths in self.layouts.items():
            if not lengths or any(int(n) < 1 for n in lengths):
                raise ValueError(f"layout {name!r} needs positive sequence lengths")
        DSATopKContract(top_k=self.top_k)
        if min(self.heads, self.head_dim, self.hidden, self.chunk, self.attn_heads) < 1:
            raise ValueError("heads, head_dim, hidden, chunk and attn_heads must be positive")
        if not 0.0 < self.decode_frac < 1.0 or not 0.0 < self.relevant_frac < 1.0:
            raise ValueError("decode_frac and relevant_frac must be in (0, 1)")


@dataclass
class Fixture:
    cfg: AblationConfig
    name: str
    lengths: tuple[int, ...]
    cu: Tensor  # int32 CPU [S + 1]
    contract: DSATopKContract
    q: Tensor  # bf16 [T, H, D]
    w: Tensor  # fp32 [T, H]
    x: Tensor  # bf16 [T, hidden]
    wk: Tensor  # bf16 [hidden, D]
    bias: Tensor  # bf16 [T, D]  per-key relevance offset added after the projection
    aq: Tensor  # fp32 [T, Hq, Dl]  sparse-attention queries
    akv: Tensor  # fp32 [T, Dl]  latent KV (keys and values)
    k: Tensor  # bf16 [T, D]  one-shot projection (training shape)
    k8: Tensor
    ksc: Tensor
    q8: Tensor
    w_eff: Tensor
    ks: Tensor  # int32 [T] global sequence start of every query
    ke: Tensor  # int32 [T] global exclusive end (the query itself included)

    @property
    def total(self) -> int:
        return int(self.cu[-1])

    @property
    def seq_starts(self) -> list[int]:
        return [int(v) for v in self.cu[:-1]]

    @property
    def visible(self) -> Tensor:
        return self.ke - self.ks


# --------------------------------------------------------------------------- fixture


def quantize_k(k: Tensor) -> tuple[Tensor, Tensor]:
    """Per-key power-of-two scaled FP8 e4m3 (bytes the DeepGEMM cache holds)."""
    kf = k.float()
    amax = kf.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    return (kf / scale).to(torch.float8_e4m3fn).contiguous(), scale.squeeze(-1).contiguous()


def quantize_q(q: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """Per-token power-of-two scaled FP8 queries; the scale is folded into the head weights."""
    qf = q.float()
    amax = qf.abs().amax((-1, -2), keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    return (qf / scale).to(torch.float8_e4m3fn).contiguous(), (w * scale[:, :, 0]).contiguous()


def project_keys(x: Tensor, wk: Tensor, bias: Tensor, chunk: int | None = None) -> Tensor:
    """Stand-in K projection ``bf16(x @ wk + bias)``, optionally in row chunks (rollout shape)."""
    rows = x.shape[0] if chunk is None else chunk
    parts = [
        ((x[i : i + rows] @ wk).float() + bias[i : i + rows].float()).to(torch.bfloat16)
        for i in range(0, x.shape[0], rows)
    ]
    return torch.cat(parts).contiguous()


def build_fixture(cfg: AblationConfig, name: str, device: str = "cuda") -> Fixture:
    """Synthetic activations with the ReLU tie structure of the real indexer.

    A fraction of keys is "relevant" (all heads fire); the rest sit far below zero for every
    head, so about ``1 - relevant_frac`` of the scores are exactly 0 and ties at the top-2048
    cutoff are the rule.
    """
    cfg.validate()
    lengths = tuple(int(n) for n in cfg.layouts[name])
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    validate_cu_seqlens(cu)
    t = int(cu[-1])
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    rnd = lambda *s: torch.randn(*s, generator=gen, device=device)  # noqa: E731
    d, h = cfg.head_dim, cfg.heads
    u = rnd(d)
    u = u / u.norm()
    sig_k, sig_q = 1.0, 1.0
    # |q.k| noise std is sig_q * sig_k * sqrt(d); separate the means by 5 sigma
    mean = 5.0 * sig_q * sig_k * math.sqrt(d)
    a = math.sqrt(mean)
    relevant = (torch.rand(t, generator=gen, device=device) < cfg.relevant_frac).float()
    bias = ((relevant * 2 - 1)[:, None] * a * u[None]).to(torch.bfloat16)
    x = rnd(t, cfg.hidden).to(torch.bfloat16)
    wk = (rnd(cfg.hidden, d) * (sig_k / math.sqrt(cfg.hidden))).to(torch.bfloat16)
    q = (a * u[None, None] + sig_q * rnd(t, h, d)).to(torch.bfloat16)
    w = (0.5 + torch.rand(t, h, generator=gen, device=device)).float()
    aq = rnd(t, cfg.attn_heads, cfg.attn_dim)
    akv = rnd(t, cfg.attn_dim)
    k = project_keys(x, wk, bias)
    k8, ksc = quantize_k(k)
    q8, w_eff = quantize_q(q, w)
    lens = torch.tensor(lengths)
    starts = torch.repeat_interleave(cu[:-1].long(), lens)
    ks = starts.to(torch.int32).to(device)
    ke = (torch.arange(t) + 1).to(torch.int32).to(device)
    return Fixture(cfg, name, lengths, cu, DSATopKContract(top_k=cfg.top_k), q, w, x, wk, bias,
                   aq, akv, k, k8, ksc, q8, w_eff, ks, ke)  # fmt: skip


# --------------------------------------------------------------------------- scores


def _dg():
    from rl_engine.kernels.ops.cuda.indexer import select

    return select


def logits_fp8_prefill(fx: Fixture, k8=None, ksc=None) -> Tensor:
    """DeepGEMM FP8 logits of all queries against the whole packed K: fp32 ``[T, T]``."""
    k8 = fx.k8 if k8 is None else k8
    ksc = fx.ksc if ksc is None else ksc
    return _dg().indexer_logits_prefill(fx.q8, fx.w_eff, k8, ksc, fx.ks, fx.ke)


def scores_reference(fx: Fixture, chunk: int = 128) -> Tensor:
    """Training-side BF16 inputs, FP32 accumulation: ``sum_h relu(q_h . k) * w_h``, ``[T, T]``."""
    t, h, d = fx.q.shape
    kf = fx.k.float()
    out = torch.empty(t, t, dtype=torch.float32, device=fx.q.device)
    for i in range(0, t, chunk):
        qc = fx.q[i : i + chunk].float().reshape(-1, d)
        dots = (qc @ kf.T).view(-1, h, t).relu_()
        out[i : i + chunk] = (dots * fx.w[i : i + chunk, :, None]).sum(1)
    return out


def select_prefill(fx: Fixture, scores: Tensor, impl: str = "cuda", **kw) -> Tensor:
    """Strict top-k of packed causal prefill scores -> global int32 indices ``[T, K]``."""
    return dsa_topk_prefill(scores, fx.cu, contract=fx.contract, impl=impl, **kw)


def torch_topk_select(scores: Tensor, starts: Tensor, ends: Tensor, top_k: int, chunk: int = 1024):
    """The native selector: ``torch.topk`` over the masked row (ties go to the smaller index)."""
    rows, width = scores.shape
    cols = torch.arange(width, device=scores.device)
    out = torch.empty(rows, top_k, dtype=torch.int32, device=scores.device)
    for i in range(0, rows, chunk):
        s, e = starts[i : i + chunk, None], ends[i : i + chunk, None]
        valid = (cols[None] >= s) & (cols[None] < e)
        picked = torch.topk(scores[i : i + chunk].masked_fill(~valid, -math.inf), top_k, dim=1)
        ok = valid.gather(1, picked.indices)
        out[i : i + chunk] = torch.where(ok, picked.indices - s, -1).to(torch.int32)
    return out


def select_torch_topk(fx: Fixture, scores: Tensor) -> Tensor:
    local = torch_topk_select(scores, fx.ks, fx.ke, fx.contract.top_k)
    return to_global_indices(local, fx.ks)


# --------------------------------------------------------------------------- rollout


def build_paged_cache(fx: Fixture, k8: Tensor, ksc: Tensor, seed: int = 3):
    """Paged FP8 cache (64-token blocks, shuffled physical order) and the block table."""
    d = fx.cfg.head_dim
    blocks = [-(-n // PAGED_BLOCK) for n in fx.lengths]
    total = sum(blocks) + 2
    order = torch.randperm(total, generator=torch.Generator().manual_seed(seed)).tolist()
    cache = torch.zeros(total, PAGED_BLOCK * (d + 4), dtype=torch.uint8, device=k8.device)
    table = torch.zeros(len(blocks), max(blocks), dtype=torch.int32, device=k8.device)
    used = 0
    for s, (start, n) in enumerate(zip(fx.seq_starts, fx.lengths, strict=True)):
        for b in range(blocks[s]):
            phys = order[used]
            used += 1
            table[s, b] = phys
            lo, hi = start + b * PAGED_BLOCK, start + min(n, (b + 1) * PAGED_BLOCK)
            cache[phys, : (hi - lo) * d] = k8[lo:hi].reshape(-1).view(torch.uint8)
            cache[phys, PAGED_BLOCK * d : PAGED_BLOCK * d + (hi - lo) * 4] = ksc[lo:hi].view(
                torch.uint8
            )
    return cache.view(total, PAGED_BLOCK, 1, d + 4), table


@dataclass
class Rollout:
    indices: Tensor  # int32 [T, K] global
    is_decode: Tensor  # bool [T]
    logit_mismatch: Tensor | None  # int64 [T] entries differing from the reference logits
    logit_maxabs: Tensor | None  # fp32 [T]


def rollout_indices(
    fx: Fixture,
    k8: Tensor | None = None,
    ksc: Tensor | None = None,
    ref_logits: Tensor | None = None,
    threads: int = 0,
) -> Rollout:
    """Chunked prefill of the first part of each sequence (contiguous K slice, per request),
    then token-by-token decode of the rest from a paged cache (one query, one sequence)."""
    sel = _dg()
    cfg, contract = fx.cfg, fx.contract
    k8 = fx.k8 if k8 is None else k8
    ksc = fx.ksc if ksc is None else ksc
    dev = k8.device
    t = fx.total
    idx = torch.full((t, cfg.top_k), -1, dtype=torch.int32, device=dev)
    is_dec = torch.zeros(t, dtype=torch.bool, device=dev)
    mism = maxabs = None
    if ref_logits is not None:
        mism = torch.zeros(t, dtype=torch.int64, device=dev)
        maxabs = torch.zeros(t, dtype=torch.float32, device=dev)
    cache, table = build_paged_cache(fx, k8, ksc)
    max_len = -(-max(fx.lengths) // PAGED_BLOCK) * PAGED_BLOCK
    lens_all = (torch.arange(t, device=dev, dtype=torch.int32) - fx.ks + 1).contiguous()

    def compare(row0: int, nrows: int, s0: int, got: Tensor, ends: Tensor) -> None:
        if ref_logits is None:
            return
        assert mism is not None and maxabs is not None
        width = got.shape[1]
        ref = ref_logits[row0 : row0 + nrows, s0 : s0 + width]
        valid = torch.arange(width, device=dev)[None] < ends[:, None]
        diff = got[:, : ref.shape[1]] != ref
        mism[row0 : row0 + nrows] = (diff & valid[:, : ref.shape[1]]).sum(1)
        ad = (got[:, : ref.shape[1]] - ref).abs()
        maxabs[row0 : row0 + nrows] = ad.masked_fill(~valid[:, : ref.shape[1]], 0).amax(1)

    for s, (s0, n) in enumerate(zip(fx.seq_starts, fx.lengths, strict=True)):
        n_dec = max(1, int(n * cfg.decode_frac))
        n_pre = max(1, n - n_dec)
        for c0 in range(s0, s0 + n_pre, cfg.chunk):
            c1 = min(c0 + cfg.chunk, s0 + n_pre)
            ends = lens_all[c0:c1]
            logits = sel.indexer_logits_prefill(
                fx.q8[c0:c1], fx.w_eff[c0:c1], k8[s0:c1], ksc[s0:c1], torch.zeros_like(ends), ends
            )
            starts = torch.zeros_like(ends)
            local = dsa_topk_select(
                logits, starts, ends, contract=contract, threads=threads, check_ranges=False
            )
            idx[c0:c1] = to_global_indices(local, fx.ks[c0:c1])
            compare(c0, c1 - c0, s0, logits, ends)
        for i in range(s0 + n_pre, s0 + n):
            lens = lens_all[i : i + 1].view(1, 1)
            logits = sel.indexer_logits_decode(
                fx.q8[i : i + 1].unsqueeze(1), fx.w_eff[i : i + 1], cache, lens,
                table[s : s + 1], max_len,
            )  # fmt: skip
            local = dsa_topk_decode(
                logits, lens, contract=contract, threads=threads, check_ranges=False
            )
            idx[i : i + 1] = to_global_indices(local, fx.ks[i : i + 1])
            compare(i, 1, s0, logits, lens_all[i : i + 1])
            is_dec[i] = True
    return Rollout(idx, is_dec, mism, maxabs)


# --------------------------------------------------------------------------- downstream


def tree_sum(x: Tensor, dim: int) -> Tensor:
    """Sum over ``dim`` with a fixed pairwise tree (zero padded to a power of two).

    Elementwise IEEE adds only, so the result depends on the element ORDER along ``dim`` but not
    on batch size, chunking or launch shape.
    """
    n = x.shape[dim]
    m = 1 << max(0, (n - 1).bit_length())
    if m != n:
        pad = list(x.shape)
        pad[dim] = m - n
        x = torch.cat([x, x.new_zeros(pad)], dim=dim)
    while m > 1:
        m //= 2
        x = x.narrow(dim, 0, m) + x.narrow(dim, m, m)
    return x.squeeze(dim)


def reference_sparse_attention(q: Tensor, kv: Tensor, idx: Tensor, *, chunk: int = 16) -> Tensor:
    """Fixed-order FP32 sparse attention over the gathered latent KV (stand-in for items 17/18).

    ``q [T, Hq, Dl]``, ``kv [T, Dl]`` (keys and values), ``idx [T, K]`` global, ``-1`` padded.
    Slots are processed in the order given, with fixed pairwise trees for every reduction, so a
    different slot ORDER may change the bits while the batch / chunking never does.
    """
    t, hq, dl = q.shape
    scale = 1.0 / math.sqrt(dl)
    out = torch.empty(t, hq, dl, dtype=torch.float32, device=q.device)
    for i in range(0, t, chunk):
        ids = idx[i : i + chunk].long()
        valid = ids >= 0
        g = kv[ids.clamp(min=0)]  # [c, K, Dl]
        s = tree_sum(q[i : i + chunk, :, None, :] * g[:, None], -1) * scale  # [c, Hq, K]
        s = s.masked_fill(~valid[:, None], -math.inf)
        p = torch.exp(s - s.amax(-1, keepdim=True))
        denom = tree_sum(p, -1)
        out[i : i + chunk] = tree_sum(p[..., None] * g[:, None], 2) / denom[..., None]
    return out


# --------------------------------------------------------------------------- comparison


def locate(a: Tensor, b: Tensor, impl: str = "cuda", max_key: int | None = None):
    """First-divergence locator: the CUDA kernel or its torch golden (same bytes)."""
    if impl == "cuda":
        from rl_engine.kernels.ops.cuda.topk import topk_divergence_cuda

        return topk_divergence_cuda(a, b, max_key=max_key)
    from rl_engine.kernels.ops.pytorch.topk import topk_divergence

    return topk_divergence(a, b)


def cutoff_gaps(scores: Tensor, fx: Fixture, rows: Tensor, chunk: int = 256) -> Tensor:
    """``score[rank K] - score[rank K+1]`` of the listed rows (the margin at the cutoff).

    Only rows with more than ``top_k`` visible keys have one; the others are dropped. Zero means
    an exact tie across the cutoff.
    """
    k = fx.contract.top_k
    rows = rows[(fx.visible[rows] > k)]
    cols = torch.arange(scores.shape[1], device=scores.device)
    gaps = []
    for i in range(0, rows.numel(), chunk):
        r = rows[i : i + chunk]
        valid = (cols[None] >= fx.ks[r, None]) & (cols[None] < fx.ke[r, None])
        top = torch.topk(scores[r].masked_fill(~valid, -math.inf), k + 1, dim=1).values
        gaps.append(top[:, k - 1] - top[:, k])
    return torch.cat(gaps) if gaps else scores.new_zeros(0)


class _OutCache:
    """Sparse-attention outputs of the same index tensor are computed once."""

    def __init__(self, fx: Fixture):
        self.fx = fx
        self._store: dict[tuple[int, torch.Size, int], tuple[Tensor, Tensor]] = {}

    def __call__(self, idx: Tensor, chunk: int = 16) -> Tensor:
        key = (idx.data_ptr(), idx.shape, chunk)
        hit = self._store.get(key)
        if hit is None or hit[0] is not idx:
            hit = (idx, reference_sparse_attention(self.fx.aq, self.fx.akv, idx, chunk=chunk))
            self._store[key] = hit
        return hit[1]


def compare_indices(
    fx: Fixture,
    idx_a: Tensor,
    idx_b: Tensor,
    *,
    scores_a: Tensor | None = None,
    attn: Callable[[Tensor], Tensor] | None = None,
    rows: Tensor | None = None,
    impl: str = "cuda",
) -> dict[str, Any]:
    """Divergence report of two global index tensors (side A is the training reference).

    ``rows`` restricts the comparison to a subset of queries (e.g. decoded tokens).
    """
    full_a, full_b = idx_a, idx_b
    if rows is not None:
        idx_a, idx_b = idx_a[rows], idx_b[rows]
        qpos = rows
    else:
        qpos = torch.arange(idx_a.shape[0], device=idx_a.device)
    div = locate(idx_a, idx_b, impl, max_key=fx.total - 1)
    n = idx_a.shape[0]
    summary = div.summary.tolist()
    order_diff = div.first_rank >= 0
    set_diff = (div.a_only + div.b_only) > 0
    selectable = fx.visible[qpos] > fx.contract.top_k
    n_sel = int(selectable.sum())
    rep: dict[str, Any] = {
        "queries": n,
        "selectable_queries": n_sel,
        "order_diff_frac": float(order_diff.float().mean()) if n else 0.0,
        "set_diff_frac": float(set_diff.float().mean()) if n else 0.0,
        "order_only_frac": float((order_diff & ~set_diff).float().mean()) if n else 0.0,
        "set_diff_frac_selectable": (
            float((set_diff & selectable).sum() / n_sel) if n_sel else 0.0
        ),
        "mean_swapped_keys": (
            float(div.a_only[set_diff].float().mean()) if bool(set_diff.any()) else 0.0
        ),
        "max_swapped_keys": int(div.a_only.max()) if n else 0,
        "bitwise_equal": summary[0] < 0,
        "first_divergent_token": None,
        "first_set_divergent_token": None,
    }  # fmt: skip
    if summary[0] >= 0:
        row = summary[0]
        tok = int(qpos[row])
        seq = int(torch.bucketize(torch.tensor(tok), fx.cu[1:], right=True))
        rank = int(div.first_rank[row])
        a_row, b_row = idx_a[row].tolist(), idx_b[row].tolist()
        rep["first_divergent_token"] = {
            "query": tok,
            "sequence": seq,
            "position_in_sequence": tok - int(fx.cu[seq]),
            "rank": rank,
            "key_a": a_row[rank],
            "key_b": b_row[rank],
            "keys_only_in_a": sorted(set(a_row) - set(b_row) - {-1})[:4],
            "keys_only_in_b": sorted(set(b_row) - set(a_row) - {-1})[:4],
        }
    if summary[1] >= 0:
        rep["first_set_divergent_token"] = int(qpos[summary[1]])
    if scores_a is not None and bool(set_diff.any()):
        flipped = qpos[set_diff]
        gaps = cutoff_gaps(scores_a, fx, flipped)
        rep["cutoff_gap"] = _gap_stats(gaps)
    else:
        rep["cutoff_gap"] = _gap_stats(torch.zeros(0))
    if attn is not None:
        rep.update(_output_stats(attn(full_a), attn(full_b), rows))
    return rep


def _output_stats(a: Tensor, b: Tensor, rows: Tensor | None) -> dict[str, Any]:
    if rows is not None:
        a, b = a[rows], b[rows]
    d = (a - b).abs()
    return {
        "out_max_abs": float(d.max()),
        "out_rows_differ_frac": float((d.flatten(1).amax(1) > 0).float().mean()),
        "out_bitwise_equal": bool(torch.equal(a, b)),
    }


def _gap_stats(gaps: Tensor) -> dict[str, Any]:
    g = gaps.float().cpu()
    n = g.numel()
    if n == 0:
        return {"n": 0, "tie_frac": None, "min": None, "median": None, "p90": None, "values": []}
    q = g.sort().values
    pick = lambda f: float(q[min(n - 1, int(f * n))])  # noqa: E731
    step = max(1, n // 2000)
    return {
        "n": n,
        "tie_frac": float((g == 0).float().mean()),
        "min": float(q[0]),
        "median": pick(0.5),
        "p90": pick(0.9),
        "values": [float(v) for v in g[::step]],
    }


# --------------------------------------------------------------------------- rows


def harness_available() -> tuple[bool, str]:
    """``(True, "")`` when DeepGEMM and the CUDA extension are usable, else the reason."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False, "NVIDIA CUDA required"
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import DeepGemmUnavailable, require_deepgemm

    try:
        require_deepgemm()
    except DeepGemmUnavailable as exc:
        return False, f"DeepGEMM unavailable: {exc}"
    try:
        import rl_engine._C as ext
    except ImportError:
        return False, "rl_engine._C is not built"
    for sym in ("stable_topk_per_row_out", "topk_divergence_out"):
        if not hasattr(ext, sym):
            return False, f"rl_engine._C lacks {sym}"
    return True, ""


def _merge(parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Fold sub-checks of one row into the row's summary (worst case over the parts)."""
    first = next((p for p in parts.values() if p["first_divergent_token"] is not None), None)
    sets = [p["set_diff_frac"] for p in parts.values()]
    orders = [p["order_diff_frac"] for p in parts.values()]
    outs = [p["out_max_abs"] for p in parts.values() if "out_max_abs" in p]
    return {
        "bitwise_equal": all(p["bitwise_equal"] for p in parts.values()),
        "order_diff_frac": max(orders),
        "set_diff_frac": max(sets),
        "first_divergent_token": None if first is None else first["first_divergent_token"],
        "first_set_divergent_token": next(
            (
                p["first_set_divergent_token"]
                for p in parts.values()
                if p["first_set_divergent_token"] is not None
            ),
            None,
        ),
        "cutoff_gap": next(
            (p["cutoff_gap"] for p in parts.values() if p["cutoff_gap"]["n"]),
            _gap_stats(torch.zeros(0)),
        ),
        **({"out_max_abs": max(outs)} if outs else {}),
        "parts": parts,
    }


class Ablation:
    """Runs the A/C rows on one layout; shared intermediates are computed once."""

    def __init__(self, fx: Fixture, impl: str = "cuda"):
        self.fx, self.impl = fx, impl
        self.attn = _OutCache(fx)
        self._cache: dict[str, Any] = {}

    def _get(self, key: str, make: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    @property
    def s_fp8(self) -> Tensor:
        return self._get("s_fp8", lambda: logits_fp8_prefill(self.fx))

    @property
    def s_ref(self) -> Tensor:
        return self._get("s_ref", lambda: scores_reference(self.fx))

    @property
    def idx_train(self) -> Tensor:
        return self._get("idx_train", lambda: select_prefill(self.fx, self.s_fp8, self.impl))

    @property
    def roll(self) -> Rollout:
        return self._get("roll", lambda: rollout_indices(self.fx, ref_logits=self.s_fp8))

    def _cmp(self, a, b, **kw):
        return compare_indices(self.fx, a, b, impl=self.impl, **kw)

    def meta(self) -> dict[str, Any]:
        fx, s = self.fx, self.s_fp8
        cols = torch.arange(s.shape[1], device=s.device)
        zeros = total = 0
        for i in range(0, s.shape[0], 512):
            v = (cols[None] >= fx.ks[i : i + 512, None]) & (cols[None] < fx.ke[i : i + 512, None])
            zeros += int(((s[i : i + 512] == 0) & v).sum())
            total += int(v.sum())
        sel = torch.nonzero(fx.visible > fx.contract.top_k).flatten()
        gaps = cutoff_gaps(s, fx, sel)
        return {
            "layout": fx.name,
            "lengths": list(fx.lengths),
            "tokens": fx.total,
            "top_k": fx.contract.top_k,
            "selectable_queries": int(sel.numel()),
            "zero_score_frac": zeros / max(total, 1),
            "tie_at_cutoff_frac": float((gaps == 0).float().mean()) if gaps.numel() else 0.0,
            "decode_tokens": int(self.roll.is_decode.sum()),
        }

    # ---- A rows

    def A0(self):
        return self._cmp(self.idx_train, self.roll.indices, scores_a=self.s_fp8, attn=self.attn)

    def A1(self):
        idx_ref = select_prefill(self.fx, self.s_ref, self.impl)
        return self._cmp(idx_ref, self.roll.indices, scores_a=self.s_ref, attn=self.attn)

    def A2(self):
        idx_native = select_torch_topk(self.fx, self.s_fp8)
        return self._cmp(self.idx_train, idx_native, scores_a=self.s_fp8, attn=self.attn)

    def A3a(self):
        roll = self.roll
        rows = torch.nonzero(roll.is_decode).flatten()
        dec = self._cmp(
            self.idx_train, roll.indices, rows=rows, scores_a=self.s_fp8, attn=self.attn
        )
        pre_rows = torch.nonzero(~roll.is_decode).flatten()
        pre = self._cmp(self.idx_train, roll.indices, rows=pre_rows)
        dec["logit_mismatch_entries"] = int(roll.logit_mismatch[rows].sum())
        dec["logit_mismatch_tokens"] = int((roll.logit_mismatch[rows] > 0).sum())
        dec["logit_max_abs"] = float(roll.logit_maxabs[rows].max())
        pre["logit_mismatch_entries"] = int(roll.logit_mismatch[pre_rows].sum())
        pre["logit_max_abs"] = float(roll.logit_maxabs[pre_rows].max())
        return _merge({"decode_paged_vs_prefill": dec, "chunked_prefill_vs_full": pre})

    def A3b(self):
        fx = self.fx
        recomputed = project_keys(fx.x, fx.wk, fx.bias, chunk=fx.cfg.chunk)
        prefix = fx.total // 2
        hit_k = torch.cat([fx.k[:prefix], recomputed[prefix:]])
        s_hit = logits_fp8_prefill(fx, *quantize_k(hit_k))
        s_miss = logits_fp8_prefill(fx, *quantize_k(recomputed))
        idx_hit = select_prefill(fx, s_hit, self.impl)
        idx_miss = select_prefill(fx, s_miss, self.impl)
        rep = self._cmp(idx_hit, idx_miss, scores_a=s_hit, attn=self.attn)
        changed = (fx.k[:prefix] != recomputed[:prefix]).any(-1)
        rep["prefix_tokens"] = prefix
        rep["prefix_key_rows_recompute_differs"] = int(changed.sum())
        rep["note"] = "hit = cached prefix keys from one-shot projection; miss = recomputed chunked"
        return _merge({"prefix_hit_vs_recompute": rep}) | {"prefix_tokens": prefix}

    def A4(self):
        asc = sort_indices_ascending(self.idx_train)
        return self._cmp(self.idx_train, asc, scores_a=self.s_fp8, attn=self.attn)

    # ---- C rows

    def C0(self):
        fx = self.fx
        gen = torch.Generator().manual_seed(7)
        perm = torch.randperm(fx.total, generator=gen).to(fx.q.device)
        sizes = [1] * 8 + [17, 333, 1500]
        rebuilt = torch.empty_like(self.idx_train)
        pos = 0
        sel = _dg()
        for size in [*sizes, fx.total - sum(sizes)]:
            if pos >= fx.total:
                break
            rows = perm[pos : pos + size]
            pos += size
            ks, ke = fx.ks[rows].contiguous(), fx.ke[rows].contiguous()
            lg = sel.indexer_logits_prefill(fx.q8[rows], fx.w_eff[rows], fx.k8, fx.ksc, ks, ke)
            local = dsa_topk_select(lg, ks, ke, contract=fx.contract, impl=self.impl)
            rebuilt[rows] = to_global_indices(local, ks)
        parts = {"permuted_batches": self._cmp(self.idx_train, rebuilt, attn=self.attn)}
        if len(fx.lengths) > 1:
            alone = torch.empty_like(self.idx_train)
            for s0, n in zip(fx.seq_starts, fx.lengths, strict=True):
                ends = torch.arange(1, n + 1, device=fx.q.device, dtype=torch.int32)
                lg = sel.indexer_logits_prefill(
                    fx.q8[s0 : s0 + n], fx.w_eff[s0 : s0 + n], fx.k8[s0 : s0 + n],
                    fx.ksc[s0 : s0 + n], torch.zeros_like(ends), ends,
                )  # fmt: skip
                local = dsa_topk_select(
                    lg, torch.zeros_like(ends), ends, contract=fx.contract, impl=self.impl
                )
                alone[s0 : s0 + n] = to_global_indices(local, fx.ks[s0 : s0 + n])
            parts["standalone_sequences"] = self._cmp(self.idx_train, alone, attn=self.attn)
        small = reference_sparse_attention(fx.aq, fx.akv, self.idx_train, chunk=48)
        parts["attention_chunking"] = {
            **self._cmp(self.idx_train, self.idx_train),
            **_output_stats(self.attn(self.idx_train), small, None),
        }
        parts["attention_chunking"]["bitwise_equal"] = parts["attention_chunking"][
            "out_bitwise_equal"
        ]
        return _merge(parts)

    def C1(self):
        fx = self.fx
        t = fx.total
        bounds = sorted({0, t // 3, t // 2 + 17, t})
        sel = _dg()
        shards = {}
        for qs, qe in reversed(list(zip(bounds[:-1], bounds[1:], strict=True))):
            lg = sel.indexer_logits_prefill(
                fx.q8[qs:qe], fx.w_eff[qs:qe], fx.k8, fx.ksc, fx.ks[qs:qe], fx.ke[qs:qe]
            )
            shards[qs] = dsa_topk_prefill(
                lg, fx.cu, contract=fx.contract, query_start=qs, query_end=qe, impl=self.impl
            )
        rebuilt = torch.cat([shards[k] for k in sorted(shards)])
        return _merge({"query_shards": self._cmp(self.idx_train, rebuilt, attn=self.attn)})

    def C2(self):
        fx = self.fx
        parts = {}
        again = select_prefill(fx, logits_fp8_prefill(fx), self.impl)
        parts["training_rerun"] = self._cmp(self.idx_train, again)
        roll2 = rollout_indices(fx)
        parts["rollout_rerun"] = self._cmp(self.roll.indices, roll2.indices)
        shapes = {}
        for th in (256, 512, 1024):
            local = dsa_topk_select(
                self.s_fp8, fx.ks, fx.ke, contract=fx.contract, impl=self.impl, threads=th
            )
            shapes[th] = to_global_indices(local, fx.ks)
        for th, idx in shapes.items():
            parts[f"launch_threads_{th}"] = self._cmp(self.idx_train, idx)
        out = reference_sparse_attention(fx.aq, fx.akv, self.idx_train)
        parts["attention_rerun"] = {
            **self._cmp(self.idx_train, self.idx_train),
            **_output_stats(self.attn(self.idx_train), out, None),
        }
        parts["attention_rerun"]["bitwise_equal"] = parts["attention_rerun"]["out_bitwise_equal"]
        return _merge(parts)

    def run(self, rows: tuple[str, ...] = ROW_IDS) -> dict[str, dict[str, Any]]:
        unknown = [r for r in rows if r not in ROW_IDS]
        if unknown:
            raise ValueError(f"unknown ablation rows {unknown}; known: {ROW_IDS}")
        return {r: getattr(self, r)() for r in rows}


def run_ablation(
    cfg: AblationConfig | None = None,
    layouts: tuple[str, ...] | None = None,
    rows: tuple[str, ...] = ROW_IDS,
    impl: str = "cuda",
) -> dict[str, dict[str, Any]]:
    """``{layout: {"meta": ..., "rows": {row_id: report}}}``; fails closed without DeepGEMM."""
    ok, why = harness_available()
    if not ok:
        raise RuntimeError(why)
    cfg = cfg or AblationConfig()
    cfg.validate()
    out = {}
    for name in layouts or tuple(cfg.layouts):
        if name not in cfg.layouts:
            raise ValueError(f"unknown layout {name!r}")
        run = Ablation(build_fixture(cfg, name), impl)
        out[name] = {"meta": run.meta(), "rows": run.run(rows)}
        del run
        torch.cuda.empty_cache()
    return out


def check_row(row_id: str, rep: dict[str, Any], meta: dict[str, Any]) -> list[str]:
    """Problems of one row against its required signature (empty list = as required)."""
    bad = []
    if row_id in ("A0", "C0", "C1", "C2"):
        if not rep["bitwise_equal"]:
            bad.append("indices differ")
        if rep.get("out_max_abs", 0.0) != 0.0:
            bad.append(f"downstream output differs (max_abs {rep['out_max_abs']:.3g})")
        return bad
    if rep["first_divergent_token"] is None and row_id in ("A1", "A2", "A4"):
        return [f"{row_id}: no divergence found; the fixture does not expose this factor"]
    if row_id in ("A1", "A2") and meta["selectable_queries"] == 0:
        bad.append("no query has more than top_k visible keys")
    if row_id == "A1" and rep["set_diff_frac"] <= 0:
        bad.append("A1 expects set differences")
    if row_id == "A2" and rep["set_diff_frac_selectable"] <= 0:
        bad.append("A2 expects set differences on selectable queries")
    if row_id == "A4":
        if rep["set_diff_frac"] != 0:
            bad.append("A4 must keep the same set")
        if rep["order_diff_frac"] <= 0:
            bad.append("A4 expects order differences")
    if row_id in ("A1", "A2", "A4") and rep.get("out_max_abs", 0.0) <= 0:
        bad.append("expected a nonzero downstream difference")
    return bad
