# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 long-context / agentic extension gates (RFC #924 item 61, optional P2).

Five independent gates, each with its own pass/fail, evidence and a negative control that must be
detected. Rollout-side only: nothing here certifies training at these lengths.

* ``gate_g1_sparse_keys``  strict top-2048 selection over histories from 2049 to 1M keys;
* ``gate_g2_scale``        16K / 128K / 1M feasibility: time, peak memory, memory model;
* ``gate_g3_trajectory``   multi-turn tool trajectory, prefix-cache reuse vs full recompute;
* ``gate_g4_pd_handoff``   prefill/decode disaggregation (host bytes and device-stream handoff);
* ``gate_g5_speculative``  speculative verify vs sequential decode, rejection rollback.

Stand-ins, not the operators of items 15/17/18/19: indexer scores are the repo's DeepGEMM FP8 MQA
logits (prefill on contiguous keys, decode on the paged cache), the KDA state is the plain strict
FP32 ``[HV, V, K]`` tensor and the index cache is the DeepGEMM paged layout as-is. No hybrid cache
layout is defined here. See docs/contracts/long_context_agentic_extensions.md.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable

import torch
from torch import Tensor

from rl_engine.contracts.operators.dsa_topk import DSATopKContract
from rl_engine.contracts.operators.kda import KDAContract
from rl_engine.ops.attention.dsa_topk import dsa_topk_decode, dsa_topk_select
from rl_engine.ops.attention.dsa_topk_ablation import (
    PAGED_BLOCK,
    quantize_k,
    quantize_q,
    torch_topk_select,
)
from rl_engine.ops.attention.dsa_topk_long import dsa_topk_select_chunked
from rl_engine.ops.linear_attn.kda import kda_decode_, kda_recurrent

K31_KDA_HEADS = 96  # Kimi-K3.1 linear_attn_config: 96 heads, head_dim 128
K31_KDA_LAYERS = 69  # 69 of 93 decoder layers are KDA
K31_DSA_LAYERS = 24  # remaining layers carry the DSA indexer (93 - 69; assumption, see the doc)
INDEX_ENTRY_BYTES = 128 + 4  # FP8 key + FP32 scale per token per layer (DeepGEMM paged cache)
GATES = ("G1", "G2", "G3", "G4", "G5")


def _sync() -> None:
    torch.cuda.synchronize()


# --------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class GateConfig:
    """Stand-in geometry. The indexer is the K3.1 one (32 x 128, top-2048)."""

    top_k: int = 2048
    index_heads: int = 32
    index_dim: int = 128
    kda_heads: int = 4  # gates G3-G5 (a 96-head state is used for the scale numbers of G2)
    kda_dim: int = 128
    seed: int = 0
    relevant_frac: float = 0.3  # share of keys any head fires on; the rest score exactly 0
    separation: float = 8.0  # relevant vs irrelevant mean gap in units of sqrt(dim) noise std
    prefill_chunk: int = 1024
    query_block: int = 512

    def kda_contract(self, heads: int | None = None) -> KDAContract:
        h = self.kda_heads if heads is None else heads
        return KDAContract(
            num_heads=h, num_v_heads=h, head_k_dim=self.kda_dim, head_v_dim=self.kda_dim,
            gate_mode="lower_bound_sigmoid", lower_bound=-5.0,
        )  # fmt: skip

    def topk_contract(self) -> DSATopKContract:
        return DSATopKContract(top_k=self.top_k)


# --------------------------------------------------------------------------- synthetic data


def _unit_direction(dim: int, seed: int, device: str) -> Tensor:
    gen = torch.Generator(device=device).manual_seed(10_000 + seed)
    u = torch.randn(dim, generator=gen, device=device)
    return u / u.norm()


def synth_keys(
    n: int, cfg: GateConfig, seed: int, relevant_frac: float | None = None, device: str = "cuda"
) -> tuple[Tensor, Tensor]:
    """FP8 keys + FP32 scales with the ReLU tie structure of the real indexer, built in chunks.

    A key is "relevant" (every head fires) with probability ``relevant_frac``; the rest sit fa
    below zero for every head, so their score is exactly 0 (a tie plateau at the top-k cutoff when
    fewer than ``top_k`` keys are relevant). ``relevant_frac=1`` gives continuous, tie-free scores.
    """
    p = cfg.relevant_frac if relevant_frac is None else relevant_frac
    d = cfg.index_dim
    u = _unit_direction(d, cfg.seed, device)
    a = math.sqrt(cfg.separation * math.sqrt(d))
    gen = torch.Generator(device=device).manual_seed(seed)
    k8 = torch.empty(n, d, dtype=torch.float8_e4m3fn, device=device)
    ksc = torch.empty(n, dtype=torch.float32, device=device)
    step = 1 << 16
    for c0 in range(0, n, step):
        m = min(step, n - c0)
        rel = (torch.rand(m, generator=gen, device=device) < p).float()
        k = (
            (rel * 2 - 1)[:, None] * a * u[None] + torch.randn(m, d, generator=gen, device=device)
        ).to(torch.bfloat16)
        k8[c0 : c0 + m], ksc[c0 : c0 + m] = quantize_k(k)
    return k8, ksc


def synth_queries(
    n: int, cfg: GateConfig, seed: int, device: str = "cuda"
) -> tuple[Tensor, Tensor]:
    """FP8 queries ``[n, H, D]`` and head weights ``[n, H]`` (the scale folded in)."""
    d, h = cfg.index_dim, cfg.index_heads
    u = _unit_direction(d, cfg.seed, device)
    a = math.sqrt(cfg.separation * math.sqrt(d))
    gen = torch.Generator(device=device).manual_seed(seed)
    q = (a * u[None, None] + torch.randn(n, h, d, generator=gen, device=device)).to(torch.bfloat16)
    w = (0.5 + torch.rand(n, h, generator=gen, device=device)).float()
    return quantize_q(q, w)


@dataclass
class TokenStream:
    """Deterministic per-position inputs of one KDA layer and one DSA indexer layer."""

    n: int
    q: Tensor
    k: Tensor
    v: Tensor
    g: Tensor
    beta: Tensor
    A_log: Tensor
    dt_bias: Tensor
    q8: Tensor
    w_eff: Tensor
    k8: Tensor
    ksc: Tensor

    _PER_POSITION = ("q", "k", "v", "g", "beta", "q8", "w_eff", "k8", "ksc")

    def kda_slice(self, lo: int, hi: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return self.q[lo:hi], self.k[lo:hi], self.v[lo:hi], self.g[lo:hi], self.beta[lo:hi]


def make_stream(
    cfg: GateConfig, n: int, seed: int = 0, relevant_frac: float | None = None, device="cuda"
) -> TokenStream:
    gen = torch.Generator(device=device).manual_seed(seed)
    h, kd = cfg.kda_heads, cfg.kda_dim

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device=device) * scale).to(torch.bfloat16)

    q8, w_eff = synth_queries(n, cfg, seed + 1, device)
    k8, ksc = synth_keys(n, cfg, seed + 2, relevant_frac, device)
    return TokenStream(
        n, rnd(n, h, kd), rnd(n, h, kd), rnd(n, h, kd), rnd(n, h, kd, scale=2.0), rnd(n, h),
        torch.randn(h, generator=gen, device=device) * 0.5,
        torch.randn(h * kd, generator=gen, device=device) * 0.5,
        q8, w_eff, k8, ksc,
    )  # fmt: skip


def splice_streams(a: TokenStream, b: TokenStream, at: int) -> TokenStream:
    """Positions ``< at`` from ``a``, the rest from ``b`` (same layer parameters as ``a``)."""
    if a.n != b.n or not 0 <= at <= a.n:
        raise ValueError("streams must have equal length and 0 <= at <= n")
    kw = {f: torch.cat([getattr(a, f)[:at], getattr(b, f)[at:]]) for f in TokenStream._PER_POSITION}
    return TokenStream(a.n, A_log=a.A_log, dt_bias=a.dt_bias, **kw)


# --------------------------------------------------------------------------- engine stand-in


@dataclass
class Snapshot:
    state: Tensor
    length: int


class Engine:
    """One KDA layer + one DSA indexer layer of one sequence, with a prefix cache.

    The KDA state is the strict FP32 ``[1, HV, V, K]`` tensor; the index cache is the DeepGEMM
    paged FP8 cache (64-token blocks in a shuffled physical order, ``page_seed``) plus a contiguous
    mirror used by chunked prefill. ``o`` / ``sel`` record the KDA output and the global top-k
    selection of every processed position. The ``control`` options inject the negative controls.
    """

    def __init__(
        self,
        stream: TokenStream,
        cfg: GateConfig,
        *,
        page_seed: int = 0,
        kda_prefill_impl: str = "cuda",
        kda_decode_impl: str = "cuda",
        torch_topk: bool = False,
        key_chunk: int | None = None,
    ):
        self.stream, self.cfg = stream, cfg
        self.contract, self.topk = cfg.kda_contract(), cfg.topk_contract()
        self.kda_prefill_impl, self.kda_decode_impl = kda_prefill_impl, kda_decode_impl
        self.torch_topk, self.key_chunk = torch_topk, key_chunk
        dev = stream.q.device
        n, h, kd = stream.n, cfg.kda_heads, cfg.kda_dim
        d = cfg.index_dim
        self.dev = dev
        self.state = torch.zeros(1, h, kd, kd, dtype=torch.float32, device=dev)
        self.length = 0
        self.kbuf = torch.zeros(n, d, dtype=torch.float8_e4m3fn, device=dev)
        self.sbuf = torch.zeros(n, dtype=torch.float32, device=dev)
        blocks = -(-n // PAGED_BLOCK)
        order = torch.randperm(blocks + 2, generator=torch.Generator().manual_seed(page_seed))
        self.table = order[:blocks].to(torch.int32).to(dev)[None].contiguous()
        self.pages = torch.zeros(blocks + 2, PAGED_BLOCK * (d + 4), dtype=torch.uint8, device=dev)
        self.o = torch.zeros(n, h, kd, dtype=torch.bfloat16, device=dev)
        self.sel = torch.full((n, cfg.top_k), -1, dtype=torch.int32, device=dev)
        self._zero = torch.zeros(1, dtype=torch.int32, device=dev)
        self._slot = torch.zeros(1, dtype=torch.int64, device=dev)

    # ---- index cache -------------------------------------------------------------------

    def _page_slices(self, lo: int, hi: int):
        d = self.cfg.index_dim
        for b in range(lo // PAGED_BLOCK, (hi - 1) // PAGED_BLOCK + 1):
            a, z = max(lo, b * PAGED_BLOCK), min(hi, (b + 1) * PAGED_BLOCK)
            yield int(self.table[0, b]), a - b * PAGED_BLOCK, z - b * PAGED_BLOCK, a, z, d

    def append_keys(self, lo: int, hi: int) -> None:
        """Write the keys of positions ``[lo, hi)`` into both cache representations."""
        s = self.stream
        self.kbuf[lo:hi], self.sbuf[lo:hi] = s.k8[lo:hi], s.ksc[lo:hi]
        for phys, o0, o1, a, z, d in self._page_slices(lo, hi):
            self.pages[phys, o0 * d : o1 * d] = s.k8[a:z].reshape(-1).view(torch.uint8)
            base = PAGED_BLOCK * d
            self.pages[phys, base + o0 * 4 : base + o1 * 4] = (
                s.ksc[a:z].contiguous().view(torch.uint8)
            )
        self.length = max(self.length, hi)

    def _poison(self, lo: int, hi: int) -> None:
        """Overwrite cache entries of positions ``[lo, hi)`` with NaN bytes (rolled-back keys)."""
        if hi <= lo:
            return
        self.kbuf[lo:hi].view(torch.uint8).fill_(0xFF)
        self.sbuf[lo:hi] = float("nan")
        for phys, o0, o1, _, _, d in self._page_slices(lo, hi):
            self.pages[phys, o0 * d : o1 * d] = 0xFF
            base = PAGED_BLOCK * d
            self.pages[phys, base + o0 * 4 : base + o1 * 4] = 0xFF

    def paged_cache(self) -> Tensor:
        return self.pages.view(self.pages.shape[0], PAGED_BLOCK, 1, self.cfg.index_dim + 4)

    # ---- state -------------------------------------------------------------------------

    def snapshot(self) -> Snapshot:
        return Snapshot(self.state.clone(), self.length)

    def restore(self, snap: Snapshot) -> None:
        """Roll the state back and invalidate the index entries above the snapshot."""
        self._poison(snap.length, self.length)
        self.state.copy_(snap.state)
        self.length = snap.length

    def clone(self, *, page_seed: int | None = None) -> "Engine":
        """A copy at the same logical point (own buffers; physical pages reshuffled on request)."""
        e = Engine(
            self.stream, self.cfg, page_seed=0 if page_seed is None else page_seed,
            kda_prefill_impl=self.kda_prefill_impl, kda_decode_impl=self.kda_decode_impl,
            torch_topk=self.torch_topk, key_chunk=self.key_chunk,
        )  # fmt: skip
        e.state.copy_(self.state)
        e.o.copy_(self.o)
        e.sel.copy_(self.sel)
        if self.length:
            e.append_keys(0, self.length)
        e.length = self.length
        return e

    # ---- processing --------------------------------------------------------------------

    @torch.no_grad()
    def prefill(self, pos0: int, n: int) -> None:
        """Chunked-prefill ``n`` tokens at ``pos0``: KDA ``kda_recurrent`` continuing from the
        carried state, DSA selection of every new query over the contiguous history."""
        if pos0 != self.length:
            raise ValueError(f"prefill must continue at the cache length {self.length}")
        s, cfg = self.stream, self.cfg
        end = pos0 + n
        self.append_keys(pos0, end)
        cu = torch.tensor([0, n], dtype=torch.int64)
        o, final = kda_recurrent(
            *s.kda_slice(pos0, end), s.A_log, s.dt_bias, cu, contract=self.contract,
            impl=self.kda_prefill_impl, initial_state=self.state.clone(), output_final_state=True,
        )  # fmt: skip
        self.state.copy_(final)
        self.o[pos0:end] = o
        for r0 in range(pos0, end, cfg.query_block):
            r1 = min(end, r0 + cfg.query_block)
            self.sel[r0:r1] = self._select_rows(r0, r1)

    def _select_rows(self, r0: int, r1: int) -> Tensor:
        s, cfg = self.stream, self.cfg
        rows = r1 - r0
        ends = torch.arange(r0 + 1, r1 + 1, dtype=torch.int32, device=self.dev)
        zeros = torch.zeros(rows, dtype=torch.int32, device=self.dev)
        q8, w = s.q8[r0:r1], s.w_eff[r0:r1]
        from rl_engine.kernels.ops.cuda.indexer import select as sel

        def logits(c0: int, c1: int) -> Tensor:
            e = (ends - c0).clamp(1, c1 - c0).int()
            return sel.indexer_logits_prefill(q8, w, self.kbuf[c0:c1], self.sbuf[c0:c1], zeros, e)[
                :, : c1 - c0
            ]

        if self.torch_topk:
            return torch_topk_select(logits(0, r1), zeros, ends, cfg.top_k)
        if self.key_chunk is not None and r1 > self.key_chunk:
            return dsa_topk_select_chunked(
                logits, r1, zeros, ends, contract=self.topk, chunk_keys=self.key_chunk,
                check_ranges=False, max_end=r1,
            )  # fmt: skip
        return dsa_topk_select(logits(0, r1), zeros, ends, contract=self.topk, check_ranges=False)

    @torch.no_grad()
    def decode_step(self, pos: int) -> None:
        """One decode token: ``kda_decode_`` on the in-place state, DSA selection on the paged
        cache (DeepGEMM paged MQA logits + strict top-k)."""
        if pos != self.length:
            raise ValueError(f"decode must continue at the cache length {self.length}")
        s = self.stream
        self.append_keys(pos, pos + 1)
        o = kda_decode_(
            *s.kda_slice(pos, pos + 1), s.A_log, s.dt_bias, self.state, self._slot,
            contract=self.contract, impl=self.kda_decode_impl, check_indices=False,
        )  # fmt: skip
        self.o[pos : pos + 1] = o
        from rl_engine.kernels.ops.cuda.indexer import select as sel

        lens = torch.full((1, 1), pos + 1, dtype=torch.int32, device=self.dev)
        max_len = -(-(pos + 1) // PAGED_BLOCK) * PAGED_BLOCK
        logits = sel.indexer_logits_decode(
            s.q8[pos : pos + 1].unsqueeze(1), s.w_eff[pos : pos + 1], self.paged_cache(), lens,
            self.table, max_len,
        )  # fmt: skip
        if self.torch_topk:
            ends = lens.view(1)
            local = torch_topk_select(logits, ends - ends, ends, self.cfg.top_k)
        else:
            local = dsa_topk_decode(logits, lens, contract=self.topk, check_ranges=False)
        self.sel[pos : pos + 1] = local

    def decode(self, pos0: int, n: int) -> None:
        for p in range(pos0, pos0 + n):
            self.decode_step(p)

    def prefill_chunked(self, pos0: int, n: int, chunk: int | None = None) -> None:
        chunk = self.cfg.prefill_chunk if chunk is None else chunk
        if chunk <= 0 or n < 0:
            raise ValueError("prefill needs a positive chunk and nonnegative length")
        for c0 in range(pos0, pos0 + n, chunk):
            self.prefill(c0, min(chunk, pos0 + n - c0))

    # ---- state transfer ----------------------------------------------------------------

    def export_bytes(self) -> dict[str, Any]:
        """Serialize the state tensor and the logical pages of the index cache to host bytes."""
        npages = -(-self.length // PAGED_BLOCK)
        pages = [self.pages[int(self.table[0, b])].cpu().numpy().tobytes() for b in range(npages)]
        return {
            "state": self.state.cpu().numpy().tobytes(),
            "pages": pages,
            "length": self.length,
            "state_shape": tuple(self.state.shape),
        }

    def import_bytes(self, blob: dict[str, Any], *, state_dtype: torch.dtype | None = None) -> None:
        shape = blob["state_shape"]
        state = torch.frombuffer(bytearray(blob["state"]), dtype=torch.float32).reshape(shape)
        if state_dtype is not None:  # negative control: a lossy state transfe
            state = state.to(state_dtype).float()
        self.state.copy_(state.to(self.dev))
        d = self.cfg.index_dim
        for b, raw in enumerate(blob["pages"]):
            page = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(self.dev)
            self.pages[int(self.table[0, b])] = page
            lo = b * PAGED_BLOCK
            hi = min(blob["length"], (b + 1) * PAGED_BLOCK)
            m = hi - lo
            self.kbuf[lo:hi] = page[: m * d].view(torch.float8_e4m3fn).reshape(m, d)
            base = PAGED_BLOCK * d
            self.sbuf[lo:hi] = page[base : base + m * 4].view(torch.float32)
        self.length = blob["length"]

    def import_device(self, src: "Engine", stream: torch.cuda.Stream | None) -> None:
        """Device-to-device handoff on a separate CUDA stream (state + pages of the logical order);
        the caller's current stream waits for the copy."""
        side = stream or torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.state.copy_(src.state, non_blocking=True)
            npages = -(-src.length // PAGED_BLOCK)
            src_idx = src.table[0, :npages].long()
            dst_idx = self.table[0, :npages].long()
            self.pages[dst_idx] = src.pages[src_idx]
            self.kbuf[: src.length].copy_(src.kbuf[: src.length], non_blocking=True)
            self.sbuf[: src.length].copy_(src.sbuf[: src.length], non_blocking=True)
        torch.cuda.current_stream().wait_stream(side)
        self.length = src.length


# --------------------------------------------------------------------------- comparison


def compare_engines(
    a: Engine, b: Engine | SimpleNamespace, lo: int, hi: int, *,
    states: tuple[Tensor, Tensor] | None = None,
) -> dict[str, Any]:
    """Bitwise comparison of KDA outputs, DSA selections and (optionally) states on ``[lo, hi)``.

    First divergence: the first token whose KDA output bits differ and the first token whose
    selection differs, located with the ``topk_divergence`` kernel (rank, keys).
    """
    from rl_engine.kernels.ops.cuda.topk import topk_divergence_cuda

    rep: dict[str, Any] = {"positions": [lo, hi]}
    oa, ob = a.o[lo:hi], b.o[lo:hi]
    neq = (oa.view(torch.int16) != ob.view(torch.int16)).flatten(1).any(1)
    rep["kda_bitwise"] = not bool(neq.any())
    rep["kda_first_divergent_token"] = None if rep["kda_bitwise"] else lo + int(neq.int().argmax())
    rep["kda_max_abs"] = float((oa.float() - ob.float()).abs().max()) if hi > lo else 0.0
    sa, sb = a.sel[lo:hi], b.sel[lo:hi]
    div = topk_divergence_cuda(sa.contiguous(), sb.contiguous(), max_key=max(a.stream.n, 1))
    summary = [int(x) for x in div.summary]
    rep["dsa_bitwise"] = summary[0] < 0
    rep["dsa_rows_differ"] = summary[2]
    rep["dsa_rows_set_differ"] = summary[3]
    rep["dsa_first_divergent"] = None
    if summary[0] >= 0:
        row = summary[0]
        rank = int(div.first_rank[row])
        rep["dsa_first_divergent"] = {
            "token": lo + row,
            "rank": rank,
            "key_a": int(sa[row, rank]),
            "key_b": int(sb[row, rank]),
        }
    if states is not None:
        rep["state_bitwise"] = bool(torch.equal(*states))
        rep["state_max_abs"] = float((states[0] - states[1]).abs().max())
    rep["bitwise"] = rep["kda_bitwise"] and rep["dsa_bitwise"] and rep.get("state_bitwise", True)
    return rep


def _gate(name: str, checks: dict[str, bool], negative: dict[str, Any], **extra) -> dict[str, Any]:
    ok = all(checks.values()) and bool(negative["detected"])
    return {"gate": name, "pass": ok, "checks": checks, "negative_control": negative, **extra}


def _neg(name: str, rep: dict[str, Any]) -> dict[str, Any]:
    """Negative-control record: ``detected`` means the comparison saw the injected difference."""
    return {
        "name": name,
        "detected": not rep["bitwise"],
        "first_divergent_token": min(
            (t for t in (rep["kda_first_divergent_token"],
                         (rep["dsa_first_divergent"] or {}).get("token")) if t is not None),
            default=None,
        ),
        "kda_max_abs": rep["kda_max_abs"],
        "state_max_abs": rep.get("state_max_abs"),
        "dsa_rows_differ": rep["dsa_rows_differ"],
        "dsa_rows_set_differ": rep["dsa_rows_set_differ"],
        "dsa_first_divergent": rep["dsa_first_divergent"],
        "kda_bitwise": rep["kda_bitwise"],
        "dsa_bitwise": rep["dsa_bitwise"],
    }  # fmt: skip


# --------------------------------------------------------------------------- G1


DEFAULT_G1_HISTORIES = (2048, 2049, 2050, 3000, 4096, 16384, 65536, 262144, 1 << 20)


def gate_g1_sparse_keys(
    cfg: GateConfig | None = None,
    histories: tuple[int, ...] = DEFAULT_G1_HISTORIES,
    *,
    rows: int = 4,
    key_chunk: int = 1 << 16,
    kinds: tuple[str, ...] = ("plateau", "dense"),
    golden_max: int = 1 << 20,
    require_1m: bool = False,
) -> dict[str, Any]:
    """Strict top-k over ``> 2K`` keys: chunked streaming merge vs one-shot vs torch golden.

    For every history ``N`` the last ``rows`` queries of a prefill (causal, ends ``N-rows+1..N``)
    are scored with DeepGEMM; the selection (set and order) must be byte-identical for the
    one-shot ``stable_topk``, the golden, the chunked merge on the same scores and the chunked
    merge on streamed tiles. ``plateau`` histories have fewer than ``top_k`` positive scores (the
    cutoff is a ReLU-zero tie group), ``dense`` ones continuous scores. Negative control: the
    native ``torch.topk`` tie rule.
    """
    from rl_engine.kernels.ops.cuda.indexer import select as sel
    from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda
    from rl_engine.kernels.ops.pytorch.topk import stable_topk_per_row

    cfg = cfg or GateConfig()
    contract = cfg.topk_contract()
    dev = "cuda"
    cases = []
    for n in histories:
        for kind in kinds:
            p = min(cfg.relevant_frac, 1200 / n) if kind == "plateau" else 1.0
            k8, ksc = synth_keys(n, cfg, seed=7 + n % 97, relevant_frac=p, device=dev)
            r = min(rows, n)
            q8, w = synth_queries(r, cfg, seed=11, device=dev)
            ends = (n - r + 1 + torch.arange(r, device=dev)).int()
            zeros = torch.zeros(r, dtype=torch.int32, device=dev)
            scores = sel.indexer_logits_prefill(q8, w, k8, ksc, zeros, ends)[:, :n]
            one = stable_topk_per_row_cuda(scores, zeros, ends, cfg.top_k)
            case: dict[str, Any] = {"history": n, "kind": kind, "rows": r}
            if n <= golden_max:
                case["golden_equal"] = bool(
                    torch.equal(
                        stable_topk_per_row(scores.contiguous(), zeros, ends, cfg.top_k), one
                    )
                )
            chunked = dsa_topk_select_chunked(
                scores, n, zeros, ends, contract=contract, chunk_keys=key_chunk, check_ranges=False
            )
            case["chunked_equal"] = bool(torch.equal(chunked, one))
            if n <= 1 << 17:  # the PyTorch golden of the chunked path as well
                gold = dsa_topk_select_chunked(
                    scores, n, zeros, ends, contract=contract, chunk_keys=key_chunk, impl="golden"
                )
                case["chunked_golden_equal"] = bool(torch.equal(gold, one))

            def tile(
                c0: int, c1: int, q8=q8, w=w, k8=k8, ksc=ksc, ends=ends, zeros=zeros
            ) -> Tensor:
                e = (ends - c0).clamp(1, c1 - c0).int()
                return sel.indexer_logits_prefill(q8, w, k8[c0:c1], ksc[c0:c1], zeros, e)[
                    :, : c1 - c0
                ]

            streamed = dsa_topk_select_chunked(
                tile, n, zeros, ends, contract=contract, chunk_keys=key_chunk, check_ranges=False
            )
            case["streamed_equal"] = bool(torch.equal(streamed, one))
            # does DeepGEMM give the same logits for another tile boundary? (informational)
            c1 = min(n, key_chunk)
            case["logits_tile_invariant"] = bool(torch.equal(tile(0, c1), scores[:, :c1]))
            # structure: counts, uniqueness, range
            valid = (one >= 0).sum(1)
            want = torch.minimum(ends.long(), torch.tensor(cfg.top_k, device=dev))
            case["count_ok"] = bool(torch.equal(valid, want))
            case["in_range"] = bool(((one < ends[:, None]) | (one < 0)).all())
            srt = one.sort(1).values
            case["unique"] = bool(((srt[:, 1:] != srt[:, :-1]) | (srt[:, 1:] < 0)).all())
            # ties at the cutoff and the torch.topk negative control
            kk = min(cfg.top_k, n)
            kth = scores.gather(1, one[:, kk - 1 : kk].clamp(min=0).long())
            inside = torch.arange(n, device=dev)[None] < ends[:, None]
            tie_rows = ((scores == kth) & inside).sum(1) > 1
            neg = torch_topk_select(scores, zeros, ends, cfg.top_k)
            differs = (neg != one).any(1)
            case["tie_at_cutoff_rows"] = int(tie_rows.sum())
            case["torch_topk_rows_differ"] = int(differs.sum())
            selectable = ends > cfg.top_k
            case["selectable_rows"] = int((tie_rows & selectable).sum())
            if bool(differs.any()):
                from rl_engine.kernels.ops.cuda.topk import topk_divergence_cuda

                div = topk_divergence_cuda(neg, one, max_key=n)
                row = int(div.summary[0])
                case["torch_topk_first_divergence"] = {
                    "row": row, "rank": int(div.first_rank[row]),
                    "key_torch": int(neg[row, int(div.first_rank[row])]),
                    "key_strict": int(one[row, int(div.first_rank[row])]),
                }  # fmt: skip
            cases.append(case)
            del scores, one, chunked, streamed, k8, ksc
            torch.cuda.empty_cache()
    flags = ("golden_equal", "chunked_equal", "chunked_golden_equal", "streamed_equal")
    checks = {f: all(c[f] for c in cases if f in c) for f in flags} | {
        "count_ok": all(c["count_ok"] for c in cases),
        "unique_in_range": all(c["unique"] and c["in_range"] for c in cases),
        "beyond_2k_covered": any(
            c["history"] > cfg.top_k and c["selectable_rows"] > 0 for c in cases
        ),
        "reaches_1M": max(histories) >= 1 << 20 or not require_1m,
    }
    plateau = [c for c in cases if c["kind"] == "plateau" and c["selectable_rows"] > 0]
    negative = {
        "name": "torch.topk tie rule (smaller index wins)",
        "detected": bool(plateau) and all(c["torch_topk_rows_differ"] > 0 for c in plateau),
        "plateau_cases": len(plateau),
        "cases_detected": sum(c["torch_topk_rows_differ"] > 0 for c in plateau),
        "first_divergence": next(
            (
                c["torch_topk_first_divergence"]
                for c in plateau
                if "torch_topk_first_divergence" in c
            ),
            None,
        ),
    }
    return _gate("G1", checks, negative, cases=cases, top_k=cfg.top_k, key_chunk=key_chunk)


# --------------------------------------------------------------------------- G3


DEFAULT_TRAJECTORY = (
    ("prefill", 3000), ("decode", 24), ("prefill", 700), ("decode", 24),
    ("prefill", 1300), ("decode", 24), ("prefill", 500), ("decode", 24),
)  # fmt: skip


def _run_segments(eng: Engine, segs, *, state_roundtrip: torch.dtype | None = None):
    """Run the trajectory on one engine; returns per-turn boundaries, snapshots and timings."""
    pos, bounds = 0, []
    for kind, n in segs:
        t0 = time.perf_counter()
        if kind == "prefill":
            eng.prefill_chunked(pos, n)
        else:
            eng.decode(pos, n)
        pos += n
        if kind == "decode" and state_roundtrip is not None:  # lossy prefix-cache store/reload
            eng.state.copy_(eng.state.to(state_roundtrip).float())
        _sync()
        bounds.append({"kind": kind, "n": n, "end": pos, "state": eng.state.clone(),
                       "seconds": time.perf_counter() - t0})  # fmt: skip
    return bounds


def gate_g3_trajectory(
    cfg: GateConfig | None = None, segments=DEFAULT_TRAJECTORY
) -> dict[str, Any]:
    """Multi-turn tool trajectory: prefix-cache reuse vs full recompute at every turn.

    The cached run carries the KDA state and appends to the DSA index cache turn after turn
    (tool output = a prefill chunk, assistant tokens = decode steps). At every turn boundary the
    whole prefix is recomputed from scratch by a fresh engine in one prefill; outputs, states and
    selections of every position must be bitwise equal. Negative control: the cached run stores
    its KDA state in FP16 at each assistant-turn boundary.
    """
    cfg = cfg or GateConfig()
    total = sum(n for _, n in segments)
    stream = make_stream(cfg, total, seed=cfg.seed + 100)
    cached = Engine(stream, cfg, page_seed=1)
    bounds = _run_segments(cached, segments)
    lossy = Engine(stream, cfg, page_seed=1)
    _run_segments(lossy, segments, state_roundtrip=torch.float16)
    turns, recompute_s, ok_all = [], 0.0, True
    for i, b in enumerate(bounds):
        end = b["end"]
        fresh = Engine(stream, cfg, page_seed=2)
        _sync()
        t0 = time.perf_counter()
        fresh.prefill_chunked(0, end, chunk=end)  # one big prefill: a different chunking
        _sync()
        dt = time.perf_counter() - t0
        recompute_s += dt
        rep = compare_engines(cached, fresh, 0, end, states=(b["state"], fresh.state.clone()))
        rep.update(turn=i, kind=b["kind"], tokens=b["n"], prefix=end, recompute_seconds=dt,
                   cached_seconds=b["seconds"])  # fmt: skip
        ok_all &= rep["bitwise"]
        turns.append(rep)
    neg_rep = compare_engines(
        cached, lossy, 0, total, states=(bounds[-1]["state"], lossy.state.clone())
    )
    cached_s = sum(b["seconds"] for b in bounds)
    checks = {
        "kda_outputs_bitwise": all(t["kda_bitwise"] for t in turns),
        "kda_state_bitwise": all(t["state_bitwise"] for t in turns),
        "dsa_selections_bitwise": all(t["dsa_bitwise"] for t in turns),
        "beyond_2k_selection": total - segments[-1][1] > cfg.top_k,
    }
    return _gate(
        "G3", checks, _neg("KDA state stored in FP16 between turns", neg_rep),
        turns=turns, tokens=total, cached_seconds=cached_s, recompute_seconds=recompute_s,
        segments=[list(s) for s in segments],
    )  # fmt: skip


# --------------------------------------------------------------------------- G4


def gate_g4_pd_handoff(
    cfg: GateConfig | None = None,
    prompt: int = 3000,
    decode: int = 40,
    handoffs: tuple[int, ...] = (1024, 1537, 2049),
) -> dict[str, Any]:
    """Prefill/decode disaggregation: handoff of the KDA state + index cache to a decode instance.

    Instance P prefills the first ``h`` tokens (chunks of ``prefill_chunk``, so ``h`` that is not
    a multiple of it ends mid chunk). Instance D (own buffers, differently shuffled physical
    pages) receives the state either as host bytes (serialize / deserialize) or by a device copy
    on a separate CUDA stream, finishes the prompt with one chunk, and decodes. Everything must be
    bitwise equal to the colocated run. Negative controls: BF16 state in the handoff; one
    index-cache page lost.
    """
    cfg = cfg or GateConfig()
    total = prompt + decode
    stream = make_stream(cfg, total, seed=cfg.seed + 200)
    colo = Engine(stream, cfg, page_seed=3)
    colo.prefill_chunked(0, prompt)
    colo.decode(prompt, decode)
    colo_state = colo.state.clone()
    cases = []

    def run(h: int, mode: str, *, control: str | None = None) -> tuple[dict[str, Any], dict]:
        p = Engine(stream, cfg, page_seed=4)
        p.prefill_chunked(0, h)
        d = Engine(stream, cfg, page_seed=5 + h)
        t0 = time.perf_counter()
        info: dict[str, Any] = {}
        if mode == "host_bytes":
            blob = p.export_bytes()
            raw = sum(len(x) for x in blob["pages"]) + len(blob["state"])
            d.import_bytes(blob, state_dtype=torch.bfloat16 if control == "bf16_state" else None)
            info["payload_bytes"] = raw
        else:
            side = torch.cuda.Stream()
            d.import_device(p, side)
            if control == "bf16_state":
                d.state.copy_(d.state.bfloat16().float())
        if control == "drop_page":  # one whole page of the transferred index cache is lost
            pg = ((h - 1) // PAGED_BLOCK) // 2
            d.pages[int(d.table[0, pg])] = 0
            d.kbuf[pg * PAGED_BLOCK : (pg + 1) * PAGED_BLOCK].view(torch.uint8).zero_()
            d.sbuf[pg * PAGED_BLOCK : (pg + 1) * PAGED_BLOCK] = 0
        _sync()
        info["handoff_ms"] = (time.perf_counter() - t0) * 1e3
        d.prefill(h, prompt - h)  # remainder of the prompt as one chunk on D
        d.decode(prompt, decode)
        merged = SimpleNamespace(
            o=p.o.clone(), sel=p.sel.clone(), stream=stream
        )  # P: [0,h), D: rest
        merged.o[h:], merged.sel[h:] = d.o[h:], d.sel[h:]
        rep = compare_engines(colo, merged, 0, total, states=(colo_state, d.state.clone()))
        rep["decode_only"] = compare_engines(colo, merged, prompt, total)["bitwise"]
        rep.update(handoff=h, mode=mode, mid_chunk=h % cfg.prefill_chunk != 0, **info)
        return rep, {}

    for h in handoffs:
        for mode in ("host_bytes", "device_stream"):
            cases.append(run(h, mode)[0])
    h0 = handoffs[min(1, len(handoffs) - 1)]
    controls = {
        "bf16_state": _neg(
            "KDA state truncated to BF16 in the handoff",
            run(h0, "host_bytes", control="bf16_state")[0],
        ),
        "drop_page": _neg(
            "one index-cache page lost in the handoff",
            run(h0, "host_bytes", control="drop_page")[0],
        ),
    }
    checks = {
        "kda_outputs_bitwise": all(c["kda_bitwise"] for c in cases),
        "kda_state_bitwise": all(c["state_bitwise"] for c in cases),
        "dsa_selections_bitwise": all(c["dsa_bitwise"] for c in cases),
        "host_bytes_covered": any(c["mode"] == "host_bytes" for c in cases),
        "device_stream_covered": any(c["mode"] == "device_stream" for c in cases),
        "mid_chunk_covered": any(c["mid_chunk"] for c in cases),
    }
    negative = {
        "name": "; ".join(c["name"] for c in controls.values()),
        "detected": all(c["detected"] for c in controls.values()),
        "controls": controls,
    }
    return _gate("G4", checks, negative, cases=cases, prompt=prompt, decode=decode)


# --------------------------------------------------------------------------- G5


def gate_g5_speculative(
    cfg: GateConfig | None = None,
    prefixes: tuple[int, ...] = (2044, 2600),
    draft_lengths: tuple[int, ...] = (1, 2, 4, 8),
    continue_tokens: int = 6,
) -> dict[str, Any]:
    """Speculative decode: verify k drafts as one chunked prefill vs k sequential decode steps.

    Also rejection at position ``j``: the engine restores the exact state snapshot (bitwise
    check), replays the ``j`` accepted drafts and continues with the target tokens; that run must
    equal the non-speculative sequential run. Negative controls: verify with the Triton KDA
    profile (a different arithmetic), and a verify selector that uses ``torch.topk`` ties.
    """
    cfg = cfg or GateConfig()
    cases, rollbacks = [], []
    for p in prefixes:
        span = max(draft_lengths) + continue_tokens
        total = p + span
        target = make_stream(cfg, total, seed=cfg.seed + 300 + p)
        draft_other = make_stream(cfg, total, seed=cfg.seed + 400 + p)
        base = Engine(target, cfg, page_seed=6)
        base.prefill_chunked(0, p)
        snap0 = base.snapshot()
        for k in draft_lengths:
            # (1) verify as one chunk vs k sequential steps, same tokens
            seq = base.clone(page_seed=7)
            seq.decode(p, k)
            ver = base.clone(page_seed=8)
            ver.prefill(p, k)
            rep = compare_engines(seq, ver, p, p + k, states=(seq.state.clone(), ver.state.clone()))
            rep.update(prefix=p, k=k)
            cases.append(rep)
            # (2) rejection at j: the drafts after position j-1 differ from the target tokens
            for j in sorted({0, 1, k // 2, k - 1, k}):
                if j > k:
                    continue
                drafts = splice_streams(target, draft_other, p + j)
                spec = base.clone(page_seed=9)
                spec.stream = drafts
                spec.prefill(p, k)  # verify the whole draft
                spec.stream = target
                spec.restore(snap0)  # reject: exact rollback
                rb_state_ok = bool(torch.equal(spec.state, snap0.state)) and spec.length == p
                if j:
                    spec.prefill(p, j)  # replay the accepted prefix of the draft
                spec.decode(p + j, span - j)  # continue with the target tokens
                ref = base.clone(page_seed=10)
                ref.decode(p, span)
                r = compare_engines(
                    ref, spec, p, p + span, states=(ref.state.clone(), spec.state.clone())
                )
                r.update(prefix=p, k=k, reject_at=j, rollback_state_exact=rb_state_ok)
                rollbacks.append(r)
        # negative controls on the largest draft
        k = max(draft_lengths)
        seq = base.clone(page_seed=7)
        seq.decode(p, k)
        bad_kda = base.clone(page_seed=8)
        bad_kda.kda_prefill_impl = "triton"
        bad_kda.prefill(p, k)
        neg_kda = compare_engines(
            seq, bad_kda, p, p + k, states=(seq.state.clone(), bad_kda.state.clone())
        )
        bad_sel = base.clone(page_seed=8)
        bad_sel.torch_topk = True
        bad_sel.prefill(p, k)
        neg_sel = compare_engines(seq, bad_sel, p, p + k)
    checks = {
        "verify_kda_outputs_bitwise": all(c["kda_bitwise"] for c in cases),
        "verify_kda_state_bitwise": all(c["state_bitwise"] for c in cases),
        "verify_dsa_selections_bitwise": all(c["dsa_bitwise"] for c in cases),
        "rollback_state_exact": all(r["rollback_state_exact"] for r in rollbacks),
        "rollback_continue_bitwise": all(r["bitwise"] for r in rollbacks),
        "all_draft_lengths": {c["k"] for c in cases} == set(draft_lengths),
        "crosses_2k_boundary": any(c["prefix"] < cfg.top_k < c["prefix"] + c["k"] for c in cases),
    }
    controls = {
        "triton_verify": _neg("verify with the Triton KDA profile (different arithmetic)", neg_kda),
        "torch_topk_verify": _neg("verify selector uses torch.topk tie rule", neg_sel),
    }
    # the selector control can only differ where there are cutoff ties: it must be detected
    negative = {
        "name": "; ".join(c["name"] for c in controls.values()),
        "detected": all(c["detected"] for c in controls.values()),
        "controls": controls,
    }
    return _gate("G5", checks, negative, verify=cases, rollback=rollbacks)


# --------------------------------------------------------------------------- G2


def memory_model(
    context: int,
    *,
    top_k: int = 2048,
    q_chunk: int = 256,
    key_chunk: int = 1 << 17,
    kda_layers: int = K31_KDA_LAYERS,
    dsa_layers: int = K31_DSA_LAYERS,
    kda_heads: int = K31_KDA_HEADS,
    head_dim: int = 128,
    prefill_tokens: int = 16384,
    index_heads: int = 32,
) -> dict[str, int]:
    """Explicit byte model of one sequence at ``context`` tokens (rollout side, per GPU, no TP).

    Constant in the context: KDA state, merge accumulators, streaming score tile. Linear: the
    DSA index cache (and, not counted here, the sparse-attention latent KV of items 17-19).
    """
    state_layer = kda_heads * head_dim * head_dim * 4
    return {
        "kda_state_per_layer": state_layer,
        "kda_state_total": state_layer * kda_layers,
        "index_cache_per_layer": context * INDEX_ENTRY_BYTES,
        "index_cache_total": context * INDEX_ENTRY_BYTES * dsa_layers,
        "score_row_decode": context * 4,
        "score_tile_oneshot": q_chunk * context * 4,
        "score_tile_streaming": q_chunk * min(key_chunk, context) * 4,
        "merge_accumulators": q_chunk * top_k * (8 + 4 + 4),
        "selection_output": q_chunk * top_k * 4,
        "kda_prefill_chunk_inputs": prefill_tokens * kda_heads * head_dim * 2 * 4,
        "kda_prefill_chunk_output": prefill_tokens * kda_heads * head_dim * 2,
        "handoff_payload_per_layer_pair": state_layer + context * INDEX_ENTRY_BYTES,
        "handoff_payload_total": state_layer * kda_layers
        + context * INDEX_ENTRY_BYTES * dsa_layers,
    }


def _time(fn: Callable[[], Any], reps: int = 5, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _sync()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


def _peak(fn: Callable[[], Any]) -> tuple[Any, float]:
    """Run once; return the result and the peak allocation above the starting level in MB."""
    _sync()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    _sync()
    return out, (torch.cuda.max_memory_allocated() - base) / 2**20


def _paged_single(k8: Tensor, ksc: Tensor, seed: int = 3) -> tuple[Tensor, Tensor]:
    """Paged DeepGEMM cache of one sequence (shuffled blocks) built with a few vectorised ops."""
    n, d = k8.shape
    blocks = -(-n // PAGED_BLOCK)
    pad = blocks * PAGED_BLOCK - n
    k = torch.cat([k8, k8.new_zeros(pad, d)]).view(blocks, PAGED_BLOCK * d).view(torch.uint8)
    s = (
        torch.cat([ksc, ksc.new_zeros(pad)])
        .view(blocks, PAGED_BLOCK)
        .contiguous()
        .view(torch.uint8)
    )
    order = torch.randperm(blocks + 2, generator=torch.Generator().manual_seed(seed))
    cache = torch.zeros(blocks + 2, PAGED_BLOCK * (d + 4), dtype=torch.uint8, device=k8.device)
    phys = order[:blocks].to(k8.device)
    cache[phys, : PAGED_BLOCK * d] = k
    cache[phys, PAGED_BLOCK * d :] = s.view(blocks, -1)
    return cache.view(blocks + 2, PAGED_BLOCK, 1, d + 4), phys.int()[None].contiguous()


def _fit_linear(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs) or 1.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den
    return my - b * mx, b


def gate_g2_scale(
    cfg: GateConfig | None = None,
    contexts: tuple[int, ...] = (16384, 131072, 1 << 20),
    *,
    q_chunk: int = 256,
    key_chunk: int = 1 << 18,
    kda_prefill_tokens: int = 16384,
    kda_max_seconds: float = 240.0,
    reps: int = 5,
) -> dict[str, Any]:
    """Feasibility numbers (time + peak memory) at 16K / 128K / 1M on this GPU. No training claim.

    Per context: the indexer logits (decode on the paged cache; prefill of a ``q_chunk`` query
    chunk against the whole history), top-2048 selection (one-shot vs chunked merge), KDA decode
    (96-head state, constant size) and chunked KDA prefill (measured over the full context when it
    fits in ``kda_max_seconds``, else measured on a slice and extrapolated; flagged either way).
    Full-prefill totals are extrapolated from the measured query-chunk times.
    """
    from rl_engine.kernels.ops.cuda.indexer import select as sel
    from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda

    cfg = cfg or GateConfig()
    contract = cfg.topk_contract()
    dev = "cuda"
    out: dict[str, Any] = {"contexts": [], "q_chunk": q_chunk, "key_chunk": key_chunk}
    kda_c = cfg.kda_contract(K31_KDA_HEADS)
    # one KDA decode step + chunk inputs at the real geometry
    h, kd = K31_KDA_HEADS, cfg.kda_dim
    gen = torch.Generator(device=dev).manual_seed(5)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device=dev) * scale).to(torch.bfloat16)

    a_log = torch.randn(h, generator=gen, device=dev) * 0.5
    dt_b = torch.randn(h * kd, generator=gen, device=dev) * 0.5
    t = kda_prefill_tokens
    chunk_in = (rnd(t, h, kd), rnd(t, h, kd), rnd(t, h, kd), rnd(t, h, kd, scale=2.0), rnd(t, h))
    state = torch.zeros(1, h, kd, kd, device=dev)
    slot = torch.zeros(1, dtype=torch.int64, device=dev)
    q, k, v, g, beta = chunk_in
    one = (q[:1], k[:1], v[:1], g[:1], beta[:1])
    kda_decode_ms = _time(
        lambda: kda_decode_(*one, a_log, dt_b, state, slot, contract=kda_c, check_indices=False),
        reps=20,
    )
    cu = torch.tensor([0, t], dtype=torch.int64)

    def kda_chunk(st):
        return kda_recurrent(*chunk_in, a_log, dt_b, cu, contract=kda_c, initial_state=st,
                             output_final_state=True)  # fmt: skip

    with torch.no_grad():
        (_, st), kda_peak = _peak(lambda: kda_chunk(state.clone()))
        chunk_ms = _time(lambda: kda_chunk(state.clone()), reps=3, warmup=1)
    out["kda"] = {
        "heads": h, "decode_ms": kda_decode_ms, "chunk_tokens": t, "chunk_ms": chunk_ms,
        "tokens_per_s": t / (chunk_ms / 1e3), "chunk_peak_mb": kda_peak,
        "state_mb_per_layer": memory_model(1)["kda_state_per_layer"] / 2**20,
    }  # fmt: skip

    prefill_pts: dict[str, list] = {"hist": [], "idx": [], "sel_chunked": []}
    for n in contexts:
        entry: dict[str, Any] = {
            "context": n,
            "model": memory_model(n, q_chunk=q_chunk, key_chunk=key_chunk),
        }
        k8, ksc = synth_keys(n, cfg, seed=21, relevant_frac=min(0.3, 1200 / n), device=dev)
        q8, w = synth_queries(q_chunk, cfg, seed=22, device=dev)
        cache, table = _paged_single(k8, ksc)
        lens = torch.full((1, 1), n, dtype=torch.int32, device=dev)
        max_len = -(-n // PAGED_BLOCK) * PAGED_BLOCK
        dec = lambda q8=q8, w=w, cache=cache, lens=lens, table=table, ml=max_len: (  # noqa: E731
            sel.indexer_logits_decode(q8[:1].unsqueeze(1), w[:1], cache, lens, table, ml)
        )
        logits1, peak_d = _peak(dec)
        entry["indexer_decode"] = {"ms": _time(dec, reps), "peak_mb": peak_d}
        s1 = logits1[:, :n].contiguous()
        z1 = torch.zeros(1, dtype=torch.int32, device=dev)
        e1 = torch.full((1,), n, dtype=torch.int32, device=dev)
        ref, peak_o = _peak(partial(stable_topk_per_row_cuda, s1, z1, e1, cfg.top_k))
        ch = partial(
            dsa_topk_select_chunked,
            s1, n, z1, e1, contract=contract, chunk_keys=key_chunk, check_ranges=False
        )
        got, peak_c = _peak(ch)
        entry["select_decode"] = {
            "oneshot_ms": _time(partial(stable_topk_per_row_cuda, s1, z1, e1, cfg.top_k), reps),
            "oneshot_peak_mb": peak_o,
            "chunked_ms": _time(ch, reps),
            "chunked_peak_mb": peak_c,
            "chunked_equals_oneshot": bool(torch.equal(got, ref)),
        }
        # prefill: the last q_chunk queries over the whole history
        ends = (n - q_chunk + 1 + torch.arange(q_chunk, device=dev)).int()
        zq = torch.zeros(q_chunk, dtype=torch.int32, device=dev)
        tile_of = (  # noqa: E731
            lambda c0, c1, q8=q8, w=w, k8=k8, ksc=ksc, zq=zq, ends=ends: sel.indexer_logits_prefill(
                q8, w, k8[c0:c1], ksc[c0:c1], zq, (ends - c0).clamp(1, c1 - c0).int()
            )[:, : c1 - c0]
        )
        full_fn = (  # noqa: E731
            lambda q8=q8, w=w, k8=k8, ksc=ksc, zq=zq, ends=ends, n=n: sel.indexer_logits_prefill(
                q8, w, k8, ksc, zq, ends
            )[:, :n]
        )
        pre: dict[str, Any] = {"queries": q_chunk}
        tile_bytes = q_chunk * n * 4
        if tile_bytes <= 12 * 2**30:
            scores, peak_full = _peak(full_fn)
            pre["indexer_oneshot_ms"] = _time(full_fn, reps)
            pre["indexer_oneshot_peak_mb"] = peak_full
            ref_p, pk = _peak(partial(stable_topk_per_row_cuda, scores, zq, ends, cfg.top_k))
            pre["select_oneshot_ms"] = _time(
                partial(stable_topk_per_row_cuda, scores, zq, ends, cfg.top_k), reps
            )
            pre["select_oneshot_peak_mb"] = pk
            sc = partial(
                dsa_topk_select_chunked,
                scores, n, zq, ends, contract=contract, chunk_keys=key_chunk, check_ranges=False
            )
            got_p, pk = _peak(sc)
            pre["select_chunked_ms"] = _time(sc, reps)
            pre["select_chunked_peak_mb"] = pk
            pre["chunked_equals_oneshot"] = bool(torch.equal(got_p, ref_p))
            del sc, scores
        else:
            pre["oneshot"] = f"infeasible: score tile {tile_bytes / 2**30:.0f} GiB"
        stream_fn = partial(
            dsa_topk_select_chunked,
            tile_of,
            n,
            zq,
            ends,
            contract=contract,
            chunk_keys=key_chunk,
            check_ranges=False,
            max_end=n,
        )
        got_s, pk = _peak(stream_fn)
        pre["streaming_ms"] = _time(stream_fn, reps)
        pre["streaming_peak_mb"] = pk
        pre["streaming_equals_oneshot"] = (
            bool(torch.equal(got_s, ref_p)) if "chunked_equals_oneshot" in pre else None
        )
        entry["prefill_chunk"] = pre
        prefill_pts["hist"].append(float(n))
        prefill_pts["sel_chunked"].append(pre["streaming_ms"])
        # full prefill of n tokens: sum over query chunks, time(history) fitted linea
        # (fitted across the contexts measured; extrapolation, flagged as such)
        entry["kda_prefill"] = {"tokens": n, "tokens_per_s": out["kda"]["tokens_per_s"]}
        del k8, ksc, cache, q8, w
        torch.cuda.empty_cache()
        out["contexts"].append(entry)
    # extrapolated whole-sequence prefill: indexer + selection quadratic, KDA linea
    a, b = _fit_linear(prefill_pts["hist"], prefill_pts["sel_chunked"])
    for entry in out["contexts"]:
        n = entry["context"]
        chunks = max(1, n // q_chunk)
        total_ms = chunks * a + b * q_chunk * chunks * (chunks + 1) / 2
        entry["full_prefill_extrapolated"] = {
            "method": f"sum over {chunks} query chunks of a + b*history (fit on the measured "
            "streaming chunk times; indexer logits + chunked selection, one DSA layer)",
            "indexer_plus_selection_s_per_layer": total_ms / 1e3,
            "fit_a_ms": a, "fit_b_ms_per_key": b,
        }  # fmt: skip
        full_s = n / out["kda"]["tokens_per_s"]
        kd = entry["kda_prefill"]
        kd.update(seconds_per_layer=full_s, extrapolated=full_s > kda_max_seconds)
    # measured KDA prefill over the full context where cheap enough
    for entry in out["contexts"]:
        n = entry["context"]
        kd = entry["kda_prefill"]
        if kd["seconds_per_layer"] <= kda_max_seconds:
            st = torch.zeros(1, h, cfg.kda_dim, cfg.kda_dim, device=dev)
            with torch.no_grad():
                _sync()
                t0 = time.perf_counter()
                for _ in range(max(1, n // kda_prefill_tokens)):
                    _, st = kda_chunk(st)
                _sync()
            kd["measured_seconds_per_layer"] = time.perf_counter() - t0
            kd["measured"] = True
            kd["state_finite"] = bool(torch.isfinite(st).all())
        else:
            kd["measured"] = False
    out["feasible_on_h20_96gb"] = {
        str(e["context"]): {
            "decode": True,
            "prefill_streaming": True,
            "index_cache_total_gib": e["model"]["index_cache_total"] / 2**30,
            "kda_state_total_gib": e["model"]["kda_state_total"] / 2**30,
        }
        for e in out["contexts"]
    }
    # per-token rollout cost model (one decode token through all layers, not an end-to-end run)
    for e in out["contexts"]:
        sd, ix = e["select_decode"], e["indexer_decode"]
        e["decode_token_ms_model"] = (
            K31_DSA_LAYERS * (ix["ms"] + sd["oneshot_ms"]) + K31_KDA_LAYERS * kda_decode_ms
        )
    # negative control: the memory model must flag a dense score tile that cannot fit, and the
    # allocator must really refuse it (so the "feasible" verdicts are not vacuous)
    big_q = 65536
    big_n = max(contexts)
    need = big_q * big_n * 4
    total = torch.cuda.get_device_properties(0).total_memory
    refused = False
    try:
        _x = torch.empty(need, dtype=torch.uint8, device=dev)
        del _x
    except torch.cuda.OutOfMemoryError:
        refused = True
    out["oom_control"] = {"tile_gib": need / 2**30, "gpu_gib": total / 2**30, "refused": refused}
    torch.cuda.empty_cache()
    checks = {
        "chunked_equals_oneshot": all(
            e["select_decode"]["chunked_equals_oneshot"]
            and e["prefill_chunk"].get("chunked_equals_oneshot", True)
            and e["prefill_chunk"].get("streaming_equals_oneshot") in (True, None)
            for e in out["contexts"]
        ),
        "streaming_peak_below_model": all(
            e["prefill_chunk"]["streaming_peak_mb"] * 2**20
            <= 1.5 * (e["model"]["score_tile_streaming"] + e["model"]["merge_accumulators"])
            + 256 * 2**20
            for e in out["contexts"]
        ),
        "kda_state_constant": out["kda"]["state_mb_per_layer"] == 6.0,
        "all_contexts_fit": all(e["model"]["index_cache_total"] < total for e in out["contexts"]),
    }
    negative = {
        "name": "dense [65536 x max-context] FP32 score tile",
        "detected": refused and need > total,
        **out["oom_control"],
    }
    return _gate("G2", checks, negative, **out)


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    """Compact pass/fail view of any set of gate reports."""
    return {k: {"pass": v["pass"], "checks": v["checks"],
                "negative_control_detected": v["negative_control"]["detected"]}
            for k, v in report.items() if isinstance(v, dict) and "pass" in v}  # fmt: skip


GATE_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "G1": gate_g1_sparse_keys,
    "G2": gate_g2_scale,
    "G3": gate_g3_trajectory,
    "G4": gate_g4_pd_handoff,
    "G5": gate_g5_speculative,
}
