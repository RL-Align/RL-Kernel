# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Multimodal K3.1 chain (item 60): merged-embedding input, rollout generation, trainer recompute.

Reuses the item-27 chain (``K31Chain``: the 4-layer KDA+DSA+MoE stack on real tensors, hybrid
cache rollout, op-boundary store) and replaces only the ENTRY (embeddings come from the vision
merge instead of a token lookup) and the HEAD (selected-token logp only on the rows that are
trained or sampled, plus a sampling step on the rollout side).

Rollout (``generate``): per request chunked prefill of the merged prompt rows (chunks split image
runs) through the #967 hybrid cache, then token-by-token decode with SEEDED sampling; the sampled
tokens and their raw logp are recorded. Trainer (``recompute``): ONE packed varlen prefill over
prompt + generated tokens, selected-token logp recomputed independently.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from rl_engine.ops.sampling.policy import sampling_keep_mask
from rl_engine.validation.k31_chain.boundaries import BoundaryMeta, BoundaryStore
from rl_engine.validation.k31_chain.chain import K31Chain, Seg, StrictOps, _DetLogp
from rl_engine.validation.k31_chain.config import DIMS
from rl_engine.validation.k31_mm_rl.data import SamplingContext, Seq


@dataclass
class MMFixture:
    """Canonical row layout of a set of sequences (input rows only; duck-types ``Fixture``)."""

    lengths: Tuple[int, ...]
    cu: List[int]

    @property
    def total(self) -> int:
        return self.cu[-1]

    @property
    def n(self) -> int:
        return len(self.lengths)


def build_layout(seqs: Sequence[Seq], n_gen: int) -> MMFixture:
    lengths = tuple(s.prompt.expanded_len + n_gen - 1 for s in seqs)
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    return MMFixture(lengths, cu)


@dataclass
class RolloutOut:
    store: BoundaryStore
    tokens: Dict[int, List[int]]
    logp: Dict[int, Tensor]  # per sequence [N] fp32 raw logp of the sampled tokens
    seconds: float = 0.0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    calls: dict = field(default_factory=dict)


@dataclass
class TrainOut:
    store: BoundaryStore
    logp_rows: Tensor  # [n_sel] fp32 (graph attached when run with grad)
    sel_pos: Tensor  # canonical rows of logp_rows
    logp_canon: Tensor  # [total] fp32 (zeros where not computed)
    emb_leaf: Optional[Tensor] = None
    seconds: float = 0.0
    tokens: int = 0


def _meta(impl: str, prof: str) -> BoundaryMeta:
    return BoundaryMeta(impl, prof)


class MMChain(K31Chain):
    """``K31Chain`` with a merged-embedding entry and selected-row heads."""

    # ------------------------------------------------------------------------------ layers
    def _run_layers(self, emb: Tensor, seg: Seg, rt, store, grad: bool = False):
        self._rec(store, seg, -1, "embedding", "embed", emb, "torch")
        prefix, blocks = emb, []
        for li in range(self.num_layers):
            prefix, blocks = self.run_layer(li, prefix, blocks, seg, rt, store, grad)
        return prefix, blocks

    def _final(self, prefix: Tensor, blocks, seg: Seg, store) -> Tensor:
        ops = self.ops
        mix = ops.attn_res(prefix, blocks, self.w.out_res_norm, self.w.out_res_proj)
        self._rec(store, seg, -1, "attnres", "output_mix", mix, "attn_res")
        fin = ops.rmsnorm(mix, self.w.final_norm, DIMS.eps)
        self._rec(store, seg, -1, "norm", "final_norm", fin, "rmsnorm")
        return fin

    def _logp(self, fin: Tensor, target: Tensor, pos: Tensor, store, grad: bool) -> Tensor:
        from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

        if grad:
            logp = _DetLogp.apply(fin, self.w.lm_head, target)
        else:
            logp, _ = sm90_deterministic_linear_logp(fin, self.w.lm_head, target)
        if store is not None:
            store.put(-1, "lm_head_logp", "logp", logp, pos, self.ops.meta("lmhead"))
        return logp

    # ------------------------------------------------------------------------------ trainer
    def recompute(
        self,
        fx: MMFixture,
        emb_pack: Tensor,
        order: Sequence[int],
        targets: Tensor,
        logp_mask: Tensor,
        *,
        grad: bool = False,
        record: bool = True,
        grad_store=None,
    ) -> TrainOut:
        """Packed varlen prefill of ``order`` (canonical sequence ids) with merged embeddings.

        ``emb_pack [sum len, H]`` follows the pack order; ``targets`` / ``logp_mask`` are canonical
        ``[total]`` arrays (next-token id of every row, rows whose logp is recomputed).
        """
        order = list(order)
        dev = emb_pack.device
        pos = torch.cat([torch.arange(fx.cu[r], fx.cu[r + 1], device=dev) for r in order])
        seg = Seg([fx.lengths[r] for r in order], pos, [0] * len(order), order)
        if grad_store is not None:
            grad_store.set_segments(seg.lengths, seg.reqs)
        store = BoundaryStore(fx.total, str(dev), "train") if record else None
        sel = torch.nonzero(logp_mask[pos], as_tuple=False).flatten()
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.set_grad_enabled(grad):
            emb = emb_pack.detach().requires_grad_(True) if grad else emb_pack
            prefix, blocks = self._run_layers(emb, seg, None, store, grad)
            fin = self._final(prefix, blocks, seg, store)
            sel_pos = pos[sel]
            logp = self._logp(fin[sel], targets[sel_pos], sel_pos, store, grad)
        torch.cuda.synchronize()
        canon = torch.zeros(fx.total, dtype=torch.float32, device=dev)
        canon[sel_pos] = logp.detach()
        return TrainOut(
            store, logp, sel_pos, canon, emb if grad else None, time.time() - t0, int(pos.numel())
        )

    # ------------------------------------------------------------------------------ rollout
    def _sample(self, fin: Tensor, gens: Sequence[torch.Generator], ctx: SamplingContext) -> Tensor:
        """Seeded top-p sampling, one row at a time (so a row never sees the batch it is in)."""
        from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

        lo, hi = ctx.window
        zeros = torch.zeros(fin.shape[0], dtype=torch.int64, device=fin.device)
        _, _, logits = sm90_deterministic_linear_logp(
            fin, self.w.lm_head, zeros, return_logits=True
        )
        out = []
        for i, g in enumerate(gens):
            lw = logits[i : i + 1, lo:hi]
            keep = sampling_keep_mask(lw, temperature=ctx.temperature, top_p=ctx.top_p)
            z = torch.where(keep, lw / ctx.temperature, torch.full_like(lw, float("-inf")))
            p = torch.softmax(z, dim=-1)
            c = torch.cumsum(p, dim=-1)
            u = torch.tensor(
                [float(torch.rand((), generator=g))], dtype=torch.float32, device=fin.device
            )
            idx = torch.searchsorted(c, (u * c[:, -1:]).contiguous(), right=False)
            out.append(idx.clamp(max=hi - lo - 1).reshape(()) + lo)
        return torch.stack(out)

    def generate(
        self,
        fx: MMFixture,
        seqs: Sequence[Seq],
        prompt_emb: Dict[int, Tensor],
        embed,
        ctx: SamplingContext,
        *,
        requests: Optional[Sequence[int]] = None,
        chunk: int = 200,
        seed: int = 3,
        record: bool = True,
    ) -> RolloutOut:
        """Chunked prefill + seeded decode of ``requests`` (default all) under the current ops."""
        reqs = list(range(fx.n)) if requests is None else list(requests)
        dev = self.w.device
        n_gen = ctx.gen_tokens
        rt = self._new_rollout(fx, reqs, seed)
        store = BoundaryStore(fx.total, str(dev), "rollout") if record else None
        gens = {r: torch.Generator().manual_seed(ctx.seed_of(seqs[r].index)) for r in reqs}
        tokens: Dict[int, List[int]] = {r: [] for r in reqs}
        logps: Dict[int, List[Tensor]] = {r: [] for r in reqs}
        lp = {r: seqs[r].prompt.expanded_len for r in reqs}
        emb_rows = {
            r: torch.zeros(fx.lengths[r], DIMS.hidden, dtype=torch.bfloat16, device=dev)
            for r in reqs
        }
        for r in reqs:
            emb_rows[r][: lp[r]] = prompt_emb[r]
        torch.cuda.synchronize()
        t0 = time.time()
        t_pre = t_dec = 0.0
        calls = {"prefill": 0, "decode": 0}

        def run(batch):  # batch: list of (req, start, n)
            emb = torch.cat([emb_rows[r][s : s + n] for r, s, n in batch])
            pos = torch.cat(
                [torch.arange(fx.cu[r] + s, fx.cu[r] + s + n, device=dev) for r, s, n in batch]
            )
            seg = Seg(
                [n for _, _, n in batch], pos, [s for _, s, _ in batch], [r for r, _, _ in batch]
            )
            with torch.no_grad():
                prefix, blocks = self._run_layers(emb, seg, rt, store)
                fin = self._final(prefix, blocks, seg, store)
            return fin, seg

        def sample_rows(fin_rows, rows, rcs):  # rows: canonical row of each; rcs: request ids
            with torch.no_grad():
                tok = self._sample(fin_rows, [gens[r] for r in rcs], ctx)
                lpv = self._logp(fin_rows, tok, torch.tensor(rows, device=dev), store, False)
            for i, r in enumerate(rcs):
                tokens[r].append(int(tok[i]))
                logps[r].append(lpv[i].clone())
            return tok

        for r in reqs:
            s = 0
            while s < lp[r]:
                n = min(chunk, lp[r] - s)
                ta = time.time()
                fin, seg = run([(r, s, n)])
                if s + n == lp[r]:  # last chunk: sample the first generated token
                    sample_rows(fin[-1:], [fx.cu[r] + lp[r] - 1], [r])
                torch.cuda.synchronize()
                t_pre += time.time() - ta
                calls["prefill"] += 1
                s += n
        for j in range(1, n_gen):
            batch = []
            for r in reqs:
                row = lp[r] - 1 + j
                emb_rows[r][row] = embed(torch.tensor([tokens[r][-1]], device=dev))[0]
                batch.append((r, row, 1))
            ta = time.time()
            fin, seg = run(batch)
            sample_rows(fin, [fx.cu[r] + s for r, s, _ in batch], [r for r, _, _ in batch])
            torch.cuda.synchronize()
            t_dec += time.time() - ta
            calls["decode"] += 1
        torch.cuda.synchronize()
        return RolloutOut(
            store,
            tokens,
            {r: torch.stack(v) for r, v in logps.items()},
            time.time() - t0,
            t_pre,
            t_dec,
            sum(lp[r] for r in reqs),
            len(reqs) * (n_gen - 1),
            calls,
        )


__all__ = ["MMChain", "MMFixture", "RolloutOut", "StrictOps", "TrainOut", "build_layout"]
