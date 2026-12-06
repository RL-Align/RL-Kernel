# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Sequence-level strict ops under test: KDA (#930), DSA packed prefill (#932) and a reduced
synthetic chain built from all five strict ops (random weights; NOT a K3.1 checkpoint).

A *sequence op* consumes a list of independent sequences (packed with ``cu_seqlens`` inside
``run``) and returns one result dict per sequence. The generic cells (V1 insert, V2 reorder,
V5 packing, V7 padding) are shared; prefill/decode, chunking, graph and cache cells are per op.
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.attn_res import AttnResContract
from rl_engine.contracts.operators.dsa_topk import DSATopKContract
from rl_engine.contracts.operators.k31_router import K31RouterContract
from rl_engine.contracts.operators.kda import KDAContract
from rl_engine.ops.activation.situ_glu import situ_glu
from rl_engine.ops.attention.dsa_topk import dsa_topk_decode, dsa_topk_prefill, dsa_topk_select
from rl_engine.ops.linear_attn.kda import kda_decode_, kda_recurrent
from rl_engine.ops.norm.attn_res import attn_res_mix
from rl_engine.ops.router.k31_router import k31_router_forward
from rl_engine.validation.k31_regression.core import Comparator, NotApplicable, gen
from rl_engine.validation.k31_regression.row_ops import SIZES, dsa_scores

Seq = dict[str, torch.Tensor]

_KDA_TOK = ("q", "k", "v", "g", "beta")


class SeqOp:
    name = "seq_op"
    token_in: tuple[str, ...] = ()  # sequence keys whose first dimension is the token axis
    token_out: tuple[str, ...] = ()  # result keys whose first dimension is the token axis

    def __init__(self, size: str, device: str = "cuda") -> None:
        self.size = size
        self.cfg = SIZES[size]
        self.device = device

    # ---- to override
    def make_seq(self, length: int, seed: int, wild: bool = False) -> Seq:
        raise NotImplementedErro

    def run(self, seqs: list[Seq]) -> list[Seq]:
        raise NotImplementedErro

    def truncate(self, seq: Seq, n: int) -> Seq:
        return {k: (v[:n] if k in self.token_in else v) for k, v in seq.items()}

    def pad_seq(self, length: int, kind: str, seed: int) -> Seq:
        s = self.make_seq(length, seed, wild=(kind == "garbage"))
        if kind == "zeros":
            s = {k: torch.zeros_like(v) for k, v in s.items()}
        return s

    @property
    def lens(self) -> tuple[int, ...]:
        return self.cfg["kda"]["lens"]

    # ---- helpers
    def _cmp_results(self, cmp: Comparator, tag: str, got: Seq, ref: Seq) -> None:
        for k in ref:
            cmp.compare(f"{tag}.{k}", got[k], ref[k])

    def _targets(self, seed: int = 200) -> list[Seq]:
        return [self.make_seq(n, seed + i) for i, n in enumerate(self.lens[:3])]

    # ---- generic cells
    def cell_v1(self, cmp: Comparator) -> None:
        targets = self._targets()
        alone = [self.run([t])[0] for t in targets]
        both_alone = self.run(targets)
        for i, r in enumerate(alone):
            self._cmp_results(cmp, f"batch3.seq{i}", both_alone[i], r)
        x = self.make_seq(61, 211)
        y = self.make_seq(5, 212)
        layouts = (
            ("before", [x, *targets], 1),
            ("after", [*targets, y], 0),
            ("both", [x, *targets, y], 1),
        )
        for tag, parts, off in layouts:
            out = self.run(parts)
            for i, r in enumerate(alone):
                self._cmp_results(cmp, f"{tag}.seq{i}", out[off + i], r)

    def cell_v2(self, cmp: Comparator) -> None:
        targets = self._targets()
        alone = [self.run([t])[0] for t in targets]
        for tag, perm in (("reverse", [2, 1, 0]), ("rotate", [1, 2, 0]), ("swap", [0, 2, 1])):
            out = self.run([targets[p] for p in perm])
            for j, p in enumerate(perm):
                self._cmp_results(cmp, f"{tag}.seq{p}", out[j], alone[p])

    def cell_v5(self, cmp: Comparator) -> str:
        lens = [0, 1, 5, self.lens[1], self.lens[0] // 2]
        lmax, B = max(lens), len(lens)
        padded = [self.make_seq(lmax, 250 + b, wild=True) for b in range(B)]  # garbage tails
        mask = torch.zeros(B, lmax, dtype=torch.bool, device=self.device)
        for b, n in enumerate(lens):
            mask[b, :n] = True
        # pack: boolean mask over the padded token axis; the result must be the padded prefixes
        seqs, packed = [], {}
        for k in self.token_in:
            packed[k] = torch.stack([p[k] for p in padded])[mask]
        off = 0
        for b, n in enumerate(lens):
            seqs.append(self.truncate(padded[b], n))
            for k, v in packed.items():
                cmp.compare(f"pack.{k}{b}", v[off : off + n], padded[b][k][:n])
            off += n
        out = self.run(seqs)
        for b, n in enumerate(lens):
            if n:
                self._cmp_results(cmp, f"seq{b}", out[b], self.run([seqs[b]])[0])
        # unpack the token-axis results to the padded layout: pad positions stay untouched zeros
        for k in self.token_out:
            cat = torch.cat([o[k] for o in out])
            full = torch.zeros(B, lmax, *cat.shape[1:], dtype=cat.dtype, device=self.device)
            full[mask] = cat
            cmp.compare(f"unpack_roundtrip.{k}", full[mask], cat)
            cmp.compare(f"pad_untouched.{k}", full[~mask], torch.zeros_like(full[~mask]))
        return f"padded [{B} x {lmax}], lengths {lens}"

    def cell_v7(self, cmp: Comparator) -> str:
        targets = self._targets(300)[:2]
        alone = [self.run([t])[0] for t in targets]
        z = self.make_seq(0, 301)
        out = self.run([z, targets[0], z, z, targets[1], z])  # zero-length padding sequences
        for i, idx in enumerate((1, 4)):
            self._cmp_results(cmp, f"empty_seqs.seq{i}", out[idx], alone[i])
        for kind in ("zeros", "garbage"):
            pad = self.pad_seq(self.lens[0], kind, 302)
            out = self.run([pad, targets[0], pad, targets[1], pad])
            for i, idx in enumerate((1, 3)):
                self._cmp_results(cmp, f"{kind}_seq.seq{i}", out[idx], alone[i])
        return "zero-length and zero/garbage pad sequences interleaved with the targets"

    def cell_v3(self, cmp: Comparator) -> str:
        raise NotApplicable("no decode path")

    def cell_v4(self, cmp: Comparator) -> str:
        raise NotApplicable("no chunked path")

    def cell_v6(self, cmp: Comparator) -> str:
        raise NotApplicable("no capturable path")

    def cell_v8(self, cmp: Comparator) -> str:
        raise NotApplicable("no cache")


# --------------------------------------------------------------------------- KDA


class KDAOp(SeqOp):
    """Strict KDA (#930): packed prefill with autograd, ``kda_decode_`` on a state pool."""

    token_in = ("q", "k", "v", "g", "beta", "do")
    token_out = ("o", "dq", "dk", "dv", "dg", "dbeta")

    def __init__(self, size: str, impl: str = "cuda", device: str = "cuda") -> None:
        super().__init__(size, device)
        c = self.cfg["kda"]
        self.impl = impl
        self.name = "kda_recurrent" if impl == "cuda" else f"kda_recurrent[{impl}]"
        self.H, self.HV, self.K, self.V, self.ckpt = c["H"], c["HV"], c["K"], c["V"], c["ckpt"]
        self.contract = KDAContract(
            num_heads=self.H,
            num_v_heads=self.HV,
            head_k_dim=self.K,
            head_v_dim=self.V,
            gate_mode="lower_bound_sigmoid",
            lower_bound=-5.0,
        )
        g = gen(902, device)
        self.A_log = torch.randn(self.HV, generator=g, device=device) * 0.5
        self.dt_bias = torch.randn(self.HV * self.K, generator=g, device=device) * 0.5

    def make_seq(self, length, seed, wild=False):
        g = gen(seed, self.device)
        H, HV, K, V, dev = self.H, self.HV, self.K, self.V, self.device
        s = 30.0 if wild else 1.0

        def rnd(*shape, scale=1.0):
            return (torch.randn(*shape, generator=g, device=dev) * scale).bfloat16()

        return {
            "q": rnd(length, H, K, scale=s),
            "k": rnd(length, H, K, scale=s),
            "v": rnd(length, HV, V, scale=s),
            "g": rnd(length, HV, K, scale=6.0 if wild else 2.0),
            "beta": rnd(length, HV),
            "do": rnd(length, HV, V),
            "h0": torch.randn(HV, V, K, generator=g, device=dev) * (5.0 if wild else 0.05),
            "dht": torch.randn(HV, V, K, generator=g, device=dev) * 0.01,
        }

    def _fwd(self, pk, cu, h0):
        return kda_recurrent(
            pk["q"], pk["k"], pk["v"], pk["g"], pk["beta"], self.A_log, self.dt_bias, cu,
            contract=self.contract, impl=self.impl, initial_state=h0, output_final_state=True,
            ckpt_interval=self.ckpt,
        )  # fmt: skip

    def run(self, seqs):
        lens = [s["q"].shape[0] for s in seqs]
        pk = {k: torch.cat([s[k] for s in seqs]) for k in self.token_in}
        leaves = {k: pk[k].clone().requires_grad_() for k in _KDA_TOK}
        h0 = torch.stack([s["h0"] for s in seqs]).requires_grad_()
        dht = torch.stack([s["dht"] for s in seqs])
        cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int64)
        o, ht = self._fwd(leaves, cu, h0)
        torch.autograd.backward((o, ht), (pk["do"], dht))
        out, a = [], 0
        for n, L in enumerate(lens):
            b = a + L
            out.append(
                {
                    "o": o[a:b].detach(),
                    "ht": ht[n].detach(),
                    "dq": leaves["q"].grad[a:b],
                    "dk": leaves["k"].grad[a:b],
                    "dv": leaves["v"].grad[a:b],
                    "dg": leaves["g"].grad[a:b],
                    "dbeta": leaves["beta"].grad[a:b],
                    "dh0": h0.grad[n],
                }
            )
            a = b
        return out

    def _decode(self, rows, pool, idx, cu=None, check=True):
        return kda_decode_(
            rows["q"], rows["k"], rows["v"], rows["g"], rows["beta"], self.A_log, self.dt_bias,
            pool, idx, contract=self.contract, impl=self.impl, cu_seqlens=cu,
            check_indices=check,
        )  # fmt: skip

    @staticmethod
    def _rows_of(seqs, t):
        return {k: torch.stack([s[k][t] for s in seqs]) for k in _KDA_TOK}

    @staticmethod
    def _cat_rows(seqs):
        return {k: torch.cat([s[k] for s in seqs]) for k in _KDA_TOK}

    def cell_v3(self, cmp):
        L = self.cfg["kda"]["step_len"]
        seqs = [self.make_seq(L, 400 + i) for i in range(3)]
        ref = self.run(seqs)
        pool = torch.full((6, self.HV, self.V, self.K), float("nan"), device=self.device)
        slots = [4, 0, 2]
        for n, s in enumerate(slots):
            pool[s] = seqs[n]["h0"]
        before = pool.clone()
        idx = torch.tensor(slots, dtype=torch.int64, device=self.device)
        outs = [[] for _ in seqs]
        for t in range(L):
            o = self._decode(self._rows_of(seqs, t), pool, idx)
            for n in range(3):
                outs[n].append(o[n])
        for n in range(3):
            cmp.compare(f"decode.seq{n}.o", torch.stack(outs[n]), ref[n]["o"])
            cmp.compare(f"decode.seq{n}.state", pool[slots[n]], ref[n]["ht"])
        for s in (1, 3, 5):  # untouched slots keep their (NaN) bytes
            cmp.compare(f"unused_slot{s}", pool[s], before[s])
        return f"{L} token-by-token kda_decode_ steps vs one prefill (outputs and final state)"

    def cell_v4(self, cmp):
        L = min(150, 2 * self.cfg["kda"]["step_len"] + 54)
        s = self.make_seq(L, 410)
        h0 = s["h0"][None]
        cu1 = torch.tensor([0, L], dtype=torch.int64)
        with torch.no_grad():
            o_ref, ht_ref = self._fwd(s, cu1, h0)
            for size in sorted({x for x in (1, 3, 7, 64, 100, 149, L) if x <= L}):
                state, outs = h0, []
                for a in range(0, L, size):
                    n = min(size, L - a)
                    part = {k: s[k][a : a + n] for k in _KDA_TOK}
                    o, state = self._fwd(part, torch.tensor([0, n], dtype=torch.int64), state)
                    outs.append(o)
                cmp.compare(f"chunk{size}.o", torch.cat(outs), o_ref)
                cmp.compare(f"chunk{size}.state", state, ht_ref)
            # the same through the decode kernel with multi-token appends (chunked prefill)
            pool = torch.zeros(3, self.HV, self.V, self.K, device=self.device)
            pool[1] = s["h0"]
            idx = torch.tensor([1], dtype=torch.int64, device=self.device)
            outs = []
            for a in range(0, L, 13):
                n = min(13, L - a)
                part = {k: s[k][a : a + n] for k in _KDA_TOK}
                outs.append(self._decode(part, pool, idx, cu=torch.tensor([0, n])))
            cmp.compare("decode_chunk13.o", torch.cat(outs), o_ref)
            cmp.compare("decode_chunk13.state", pool[1], ht_ref[0])
        return (
            f"{L} tokens: prefill chunks 1/3/7/64/100/149/{L} and decode_ chunks of 13, "
            "state handed off"
        )

    def cell_v6(self, cmp):
        N, S = 4, 9
        dev = self.device
        g = gen(420, dev)
        seqs = [self.make_seq(1, 421 + i) for i in range(N)]
        pool0 = torch.randn(S, self.HV, self.V, self.K, generator=g, device=dev) * 0.05
        idx0 = torch.tensor([6, 1, 8, 3], dtype=torch.int64, device=dev)

        def eager(rws, pool, idx):
            p = pool.clone()
            return self._decode(rws, p, idx, check=False), p

        eager(self._cat_rows(seqs), pool0, idx0)  # warm up (cached unit cu_seqlens, Triton compile)
        static, spool, sidx = self._cat_rows(seqs), pool0.clone(), idx0.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sout = self._decode(static, spool, sidx, check=False)
        spool.copy_(pool0)
        graph.replay()
        o_e, p_e = eager(self._cat_rows(seqs), pool0, idx0)
        cmp.compare("replay.o", sout, o_e)
        cmp.compare("replay.pool", spool, p_e)
        # new inputs, new state and a new slot mapping copied into the captured buffers in place
        seqs2 = [self.make_seq(1, 430 + i) for i in range(N)]
        pool2 = torch.randn(S, self.HV, self.V, self.K, generator=g, device=dev) * 0.05
        idx2 = torch.tensor([2, 7, 0, 5], dtype=torch.int64, device=dev)
        for k, v in self._cat_rows(seqs2).items():
            static[k].copy_(v)
        spool.copy_(pool2)
        sidx.copy_(idx2)
        graph.replay()
        o_e, p_e = eager(self._cat_rows(seqs2), pool2, idx2)
        cmp.compare("mutated.o", sout, o_e)
        cmp.compare("mutated.pool", spool, p_e)
        # padded capture: graph for 8 rows, 3 live; padding rows have slot -1 and garbage inputs
        cap, live = 8, 3
        pstatic = self._cat_rows([self.make_seq(1, 440 + i, wild=True) for i in range(cap)])
        ppool = pool0.clone()
        pidx = torch.full((cap,), -1, dtype=torch.int64, device=dev)
        eager(pstatic, pool0, pidx)
        graph2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph2):
            pout = self._decode(pstatic, ppool, pidx, check=False)
        live_seqs = [self.make_seq(1, 450 + i) for i in range(live)]
        filler = [self.make_seq(1, 460 + i, wild=True) for i in range(cap - live)]
        for k, v in self._cat_rows(live_seqs + filler).items():
            pstatic[k].copy_(v)
        ppool.copy_(pool0)
        live_idx = torch.tensor([5, 0, 7], dtype=torch.int64, device=dev)
        pidx.copy_(torch.cat([live_idx, torch.full((cap - live,), -1, device=dev)]))
        graph2.replay()
        o_e, p_e = eager(self._cat_rows(live_seqs), pool0, live_idx)
        cmp.compare("padded.live_o", pout[:live], o_e)
        cmp.compare("padded.pool", ppool, p_e)  # padding rows (slot -1) wrote nothing
        return "kda_decode_ captured at 4 rows (replay + in-place mutation) and at 8 rows / 3 live"

    def _v8(self, cmp: Comparator, scribble_live: bool = False) -> str:
        L = self.cfg["kda"]["step_len"]
        dev = self.device
        g = gen(470, dev)
        seqs = [self.make_seq(L, 471 + i) for i in range(3)]
        ref = self.run(seqs)
        S = 12
        pool = torch.randn(S, self.HV, self.V, self.K, generator=g, device=dev)
        slots = [5, 2, 9]
        for n, s in enumerate(slots):
            pool[s] = seqs[n]["h0"]
        pos = [0, 0, 0]
        outs = [torch.empty_like(ref[n]["o"]) for n in range(3)]
        plan = [[L // 4, 3, L // 2]] + [[1, 1, 1]] * L  # staggered multi-token appends first
        foreign = self.make_seq(1, 499)
        foreign_rows = {k: foreign[k] for k in _KDA_TOK}
        foreign_slot = torch.tensor([11], dtype=torch.int64, device=dev)
        for rnd, want in enumerate(plan):
            take = [min(t, L - p) for t, p in zip(want, pos, strict=True)]
            act = [n for n in range(3) if take[n] > 0]
            if not act:
                break
            rows = {
                k: torch.cat([seqs[n][k][pos[n] : pos[n] + take[n]] for n in act]) for k in _KDA_TOK
            }
            cu = torch.tensor([0, *torch.tensor([take[n] for n in act]).cumsum(0).tolist()])
            idx = torch.tensor([slots[n] for n in act], dtype=torch.int64, device=dev)
            o = self._decode(rows, pool, idx, cu=cu)
            a = 0
            for n in act:
                outs[n][pos[n] : pos[n] + take[n]] = o[a : a + take[n]]
                a += take[n]
                pos[n] += take[n]
            # another sequence advances in the same pool and every unused slot is rewritten
            self._decode(foreign_rows, pool, foreign_slot, check=False)
            live = set(slots)
            for s in range(S):
                if s not in live and s != 11:
                    pool[s] = float("nan") if (s + rnd) % 3 == 0 else 1e3 * (s + 1)
            if rnd % 5 == 4:  # slot remap: move one live sequence to another slot
                n = rnd % 3
                new = next(s for s in range(S) if s not in live and s != 11)
                pool[new] = pool[slots[n]]
                pool[slots[n]] = float("nan")
                slots[n] = new
            if scribble_live and rnd == 7:
                pool[slots[0]] += 1e-3  # control: corrupt a LIVE slot
        for n in range(3):
            cmp.compare(f"seq{n}.o", outs[n], ref[n]["o"])
            cmp.compare(f"seq{n}.state", pool[slots[n]], ref[n]["ht"])
        return (
            "decode_ on a shared state pool: slot remap, foreign sequence, NaN/garbage neighbours"
        )

    def cell_v8(self, cmp):
        return self._v8(cmp)


# --------------------------------------------------------------------------- DSA prefill


class DSAPrefillOp(SeqOp):
    """``dsa_topk_prefill`` (#932) on packed causal ranges. Scores are a stand-in (random,
    tie-heavy FP32) for the indexer logits, which belong to another RFC item."""

    name = "dsa_topk_prefill"
    token_in = ("S",)
    token_out = ("idx",)

    def __init__(self, size: str, device: str = "cuda") -> None:
        super().__init__(size, device)
        self.contract = DSATopKContract(top_k=self.cfg["dsa_top_k"])
        k = self.contract.top_k
        self.dlens = (
            (k + k // 3, 2 * k + 7, 33, 1, k // 2) if size == "k31" else (70, 150, 33, 1, 20)
        )

    @property
    def lens(self):
        return self.dlens

    def make_seq(self, length, seed, wild=False):
        g = gen(seed, self.device)
        return {"S": dsa_scores(length, length, g, self.device, wild)}

    def truncate(self, seq, n):
        return {"S": seq["S"][:n, :n]}

    def cell_v5(self, cmp):
        # square score blocks: pack by truncation; token-axis results unpack as in the base cell
        lens = [0, 1, 5, self.lens[1], self.lens[0] // 2]
        lmax, B = max(lens), len(lens)
        padded = [self.make_seq(lmax, 250 + b, wild=True) for b in range(B)]
        seqs = [self.truncate(p, n) for p, n in zip(padded, lens, strict=True)]
        out = self.run(seqs)
        mask = torch.zeros(B, lmax, dtype=torch.bool, device=self.device)
        for b, n in enumerate(lens):
            mask[b, :n] = True
            if n:
                self._cmp_results(cmp, f"seq{b}", out[b], self.run([seqs[b]])[0])
        cat = torch.cat([o["idx"] for o in out])
        full = torch.zeros(B, lmax, cat.shape[1], dtype=cat.dtype, device=self.device)
        full[mask] = cat
        cmp.compare("unpack_roundtrip.idx", full[mask], cat)
        cmp.compare("pad_untouched.idx", full[~mask], torch.zeros_like(full[~mask]))
        return f"padded [{B} x {lmax}] score blocks, lengths {lens}"

    def _pack(self, seqs):
        lens = [s["S"].shape[0] for s in seqs]
        T = sum(lens)
        g = gen(77, self.device)
        full = dsa_scores(T, T, g, self.device, wild=True) * 1e3  # garbage outside every block
        a = 0
        for s, n in zip(seqs, lens, strict=True):
            full[a : a + n, a : a + n] = s["S"]
            a += n
        cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int64)
        return full, cu, lens

    def run(self, seqs):
        full, cu, lens = self._pack(seqs)
        idx = dsa_topk_prefill(full, cu, contract=self.contract, global_indices=False)
        return [{"idx": r} for r in idx.split(lens)]

    def cell_v3(self, cmp):
        seqs = self._targets(500)[:2]
        ref = self.run(seqs)
        for n, s in enumerate(seqs):
            S = s["S"]
            L = S.shape[0]
            pos = torch.arange(L, device=self.device)
            stale = dsa_scores(L, L, gen(510 + n, self.device), self.device, wild=True)
            rows = torch.where(pos[None] <= pos[:, None], S, stale)  # capacity L, future = stale
            ctx = (pos + 1).int()
            batch = dsa_topk_decode(rows, ctx, contract=self.contract)
            cmp.compare(f"decode_batch.seq{n}", batch, ref[n]["idx"])
            for i in range(0, L, max(1, L // 12)):
                one = dsa_topk_decode(rows[i : i + 1], ctx[i : i + 1], contract=self.contract)
                cmp.compare(f"decode_row{i}.seq{n}", one, ref[n]["idx"][i : i + 1])
        return "prefill row i == decode with context_len i+1 (batched and one query at a time)"

    def cell_v4(self, cmp):
        full, cu, _ = self._pack(self._targets(520))
        T = full.shape[0]
        ref = dsa_topk_prefill(full, cu, contract=self.contract, global_indices=True)
        for size in (1, 7, 100, 333, T // 2 + 1, T):
            outs = []
            for a in range(0, T, size):
                b = min(a + size, T)
                outs.append(
                    dsa_topk_prefill(full[a:b], cu, contract=self.contract, query_start=a,
                                     query_end=b, global_indices=True)
                )  # fmt: skip
            cmp.compare(f"qchunk{size}", torch.cat(outs), ref)
        return f"{T} packed queries in chunks of 1, 7, 100, 333, {T // 2 + 1}, {T} (global indices)"

    def cell_v6(self, cmp):
        raise NotApplicable("the graph entry point is dsa_topk_decode/select: see their V6 cells")

    def cell_v8(self, cmp):
        raise NotApplicable("paged-cache decode is covered by dsa_topk_decode V8")


# ---------------------------------------------------------------------- reduced synthetic chain


class SyntheticChainOp(SeqOp):
    """Reduced SYNTHETIC chain (random weights, small hidden size, no checkpoint).

    Per layer: AttnRes mix -> KDA mixer -> output projection -> AttnRes mix -> top-16-of-896
    router + SiTU-GLU MLP stand-in; finally a DSA top-k over indexer scores of the last hidden
    state. Projections use the repo's batch-invariant ``lm_head_sm90_forward_fp32``; the expert
    MLP is one dense SiTU-GLU gated by the ascending sum of the router weights (not 896 experts).
    """

    name = "synthetic_chain"
    token_in = ("x",)
    token_out = ("h", "dsa", "ids", "rw")

    def __init__(self, size: str, device: str = "cuda") -> None:
        super().__init__(size, device)
        from rl_engine.backends.extension import _C

        self._gemm = _C.lm_head_sm90_forward_fp32
        c = self.cfg["chain"]
        self.Hc, self.H, self.K, self.L = c["hidden"], c["H"], c["K"], c["layers"]
        self.inter, self.di = c["inter"], c["di"]
        self.attn_contract = AttnResContract(hidden=self.Hc, eps=1e-5)
        self.kda_contract = KDAContract(
            num_heads=self.H,
            num_v_heads=self.H,
            head_k_dim=self.K,
            head_v_dim=self.K,
            gate_mode="lower_bound_sigmoid",
            lower_bound=-5.0,
        )
        self.router_contract = K31RouterContract(hidden_size=self.Hc)
        self.dsa_contract = DSATopKContract(top_k=c["top_k"])
        g = gen(903, device)
        Hc, HK = self.Hc, self.H * self.K

        def w(i, o, s=1.0):
            return (torch.randn(i, o, generator=g, device=device) * (s / i**0.5)).contiguous()

        def vec(n, loc=0.0, scale=1.0):
            return loc + scale * torch.randn(n, generator=g, device=device)

        self.layers = [
            dict(
                wq=w(Hc, HK), wk=w(Hc, HK), wv=w(Hc, HK), wg=w(Hc, HK, 2.0), wb=w(Hc, self.H),
                wo=w(HK, Hc, 0.5), up=w(Hc, 2 * self.inter, 2.0), down=w(self.inter, Hc, 0.5),
                a_log=vec(self.H, scale=0.5), dt_bias=vec(HK, scale=0.5),
                nw_a=vec(Hc, 1.0, 0.2), pw_a=vec(Hc), nw_m=vec(Hc, 1.0, 0.2), pw_m=vec(Hc),
                gate=(torch.randn(896, Hc, generator=g, device=device) * 0.05).contiguous(),
                gbias=(torch.randn(896, generator=g, device=device) * 5e-3).contiguous(),
            )
            for _ in range(self.L)
        ]  # fmt: skip
        self.wqi, self.wki = w(Hc, self.di), w(Hc, self.di)

    @property
    def lens(self):
        return (40, 17, 29, 1) if self.size == "k31" else (30, 13, 21, 1)

    def make_seq(self, length, seed, wild=False):
        g = gen(seed, self.device)
        x = torch.randn(length, self.Hc, generator=g, device=self.device)
        return {"x": x * (20.0 if wild else 1.0)}

    def lin(self, x, w):
        return self._gemm(x.contiguous(), w.t().contiguous(), None)

    def _new_state(self):
        dev = self.device
        return {
            "kda": [torch.zeros(self.H, self.K, self.K, device=dev) for _ in range(self.L)],
            "ki": torch.zeros(0, self.di, device=dev),
        }

    def forward(self, xs, states, mode="prefill", slot_seed=0):
        """``xs``: per-sequence ``[L_n, Hc]``; ``states``: per-sequence state (updated in place)."""
        lens = [x.shape[0] for x in xs]
        N, T = len(xs), sum(lens)
        dev = self.device
        cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int64)
        h = torch.cat(xs)
        blocks = h.new_zeros(T, 0, self.Hc)
        ids_all, rw_all = [], []
        for i, p in enumerate(self.layers):
            prefix = h
            if blocks.shape[1] > 0:
                h = attn_res_mix(prefix, blocks.contiguous(), p["nw_a"], p["pw_a"],
                                 contract=self.attn_contract)  # fmt: skip
            pushed = i % 2 == 0
            if pushed:
                blocks = torch.cat((blocks, prefix.unsqueeze(1)), dim=1)
            q = self.lin(h, p["wq"]).view(T, self.H, self.K)
            k = self.lin(h, p["wk"]).view(T, self.H, self.K)
            v = self.lin(h, p["wv"]).view(T, self.H, self.K)
            gg = self.lin(h, p["wg"]).view(T, self.H, self.K)
            bb = self.lin(h, p["wb"])
            st = torch.stack([s["kda"][i] for s in states])
            if mode == "prefill":
                o, ht = kda_recurrent(q, k, v, gg, bb, p["a_log"], p["dt_bias"], cu,
                                      contract=self.kda_contract, initial_state=st,
                                      output_final_state=True)  # fmt: skip
            else:  # one token per sequence: state pool with shuffled slots and NaN neighbours
                assert T == N
                S = N + 3
                perm = torch.randperm(S, generator=torch.Generator().manual_seed(slot_seed + i))
                slots = perm[:N].to(device=dev, dtype=torch.int64)
                pool = torch.full((S, self.H, self.K, self.K), float("nan"), device=dev)
                pool[slots] = st
                o = kda_decode_(q, k, v, gg, bb, p["a_log"], p["dt_bias"], pool, slots,
                                contract=self.kda_contract)  # fmt: skip
                ht = pool[slots]
            for n, s in enumerate(states):
                s["kda"][i] = ht[n]
            attn_out = self.lin(o.reshape(T, -1), p["wo"])
            prefix = attn_out if pushed else prefix + attn_out
            mlp_in = attn_res_mix(prefix, blocks.contiguous(), p["nw_m"], p["pw_m"],
                                  contract=self.attn_contract)  # fmt: skip
            mlp_in = torch.tanh(mlp_in)
            rw, ids, _ = k31_router_forward(
                mlp_in,
                p["gate"],
                p["gbias"],
                self.router_contract,
                gemm="fma" if self.Hc % 1024 == 0 else "rowwise",
            )
            gate_sum = rw[:, 0]
            for e in range(1, rw.shape[1]):  # fixed ascending orde
                gate_sum = gate_sum + rw[:, e]
            u = self.lin(mlp_in, p["up"])
            m = situ_glu(u, beta=4.0, linear_beta=25.0, routing_weights=gate_sum.contiguous())
            h = prefix + self.lin(m, p["down"])
            ids_all.append(ids)
            rw_all.append(rw)
        # DSA: indexer scores of every query against its sequence's whole key history
        qi = self.lin(h, self.wqi)
        ki = self.lin(h, self.wki)
        rows_scores, ends, a = [], [], 0
        wmax = max(s["ki"].shape[0] + n for s, n in zip(states, lens, strict=True))
        for n, s in enumerate(states):
            L = lens[n]
            keys = torch.cat([s["ki"], ki[a : a + L]])
            if L:
                sc = self.lin(qi[a : a + L], keys.t().contiguous())
                pad = torch.full((L, wmax - sc.shape[1]), 1e4, device=dev)  # finite garbage
                rows_scores.append(torch.cat([sc, pad], dim=1))
                ends.append(s["ki"].shape[0] + 1 + torch.arange(L, device=dev))
            s["ki"] = keys
            a += L
        scores = torch.cat(rows_scores).contiguous()
        ends_t = torch.cat(ends).int()
        idx = dsa_topk_select(scores, torch.zeros_like(ends_t), ends_t, contract=self.dsa_contract)
        return h, idx, torch.stack(ids_all, 1), torch.stack(rw_all, 1)

    def run(self, seqs):
        states = [self._new_state() for _ in seqs]
        lens = [s["x"].shape[0] for s in seqs]
        h, idx, ids, rw = self.forward([s["x"] for s in seqs], states)
        out = []
        for n, parts in enumerate(zip(h.split(lens), idx.split(lens), ids.split(lens),
                                      rw.split(lens), strict=True)):  # fmt: skip
            r = dict(zip(("h", "dsa", "ids", "rw"), parts, strict=True))
            for i in range(self.L):
                r[f"kda_state{i}"] = states[n]["kda"][i]
            r["ki_cache"] = states[n]["ki"]
            out.append(r)
        return out

    def _decode_all(self, seqs, slot_seed):
        L = seqs[0]["x"].shape[0]
        states = [self._new_state() for _ in seqs]
        parts = [
            self.forward([s["x"][t : t + 1] for s in seqs], states, mode="decode",
                         slot_seed=slot_seed * 1000 + t)
            for t in range(L)
        ]  # fmt: skip
        res = []
        for n in range(len(seqs)):
            r = {key: torch.cat([p[j][n : n + 1] for p in parts])
                 for j, key in enumerate(("h", "dsa", "ids", "rw"))}  # fmt: skip
            for i in range(self.L):
                r[f"kda_state{i}"] = states[n]["kda"][i]
            r["ki_cache"] = states[n]["ki"]
            res.append(r)
        return res

    def cell_v3(self, cmp):
        L = 12
        seqs = [self.make_seq(L, 600 + i) for i in range(3)]
        ref = self.run(seqs)
        for n, got in enumerate(self._decode_all(seqs, 0)):
            self._cmp_results(cmp, f"decode.seq{n}", got, ref[n])
        return f"{self.L}-layer synthetic chain: prefill vs {L} token-by-token decode steps"

    def cell_v4(self, cmp):
        L = 37
        seqs = [self.make_seq(L, 610 + i) for i in range(2)]
        ref = self.run(seqs)
        for size in (1, 5, 8, 16, L):
            states = [self._new_state() for _ in seqs]
            outs = [
                self.forward([s["x"][a : a + size] for s in seqs], states)
                for a in range(0, L, size)
            ]
            for n in range(2):
                for j, key in enumerate(("h", "dsa", "ids", "rw")):
                    got = torch.cat(
                        [o[j].split(min(size, L - a))[n] for o, a in
                         zip(outs, range(0, L, size), strict=True)]
                    )  # fmt: skip
                    cmp.compare(f"chunk{size}.seq{n}.{key}", got, ref[n][key])
                for i in range(self.L):
                    cmp.compare(f"chunk{size}.seq{n}.state{i}", states[n]["kda"][i],
                                ref[n][f"kda_state{i}"])  # fmt: skip
                cmp.compare(f"chunk{size}.seq{n}.ki", states[n]["ki"], ref[n]["ki_cache"])
        return f"{L} tokens in chunks 1/5/8/16/{L}; KDA state + indexer-key cache handed off"

    def cell_v8(self, cmp):
        seqs = [self.make_seq(10, 620 + i) for i in range(3)]
        ref = self.run(seqs)
        for slot_seed in (11, 12, 13):  # other slot assignments, NaN in the unused slots
            for n, got in enumerate(self._decode_all(seqs, slot_seed)):
                self._cmp_results(cmp, f"slots{slot_seed}.seq{n}", got, ref[n])
        return "decode with a different random slot mapping and NaN neighbour slots per step"

    def cell_v6(self, cmp):
        raise NotApplicable(
            "graph capture is covered per op; the chain reads host metadata and allocates per layer"
        )
