# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row-wise strict ops under test and the generic variant cells (V1, V2, V3, V4, V5, V6, V7).

A *row op* maps ``R`` independent rows (first dimension of every input) to outputs whose first
dimension is also ``R`` (forward results and the row-wise gradients). Every cell compares the
bytes of the target rows between two executions that differ only in the batch construction.
Parameters that are shared by all rows (gate matrix, norm weights) are fixed per op; thei
gradients reduce over rows by definition and are covered by the per-row partials the ops expose
(``attn_res_mix_param_grad_rows``).
"""

from __future__ import annotations

from typing import Callable

import torch

from rl_engine.contracts.operators.attn_res import AttnResContract
from rl_engine.contracts.operators.dsa_topk import DSATopKContract
from rl_engine.contracts.operators.k31_router import K31RouterContract
from rl_engine.ops.activation.situ_glu import situ_glu
from rl_engine.ops.attention.dsa_topk import dsa_topk_decode, dsa_topk_select
from rl_engine.ops.norm.attn_res import attn_res_mix, attn_res_mix_param_grad_rows
from rl_engine.ops.router.k31_router import k31_router_backward_dx, k31_router_forward
from rl_engine.validation.k31_regression.core import Comparator, NotApplicable, gen

Rows = dict[str, torch.Tensor]

SIZES: dict[str, dict] = {
    "k31": dict(
        rows=53, before=129, after=7, chunk_rows=61, hidden=7168, situ_i=2048, k_blocks=5,
        dsa_width=4096, dsa_top_k=2048, pad_to=64, cap_rows=64, live_rows=5,
        kda=dict(H=96, HV=96, K=128, V=128, ckpt=16, lens=(150, 37, 64, 1), step_len=48),
        chain=dict(hidden=256, H=4, K=64, layers=3, inter=128, di=32, top_k=64),
    ),
    "small": dict(
        rows=21, before=40, after=5, chunk_rows=33, hidden=1024, situ_i=256, k_blocks=3,
        dsa_width=512, dsa_top_k=64, pad_to=32, cap_rows=32, live_rows=3,
        kda=dict(H=2, HV=4, K=64, V=64, ckpt=16, lens=(70, 19, 33, 1), step_len=24),
        chain=dict(hidden=128, H=2, K=64, layers=2, inter=64, di=16, top_k=32),
    ),
}  # fmt: skip


# --------------------------------------------------------------------------- row helpers


def cat_rows(parts: list[Rows]) -> Rows:
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def slice_rows(d: Rows, a: int, b: int) -> Rows:
    return {k: v[a:b] for k, v in d.items()}


def index_rows(d: Rows, idx: torch.Tensor) -> Rows:
    return {k: v[idx.to(v.device)] for k, v in d.items()}


def clone_rows(d: Rows) -> Rows:
    return {k: v.clone() for k, v in d.items()}


# --------------------------------------------------------------------------- base class


class RowOp:
    name = "row_op"
    graph_reason = "no capturable forward"
    v8_reason = "stateless row op: there is no cache to mutate"

    def __init__(self, size: str, device: str = "cuda") -> None:
        self.size = size
        self.cfg = SIZES[size]
        self.device = device

    # ---- to override
    def make(self, rows: int, seed: int, wild: bool = False) -> Rows:
        raise NotImplementedErro

    def run(self, inp: Rows) -> Rows:
        raise NotImplementedErro

    def graph_run(self, inp: Rows) -> Rows:
        raise NotApplicable(self.graph_reason)

    # ---- padding rows: zeros for float tensors (integer metadata stays valid) or wild garbage
    def pad(self, rows: int, kind: str, seed: int) -> Rows:
        d = self.make(rows, seed, wild=(kind == "garbage"))
        if kind == "zeros":
            d = {k: (torch.zeros_like(v) if v.is_floating_point() else v) for k, v in d.items()}
        return d

    # ---- cells
    def cell_v1(self, cmp: Comparator) -> None:
        c = self.cfg
        base = self.make(c["rows"], 10)
        alone = self.run(base)
        x = self.make(c["before"], 11)
        y = self.make(c["after"], 12)
        R = c["rows"]
        layouts = {
            "before": ([x, base], c["before"]),
            "after": ([base, y], 0),
            "both": ([x, base, y], c["before"]),
        }
        for tag, (parts, off) in layouts.items():
            out = self.run(cat_rows(parts))
            cmp.compare_dicts(f"{tag}.", slice_rows(out, off, off + R), alone)
        # one row on its own against the same row inside the full batch
        for i in (0, R // 2, R - 1):
            one = self.run(slice_rows(base, i, i + 1))
            cmp.compare_dicts(f"row{i}.", one, slice_rows(alone, i, i + 1))

    def cell_v2(self, cmp: Comparator) -> None:
        c = self.cfg
        base = self.make(c["rows"], 20)
        alone = self.run(base)
        R = c["rows"]
        g = torch.Generator().manual_seed(7)
        for tag, perm in {"random": torch.randperm(R, generator=g),
                          "reverse": torch.arange(R - 1, -1, -1)}.items():  # fmt: skip
            out = self.run(index_rows(base, perm))
            cmp.compare_dicts(f"{tag}.", out, index_rows(alone, perm))

    def cell_v3(self, cmp: Comparator) -> None:
        c = self.cfg
        n = 16
        base = self.make(c["rows"], 30)
        alone = self.run(base)
        outs = [self.run(slice_rows(base, i, i + 1)) for i in range(n)]
        cmp.compare_dicts("decode1.", cat_rows(outs), slice_rows(alone, 0, n))
        return f"{n} single-row calls (decode shape) vs one {c['rows']}-row call (prefill shape)"

    def cell_v4(self, cmp: Comparator) -> None:
        R = self.cfg["chunk_rows"]
        base = self.make(R, 40)
        alone = self.run(base)
        for size in (1, 2, 3, 7, 16, 50, R):
            outs = [self.run(slice_rows(base, a, min(a + size, R))) for a in range(0, R, size)]
            cmp.compare_dicts(f"chunk{size}.", cat_rows(outs), alone)
        return f"{R} rows in chunks of 1, 2, 3, 7, 16, 50, {R}"

    def cell_v5(self, cmp: Comparator) -> None:
        lens = [0, 1, 5, 17, 9, 13]
        lmax = max(lens)
        B = len(lens)
        padded = self.make(B * lmax, 50, wild=True)  # garbage everywhere, valid rows included
        valid = torch.cat([torch.arange(b * lmax, b * lmax + n) for b, n in enumerate(lens)])
        packed = index_rows(padded, valid)
        out_packed = self.run(packed)
        # unpack -> pad rows stay zero, valid rows round-trip
        for k, v in padded.items():
            full = torch.zeros_like(v)
            full[valid.to(v.device)] = packed[k]
            cmp.compare(f"roundtrip.{k}", full[valid.to(v.device)], v[valid.to(v.device)])
        off = 0
        for b, n in enumerate(lens):
            if n == 0:
                continue
            alone = self.run(slice_rows(padded, b * lmax, b * lmax + n))
            cmp.compare_dicts(f"seq{b}.", slice_rows(out_packed, off, off + n), alone)
            off += n
        unpacked = {}
        for k, v in out_packed.items():
            full = torch.zeros(B * lmax, *v.shape[1:], dtype=v.dtype, device=v.device)
            full[valid.to(v.device)] = v
            unpacked[k] = full
        # the padded positions of the unpacked output carry no data
        pad_mask = torch.ones(B * lmax, dtype=torch.bool)
        pad_mask[valid] = False
        for k, v in unpacked.items():
            zeros = torch.zeros_like(v[pad_mask.to(v.device)])
            cmp.compare(f"pad_untouched.{k}", v[pad_mask.to(v.device)], zeros)
        return f"padded [{B} x {lmax}] layout, lengths {lens}"

    def cell_v6(self, cmp: Comparator) -> None:
        c = self.cfg
        R = c["rows"]
        inp = self.make(R, 60)
        eager = self.graph_run(inp)  # also raises NotApplicable when there is no graph path
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            for _ in range(2):
                self.graph_run(clone_rows(inp))
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        static = clone_rows(inp)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_static = self.graph_run(static)
        graph.replay()
        cmp.compare_dicts("replay.", out_static, eager)
        inp2 = self.make(R, 61)
        for k in static:
            static[k].copy_(inp2[k])
        graph.replay()
        cmp.compare_dicts("mutated.", out_static, self.graph_run(inp2))
        graph.replay()  # replaying twice on unchanged inputs is idempotent
        cmp.compare_dicts("replay_again.", out_static, self.graph_run(inp2))
        # padded capture: graph for ``cap_rows``, live batch of ``live_rows`` + garbage padding
        cap, live = c["cap_rows"], c["live_rows"]
        pad_inp = self.make(cap, 62)
        gpad = clone_rows(pad_inp)
        graph2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph2):
            out_pad = self.graph_run(gpad)
        for seed, kind in ((63, "garbage"), (64, "zeros")):
            live_in = self.make(live, seed)
            filler = self.pad(cap - live, kind, seed + 100)
            for k in gpad:
                gpad[k].copy_(torch.cat([live_in[k], filler[k]]))
            graph2.replay()
            expect = self.graph_run(live_in)
            cmp.compare_dicts(f"padded_{kind}.", slice_rows(out_pad, 0, live), expect)
        return (
            f"captured at {R} rows (replay, in-place mutation) and at {cap} rows with {live} live"
        )

    def cell_v7(self, cmp: Comparator) -> str:
        c = self.cfg
        R, pad_to = c["rows"], c["pad_to"]
        base = self.make(R, 70)
        alone = self.run(base)
        notes = []
        for kind in ("zeros", "garbage"):
            filler = self.pad(pad_to - R, kind, 71)
            for tag, parts, off in (
                ("tail", [base, filler], 0),
                ("head", [filler, base], pad_to - R),
            ):
                out = self.run(cat_rows(parts))
                cmp.compare_dicts(f"{kind}_{tag}.", slice_rows(out, off, off + R), alone)
                if tag == "tail":
                    pad_out = slice_rows(out, R, pad_to)
                    bad = sum(
                        int((~torch.isfinite(v)).sum())
                        for v in pad_out.values()
                        if v.is_floating_point()
                    )
                    notes.append(f"{kind}: non-finite pad outputs {bad}")
        return f"{R} live rows padded to {pad_to}; " + ", ".join(notes)

    def cell_v8(self, cmp: Comparator) -> None:
        raise NotApplicable(self.v8_reason)


# --------------------------------------------------------------------------- SiTU-GLU


class SituOp(RowOp):
    """Strict SiTU-GLU (#931) forward + dx + dw with per-row routing weights (K3.1 betas)."""

    BETA, LINEAR_BETA = 4.0, 25.0

    def __init__(self, size: str, impl: str = "cuda", device: str = "cuda") -> None:
        super().__init__(size, device)
        self.impl = impl
        self.name = "situ_glu" if impl == "cuda" else f"situ_glu[{impl}]"

    def make(self, rows, seed, wild=False):
        g = gen(seed, self.device)
        inter = self.cfg["situ_i"]
        scale = 1e3 if wild else 2.0
        return {
            "x": (torch.randn(rows, 2 * inter, generator=g, device=self.device) * scale).bfloat16(),
            "w": torch.rand(rows, generator=g, device=self.device) + 0.1,
            "dout": torch.randn(rows, inter, generator=g, device=self.device).bfloat16(),
        }

    def _apply(self, x, w):
        return situ_glu(x, beta=self.BETA, linear_beta=self.LINEAR_BETA, routing_weights=w,
                        impl=self.impl)  # fmt: skip

    def run(self, inp):
        x = inp["x"].clone().requires_grad_()
        w = inp["w"].clone().requires_grad_()
        out = self._apply(x, w)
        out.backward(inp["dout"])
        return {"out": out.detach(), "dx": x.grad, "dw": w.grad}

    def graph_run(self, inp):
        with torch.no_grad():
            return {"out": self._apply(inp["x"], inp["w"])}


# --------------------------------------------------------------------------- AttnRes


class AttnResOp(RowOp):
    """Strict AttnRes mix (#935): forward, d_prefix, d_block and per-row score-weight partials."""

    name = "attn_res_mix"

    def __init__(self, size: str, device: str = "cuda") -> None:
        super().__init__(size, device)
        H = self.cfg["hidden"]
        g = gen(900, device)
        self.H, self.k = H, self.cfg["k_blocks"]
        self.contract = AttnResContract(hidden=H, eps=1e-5)
        self.nw = (1.0 + 0.2 * torch.randn(H, generator=g, device=device)).contiguous()
        self.pw = torch.randn(H, generator=g, device=device).contiguous()

    def make(self, rows, seed, wild=False):
        g = gen(seed, self.device)
        scale = 1e3 if wild else 1.0
        return {
            "prefix": (
                torch.randn(rows, self.H, generator=g, device=self.device) * scale
            ).bfloat16(),
            "block": (
                torch.randn(rows, self.k, self.H, generator=g, device=self.device) * scale
            ).bfloat16(),
            "dout": torch.randn(rows, self.H, generator=g, device=self.device).bfloat16(),
        }

    def run(self, inp):
        with torch.no_grad():
            out = attn_res_mix(
                inp["prefix"], inp["block"], self.nw, self.pw, contract=self.contract
            )
        dp, db, sw = attn_res_mix_param_grad_rows(
            inp["prefix"], inp["block"], self.nw, self.pw, inp["dout"].contiguous(),
            contract=self.contract,
        )  # fmt: skip
        return {"out": out, "d_prefix": dp, "d_block": db, "score_weight_rows": sw}

    def graph_run(self, inp):
        with torch.no_grad():
            return {"out": attn_res_mix(inp["prefix"], inp["block"], self.nw, self.pw,
                                        contract=self.contract)}  # fmt: skip


# --------------------------------------------------------------------------- route


class RouterOp(RowOp):
    """Strict K3.1 router (#958): top-16 of 896 (weights, ids, logits) and the dX backward."""

    name = "k31_router"

    def __init__(self, size: str, device: str = "cuda") -> None:
        super().__init__(size, device)
        H = self.cfg["hidden"]
        g = gen(901, device)
        self.contract = K31RouterContract(hidden_size=H)
        self.weight = (torch.randn(896, H, generator=g, device=device) * 0.02).contiguous()
        self.bias = (torch.randn(896, generator=g, device=device) * 5e-3).contiguous()
        self.H = H

    def make(self, rows, seed, wild=False):
        g = gen(seed, self.device)
        scale = 30.0 if wild else 1.0
        return {
            "hidden": (
                torch.randn(rows, self.H, generator=g, device=self.device) * scale
            ).bfloat16(),
            "d_weights": torch.randn(rows, 16, generator=g, device=self.device) * 0.1,
        }

    def run(self, inp):
        with torch.no_grad():
            w, ids, logits = k31_router_forward(
                inp["hidden"], self.weight, self.bias, self.contract
            )
            dx = k31_router_backward_dx(logits, ids, inp["d_weights"].contiguous(), self.weight,
                                        self.contract, torch.float32)  # fmt: skip
        return {"weights": w, "ids": ids, "logits": logits, "dx": dx}

    def graph_run(self, inp):
        with torch.no_grad():
            w, ids, logits = k31_router_forward(inp["hidden"], self.weight, self.bias,
                                                self.contract, validate=False)  # fmt: skip
        return {"weights": w, "ids": ids, "logits": logits}


# --------------------------------------------------------------------------- DSA top-k rows


def dsa_scores(rows: int, width: int, g: torch.Generator, device, wild: bool = False):
    """FP32 scores, alternate rows tie-heavy (16 distinct values) so the tie rule is exercised."""
    smooth = torch.randn(rows, width, generator=g, device=device)
    ties = torch.randint(0, 16, (rows, width), generator=g, device=device).float() / 4.0
    use_ties = (torch.arange(rows, device=device) % 2 == 0)[:, None]
    s = torch.where(use_ties, ties, smooth)
    return s * 1e3 if wild else s


class DSASelectOp(RowOp):
    """``dsa_topk_select`` (#932): rank columns ``[start, end)`` of each score row, top-k."""

    name = "dsa_topk_select"

    def __init__(self, size: str, device: str = "cuda") -> None:
        super().__init__(size, device)
        self.W = self.cfg["dsa_width"]
        self.contract = DSATopKContract(top_k=self.cfg["dsa_top_k"])

    def make(self, rows, seed, wild=False):
        g = gen(seed, self.device)
        W, k = self.W, self.contract.top_k
        ends = torch.randint(k // 4, W + 1, (rows,), generator=g, device=self.device)
        starts = torch.where(
            torch.rand(rows, generator=g, device=self.device) < 0.5,
            torch.zeros_like(ends),
            (torch.rand(rows, generator=g, device=self.device) * (ends // 2)).long(),
        )
        return {
            "scores": dsa_scores(rows, W, g, self.device, wild),
            "starts": starts.int(),
            "ends": ends.int(),
        }

    def run(self, inp):
        return {"idx": dsa_topk_select(inp["scores"], inp["starts"], inp["ends"],
                                       contract=self.contract)}  # fmt: skip

    def graph_run(self, inp):
        return {"idx": dsa_topk_select(inp["scores"], inp["starts"], inp["ends"],
                                       contract=self.contract, check_ranges=False)}  # fmt: skip


class DSADecodeOp(RowOp):
    """``dsa_topk_decode`` (#932): one query per sequence over ``context_lens`` of history."""

    name = "dsa_topk_decode"

    def __init__(self, size: str, device: str = "cuda") -> None:
        super().__init__(size, device)
        self.W = self.cfg["dsa_width"]
        self.contract = DSATopKContract(top_k=self.cfg["dsa_top_k"])
        self.v8_reason = ""

    def make(self, rows, seed, wild=False):
        g = gen(seed, self.device)
        ctx = torch.randint(1, self.W + 1, (rows,), generator=g, device=self.device).int()
        return {"scores": dsa_scores(rows, self.W, g, self.device, wild), "ctx": ctx}

    def run(self, inp):
        return {"idx": dsa_topk_decode(inp["scores"], inp["ctx"], contract=self.contract)}

    def graph_run(self, inp):
        return {"idx": dsa_topk_decode(inp["scores"], inp["ctx"], contract=self.contract,
                                       check_ranges=False)}  # fmt: skip

    def cell_v8(self, cmp: Comparator) -> str:
        """Paged decode after cache appends: only ``[0, context_len)`` of the cache is history."""
        W, k, dev = self.W, self.contract.top_k, self.device
        N, steps = 6, 5
        g = gen(80, dev)
        hist = torch.randint(k // 2, W - steps - 1, (N,), generator=g, device=dev)
        cache = dsa_scores(N, W, g, dev)
        garbage = lambda r: dsa_scores(r, W, g, dev, wild=True)  # noqa: E731
        pos = torch.arange(W, device=dev)[None]
        cache = torch.where(pos < hist[:, None], cache, garbage(N))  # stale data past the history
        other = garbage(9)
        for step in range(steps):
            new = dsa_scores(N, 1, g, dev)  # the appended token's index score column
            cache.scatter_(1, hist[:, None], new)
            ctx = (hist + 1).int()
            got = dsa_topk_decode(cache, ctx, contract=self.contract)
            # fresh tight buffers, one sequence per call
            for n in range(N):
                tight = cache[n : n + 1, : int(ctx[n])].contiguous()
                alone = dsa_topk_decode(tight, ctx[n : n + 1], contract=self.contract)
                cmp.compare(f"step{step}.seq{n}", got[n : n + 1], alone)
            # extra sequences inserted and the batch reordered
            perm = torch.randperm(N + 9, generator=torch.Generator().manual_seed(step))
            big = torch.cat([cache, other])[perm.to(dev)]
            big_ctx = torch.cat([ctx, torch.full((9,), W // 2, dtype=torch.int32, device=dev)])
            big_ctx = big_ctx[perm.to(dev)]
            out = dsa_topk_decode(big, big_ctx, contract=self.contract)
            inv = torch.argsort(perm).to(dev)
            cmp.compare(f"step{step}.reordered", out[inv][:N], got)
            # mutate everything past the history (freed pages reused by other sequences)
            cache = torch.where(pos < (hist + 1)[:, None], cache, garbage(N))
            again = dsa_topk_decode(cache, ctx, contract=self.contract)
            cmp.compare(f"step{step}.stale_rewritten", again, got)
            hist = hist + 1
        return f"{N} sequences, {steps} append steps, capacity {W}"


ROW_OPS: dict[str, Callable[..., RowOp]] = {
    "situ_glu": SituOp,
    "attn_res_mix": AttnResOp,
    "k31_router": RouterOp,
    "dsa_topk_select": DSASelectOp,
    "dsa_topk_decode": DSADecodeOp,
}
