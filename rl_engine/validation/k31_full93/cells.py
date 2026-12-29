# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Item 29 cells on the layer-pipelined full 93-layer chain.

Strict cells (every one must be bitwise zero: all op boundaries and the FP32 selected logp):

* ``S1_train_vs_rollout``: trainer recompute (packed varlen prefill of all requests) vs rollout
  (per-request chunked prefill through the hybrid cache, then batched token-by-token decode);
* ``S2_train_reordered``: the trainer recompute with the requests packed in reverse order;
* ``S3_train_subset``: request 1 recomputed alone, request 0 + 2 recomputed together;
* ``S4_rollout_other_schedule``: rollout with another chunk size and decode length vs train.

Negative controls (each must be detected, with the first drift at the expected boundary):

* ``C1_cublas_gemm``: rollout dense projections through default cuBLAS;
* ``C2_arrival_combine``: rollout MoE combine in expert-id order;
* ``C3_stale_expert``: rollout with ONE routed expert of one layer at another weight version
  (one E8M0 scale byte of ``w2`` moved by +1, i.e. that 32-group doubled), the expert being the
  most-routed one of that layer in the train baseline.
"""

from __future__ import annotations

import gc
import time
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.distributed as dist

from rl_engine.validation.k31_chain.chain import Fixture, RunResult
from rl_engine.validation.k31_full93.ops import C1CublasGemm, C2ArrivalCombine, PortableStrictOps
from rl_engine.validation.k31_full93.pipeline import StageChain, gather_drift, logp_compare
from rl_engine.validation.k31_full93.weights import StageWeights

#: (layer, ops) where each control's first drift must appear; ``None`` = decided at run time
EXPECTED_FIRST_DRIFT: Dict[str, tuple] = {
    # the first dense projections of layer 0 (KDA) see decode/chunk batch shapes
    "C1_cublas_gemm": (0, {"q_proj", "k_proj", "v_proj"}),
    # layer 0 is dense; layer 1 is the first MoE layer
    "C2_arrival_combine": (1, {"moe_combine"}),
}


def fixture_from_ids(requests: Sequence[Sequence[int]], device: str) -> Fixture:
    """Fixture whose request ``r`` has inputs ``ids[:-1]`` and next-token targets ``ids[1:]``."""
    cu = [0]
    ins, tgts = [], []
    for ids in requests:
        t = torch.tensor(list(ids), dtype=torch.int64)
        if t.numel() < 2:
            raise ValueError("every request needs at least two tokens")
        ins.append(t[:-1].to(device))
        tgts.append(t[1:].to(device))
        cu.append(cu[-1] + t.numel() - 1)
    return Fixture(tuple(int(i.numel()) for i in ins), ins, tgts, cu)


def random_requests(lengths: Sequence[int], vocab: int, seed: int) -> List[List[int]]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (int(n) + 1,), generator=gen).tolist() for n in lengths]


def row_mask(fx: Fixture, reqs: Sequence[int], device) -> torch.Tensor:
    m = torch.zeros(fx.total, dtype=torch.bool, device=device)
    for r in reqs:
        m[fx.cu[r] : fx.cu[r + 1]] = True
    return m


@contextmanager
def stale_expert(w: StageWeights, layer: int, expert: int):
    """Serve ``expert`` of ``layer`` from another weight version (scale byte [0, 0] of w2 + 1)."""
    if not w.owned(layer):
        yield
        return
    scale = w.layers[layer].packed[expert]["w2"][1]
    old = scale[0, 0].clone()
    if int(old) >= 254:
        raise ValueError("scale byte too large to perturb")
    scale[0, 0] = old + 1
    try:
        yield
    finally:
        scale[0, 0] = old


class Full93Cells:
    def __init__(
        self,
        weights: StageWeights,
        fx: Fixture,
        *,
        rank: int,
        world: int,
        chunk: int = 512,
        decode_tokens: int = 16,
        log: Callable[[str], None] = print,
    ):
        self.w, self.fx, self.rank, self.world = weights, fx, rank, world
        self.chunk, self.decode = chunk, decode_tokens
        self.log = log
        self.strict = StageChain(weights, PortableStrictOps(), rank=rank, world=world)
        self.base: Optional[RunResult] = None
        self.dev = weights.device
        self.rows: Dict[str, dict] = {}

    # ------------------------------------------------------------------ helpers
    def _timed(self, name: str, fn):
        dist.barrier()
        t0 = time.time()
        out = fn()
        dist.barrier()
        secs = time.time() - t0
        self.log(f"[{name}] {secs:.1f}s")
        return out, secs

    def _cmp(self, a: RunResult, b: RunResult, reqs=None) -> dict:
        rows = None if reqs is None else row_mask(self.fx, reqs, self.dev)
        drift = gather_drift(a.store, b.store, self.fx.cu, rows)
        lp = logp_compare(a.logp, b.logp, rows)
        return {
            "bitwise_zero": bool(drift["bitwise_zero"] and lp["bitwise_equal"]),
            "logp": lp,
            "drift": drift,
        }

    def _free(self, *runs):
        for r in runs:
            del r
        gc.collect()
        torch.cuda.empty_cache()

    def baseline(self) -> RunResult:
        if self.base is None:
            self.base, secs = self._timed("train baseline", lambda: self.strict.run_train(self.fx))
            self.rows["S0_train"] = {
                "seconds": secs,
                "tokens": self.fx.total,
                "nll_mean": float(-self.base.logp.mean()),
                "logp_sha256": _sha(self.base.logp),
            }
        return self.base

    # ------------------------------------------------------------------ strict cells
    def S1(self) -> dict:
        base = self.baseline()
        roll, secs = self._timed(
            "rollout",
            lambda: self.strict.run_rollout(self.fx, chunk=self.chunk, decode_tokens=self.decode),
        )
        row = self._cmp(base, roll)
        row.update(seconds=secs, rollout=roll.extra, logp_sha256=_sha(roll.logp))
        self.rows["S1_train_vs_rollout"] = row
        self._free(roll)
        return row

    def S2(self) -> dict:
        base = self.baseline()
        order = list(range(self.fx.n))[::-1]
        r, secs = self._timed(
            "train reordered", lambda: self.strict.run_train(self.fx, order=order)
        )
        row = self._cmp(base, r)
        row.update(seconds=secs, order=order)
        self.rows["S2_train_reordered"] = row
        self._free(r)
        return row

    def S3(self) -> dict:
        base = self.baseline()
        out = {}
        groups = [[1], [0, 2]] if self.fx.n >= 3 else [[i] for i in range(self.fx.n)]
        for reqs in groups:
            r, secs = self._timed(
                f"train subset {reqs}", lambda: self.strict.run_train(self.fx, order=reqs)
            )
            out["+".join(map(str, reqs))] = dict(self._cmp(base, r, reqs), seconds=secs)
            self._free(r)
        row = {"cases": out, "bitwise_zero": all(c["bitwise_zero"] for c in out.values())}
        self.rows["S3_train_subset"] = row
        return row

    def S4(self, chunk: int = 300, extra_decode: int = 5) -> dict:
        base = self.baseline()
        roll, secs = self._timed(
            "rollout other schedule",
            lambda: self.strict.run_rollout(
                self.fx, chunk=chunk, decode_tokens=self.decode + extra_decode, seed=11
            ),
        )
        row = self._cmp(base, roll)
        row.update(seconds=secs, chunk=chunk, decode_tokens=self.decode + extra_decode)
        self.rows["S4_rollout_other_schedule"] = row
        self._free(roll)
        return row

    # ------------------------------------------------------------------ controls
    def _control(self, key: str, chain: StageChain, expected: tuple, ctx=None) -> dict:
        base = self.baseline()
        if ctx is None:
            roll, secs = self._timed(
                key,
                lambda: chain.run_rollout(self.fx, chunk=self.chunk, decode_tokens=self.decode),
            )
        else:
            with ctx:
                roll, secs = self._timed(
                    key,
                    lambda: chain.run_rollout(self.fx, chunk=self.chunk, decode_tokens=self.decode),
                )
        row = self._cmp(base, roll)
        f = row["drift"]["first_drift"]
        lay, ops = expected
        row.update(
            seconds=secs,
            detected=not row["bitwise_zero"],
            expected_first_drift={"layer": lay, "ops": sorted(ops)},
            first_drift_correct=bool(f is not None and f["layer"] == lay and f["name"] in ops),
        )
        growth = row["drift"]["growth"]
        by_layer: Dict[int, int] = {}
        for g in growth:
            by_layer[g["layer"]] = max(by_layer.get(g["layer"], 0), g["mismatch_rows"])
        row["drift_rows_by_layer"] = sorted(by_layer.items())  # layer -1 = embedding / head
        row["drift"]["growth_boundaries"] = len(growth)
        row["drift"]["growth"] = growth[:12]  # keep the summary small
        self.rows[key] = row
        self._free(roll)
        return row

    def C1(self) -> dict:
        chain = StageChain(self.w, C1CublasGemm(), rank=self.rank, world=self.world)
        return self._control("C1_cublas_gemm", chain, EXPECTED_FIRST_DRIFT["C1_cublas_gemm"])

    def C2(self) -> dict:
        chain = StageChain(self.w, C2ArrivalCombine(), rank=self.rank, world=self.world)
        return self._control(
            "C2_arrival_combine", chain, EXPECTED_FIRST_DRIFT["C2_arrival_combine"]
        )

    def C3(self, layer: int) -> dict:
        """Stale expert at ``layer``: the expert most routed to in the train baseline."""
        base = self.baseline()
        key = (layer, "router", "moe_ids")
        pick = torch.zeros(1, dtype=torch.int64, device=self.dev)
        if self.w.owned(layer):
            ids = base.store.full(key).reshape(-1).long()
            pick[0] = torch.bincount(ids, minlength=896).argmax()
        dist.broadcast(pick, _owner_rank(self.w, layer, self.world))
        expert = int(pick.item())
        row = self._control(
            "C3_stale_expert",
            self.strict,
            (layer, {"expert_out"}),
            ctx=stale_expert(self.w, layer, expert),
        )
        row["stale_expert"] = {"layer": layer, "expert": expert, "perturbation": "w2 scale[0,0]+1"}
        return row


def _owner_rank(w: StageWeights, layer: int, world: int) -> int:
    t = torch.tensor([1 if w.owned(layer) else 0], dtype=torch.int64, device="cuda")
    flags = [torch.zeros_like(t) for _ in range(world)]
    dist.all_gather(flags, t)
    return [int(f.item()) for f in flags].index(1)


def _sha(t: torch.Tensor) -> str:
    import hashlib

    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


__all__ = ["EXPECTED_FIRST_DRIFT", "Full93Cells", "fixture_from_ids", "random_requests"]
