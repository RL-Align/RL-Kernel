# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Layer-pipelined full 93-layer Kimi-K3.1 chain over NCCL ranks (RFC #924 item 29).

The released checkpoint (1.56 TB) does not fit one 8-GPU node, so the decoder is cut into
contiguous layer ranges, one per rank (:func:`~rl_engine.validation.k31_full93.checkpoint.
plan_stages`). :class:`StageChain` is the item 27/28 :class:`K31Chain` with ``_forward`` split at
the stage boundaries:

* rank 0 embeds; every rank runs its own layers with the unchanged ``run_layer``; the AttnRes
  state crossing a boundary is the ``prefix [T, H]`` and the committed block history
  ``[T, k, H]`` (BF16), sent with NCCL point-to-point (a byte copy);
* the last rank runs the output AttnRes, final norm and LM-head logp and broadcasts the FP32
  selected-token logp to every rank, so train and rollout drivers are unchanged;
* each rank records the boundaries of its own layers in its own :class:`BoundaryStore`
  (host-offloaded); :func:`gather_drift` merges the per-rank first-drift reports in layer order.

A layer always runs whole on one GPU, so the placement does not enter the arithmetic: the
boundary tensors are those of a single-device 93-layer chain with the same operators.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import torch
import torch.distributed as dist
from torch import Tensor

from rl_engine.validation.k31_chain.boundaries import BoundaryStore, compare_stores
from rl_engine.validation.k31_chain.chain import K31Chain, StrictOps
from rl_engine.validation.k31_chain.config import DIMS
from rl_engine.validation.k31_full93.weights import StageWeights


class StageChain(K31Chain):
    """One pipeline stage of the 93-layer chain (layers ``[w.lo, w.hi)``)."""

    def __init__(
        self,
        weights: StageWeights,
        ops: Optional[StrictOps] = None,
        *,
        rank: int,
        world: int,
        trace_history: bool = True,
    ):
        self.rank, self.world = int(rank), int(world)
        super().__init__(cast(Any, weights), ops, trace_history=trace_history, offload_store=True)
        self.truncated = weights.end != weights.num_layers

    @property
    def first(self) -> bool:
        return self.rank == 0

    @property
    def last(self) -> bool:
        return self.rank == self.world - 1

    def _prep(self):
        for li in range(self.w.lo, self.w.hi):
            lw = self.w.layers[li]
            t = lw.t
            if lw.kind == "kda":
                for s in "qkv":
                    t[f"conv_{s}"] = t[f"self_attn.{s}_conv1d.weight"].reshape(-1, DIMS.conv_width)
            if lw.mlp == "moe" and "gate_f32" not in t:
                t["gate_f32"] = t["block_sparse_moe.gate.weight"].float().contiguous()

    # ------------------------------------------------------------------ point-to-point
    def _send_state(self, prefix: Tensor, hist: Tensor) -> None:
        dst = self.rank + 1
        shape = torch.tensor([prefix.shape[0], hist.shape[1]], dtype=torch.int64, device="cuda")
        dist.send(shape, dst)
        dist.send(prefix.contiguous(), dst)
        dist.send(hist.contiguous(), dst)

    def _recv_state(self) -> Tuple[Tensor, Tensor]:
        src = self.rank - 1
        shape = torch.empty(2, dtype=torch.int64, device="cuda")
        dist.recv(shape, src)
        t, k = (int(v) for v in shape.tolist())
        prefix = torch.empty(t, DIMS.hidden, dtype=torch.bfloat16, device="cuda")
        hist = torch.empty(t, k, DIMS.hidden, dtype=torch.bfloat16, device="cuda")
        dist.recv(prefix, src)
        dist.recv(hist, src)
        return prefix, hist

    # ------------------------------------------------------------------ forward
    def _head(self, prefix, hist, targets, seg, store, grad=False):
        if grad:
            raise NotImplementedError("the full 93-layer chain is forward-only (item 29)")
        ops = self.ops
        mix = ops.attn_res(prefix, ops.gather(hist), self.w.out_res_norm, self.w.out_res_proj)
        self._rec(store, seg, -1, "attnres", "output_mix", mix, "attn_res")
        fin = ops.rmsnorm(mix, self.w.final_norm, DIMS.eps)
        self._rec(store, seg, -1, "norm", "final_norm", fin, "rmsnorm")
        logp, lse = ops.lm_logp(fin, self.w.lm_head, targets)
        self._rec(store, seg, -1, "lm_head_logp", "lse", lse, "lmhead")
        self._rec(store, seg, -1, "lm_head_logp", "logp", logp, "lmhead")
        return logp, fin

    def _forward(self, ids, targets, seg, rt, store, grad=False):
        if grad:
            raise NotImplementedError("the full 93-layer chain is forward-only (item 29)")
        if self.first:
            prefix = self.w.embed(ids)
            self._rec(store, seg, -1, "embedding", "embed", prefix, "torch")
            hist = None
        else:
            prefix, hist = self._recv_state()
        for li in range(self.w.lo, self.w.hi):
            prefix, hist = self.run_layer(li, prefix, hist, seg, rt, store, grad)
        logp = torch.empty(ids.numel(), dtype=torch.float32, device=ids.device)
        if self.last:
            logp, _ = self._head(prefix, hist, targets, seg, store)
        else:
            self._send_state(prefix, hist)
        dist.broadcast(logp, self.world - 1)
        return logp, None

    def run_train_backward(self, *a, **k):  # pragma: no cover - explicit scope
        raise NotImplementedError("the full 93-layer chain is forward-only (item 29)")


# --------------------------------------------------------------------------- drift aggregation


def gather_drift(
    a: BoundaryStore,
    b: BoundaryStore,
    cu: Sequence[int],
    rows: Optional[Tensor] = None,
    *,
    ignore: Sequence[str] = (),
) -> dict:
    """Compare this rank's stores, gather every rank's report, merge them in layer order.

    Rank order is layer order (contiguous stages); global (``layer == -1``) boundaries live on the
    first (embedding) and last (head) ranks and are placed accordingly. Returns the merged report
    (identical on every rank).
    """
    rep = compare_stores(a, b, cu, rows, ignore=ignore).to_dict()
    world = dist.get_world_size()
    reports: List[Any] = [None] * world
    dist.all_gather_object(reports, rep)
    merged: Dict[str, Any] = {
        "bitwise_zero": all(r["bitwise_zero"] for r in reports),
        "compared_boundaries": sum(r["compared_boundaries"] for r in reports),
        "identical_boundaries": sum(r["identical_boundaries"] for r in reports),
        "first_drift": None,
        "first_drift_rank": None,
        "growth": [],
    }
    for rk, r in enumerate(reports):
        for g in r["growth"]:
            merged["growth"].append(dict(g, rank=rk))
        if merged["first_drift"] is None and r["first_drift"] is not None:
            merged["first_drift"] = r["first_drift"]
            merged["first_drift_rank"] = rk
    return merged


def logp_compare(a: Tensor, b: Tensor, rows: Optional[Tensor] = None) -> dict:
    """Bitwise comparison of two FP32 selected-logp vectors (optionally on a row subset)."""
    if rows is not None:
        a, b = a[rows], b[rows]
    ai, bi = a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)
    neq = ai != bi
    diff = (a.double() - b.double()).abs()
    return {
        "rows": int(a.numel()),
        "bitwise_equal": not bool(neq.any()),
        "rows_differing": int(neq.sum()),
        "max_abs_diff": float(diff.max()) if diff.numel() else 0.0,
    }


__all__ = ["StageChain", "gather_drift", "logp_compare"]
