# SPDX-License-Identifier: Apache-2.0
"""INK-56 topology check: the strict routed-expert layer is bitwise the same at every EP x DP shape.

The trainer runs the experts under expert parallelism (TorchTitan's dispatcher moves rows; the
strict operators compute them) and the rollout runs them on one GPU. The gate needs the
two to agree bit for bit, whatever the number of EP ranks, the data-parallel split of the
tokens or how unevenly the router loads the experts. This module checks exactly that with
real collectives and no framework:

* ``world = dp * ep`` ranks; EP groups are contiguous rank blocks of size ``ep``; the global
  token batch is cut unevenly over the ``dp`` groups and then over the ranks of a group;
* each rank routes its tokens, sends one row per (token, slot) to the rank that owns the
  expert (``all_to_all``, rows arrive source-rank major), computes its local experts with the
  strict grouped operators (the call the Miles binding makes), sends the rows back and merges
  each token's slots in slot order;
* the result of every token must equal, bit for bit, the EP1 backend run (a) on the whole
  global batch and (b) on this rank's tokens alone.

Backends: ``triton`` (ARITH v2: grouped Triton / ``torch._grouped_mm`` experts + the INK-28
slot-order merge; needs CUDA), ``reference`` (ARITH v1: per-expert deterministic GEMM; needs
CUDA) and ``fake`` (an elementwise row function; CPU, tests the dispatch bookkeeping only).

``torchrun --nproc-per-node N -m rl_engine.validation.models.inkling2.ep_shapes --ep E``
writes ``ep_shapes-ep<E>-dp<D>-<backend>.json`` (one file, rank 0) and exits non-zero on any
mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.models.inkling2.strict.moe import slot_order_merge

GATE_CAP, UP_CAP = 4.0, 25.0


def ep_slices(num_experts: int, ep: int) -> list[range]:
    """Contiguous expert ranges per EP rank (TorchTitan's ``num_experts // ep`` local experts)."""
    if ep < 1 or num_experts % ep:
        raise ValueError(f"{num_experts} experts do not divide over EP={ep}")
    per = num_experts // ep
    return [range(r * per, (r + 1) * per) for r in range(ep)]


@dataclass
class Problem:
    x: torch.Tensor  # [N, D] bf16
    ids: torch.Tensor  # [N, K] int64
    weights: torch.Tensor  # [N, K] fp32
    w13: torch.Tensor  # [E, 2F, D] bf16 (interleaved gate/up rows)
    w2: torch.Tensor  # [E, D, F] bf16


def make_problem(
    *, tokens: int, hidden: int, moe_hidden: int, experts: int, top_k: int, seed: int, skew: bool
) -> Problem:
    """Deterministic CPU problem; ``skew`` = a quarter dead experts, a quarter hot."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=g).bfloat16()
    scores = torch.rand(tokens, experts, generator=g)
    if skew:
        # interleaved so that every EP rank owns hot, normal and dead experts and none is empty
        scores[:, 0::4] += 0.12  # hot experts: most rows, the rest still fire
        scores[:, 3::4] = -1.0  # dead experts (never selected)
    ids = scores.topk(top_k, dim=-1).indices.long()
    weights = torch.softmax(torch.randn(tokens, top_k, generator=g), dim=-1)
    w13 = (torch.randn(experts, 2 * moe_hidden, hidden, generator=g) * hidden**-0.5).bfloat16()
    w2 = (torch.randn(experts, hidden, moe_hidden, generator=g) * moe_hidden**-0.5).bfloat16()
    return Problem(x, ids, weights, w13, w2)


def uneven_split(total: int, parts: int, seed: int, minimum: int = 1) -> list[int]:
    """``parts`` sizes >= ``minimum`` summing to ``total``, uneven (a rank may hold ``minimum``)."""
    if minimum > 1:
        extra = uneven_split(total - parts * (minimum - 1), parts, seed)
        return [size + minimum - 1 for size in extra]
    if total < parts:
        raise ValueError("fewer tokens than ranks")
    g = torch.Generator().manual_seed(seed)
    cuts = torch.randperm(total - 1, generator=g)[: parts - 1].sort().values.tolist()
    edges = [0, *[c + 1 for c in cuts], total]
    return [b - a for a, b in zip(edges[:-1], edges[1:], strict=True)]


# --------------------------------------------------------------------------- backends
class Backend:
    name = ""
    arith = ""

    def ep1(self, p: Problem, x, ids, weights) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def local_rows(self, rows, counts, w13, w2, first=0) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def merge(self, rows, weights) -> torch.Tensor:
        return slot_order_merge(rows, weights)


class FakeBackend(Backend):
    """Row-independent elementwise 'expert': y = bf16(x * a[e] + b[e]); EP1 = same per row."""

    name, arith = "fake", "none"

    def __init__(self, p: Problem):
        e = p.w13.shape[0]
        g = torch.Generator().manual_seed(7)
        self.a = torch.randn(e, p.x.shape[1], generator=g)
        self.b = torch.randn(e, p.x.shape[1], generator=g)

    def _row(self, rows, expert):
        return (rows.float() * self.a[expert] + self.b[expert]).bfloat16()

    def ep1(self, p, x, ids, weights):
        k = ids.shape[1]
        rows = self._row(x.repeat_interleave(k, 0), ids.reshape(-1)).view(x.shape[0], k, -1)
        return self.merge(rows, weights)

    def local_rows(self, rows, counts, w13, w2, first=0):
        expert = torch.repeat_interleave(
            torch.arange(counts.numel(), device=rows.device) + first, counts
        )
        return self._row(rows, expert)


class TritonBackend(Backend):
    """ARITH v2: what the Miles binding runs per EP rank (``_grouped_experts_triton``)."""

    name, arith = "triton", "v2"

    def ep1(self, p, x, ids, weights):
        from rl_engine.models.inkling2.strict.moe import triton_moe

        return triton_moe(x, ids, weights, p.w13, p.w2, gate_cap=GATE_CAP, up_cap=UP_CAP)

    def local_rows(self, rows, counts, w13, w2, first=0):
        from rl_engine.models.inkling2 import moe_triton as mt

        offsets = torch.zeros(counts.numel() + 1, dtype=torch.int32, device=rows.device)
        offsets[1:] = torch.cumsum(counts, 0).to(torch.int32)
        schedule = mt.expert_block_schedule(offsets, rows.shape[0])
        hidden = mt.grouped_gate_up_act(
            rows,
            w13,
            offsets,
            w13_layout="interleaved",
            gate_cap=GATE_CAP,
            up_cap=UP_CAP,
            schedule=schedule,
        )
        return mt.grouped_down(hidden, w2, offsets, schedule=schedule)


class ReferenceBackend(Backend):
    """ARITH v1: per-expert deterministic GEMM; the merge folds in ascending expert id."""

    name, arith = "reference", "v1"

    def ep1(self, p, x, ids, weights):
        from rl_engine.models.inkling2.strict.moe import reference_moe

        return reference_moe(x, ids, weights, p.w13, p.w2, gate_cap=GATE_CAP, up_cap=UP_CAP)

    def local_rows(self, rows, counts, w13, w2, first=0):
        from rl_engine.models.inkling2.strict.moe import expert_rows

        out, start = [], 0
        for expert, count in enumerate(counts.tolist()):
            if count:
                out.append(
                    expert_rows(
                        rows[start : start + count],
                        w13[expert],
                        w2[expert],
                        gate_cap=GATE_CAP,
                        up_cap=UP_CAP,
                    )
                )
                start += count
        return torch.cat(out) if out else rows[:0]


def get_backend(name: str, p: Problem) -> Backend:
    if name == "fake":
        return FakeBackend(p)
    if name == "triton":
        return TritonBackend()
    if name == "reference":
        return ReferenceBackend()
    raise ValueError(f"unknown backend {name!r}")


# --------------------------------------------------------------------------- EP forward
def ep_moe_forward(
    be: Backend,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13_local: torch.Tensor,
    w2_local: torch.Tensor,
    *,
    group: Any,
    ep_rank: int,
    ep: int,
    experts: int,
) -> torch.Tensor:
    """Dispatch -> local experts -> combine, for this rank's tokens. Data movement only."""
    n, k = ids.shape
    d = x.shape[1]
    per = experts // ep
    flat = ids.reshape(-1)
    dest = torch.div(flat, per, rounding_mode="floor")
    order = torch.argsort(dest, stable=True)
    send_rows = x.index_select(0, order // k).contiguous()
    send_ids = flat[order].contiguous()
    in_splits = torch.bincount(dest, minlength=ep)
    out_splits = torch.empty_like(in_splits)
    dist.all_to_all_single(out_splits, in_splits, group=group)
    in_l, out_l = in_splits.tolist(), out_splits.tolist()
    recv_rows = torch.empty(sum(out_l), d, dtype=x.dtype, device=x.device)
    recv_ids = torch.empty(sum(out_l), dtype=flat.dtype, device=x.device)
    dist.all_to_all_single(recv_rows, send_rows, out_l, in_l, group=group)
    dist.all_to_all_single(recv_ids, send_ids, out_l, in_l, group=group)
    local = recv_ids - ep_rank * per
    by_expert = torch.argsort(local, stable=True)
    counts = torch.bincount(local, minlength=per)
    first = ep_rank * per
    if recv_rows.shape[0]:
        done = be.local_rows(recv_rows[by_expert], counts, w13_local, w2_local, first)
    else:  # a rank no token routes to: nothing to compute (the kernels get no empty launch)
        done = recv_rows
    back_rows = torch.empty_like(recv_rows)
    back_rows[by_expert] = done
    returned = torch.empty(n * k, d, dtype=x.dtype, device=x.device)
    dist.all_to_all_single(returned, back_rows, in_l, out_l, group=group)
    slot_rows = torch.empty_like(returned)
    slot_rows[order] = returned
    slot_rows = slot_rows.view(n, k, d)
    if isinstance(be, ReferenceBackend):
        from rl_engine.models.inkling2.strict.moe import combine_expert_rows

        return combine_expert_rows(slot_rows, ids, weights)
    return be.merge(slot_rows, weights)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(_bits(t).cpu().numpy().tobytes()).hexdigest()


def run_check(
    *,
    ep: int,
    backend: str,
    tokens: int = 211,
    hidden: int = 256,
    moe_hidden: int = 128,
    experts: int = 128,
    top_k: int = 8,
    seed: int = 0,
    skew: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """One rank's part of the check; every rank of ``dist`` must call it. Returns the report."""
    world, rank = dist.get_world_size(), dist.get_rank()
    if world % ep:
        raise ValueError(f"world {world} is not a multiple of ep {ep}")
    dp = world // ep
    if backend != "fake" and device == "cpu":
        raise ValueError(f"backend {backend} needs CUDA")
    ep_slices(experts, ep)
    groups = [dist.new_group(list(range(g * ep, (g + 1) * ep))) for g in range(dp)]
    dp_index, ep_rank = divmod(rank, ep)
    p = make_problem(
        tokens=tokens,
        hidden=hidden,
        moe_hidden=moe_hidden,
        experts=experts,
        top_k=top_k,
        seed=seed,
        skew=skew,
    )
    if backend != "fake":
        p = Problem(*(t.to(device) for t in (p.x, p.ids, p.weights, p.w13, p.w2)))
    be = get_backend(backend, p)
    if backend == "reference":
        os.environ["RL_KERNEL_INKLING2_ARITH"] = "v1"
    elif backend == "triton":
        os.environ["RL_KERNEL_INKLING2_ARITH"] = "v2"
    dp_sizes = uneven_split(tokens, dp, seed + 1, minimum=ep)  # every rank of a group gets a token
    dp_start = sum(dp_sizes[:dp_index])
    rank_sizes = uneven_split(dp_sizes[dp_index], ep, seed + 2 + dp_index)
    lo = dp_start + sum(rank_sizes[:ep_rank])
    hi = lo + rank_sizes[ep_rank]
    sl = slice(lo, hi)
    lo_e, hi_e = ep_slices(experts, ep)[ep_rank].start, ep_slices(experts, ep)[ep_rank].stop
    out = ep_moe_forward(
        be,
        p.x[sl],
        p.ids[sl],
        p.weights[sl],
        p.w13[lo_e:hi_e].contiguous(),
        p.w2[lo_e:hi_e].contiguous(),
        group=groups[dp_index],
        ep_rank=ep_rank,
        ep=ep,
        experts=experts,
    )
    ref_full = be.ep1(p, p.x, p.ids, p.weights)[sl]
    ref_local = be.ep1(p, p.x[sl], p.ids[sl], p.weights[sl])
    bad_full = int((_bits(out) != _bits(ref_full)).any(dim=-1).sum())
    bad_local = int((_bits(out) != _bits(ref_local)).any(dim=-1).sum())
    load = torch.bincount(p.ids.reshape(-1).cpu(), minlength=experts)
    mine = {
        "rank": rank,
        "tokens": hi - lo,
        "rows_mismatch_vs_ep1_full": bad_full,
        "rows_mismatch_vs_ep1_local": bad_local,
        "digest": _digest(out),
    }
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, mine)
    # ranks hold contiguous token slabs in rank order, so the concatenation is the whole batch
    parts: list[Any] = [None] * world
    dist.all_gather_object(parts, _bits(out).cpu())
    whole = torch.cat(parts)
    full_digest = hashlib.sha256(whole.numpy().tobytes()).hexdigest()
    ep1_digest = _digest(be.ep1(p, p.x, p.ids, p.weights))
    return {
        "ep": ep,
        "dp": dp,
        "world": world,
        "backend": backend,
        "arith": be.arith,
        "device": device,
        "tokens": tokens,
        "hidden": hidden,
        "moe_hidden": moe_hidden,
        "experts": experts,
        "top_k": top_k,
        "seed": seed,
        "skew": skew,
        "experts_never_routed": int((load == 0).sum()),
        "max_expert_rows": int(load.max()),
        "ranks": gathered,
        "global_digest": full_digest,
        "ep1_full_digest": ep1_digest,
        "ok": full_digest == ep1_digest
        and all(
            r["rows_mismatch_vs_ep1_full"] == 0 and r["rows_mismatch_vs_ep1_local"] == 0
            for r in gathered
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ep", type=int, default=0, help="EP group size (default: world size)")
    ap.add_argument("--backend", choices=["triton", "reference", "fake"], default="triton")
    ap.add_argument("--tokens", type=int, default=211)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--moe-hidden", type=int, default=128)
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-skew", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args(argv)
    cuda = torch.cuda.is_available() and args.backend != "fake"
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=10))
    try:
        ep = args.ep or dist.get_world_size()
        report = run_check(
            ep=ep,
            backend=args.backend,
            tokens=args.tokens,
            hidden=args.hidden,
            moe_hidden=args.moe_hidden,
            experts=args.experts,
            seed=args.seed,
            skew=not args.no_skew,
            device="cuda" if cuda else "cpu",
        )
        if dist.get_rank() == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            name = f"ep_shapes-ep{report['ep']}-dp{report['dp']}-{args.backend}.json"
            (args.out / name).write_text(json.dumps(report, indent=1))
            print(f"[ep_shapes] {name} ok={report['ok']}", flush=True)
        dist.barrier()
        return 0 if report["ok"] else 1
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
