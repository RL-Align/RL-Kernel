#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash expert parallelism on real ranks against EP1 (RFC #1408 slice 30a).

Fixture-level evidence only: synthetic inputs and weights, REFERENCE PyTorch experts. The
strict-chain rerun waits for RFC row 46.

Each rank holds its own tokens and its own experts. Rank 0 also holds all 512 experts and
runs the same global tokens at EP1 with the 17b plan and no exchange. Output, ``dx`` and
``dweights`` are compared as FP32 bytes, before any BF16 cast, and their sha256 is recorded.

    torchrun --nproc-per-node 8 scripts/check_hy41_moe_ep.py --out-dir <dir>
    torchrun --nproc-per-node 4 scripts/check_hy41_moe_ep.py --out-dir <dir> \\
        --backend gloo --ffn 8 --tokens 32        # CPU smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.kernels.ops.pytorch.moe.hy41_route_plan import TOP_K, build_plan
from rl_engine.models.hy41_flash import moe_ep as M
from rl_engine.models.hy41_flash.reference_experts import Hy41ExpertRows, Hy41ReferenceExperts

NAMES = ("out_fp32", "dx_fp32", "dweights_fp32")
E = M.NUM_EXPERTS


def cases(world: int, tokens: int) -> dict[str, list[int]]:
    even = [tokens // world + (r < tokens % world) for r in range(world)]
    uneven = [1 + (7 * r) % 11 for r in range(world)]
    uneven[world // 2] = 0
    return {
        "prefill": even,
        "uneven_with_empty_rank": uneven,
        "one_token_per_rank": [1] * world,
        "all_on_last_rank": [0] * (world - 1) + [32],
        "zero_tokens": [0] * world,
    }


def make_inputs(total: int, latent: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """The same global tokens on every rank (CPU generator)."""
    g = torch.Generator().manual_seed(20261225)
    x = torch.randn(total, latent, generator=g).bfloat16()
    top, ids = torch.rand(total, E, generator=g).topk(TOP_K, dim=1)
    weights = top / (top.sum(1, keepdim=True) + 1e-20) * 3.998
    dout = torch.randn(total, latent, generator=g)
    return tuple(t.to(device) for t in (x, ids, weights, dout))


def sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def compare(got: torch.Tensor, want: torch.Tensor) -> dict[str, Any]:
    same_shape = got.shape == want.shape and got.dtype == want.dtype
    result: dict[str, Any] = {"sha256": sha256(got), "ep1_sha256": sha256(want)}
    if same_shape:
        result["mismatched"] = int((got.view(torch.int32) != want.view(torch.int32)).sum())
        result["elements"] = got.numel()
    result["equal"] = same_shape and result["mismatched"] == 0
    return result


class TimedExperts:
    """Records the time spent in the expert kernel, so the EP overhead can be told apart."""

    def __init__(self, inner: Hy41ReferenceExperts, sync) -> None:
        self.inner, self.sync, self.ms = inner, sync, 0.0
        self.kernel_id, self.is_reference = inner.kernel_id, inner.is_reference
        self.expert_ids, self.latent = inner.expert_ids, inner.latent

    def forward(self, rows: Hy41ExpertRows):
        self.sync()
        start = time.perf_counter()
        result = self.inner.forward(rows)
        self.sync()
        self.ms = (time.perf_counter() - start) * 1e3
        return result

    def backward(self, state, dy):
        return self.inner.backward(state, dy)


def ownership_controls(moe, placement, rank: int, world: int) -> dict[str, Any]:
    """One wrong rank must make every rank raise the same code before any row moves."""
    held = list(moe.experts.expert_ids)
    striped = M.placement_from_rank_experts([range(r, E, world) for r in range(world)])
    wrong = {
        "missing_owner": (placement, held[1:]),
        "duplicate_owner": (placement, [*held, (held[-1] + 1) % E]),
        "ownership_mismatch": (striped, held),
    }
    result = {}
    for code, (bad_map, bad_held) in wrong.items():
        try:
            args = (bad_map, bad_held) if rank == world - 1 else (placement, held)
            M.check_group_ownership(moe.transport, *args)
            raised = None
        except M.Hy41EPError as exc:
            raised = exc.code
        codes: list[Any] = [None] * world
        dist.all_gather_object(codes, raised)
        result[code] = {"raised": codes, "pass": codes == [code] * world}
    return result


def fan_in_control(experts, inputs) -> dict[str, Any]:
    """Expert-id order instead of slot order: visible in FP32, mostly hidden by a BF16 cast."""
    x, ids, weights, dout = inputs
    plan = build_plan(ids)
    rows = Hy41ExpertRows(x[plan.token], weights.reshape(-1)[plan.perm], plan.expert_offsets)
    _, state = experts.forward(rows)
    dx, _ = experts.backward(state, dout[plan.token])
    strict = M._fanin(dx, plan.inv)
    reordered = M._fanin(dx, plan.inv.gather(1, ids.argsort(dim=1)))
    changed = int((strict != reordered).sum())
    return {
        "elements": strict.numel(),
        "changed_fp32": changed,
        "changed_bf16": int((strict.bfloat16() != reordered.bfloat16()).sum()),
        "pass": changed > 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    parser.add_argument("--latent", type=int, default=1536)
    parser.add_argument("--ffn", type=int, default=1536)
    parser.add_argument("--tokens", type=int, default=2048, help="global prefill tokens")
    parser.add_argument("--timing-iters", type=int, default=5)
    args = parser.parse_args()

    dist.init_process_group(args.backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    if args.backend == "nccl":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    placement = M.contiguous_placement(world)
    mine = placement.local_expert_ids(rank).tolist()
    build = dict(latent=args.latent, ffn=args.ffn, seed=30, device=device)
    full = Hy41ReferenceExperts.synthesize(range(E), **build) if rank == 0 else None
    held = full.subset(mine) if full else Hy41ReferenceExperts.synthesize(mine, **build)
    timed = TimedExperts(held, sync)
    moe = M.Hy41LatentMoEEP(placement, timed, model_version="fixture")

    report: dict[str, Any] = {
        "scope": "fixture-level; the strict-chain rerun waits for RFC #1408 row 46",
        "experts": {"kernel_id": held.kernel_id, "reference": held.is_reference},
        "config": {
            "ep": world,
            "num_experts": E,
            "top_k": TOP_K,
            "latent": args.latent,
            "ffn": args.ffn,
            "strict_echo": moe.exchange.strict,
            "placement": placement.fingerprint,
        },
        "ownership_controls": ownership_controls(moe, placement, rank, world),
        "cases": {},
    }

    for name, sizes in cases(world, args.tokens).items():
        inputs = make_inputs(sum(sizes), args.latent, device)
        x, ids, weights, dout = (t.split(sizes)[rank] for t in inputs)
        runs = []
        for _ in range(2):
            out, ctx = moe.forward(x, ids, weights, run_id=name)
            runs.append((out, *moe.backward(dout, ctx)))
        expert, source, token, slot = ctx.owner_rows()
        begins = torch.tensor([0, *sizes], device=device).cumsum(0)
        order = torch.stack((expert, (begins[source] + token) * TOP_K + slot))

        parts: list[Any] = [None] * world
        payload = ([t.cpu() for t in runs[0]], [t.cpu() for t in runs[1]], order.cpu())
        dist.gather_object(payload, parts if rank == 0 else None, dst=0)
        if full is not None:
            x_all, ids_all, weights_all, dout_all = inputs
            want = M.hy41_moe_ep1(x_all, ids_all, weights_all, full, dout_all)
            plan = build_plan(ids_all)
            ep1_order = torch.stack((ids_all.reshape(-1)[plan.perm], plan.perm)).cpu()
            got = [torch.cat([p[0][i] for p in parts]) for i in range(3)]
            again = [torch.cat([p[1][i] for p in parts]) for i in range(3)]
            case: dict[str, Any] = {"tokens_per_rank": sizes, "rows_per_owner": []}
            case["vs_ep1"] = {
                n: compare(g, w.cpu())
                for n, g, w in zip(NAMES, got, want, strict=True)
                if w is not None
            }
            case["rows_per_owner"] = [p[2].shape[1] for p in parts]
            case["run_to_run_equal"] = all(
                sha256(a) == sha256(b) for a, b in zip(got, again, strict=True)
            )
            case["expert_ids_and_row_order_equal"] = torch.equal(
                torch.cat([p[2] for p in parts], dim=1), ep1_order
            )
            case["pass"] = (
                all(c["equal"] for c in case["vs_ep1"].values())
                and case["run_to_run_equal"]
                and case["expert_ids_and_row_order_equal"]
            )
            report["cases"][name] = case
            print(f"[ep{world}] {name}: pass={case['pass']}", flush=True)

        if name == "prefill" and args.timing_iters:
            walls, kernels = [], []
            for _ in range(args.timing_iters):
                dist.barrier()
                sync()
                start = time.perf_counter()
                moe.forward(x, ids, weights, run_id="timing")
                sync()
                spent = torch.tensor([(time.perf_counter() - start) * 1e3, timed.ms], device=device)
                dist.all_reduce(spent, op=dist.ReduceOp.MAX)  # the slowest rank
                walls.append(spent[0].item())
                kernels.append(spent[1].item())
            report["prefill_forward_ms"] = {
                "note": "median of the slowest rank; REFERENCE experts dominate it",
                "iterations": args.timing_iters,
                "wall": statistics.median(walls),
                "reference_experts": statistics.median(kernels),
            }

    ok = torch.ones(1, dtype=torch.int64, device=device)
    if full is not None:
        report["fan_in_control"] = fan_in_control(full, make_inputs(64, args.latent, device))
        checks = [*report["cases"].values(), *report["ownership_controls"].values()]
        report["pass"] = all(c["pass"] for c in [*checks, report["fan_in_control"]])
        report["environment"] = {
            "git": os.environ.get("RLK_GIT_SHA", "unknown"),
            "torch": torch.__version__,
            "backend": args.backend,
            "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "nodes": int(os.environ.get("GROUP_WORLD_SIZE", "1")),
        }
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / f"ep{world}_report.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[ep{world}] pass={report['pass']} -> {path}", flush=True)
        ok.fill_(int(report["pass"]))
    dist.broadcast(ok, src=0)
    dist.destroy_process_group()
    return 0 if ok.item() else 1


if __name__ == "__main__":
    raise SystemExit(main())
