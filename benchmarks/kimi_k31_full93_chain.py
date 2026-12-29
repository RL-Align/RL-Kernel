# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Full 93-layer Kimi-K3.1 text chain on the released checkpoint (RFC #924 item 29).

Two homogeneous 8-GPU nodes, one layer range per rank::

    torchrun --nnodes 2 --nproc-per-node 8 ... benchmarks/kimi_k31_full93_chain.py \\
        --ckpt CKPT --verify-report REPORT.json --out OUT [--tokens TOKENS.json]

``REPORT.json`` is the item-01 verifier's ``full`` report of ``CKPT``
(``python -m rl_engine.models.kimi_k31.checkpoint_identity --checkpoint-dir CKPT --mode full``);
the run refuses to start without it. ``TOKENS.json`` is ``{"requests": [[ids...], ...]}``
(default: uniform ids over the full vocabulary). Results: ``OUT/summary.json`` (rank 0, rewritten
after every cell) and ``OUT/rank<r>.json`` (per-rank load, memory and timing).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_engine.validation.k31_chain.config import DIMS  # noqa: E402
from rl_engine.validation.k31_full93 import checkpoint as ck  # noqa: E402
from rl_engine.validation.k31_full93.cells import (  # noqa: E402
    Full93Cells,
    fixture_from_ids,
    random_requests,
)
from rl_engine.validation.k31_full93.ops import canonical_k_chunks  # noqa: E402
from rl_engine.validation.k31_full93.weights import StageWeights  # noqa: E402

SCHEMA = "rlkernel.k31.full93_chain.v1"
EMBED_BYTES = DIMS.vocab * DIMS.hidden * 2
HEAD_BYTES = DIMS.vocab * DIMS.hidden * 2 + 3 * DIMS.hidden * 2


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--verify-report", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default="", help='JSON {"requests": [[ids...], ...]}')
    ap.add_argument("--lengths", default="2304,416,128", help="random fixture request lengths")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument("--cells", default="S1,S2,S3,S4,C1,C2,C3")
    ap.add_argument("--c3-layer", type=int, default=46)
    ap.add_argument(
        "--save-logp", action="store_true",
        help="also write the S0_train FP32 selected-token logp to OUT/s0_train_logp.pt (rank 0)",
    )  # fmt: skip
    ap.add_argument("--plan", default="", help="explicit stage ranges 'lo-hi,lo-hi,...'")
    ap.add_argument(
        "--end", type=int, default=ck.NUM_LAYERS,
        help="DEBUG ONLY: truncated chain of layers [0, END) + head (never item-29 evidence)",
    )  # fmt: skip
    ap.add_argument(
        "--smoke-unverified", action="store_true",
        help="DEBUG ONLY: skip the checkpoint verification gate (needs --end < 93)",
    )  # fmt: skip
    return ap.parse_args()


def _log(rank: int):
    t0 = time.time()

    def log(msg: str) -> None:
        if rank == 0 or msg.startswith("!"):
            print(f"[{time.time() - t0:8.1f}s r{rank}] {msg}", flush=True)

    return log


def _plan(args, world: int, log) -> tuple:
    if args.plan:
        plan = [tuple(int(v) for v in p.split("-")) for p in args.plan.split(",")]
        info = {"source": "explicit"}
    elif args.end < ck.NUM_LAYERS:
        per = -(-args.end // world)
        plan = [(r * per, min(args.end, (r + 1) * per)) for r in range(world)]
        info = {"source": "debug_truncated_even_split"}
    else:
        idx = ck.CheckpointIndex(args.ckpt)
        lb = idx.layer_bytes()
        plan = ck.plan_stages(lb, world, first_extra=EMBED_BYTES, last_extra=HEAD_BYTES)
        sb = ck.stage_bytes(plan, lb, first_extra=EMBED_BYTES, last_extra=HEAD_BYTES)
        info = {
            "source": "plan_stages(min max-stage bytes)",
            "layer_bytes": lb,
            "stage_bytes": sb,
            "text_bytes": sum(lb) + EMBED_BYTES + HEAD_BYTES,
        }
        log(f"plan {plan} max stage {max(sb) / 1e9:.1f} GB")
    if len(plan) != world or plan[0][0] != 0 or plan[-1][1] != args.end:
        raise ValueError(f"plan {plan} does not cover {args.end} layers on {world} ranks")
    for (_, b), (c, _) in zip(plan, plan[1:]):
        if b != c:
            raise ValueError(f"plan {plan} is not contiguous")
    return [list(p) for p in plan], info


def main() -> int:
    args = _parse()
    dist.init_process_group("nccl", timeout=timedelta(hours=3))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    log = _log(rank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec: dict = {"rank": rank, "host_index": int(os.environ.get("GROUP_RANK", "0"))}
    summary: dict = {"schema": SCHEMA, "world": world, "cells": {}}
    try:
        from rl_engine.backends.extension import _C

        rec["c_extension"] = os.path.basename(os.path.realpath(_C.__file__))
        rec["det_gemm_tma_compiled"] = bool(_C.det_gemm_sm90_compiled())
        obj = [None, None]
        if args.smoke_unverified and args.end >= ck.NUM_LAYERS:
            raise ValueError("--smoke-unverified is only for truncated debug chains")
        if rank == 0:
            if args.smoke_unverified:
                obj[0] = {"scope": "UNVERIFIED DEBUG SMOKE (truncated chain)"}
            else:
                obj[0] = ck.require_verified(args.ckpt, args.verify_report)
            obj[1] = _plan(args, world, log)
        dist.broadcast_object_list(obj, 0)
        verified, (plan, plan_info) = obj
        lo, hi = plan[rank]
        log(f"checkpoint verified: {verified['scope']}")
        t0 = time.time()
        w = StageWeights(args.ckpt, lo, hi, end=args.end, log=log if rank == 0 else None)
        rec.update(
            layers=[lo, hi],
            load_seconds=round(time.time() - t0, 1),
            loaded_bytes=w.loaded_bytes,
            resident_bytes=w.resident_bytes(),
            mem_after_load=torch.cuda.memory_allocated(),
        )
        dist.barrier()
        log(f"weights loaded; rank0 {rec['loaded_bytes'] / 1e9:.1f} GB in {rec['load_seconds']}s")

        if args.tokens:
            requests = json.load(open(args.tokens))["requests"]
            fixture_src = {"kind": "tokens_file", "file": os.path.basename(args.tokens)}
        else:
            lengths = [int(x) for x in args.lengths.split(",")]
            requests = random_requests(lengths, DIMS.vocab, args.seed)
            fixture_src = {"kind": "uniform_random_ids", "seed": args.seed}
        fx = fixture_from_ids(requests, "cuda")
        cells = Full93Cells(
            w, fx, rank=rank, world=world, chunk=args.chunk, decode_tokens=args.decode, log=log
        )
        summary.update(
            debug_truncated_end=None if args.end == ck.NUM_LAYERS else args.end,
            checkpoint=verified,
            plan=plan,
            plan_info=plan_info,
            fixture={**fixture_src, "lengths": list(fx.lengths), "tokens": fx.total},
            rollout_schedule={"chunk": args.chunk, "decode_tokens": args.decode},
            k_chunks={"dense.down_proj": canonical_k_chunks(DIMS.dense_inter)},
            env={
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(),
                "python": platform.python_version(),
                "git_sha": os.environ.get("RLK_GIT_SHA", ""),
            },
        )

        def dump():
            if rank == 0:
                summary["cells"] = cells.rows
                tmp = out / "summary.json.tmp"
                tmp.write_text(json.dumps(summary, indent=1, sort_keys=True))
                os.replace(tmp, out / "summary.json")

        base = cells.baseline()
        dump()
        if args.save_logp and rank == 0:
            torch.save(
                {
                    "logp": base.logp.detach().float().cpu(),
                    "sha256": cells.rows["S0_train"]["logp_sha256"],
                    "lengths": list(fx.lengths),
                },
                out / "s0_train_logp.pt",
            )
        for c in [c.strip() for c in args.cells.split(",") if c.strip()]:
            fn = getattr(cells, c)
            row = fn(args.c3_layer) if c == "C3" else fn()
            ok = row.get("detected", row.get("bitwise_zero"))
            log(f"cell {c}: {'PASS' if ok else 'FAIL'}")
            dump()
        rec["peak_mem"] = torch.cuda.max_memory_allocated()
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - recorded, then re-raised for the exit code
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
        print(f"! r{rank} {rec['error']}\n{rec['traceback']}", flush=True)
        (out / f"rank{rank}.json").write_text(json.dumps(rec, indent=1))
        raise
    (out / f"rank{rank}.json").write_text(json.dumps(rec, indent=1))
    recs = [None] * world
    dist.all_gather_object(recs, rec)
    if rank == 0:
        summary["ranks"] = recs
        summary["peak_mem_max_gib"] = max(r["peak_mem"] for r in recs) / 2**30
        (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
        log(f"done; peak {summary['peak_mem_max_gib']:.1f} GiB")
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
