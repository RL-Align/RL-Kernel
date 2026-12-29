# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 TP1/TP2/TP4/TP8 placement matrix on real NCCL ranks (RFC #924 item 31).

Launch on one node (8 GPUs) or several homogeneous nodes::

    torchrun --nproc-per-node 8 benchmarks/kimi_k31_tp_matrix.py --out OUT
    torchrun --nnodes 2 --nproc-per-node 8 ... benchmarks/kimi_k31_tp_matrix.py --out OUT

For every TP size the world is cut into contiguous TP groups (DP replicas of the
same logical input), so TP2 runs on GPU pairs {0,1}, {2,3}, ..., TP4 on {0-3} and
{4-7}, and every replica of every topology is compared bit for bit against the
TP1 result of global rank 0. Results: ``OUT/summary.json`` and one payload per
cell under ``OUT/cells``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_engine.validation.distributed import k31_tp_matrix as tpm  # noqa: E402


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixtures", default="k31_4layer_kda_dsa,k31_13layer_attnres_boundary")
    ap.add_argument("--tp", default="1,2,4,8")
    ap.add_argument(
        "--cases",
        default="strict," + ",".join(c.name for c in tpm.NEGATIVE_CONTROLS),
        help="strict, negative-control and/or prior-art (pa_*) case names",
    )
    ap.add_argument("--repeats", type=int, default=2, help="runs per cell (run-to-run)")
    ap.add_argument("--seed", type=int, default=tpm.DEFAULT_BASE_SEED)
    return ap.parse_args()


def _check_request(
    tp_sizes: list[int], case_names: list[str], world: int, local_world: int
) -> None:
    """Fail closed on every rank before any process group exists."""

    for tp in tp_sizes:
        tpm.K31TPGeometry().validate_tp(tp)
        if world % tp or local_world % tp:
            raise tpm.TPMatrixError(
                f"TP={tp} must divide the world ({world}) and the ranks of a node ({local_world})"
            )
    if 1 not in tp_sizes or "strict" not in case_names:
        raise tpm.TPMatrixError(
            "--tp must include 1 and --cases must include strict: every cell is compared "
            "with the strict TP1 result of this run"
        )


def _cell_file(t: dict[str, Any]) -> str:
    return f"{t['fixture']}__{t['case']}__tp{t['tp']}__r{t['replica']}__rep{t['repeat']}.pt"


def _cases(names: str) -> list[tpm.TPCase]:
    table = {
        "strict": tpm.STRICT_CASE,
        **{c.name: c for c in tpm.NEGATIVE_CONTROLS + tpm.PRIOR_ART_CASES},
    }
    return [table[n] for n in names.split(",") if n]


def _environment(local_world: int) -> dict:
    from rl_engine.backends.extension import _C

    props = torch.cuda.get_device_properties(0)
    return {
        "gpu": props.name,
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nccl": ".".join(str(v) for v in torch.cuda.nccl.version()),
        "python": platform.python_version(),
        "local_world_size": local_world,
        "det_gemm_tma_compiled": bool(_C.det_gemm_sm90_compiled()),
        # Basename only: the absolute path is host specific.
        "ext_file": Path(_C.__file__).name,
    }


def main() -> None:
    args = _parse()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    tp_sizes = [int(v) for v in args.tp.split(",")]
    cases = _cases(args.cases)
    _check_request(tp_sizes, [c.name for c in cases], world, local_world)
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl", timeout=timedelta(minutes=60), device_id=torch.device("cuda", local_rank)
    )
    out = Path(args.out)
    cells = out / "cells"
    if rank == 0:
        cells.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    tp_sizes = [int(v) for v in args.tp.split(",")]
    fixtures = [f for f in args.fixtures.split(",") if f]
    cases = _cases(args.cases)

    rejected = {}
    for bad in (3, 16):
        try:
            tpm.K31TPGeometry().validate_tp(bad)
            rejected[str(bad)] = "ACCEPTED (unexpected)"
        except tpm.TPMatrixError as exc:
            rejected[str(bad)] = f"rejected: {exc}"

    groups: dict[int, tuple[object, int, int]] = {}
    for tp in tp_sizes:
        for replica in range(world // tp):
            ranks = list(range(replica * tp, (replica + 1) * tp))
            group = dist.new_group(ranks=ranks) if tp > 1 else None
            if rank in ranks:
                groups[tp] = (group, ranks.index(rank), replica)

    from rl_engine.validation.distributed.k31_ownership_trace import (
        DistributedOwnershipTracer,
        K31ParallelTopology,
    )

    tree_checks = []
    for tp in tp_sizes:
        group, tp_rank, replica = groups[tp]
        ctx = tpm.TPContext(tp_size=tp, tp_rank=tp_rank, group=group, case=tpm.STRICT_CASE)
        check = tpm.collective_tree_check(ctx)
        if tp_rank == 0:
            tree_checks.append(check | {"replica": replica, "node_index": rank // local_world})

    timings = []
    for fixture in fixtures:
        for case in cases:
            for tp in tp_sizes:
                group, tp_rank, replica = groups[tp]
                for rep in range(args.repeats):
                    ctx = tpm.TPContext(tp_size=tp, tp_rank=tp_rank, group=group, case=case)
                    topo = K31ParallelTopology(
                        world_size=world,
                        dp_size=world // tp,
                        tp_size=tp,
                        pp_size=1,
                        ep_size=1,
                        cp_size=1,
                        mode="strict" if case.strict else "audit",
                    )
                    tracer = DistributedOwnershipTracer(topology=topo, global_rank=rank)
                    dist.barrier()
                    result = tpm.run_tp_chain(fixture, ctx, base_seed=args.seed, tracer=tracer)
                    if tp_rank == 0:
                        meta = {
                            "fixture": fixture,
                            "case": case.name,
                            "tp": tp,
                            "replica": replica,
                            "repeat": rep,
                            "global_ranks": list(range(replica * tp, (replica + 1) * tp)),
                            "node_index": rank // local_world,
                            "trace": [ev.to_dict() for ev in tracer.events],
                        }
                        payload = tpm.result_to_payload(result, meta)
                        torch.save(payload, cells / _cell_file(meta))
                        timings.append(
                            {
                                "fixture": fixture,
                                "case": case.name,
                                "tp": tp,
                                "replica": replica,
                                "repeat": rep,
                                "seconds": result.seconds,
                                "layer_seconds": result.layer_seconds,
                            }
                        )
                    del result
                    torch.cuda.empty_cache()

    gathered: list[list[dict]] = [[] for _ in range(world)]
    dist.all_gather_object(gathered, timings)
    gathered_checks: list[list[dict]] = [[] for _ in range(world)]
    dist.all_gather_object(gathered_checks, tree_checks)
    dist.barrier()
    if rank == 0:
        summary: dict[str, Any] = {
            "manifest": tpm.manifest(),
            "environment": _environment(local_world),
            "world_size": world,
            "nodes": world // local_world,
            "unsupported_topologies": rejected,
            "timings": [t for part in gathered for t in part],
            "collective_tree_check": [c for part in gathered_checks for c in part],
            "cells": [],
        }
        # Only the cells of this run: ``--out`` may still hold files of an earlier one.
        written = {_cell_file(t) for t in summary["timings"]}
        for fixture in fixtures:
            reference = torch.load(
                cells / f"{fixture}__strict__tp1__r0__rep0.pt", weights_only=False
            )
            for path in sorted(cells / f for f in written if f.startswith(f"{fixture}__")):
                payload = torch.load(path, weights_only=False)
                meta = payload["meta"]
                cmp = tpm.compare_to_reference(reference, payload, meta["tp"])
                own_tp1 = cells / f"{fixture}__{meta['case']}__tp1__r0__rep0.pt"
                if meta["case"] != "strict" and own_tp1.name in written and meta["tp"] > 1:
                    own = torch.load(own_tp1, weights_only=False)
                    cmp["vs_own_tp1"] = tpm.compare_to_reference(own, payload, meta["tp"])
                summary["cells"].append(
                    {
                        k: meta[k]
                        for k in (
                            "fixture",
                            "case",
                            "tp",
                            "replica",
                            "repeat",
                            "global_ranks",
                            "node_index",
                        )
                    }
                    | {"seconds": payload["seconds"], **cmp}
                )
        (out / "summary.json").write_text(tpm.stable_json(summary))
        strict = [c for c in summary["cells"] if c["case"] == "strict"]
        ok = all(c["bitwise_equal"] for c in strict)
        print(f"[k31-tp-matrix] strict cells {len(strict)} all bitwise equal: {ok}")
        for c in summary["cells"]:
            print(
                f"  {c['fixture']:32s} {c['case']:16s} tp{c['tp']} r{c['replica']} "
                f"rep{c['repeat']} node{c['node_index']} mism={c['logp_mismatched_tokens']} "
                f"max={c['logp_max_abs_diff']:.3e} drift={json.dumps(c['first_drift'])[:160]}"
            )
    dist.barrier()
    dist.destroy_process_group()
    time.sleep(0.1)


if __name__ == "__main__":
    main()
