# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 sequence-parallel matrix on real NCCL ranks (RFC #924 item 35).

One node (8 GPUs) or two nodes::

    torchrun --nproc-per-node 8 benchmarks/kimi_k31_sp_matrix.py --preset node1 --out OUT
    torchrun --nnodes 2 --nproc-per-node 8 ... benchmarks/kimi_k31_sp_matrix.py --preset node2 ...
    torchrun --nproc-per-node 4 benchmarks/kimi_k31_sp_matrix.py --preset node1x4 --out OUT
    torchrun --nnodes 2 --nproc-per-node 4 ... benchmarks/kimi_k31_sp_matrix.py --preset node2x4 ...

A cell is (family, fixture, case, TP, SP on/off, PP). The world is cut into contiguous replicas
of ``TP * PP`` ranks; inside a replica, stage ``s`` owns ranks ``[s * TP, (s + 1) * TP)``. Every
replica of every cell is compared bit for bit with the family's TP1 non-SP reference (replica 0,
repeat 0); SP cells are also compared with the non-SP cell of the same TP, and the core TP1
reference with item 31's ``run_tp_chain``. Results: ``OUT/summary.json``, payloads in
``OUT/cells``.
"""

from __future__ import annotations

import argparse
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

from rl_engine.validation.distributed import k31_sp_matrix as spm  # noqa: E402
from rl_engine.validation.distributed import k31_tp_matrix as tpm  # noqa: E402


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="node1", choices=spm.PRESETS)
    ap.add_argument("--fixtures", default=",".join(spm.FIXTURES_MAIN))
    ap.add_argument("--families", default="core,ep")
    ap.add_argument("--repeats", type=int, default=2, help="strict runs per cell (run-to-run)")
    ap.add_argument("--seed", type=int, default=tpm.DEFAULT_BASE_SEED)
    return ap.parse_args()


def _environment(local_world: int) -> dict[str, Any]:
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
        "ext_file": Path(_C.__file__).name,
        "git_sha": os.environ.get("RLK_GIT_SHA", "unknown"),
    }


def _rejections(local_world: int) -> dict[str, str]:
    """Unsupported SP combinations; every one must raise ``SPLayoutError``."""

    full, reduced = tpm.K31TPGeometry(), tpm.K31TPGeometry.reduced()
    probes: dict[str, dict[str, Any]] = {
        "sp_tp1": dict(geometry=full, tp=1, sp=True),
        "sp_tp3": dict(geometry=full, tp=3, sp=True),
        "sp_tp16_two_nodes": dict(geometry=full, tp=16, sp=True),
        "sp_tp8_tokens_3070": dict(geometry=full, tp=8, sp=True, tokens=3070),
        "sp_cp2": dict(geometry=full, tp=4, sp=True, cp=2),
        "sp_cp4_tp2": dict(geometry=full, tp=2, sp=True, cp=4),
        "ep4_without_sp": dict(geometry=full, tp=4, sp=False, ep=4),
        "ep8_on_sp4": dict(geometry=full, tp=4, sp=True, ep=8),
        "ep2_reduced_geometry": dict(geometry=reduced, tp=2, sp=True, ep=2),
        "sp_pp3": dict(geometry=full, tp=2, sp=True, pp=3),
        "sp_pp8_4layers": dict(geometry=full, tp=2, sp=True, pp=8, num_layers=4),
    }
    out = {}
    for name, kw in probes.items():
        kw.setdefault("tokens", 3072)
        kw.setdefault("num_layers", 13)
        try:
            spm.validate_sp_layout(local_world=local_world, **kw)
            out[name] = "ACCEPTED (unexpected)"
        except spm.SPLayoutError as exc:
            out[name] = f"rejected {exc.code}: {exc}"
    return out


def _collective_check(groups: dict[int, Any], rank: int) -> list[dict[str, Any]]:
    """SP reduce-scatter rows vs item 31's IPC fixed-tree all-reduce (and the prior-art RS)."""

    out = []
    for tp, (group, tp_rank) in sorted(groups.items()):
        if tp == 1:
            continue
        row: dict[str, Any] = {"tp": tp}
        for rows, cols in ((64, 1024), (384, 7168), (3072, 7168)):
            for dtype in (torch.bfloat16, torch.float32):
                gen = torch.Generator(device="cuda").manual_seed(2000 + rank)
                partial = torch.randn(rows, cols, device="cuda", generator=gen).to(dtype)
                ar_ctx = tpm.TPContext(
                    tp_size=tp, tp_rank=tp_rank, group=group, case=tpm.STRICT_CASE
                )
                reduced = ar_ctx.all_reduce(partial)
                per = rows // tp
                want = reduced[tp_rank * per : (tp_rank + 1) * per]
                key = f"{str(dtype).replace('torch.', '')}[{rows}x{cols}]"
                for impl in ("fixed_tree", "nccl", "fp32_tree_975", "rotated_tree"):
                    case = spm.SPCase(name=impl, reduce_scatter=impl)
                    ctx = spm.SPContext(
                        tp_size=tp,
                        tp_rank=tp_rank,
                        group=group,
                        case=tpm.STRICT_CASE,
                        sequence_parallel=True,
                        sp_case=case,
                    )
                    got = ctx.reduce_scatter(partial)
                    eq = torch.tensor(int(torch.equal(got, want)), device="cuda")
                    dist.all_reduce(eq, op=dist.ReduceOp.MIN, group=group)
                    row[f"{impl}:{key}"] = bool(eq.item())
        if tp_rank == 0:
            out.append(row)
    return out


def main() -> None:
    args = _parse()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl", timeout=timedelta(minutes=60), device_id=torch.device("cuda", local_rank)
    )
    out = Path(args.out)
    cells_dir = out / "cells"
    if rank == 0:
        cells_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    fixtures = tuple(f for f in args.fixtures.split(",") if f)
    families = set(args.families.split(","))
    cells = [
        c
        for c in spm.preset_cells(args.preset, fixtures)
        if c.family in families and world % c.group_size == 0
    ]
    # Fail closed before any collective: every SP/TP group must fit in one node.
    for c in cells:
        spec = tpm.FIXTURES[c.fixture]
        spm.validate_sp_layout(
            tpm.K31TPGeometry(),
            tokens=sum(spec["seqlens"]),
            num_layers=spec["num_layers"],
            tp=c.tp,
            sp=c.sp,
            pp=c.pp,
            local_world=local_world,
        )

    # Process groups: every rank creates every group in the same order.
    layouts = sorted({(c.tp, c.pp) for c in cells} | {(1, 1)})
    stage_groups: dict[tuple[int, int], tuple[Any, int, int, int]] = {}
    for tp, pp in layouts:
        g = tp * pp
        for replica in range(world // g):
            for stage in range(pp):
                ranks = [replica * g + stage * tp + j for j in range(tp)]
                group = dist.new_group(ranks=ranks) if tp > 1 else None
                if rank in ranks:
                    stage_groups[(tp, pp)] = (group, ranks.index(rank), stage, replica)
    flat_groups = {
        tp: (stage_groups[(tp, 1)][0], stage_groups[(tp, 1)][1]) for tp, pp in layouts if pp == 1
    }
    collective = _collective_check(flat_groups, rank)

    from rl_engine.models.kimi_k31.pipeline_map import plan_stages
    from rl_engine.validation.distributed.k31_ownership_trace import (
        DistributedOwnershipTracer,
        K31ParallelTopology,
    )

    records: list[dict[str, Any]] = []
    ep_cache: dict[tuple[int, int], spm.SPExpertParallel] = {}
    item31_check: dict[str, Any] = {}
    for fixture in fixtures:
        # Item 31's own chain at TP1 (the non-SP reference of the core family).
        ctx31 = tpm.TPContext(tp_size=1, tp_rank=0, group=None, case=tpm.STRICT_CASE)
        r31 = tpm.run_tp_chain(fixture, ctx31, base_seed=args.seed)
        if rank == 0:
            torch.save(
                tpm.result_to_payload(r31, {"fixture": fixture, "source": "item31_run_tp_chain"}),
                cells_dir / f"item31__{fixture}.pt",
            )
        del r31

    for cell in cells:
        case = spm.ALL_SP_CASES[cell.case]
        group, tp_rank, stage, replica = stage_groups[(cell.tp, cell.pp)]
        spec = tpm.FIXTURES[cell.fixture]
        num_layers = spec["num_layers"]
        tokens = sum(spec["seqlens"])
        if cell.family == "ep":
            key = (cell.tp, cell.pp)
            if key not in ep_cache:
                ep_cache.clear()
                torch.cuda.empty_cache()
                ctx0 = spm.SPContext(
                    tp_size=cell.tp,
                    tp_rank=tp_rank,
                    group=group,
                    case=tpm.STRICT_CASE,
                    sequence_parallel=cell.sp,
                )
                ep_cache[key] = spm.SPExpertParallel(ctx0)
            ep = ep_cache[key]
        else:
            ep = None
        stage_range = None
        link = None
        if cell.pp > 1:
            smap = plan_stages(num_layers, cell.pp, policy=cell.pp_policy)
            st = smap.stages[stage]
            stage_range = (st.lo, st.hi)
            link = spm.PPLink(
                prev_rank=rank - cell.tp if stage > 0 else None,
                next_rank=rank + cell.tp if stage < cell.pp - 1 else None,
                entries_in=st.entries_in,
                entries_out=st.entries_out,
            )
            rows = tokens // cell.tp if cell.sp else tokens
            wire = spm.pp_wire_spec(
                st.lo, st.hi, num_layers, st.entries_in, st.entries_out, rows, cell.sp, cell.tp
            )
            specs: list[Any] = [None] * world
            dist.all_gather_object(specs, (replica, stage, tp_rank, wire))
            mine = sorted(
                (s for s in specs if s[0] == replica and s[2] == tp_rank), key=lambda s: s[1]
            )
            problems = spm.pp_wire_problems([s[3] for s in mine])
            if problems:
                raise spm.SPLayoutError("pp_wire_mismatch", "; ".join(problems))
        repeats = args.repeats if case.strict else 1
        for rep in range(repeats):
            ctx = spm.SPContext(
                tp_size=cell.tp,
                tp_rank=tp_rank,
                group=group,
                case=case.tp_case(),
                sequence_parallel=cell.sp,
                sp_case=case,
            )
            if cell.pp == 1:
                topo = K31ParallelTopology(
                    world_size=world,
                    dp_size=world // cell.tp,
                    tp_size=cell.tp,
                    pp_size=1,
                    ep_size=cell.ep,
                    cp_size=1,
                    sequence_parallel=cell.sp,
                    mode="strict" if case.strict else "audit",
                )
                tracer = DistributedOwnershipTracer(topology=topo, global_rank=rank)
                trace_scope = "world"
            else:
                # #977's pp_layer_range splits the 93-layer model; fixture stages are traced
                # stage-locally (one TP group, PP = 1).
                topo = K31ParallelTopology(
                    world_size=cell.tp,
                    dp_size=1,
                    tp_size=cell.tp,
                    pp_size=1,
                    ep_size=cell.ep,
                    cp_size=1,
                    sequence_parallel=cell.sp,
                    mode="strict" if case.strict else "audit",
                )
                tracer = DistributedOwnershipTracer(topology=topo, global_rank=tp_rank)
                trace_scope = "stage_local"
            torch.cuda.reset_peak_memory_stats()
            dist.barrier()
            result = spm.run_sp_chain(
                cell.fixture,
                ctx,
                base_seed=args.seed,
                tracer=tracer,
                stage=stage_range,
                link=link,
                ep=ep,
            )
            peak = torch.cuda.max_memory_allocated()
            part = {
                "stage": stage,
                "tp_rank": tp_rank,
                "replica": replica,
                "global_rank": rank,
                "node_index": rank // local_world,
                "handoff": result.handoff,
                "seconds": result.seconds,
                "layer_seconds": result.layer_seconds,
                "peak_bytes": peak,
                "rs_calls": result.rs_calls,
            }
            if tp_rank == 0:
                part["boundaries"] = result.boundaries
                part["trace"] = [ev.to_dict() for ev in tracer.events]
                if result.selected_logp is not None:
                    part["selected_logp"] = result.selected_logp.cpu()
                    part["lse"] = result.lse.cpu() if result.lse is not None else None
            parts: list[Any] = [None] * world
            dist.all_gather_object(parts, part)
            if rank == 0:
                for rep_idx in range(world // cell.group_size):
                    mine = [p for p in parts if p["replica"] == rep_idx]
                    leaders = sorted(
                        (p for p in mine if p["tp_rank"] == 0), key=lambda p: p["stage"]
                    )
                    last = leaders[-1]
                    boundaries = [b for p in leaders for b in p["boundaries"]]
                    handoff_ok = True
                    for p in mine:
                        if p["stage"] < cell.pp - 1:
                            nxt = next(
                                q
                                for q in mine
                                if q["stage"] == p["stage"] + 1 and q["tp_rank"] == p["tp_rank"]
                            )
                            handoff_ok &= p["handoff"]["sent"] == nxt["handoff"]["recv"]
                    meta = {
                        "cell": cell.key,
                        "family": cell.family,
                        "fixture": cell.fixture,
                        "case": cell.case,
                        "tp": cell.tp,
                        "sp": cell.sp,
                        "pp": cell.pp,
                        "pp_policy": cell.pp_policy,
                        "ep": cell.ep,
                        "replica": rep_idx,
                        "repeat": rep,
                        "global_ranks": sorted(p["global_rank"] for p in mine),
                        "nodes": sorted({p["node_index"] for p in mine}),
                        "stage_nodes": [
                            sorted({p["node_index"] for p in mine if p["stage"] == s})
                            for s in range(cell.pp)
                        ],
                        "handoff_digests_equal": handoff_ok if cell.pp > 1 else None,
                        "peak_gib_max_rank": max(p["peak_bytes"] for p in mine) / 2**30,
                        "rs_calls": max(p["rs_calls"] for p in mine),
                        "trace_scope": trace_scope,
                        "trace": [ev for p in leaders for ev in p["trace"]],
                    }
                    payload = {
                        "selected_logp": last["selected_logp"],
                        "lse": last["lse"],
                        "boundaries": boundaries,
                        "seconds": max(p["seconds"] for p in mine),
                        "layer_seconds": [s for p in leaders for s in p["layer_seconds"]],
                        "meta": meta,
                    }
                    torch.save(payload, cells_dir / f"{cell.key}__r{rep_idx}__rep{rep}.pt")
                    records.append(
                        {k: meta[k] for k in meta if k != "trace"} | {"seconds": payload["seconds"]}
                    )
            del result
            torch.cuda.empty_cache()
    ep_cache.clear()

    dist.barrier()
    if rank == 0:
        summary: dict[str, Any] = {
            "manifest": spm.manifest(),
            "environment": _environment(local_world),
            "world_size": world,
            "nodes": world // local_world,
            "preset": args.preset,
            "unsupported_layouts": _rejections(local_world),
            "sp_cp_layout": [
                spm.sp_cp_layout([0, 2560, 3072], cp, tp)
                for cp in (2, 4, 8)
                for tp in spm.SUPPORTED_SP_SIZES
            ],
            "collective_check": collective,
            "cells": [],
        }
        for fixture in fixtures:
            p31 = torch.load(cells_dir / f"item31__{fixture}.pt", weights_only=False)
            ref_path = (
                cells_dir / f"{spm.SPCell('core', fixture, 'strict', 1, False).key}__r0__rep0.pt"
            )
            if ref_path.exists():
                ref = torch.load(ref_path, weights_only=False)
                stripped = dict(ref, boundaries=spm.strip_extra(ref["boundaries"]))
                item31_check[fixture] = tpm.compare_to_reference(p31, stripped, 1)
        summary["sp_chain_tp1_vs_item31_tp1"] = item31_check
        for rec in records:
            cell = next(c for c in cells if c.key == rec["cell"])
            payload = torch.load(
                cells_dir / f"{cell.key}__r{rec['replica']}__rep{rec['repeat']}.pt",
                weights_only=False,
            )
            ref = torch.load(cells_dir / f"{cell.reference().key}__r0__rep0.pt", weights_only=False)
            tokens = sum(tpm.FIXTURES[cell.fixture]["seqlens"])
            rows = tokens // cell.tp if cell.sp else None
            cmp = spm.sp_compare(ref, payload, cell.tp, rows)
            row = rec | cmp
            if cell.sp and cell.pp == 1:
                nosp = spm.SPCell(cell.family, cell.fixture, "strict", cell.tp, False)
                path = cells_dir / f"{nosp.key}__r0__rep0.pt"
                if path.exists():
                    other = torch.load(path, weights_only=False)
                    row["vs_nosp_same_tp"] = spm.sp_compare(other, payload, cell.tp, rows)[
                        "bitwise_equal"
                    ]
            summary["cells"].append(row)
        (out / "summary.json").write_text(tpm.stable_json(summary))
        strict = [c for c in summary["cells"] if c["case"] == "strict"]
        ok = all(c["bitwise_equal"] for c in strict)
        print(f"[k31-sp-matrix] strict cells {len(strict)} all bitwise equal: {ok}")
        cross = {k: v["bitwise_equal"] for k, v in item31_check.items()}
        print(f"[k31-sp-matrix] item31 cross-check: {cross}")
        for c in summary["cells"]:
            drift = c["first_drift"]
            short = (
                None
                if drift is None
                else {
                    k: drift.get(k)
                    for k in (
                        "layer",
                        "op",
                        "first_row",
                        "owner_sp_rank",
                        "owner_tp_rank",
                        "first_chunk",
                    )
                    if k in drift
                }
            )
            print(
                f"  {c['cell']:72s} r{c['replica']} rep{c['repeat']} nodes={c['nodes']} "
                f"eq={c['bitwise_equal']} mism={c['logp_mismatched_tokens']} "
                f"max={c['logp_max_abs_diff']:.3e} drift={short}"
            )
        for name, msg in summary["unsupported_layouts"].items():
            print(f"  reject {name:24s} {msg[:110]}")
    dist.barrier()
    dist.destroy_process_group()
    time.sleep(0.1)


if __name__ == "__main__":
    main()
