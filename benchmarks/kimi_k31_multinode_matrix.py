# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 single-node to multi-node layout matrix on real NCCL ranks (RFC #924 item 37).

One node (writes the single-node reference)::

    torchrun --nproc-per-node 8 benchmarks/kimi_k31_multinode_matrix.py --out OUT1

Two or four homogeneous nodes (compares with the single-node reference)::

    torchrun --nnodes N --nproc-per-node 8 ... benchmarks/kimi_k31_multinode_matrix.py \\
        --out OUTN --reference OUT1

Every rank runs every cell; DP replicas of a layout fill the world. Rank 0 of the
reference cell (TP1/PP1/CP1/EP1 on physical rank 0) is the single-node reference.
Each cell replica is compared with it bit for bit: logp, LSE and every op-boundary
row fingerprint, with the first drift localized to its owning rank and node. The
reference cell of a multi-node run is also compared with the single-node file.
Results: ``OUT/summary.json``, ``OUT/reference/<fixture>.{pt,json}`` (single node)
and one payload per cell replica and stage under ``OUT/cells``.

SM90 round (H100 only): ``--dsa sm90_strict --experts sm90mx`` runs the #956 / #957
DSA kernels and item 32's MXFP8 x MXFP4 experts in place of the portable DSA and the
BF16 reference experts. ``--dsa emulated --sm90-plan`` dry-runs that layer structure
with native ops on any GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_engine.validation.distributed import k31_multinode_matrix as mm  # noqa: E402
from rl_engine.validation.distributed import k31_tp_matrix as tpm  # noqa: E402


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="", help="single-node output dir (multi-node runs)")
    ap.add_argument("--only", default="", help="comma list of substrings of cell ids to run")
    ap.add_argument("--fixtures", default="", help="restrict to these fixtures")
    ap.add_argument("--seed", type=int, default=tpm.DEFAULT_BASE_SEED)
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="reduced-geometry fixtures (fast)")
    ap.add_argument(
        "--routed-ffn", type=int, default=0,
        help="override the routed expert FFN width (GPUs that cannot hold the FFN 3072 bank)",
    )  # fmt: skip
    ap.add_argument(
        "--dsa", default="portable", choices=mm.DSA_PATHS,
        help="DSA layer path: sm90_strict = #956 gated MLA + #957 indexer (SM90 only); "
        "emulated = the same layer structure with native ops (plumbing dry run)",
    )  # fmt: skip
    ap.add_argument(
        "--experts", default="ref", choices=mm.EXPERT_PATHS,
        help="routed experts: ref = BF16 reference, sm90mx = item 32 MXFP8 x MXFP4 (SM90 only)",
    )  # fmt: skip
    ap.add_argument(
        "--sm90-plan", action="store_true",
        help="the plan of the SM90 round (no SP / item 35 cells); implied by a non-default "
        "--dsa or --experts",
    )  # fmt: skip
    return ap.parse_args()


def _environment(local_world: int) -> dict[str, Any]:
    from rl_engine.backends.extension import _C

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "gpu": props.name,
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nccl": ".".join(str(v) for v in torch.cuda.nccl.version()),
        "python": platform.python_version(),
        "local_world_size": local_world,
        "memory_gib": round(props.total_memory / 2**30, 1),
        "det_gemm_tma_compiled": bool(_C.det_gemm_sm90_compiled()),
        "ext_file": Path(_C.__file__).name,
        "git_sha": os.environ.get("RLK_GIT_SHA", ""),
    }


class GroupCache:
    """Process groups keyed by their physical rank tuple; created by every rank in order."""

    def __init__(self) -> None:
        self.groups: dict[tuple[int, ...], Any] = {}

    def ensure(self, groups: list[tuple[int, ...]]) -> None:
        for ranks in groups:
            key = tuple(sorted(ranks))
            if key not in self.groups:
                self.groups[key] = dist.new_group(ranks=list(key))

    def get(self, ranks: tuple[int, ...]) -> Any:
        return None if len(ranks) == 1 else self.groups[tuple(sorted(ranks))]


def _mine(groups: tuple[tuple[int, ...], ...], rank: int) -> tuple[int, ...]:
    return next(g for g in groups if rank in g)


def _build_mesh(
    spec: mm.CellSpec, placement: mm.Placement, info: dict, cache: GroupCache, world: int,
    local_world: int, rank: int,
) -> mm.RankMesh:  # fmt: skip
    layout = spec.layout
    groups = mm.mesh_groups(layout, world, placement)
    cache.ensure(groups.all_groups())
    logical = placement.physical_to_logical[rank]
    coords = mm.logical_coords(layout, world, logical)
    tp_ranks = _mine(groups.tp, rank)
    cp_ranks = _mine(groups.cp, rank)
    ep_ranks = _mine(groups.ep, rank)
    # EP coordinate = group rank (item 32's ownership is indexed by it).
    coords = dataclasses.replace(coords, ep=sorted(ep_ranks).index(rank))
    if tp_ranks.index(rank) != coords.tp or sorted(tp_ranks) != list(tp_ranks):
        raise mm.MeshError("tp_group_order", "TP coordinate must equal the group rank")
    tcase = tpm.TPCase(name=spec.case.name, reduce=spec.case.reduce)
    tp = mm.LayoutTPContext(
        tp_size=layout.tp, tp_rank=coords.tp, group=cache.get(tp_ranks), case=tcase
    )
    tp.tree_transport = info["tp_transport"] if layout.tp > 1 else "ipc"
    stage_map = mm.resolve_stage_map(layout, mm.fixture_spec(spec.fixture)["num_layers"])
    return mm.RankMesh(
        layout=layout,
        world=world,
        local_world=local_world,
        physical=rank,
        placement=placement,
        coords=coords,
        tp=tp,
        cp_group=cache.get(cp_ranks),
        cp_ranks=cp_ranks,
        ep_group=cache.get(ep_ranks),
        ep_ranks=ep_ranks,
        stage_map=stage_map,
        case=spec.case,
    )


def _agree(spec: mm.CellSpec, placement: mm.Placement, rank: int, world: int) -> None:
    digest = mm.layout_agreement_digest(spec.layout, placement, spec.fixture)
    if spec.disagree and rank == world - 1:
        other = dataclasses.replace(spec.layout, tp=spec.layout.tp * 2)
        digest = mm.layout_agreement_digest(other, placement, spec.fixture)
    mine = torch.tensor([digest], dtype=torch.int64, device="cuda")
    allv = [torch.empty_like(mine) for _ in range(world)]
    dist.all_gather(allv, mine)
    values = sorted({int(v.item()) for v in allv})
    if len(values) != 1:
        bad = [r for r, v in enumerate(allv) if int(v.item()) != int(allv[0].item())]
        raise mm.MeshError(
            "layout_disagreement", f"ranks {bad} announce a different layout; nothing ran"
        )


def _run_cell(
    spec: mm.CellSpec, args, cache: GroupCache, world: int, local_world: int, rank: int,
    out: Path,
) -> dict[str, Any]:  # fmt: skip
    placement = mm.make_placement(spec.placement, world, local_world, layout=spec.layout)
    info = mm.validate_layout(
        spec.layout, spec.fixture, world, local_world, placement, tp_transport=spec.tp_transport
    )
    _agree(spec, placement, rank, world)
    mesh = _build_mesh(spec, placement, info, cache, world, local_world, rank)
    cell_dir = out / "cells" / spec.cell_id
    if rank == 0:
        cell_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    rank_report: dict[str, Any] = {
        "physical": rank,
        "logical": mesh.coords.logical,
        "node": rank // local_world,
        "coords": mesh.coords.to_dict(),
        "runs": [],
    }
    torch.cuda.reset_peak_memory_stats()
    for rep in range(spec.repeats):
        tracer = mm.make_tracer(
            spec.layout, world, mesh.coords.logical, mesh.stage_map, strict=spec.strict
        )
        dist.barrier()
        if spec.chain == "item35":
            result = mm.run_sp_layout_chain(spec.fixture, mesh, base_seed=args.seed, tracer=tracer)
        else:
            result = mm.run_layout_chain(spec.fixture, mesh, base_seed=args.seed, tracer=tracer)
        c = mesh.coords
        if c.tp == 0 and c.cp == 0:
            part = {
                "records": result.records,
                "selected_logp": (
                    None if result.selected_logp is None else result.selected_logp.cpu()
                ),
                "lse": None if result.lse is None else result.lse.cpu(),
                "seconds": result.seconds,
                "stage": c.pp,
                "replica": c.dp,
                "repeat": rep,
            }
            torch.save(part, cell_dir / f"r{c.dp}_s{c.pp}_rep{rep}.pt")
        rank_report["runs"].append(
            {"repeat": rep, "seconds": result.seconds, "provenance": result.provenance,
             "trace": result.trace}  # fmt: skip
        )
        del result
        torch.cuda.empty_cache()
    rank_report["peak_bytes"] = int(torch.cuda.max_memory_allocated())
    dist.barrier()
    return {"info": info, "rank": rank_report}


def _assemble(cell_dir: Path, replica: int, pp: int, rep: int) -> dict[str, Any]:
    records: list = []
    seconds = 0.0
    last: dict[str, Any] = {}
    for s in range(pp):
        part = torch.load(cell_dir / f"r{replica}_s{s}_rep{rep}.pt", weights_only=False)
        records.extend(part["records"])
        seconds = max(seconds, part["seconds"])
        if s == pp - 1:
            last = part
    return {"boundaries": records, "selected_logp": last["selected_logp"], "lse": last["lse"],
            "seconds": seconds}  # fmt: skip


def _provenance_checks(spec: mm.CellSpec, ranks: list[dict[str, Any]]) -> dict[str, Any]:
    """PP handoff digests sender == receiver; EP rows conserved per layer."""

    out: dict[str, Any] = {}
    sends, recvs = {}, {}
    for r in ranks:
        for run in r["runs"]:
            prov = run["provenance"]
            if "pp_send" in prov:
                sends[(r["physical"], prov["pp_send"]["to_physical"], run["repeat"])] = prov[
                    "pp_send"
                ]
            if "pp_recv" in prov:
                recvs[(prov["pp_recv"]["from_physical"], r["physical"], run["repeat"])] = prov[
                    "pp_recv"
                ]
    if sends or recvs:
        ok = set(sends) == set(recvs) and all(
            sends[k]["hidden"] == recvs[k]["hidden"] and sends[k]["blocks"] == recvs[k]["blocks"]
            for k in sends
        )
        out["pp_handoffs"] = len(sends)
        out["pp_handoff_digests_equal"] = ok
    ep_layers: dict[str, list[int]] = {}
    for r in ranks:
        for run in r["runs"]:
            if run["repeat"]:
                continue
            for layer, ev in run["provenance"].get("ep", {}).items():
                acc = ep_layers.setdefault(layer, [0, 0])
                acc[0] += sum(ev["send_splits"])
                acc[1] += sum(ev["recv_splits"])
    if ep_layers:
        out["ep_rows_conserved"] = all(a == b for a, b in ep_layers.values())
        out["ep_rows_per_layer"] = {k: v[0] for k, v in ep_layers.items()}
    relays = sum(
        len(log)
        for r in ranks
        for run in r["runs"]
        if not run["repeat"]
        for log in run["provenance"].get("cp_kda_relay", {}).values()
    )
    if relays:
        out["cp_kda_relay_p2p"] = relays
    return out


def _trace_events(trace: list[dict[str, Any]]):
    from rl_engine.validation.distributed.k31_ownership_trace import RankTraceEvent

    return [
        RankTraceEvent(
            step=e["step"],
            layer_id=e["layer_id"],
            op_name=e["op_name"],
            rank_coords=e["rank_coords"],
            comm_order=e["comm_order"],
            kernel_id=e["kernel_id"],
            fallback_used=e["fallback_used"],
            slice_digest_u64=int(e["slice_digest_hex"], 16),
            non_finite_count=e["non_finite_count"],
            tensor_shape=tuple(e["tensor_shape"]),
            dtype=e["dtype"],
        )
        for e in trace
    ]


def main() -> None:
    args = _parse()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl", timeout=timedelta(minutes=30), device_id=torch.device("cuda", local_rank)
    )
    out = Path(args.out)
    if rank == 0:
        (out / "cells").mkdir(parents=True, exist_ok=True)
        (out / "reference").mkdir(parents=True, exist_ok=True)
    env = _environment(local_world)
    envs: list[Any] = [None] * world
    dist.all_gather_object(envs, {k: env[k] for k in ("gpu", "capability", "local_world_size")})
    if len({json.dumps(e, sort_keys=True) for e in envs}) != 1:
        raise mm.MeshError("inhomogeneous_nodes", f"ranks disagree on hardware: {envs}")
    dist.barrier()

    if args.routed_ffn:
        mm.set_routed_ffn(args.routed_ffn)
    profile = mm.set_kernel_profile(dsa=args.dsa, experts=args.experts)
    mm.require_profile_device(env["capability"])
    if args.reference:
        for meta in sorted((Path(args.reference) / "reference").glob("*.json")):
            # Reference files from before the profile existed are portable runs.
            legacy = {"dsa": "portable", "experts": "ref"}
            ref_profile = json.loads(meta.read_text()).get("kernel_profile", legacy)
            if ref_profile != mm.KERNEL_PROFILE:
                raise mm.MeshError(
                    "reference_profile_mismatch",
                    f"{meta.name}: reference profile {ref_profile} != {mm.KERNEL_PROFILE}",
                )
    sm90_plan = args.sm90_plan or profile != {"dsa": "portable", "experts": "ref"}
    cells = mm.default_cells(world, local_world, sm90_plan=sm90_plan)
    if args.smoke:
        swap = {mm.FIXTURE_4L: "reduced_4layer_moe", mm.FIXTURE_13L: "reduced_13layer_moe"}
        cells = [dataclasses.replace(c, fixture=swap[c.fixture]) for c in cells]
    if args.fixtures:
        keep = set(args.fixtures.split(","))
        cells = [c for c in cells if c.fixture in keep]
    if args.only:
        subs = [s for s in args.only.split(",") if s]
        cells = [c for c in cells if c.layout == mm.REFERENCE_LAYOUT and c.case.strict
                 or any(s in c.cell_id for s in subs)]  # fmt: skip
    if args.max_cells:
        cells = cells[: args.max_cells]

    cache = GroupCache()
    reports: dict[str, Any] = {}
    t_all = time.perf_counter()
    for spec in cells:
        t0 = time.perf_counter()
        try:
            res = _run_cell(spec, args, cache, world, local_world, rank, out)
            status = "ran"
        except mm.MeshError as exc:
            res = {"error": {"code": exc.code, "message": str(exc)}}
            status = "rejected"
        except Exception:
            # The other ranks may already wait in one of the cell's collectives, so this rank
            # cannot join the gather below: leave the traceback and let torchrun stop the job.
            (out / "errors").mkdir(parents=True, exist_ok=True)
            (out / "errors" / f"{spec.cell_id}__rank{rank}.txt").write_text(traceback.format_exc())
            raise
        gathered: list[Any] = [None] * world
        dist.all_gather_object(gathered, res)
        if rank == 0:
            errors = [g["error"] for g in gathered if "error" in g]
            reports[spec.cell_id] = {
                "spec": spec,
                "status": "rejected" if status == "rejected" else ("error" if errors else "ran"),
                "errors": errors[:2],
                "info": gathered[0].get("info"),
                "ranks": [g.get("rank") for g in gathered if "rank" in g],
                "wall_s": time.perf_counter() - t0,
            }
            print(f"[k31-37] {spec.cell_id}: {reports[spec.cell_id]['status']} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)  # fmt: skip
        dist.barrier()

    if rank == 0:
        _summarize(args, out, cells, reports, env, world, local_world, time.perf_counter() - t_all)
    dist.barrier()
    dist.destroy_process_group()


def _summarize(args, out: Path, cells, reports, env, world, local_world, total_s) -> None:
    from rl_engine.validation.distributed.k31_ownership_trace import compare_distributed_traces

    nodes = world // local_world
    summary: dict[str, Any] = {
        "manifest": mm.manifest(),
        "environment": env,
        "world_size": world,
        "nodes": nodes,
        "rejected_layouts": mm.rejected_layouts(world, local_world),
        "routed_ffn_override": args.routed_ffn or None,
        "kernel_profile": dict(mm.KERNEL_PROFILE),
        "total_seconds": total_s,
        "cells": [],
    }
    references: dict[str, Any] = {}
    item35_refs: dict[str, Any] = {}
    for fixture in sorted({c.fixture for c in cells}):
        for store, case, name in (
            (references, mm.STRICT, fixture),
            (item35_refs, mm.ITEM35_REFERENCE_CASE, f"{fixture}__item35_tp1"),
        ):
            ref_spec = mm.CellSpec(fixture, mm.REFERENCE_LAYOUT, case=case,
                                   repeats=2 if case is mm.STRICT else 1)  # fmt: skip
            if reports.get(ref_spec.cell_id, {}).get("status") != "ran":
                continue
            in_run = _assemble(out / "cells" / ref_spec.cell_id, 0, 1, 0)
            if args.reference:
                ref_path = Path(args.reference) / "reference" / f"{name}.pt"
                store[fixture] = torch.load(ref_path, weights_only=False)
                store[fixture]["source"] = "single_node_file"
            else:
                store[fixture] = dict(in_run, source="this_run_physical_rank0")
                torch.save(in_run, out / "reference" / f"{name}.pt")
                (out / "reference" / f"{name}.json").write_text(
                    mm.stable_json(
                        mm.payload_digests(in_run)
                        | {"environment": env, "kernel_profile": dict(mm.KERNEL_PROFILE)}
                    )
                )
    traces_by_layout: dict[tuple, dict[int, list]] = {}
    for spec in cells:
        rep = reports.get(spec.cell_id)
        if rep is None:
            continue
        row: dict[str, Any] = {
            "cell_id": spec.cell_id,
            "chain": spec.chain,
            "fixture": spec.fixture,
            "layout": dataclasses.asdict(spec.layout),
            "layout_name": spec.layout.name,
            "placement": spec.placement,
            "case": spec.case.name,
            "strict": spec.strict,
            "status": rep["status"],
            "errors": rep["errors"],
            "info": rep["info"],
            "wall_s": rep["wall_s"],
        }
        if (
            rep["status"] != "ran"
            or spec.fixture not in references
            or (spec.chain == "item35" and spec.fixture not in item35_refs)
        ):
            summary["cells"].append(row)
            continue
        info = rep["info"]
        placement = mm.make_placement(spec.placement, world, local_world, layout=spec.layout)
        stage_map = mm.resolve_stage_map(spec.layout, mm.fixture_spec(spec.fixture)["num_layers"])
        spec_f = mm.fixture_spec(spec.fixture)
        cu = [0]
        for length in spec_f["seqlens"]:
            cu.append(cu[-1] + length)
        replicas = []
        for d in range(info["dp"]):
            for r in range(spec.repeats):
                cand = _assemble(out / "cells" / spec.cell_id, d, spec.layout.pp, r)
                extra: dict[str, Any] = {}
                if spec.chain == "item35":
                    # Logp / LSE vs this matrix's reference, boundaries vs item 35's TP1.
                    extra = {"boundary_reference": item35_refs[spec.fixture],
                             "sp_rows": info.get("sp_rows_per_rank")}  # fmt: skip
                cmp = mm.compare_cell(
                    references[spec.fixture], cand, layout=spec.layout, world=world,
                    local_world=local_world, placement=placement, stage_map=stage_map, cu=cu,
                    replica=d, **extra,
                )  # fmt: skip
                replicas.append({"replica": d, "repeat": r, "seconds": cand["seconds"]} | cmp)
        row["replicas"] = replicas
        row["bitwise_equal_all"] = all(x["bitwise_equal"] for x in replicas)
        row["first_drift"] = next((x["first_drift"] for x in replicas if x["first_drift"]), None)
        row["max_logp_mismatch"] = max(x["logp_mismatched_tokens"] for x in replicas)
        row["seconds_median"] = sorted(x["seconds"] for x in replicas)[len(replicas) // 2]
        row["provenance_checks"] = _provenance_checks(spec, rep["ranks"])
        row["peak_gib_max_rank"] = round(
            max(r.get("peak_bytes", 0) for r in rep["ranks"]) / 2**30, 2
        )
        traces = {r["logical"]: r["runs"][0]["trace"] for r in rep["ranks"]}
        row["trace_events"] = sum(len(t) for t in traces.values())
        key = (spec.fixture, spec.layout, spec.case.name)
        if spec.placement == "contiguous":
            traces_by_layout[key] = traces
        row["_traces"] = traces
        summary["cells"].append(row)
    # Per-logical-rank #977 trace of every placement vs the contiguous placement.
    for row in summary["cells"]:
        traces = row.pop("_traces", None)
        if traces is None or row["placement"] == "contiguous":
            continue
        spec = reports[row["cell_id"]]["spec"]
        base = traces_by_layout.get((spec.fixture, spec.layout, spec.case.name))
        if base is None:
            continue
        aligned = [
            compare_distributed_traces(_trace_events(base[lr]), _trace_events(traces[lr]))
            for lr in sorted(traces)
        ]
        row["trace_vs_contiguous"] = {
            "ranks": len(aligned),
            "aligned": all(a["aligned"] for a in aligned),
            "first_mismatch": next((a for a in aligned if not a["aligned"]), None),
        }
    if args.reference:
        summary["reference_source"] = str(Path(args.reference).name)
    (out / "summary.json").write_text(mm.stable_json(summary))
    strict = [c for c in summary["cells"] if c["strict"]]
    ran = [c for c in strict if c["status"] == "ran"]
    ok = len(ran) == len(strict) and all(c.get("bitwise_equal_all") for c in ran)
    print(f"[k31-37] world {world} ({nodes} nodes): strict cells ran {len(ran)}/{len(strict)}, "
          f"all bitwise: {ok}")  # fmt: skip
    for c in summary["cells"]:
        drift = c.get("first_drift")
        print(
            f"  {c['cell_id']:78s} {c['status']:8s} eq={c.get('bitwise_equal_all')} "
            f"mism={c.get('max_logp_mismatch')} peak={c.get('peak_gib_max_rank')} "
            f"drift={json.dumps(drift)[:200] if drift else '-'} "
            f"err={c['errors'][0]['message'][:160] if c['errors'] else ''}"
        )


if __name__ == "__main__":
    main()
