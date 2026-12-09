# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro full-checkpoint strict logprob across topology cells (RFC #924 item 38).

Reference (one GPU; streams the 93 layers from the node page cache, two repeats)::

    torchrun --nproc-per-node 1 benchmarks/kimi_k31_full_model_closeout.py \\
        --checkpoint CKPT --out OUT1

Two or four 8-GPU nodes (every resident cell of the item 38 plan + one control)::

    torchrun --nnodes N --nproc-per-node 8 ... benchmarks/kimi_k31_full_model_closeout.py \\
        --checkpoint CKPT --out OUTN --reference OUT1

Per-layer cells (option C; one node that cannot hold the checkpoint, e.g. 4 x H100)
replay the layers the reference dumped (``--dump-dir``, default ``OUT1/dumps``)::

    torchrun --nproc-per-node 4 benchmarks/kimi_k31_full_model_closeout.py \\
        --checkpoint CKPT --out OUTL --layer-cells OUT1/dumps [--dsa-impl both]

Each layer runs under TP1/2/4, CP2/4, EP2/4 and their mixes; every cell is compared
bit for bit with the same node's TP1 cell of that layer, and its distance to the
reference dump (another architecture) is reported. ``--dsa-impl sm90`` runs the DSA
layers through the SM90 strict operators (#956, #957).

The cells are item 37's layout chain (``rl_engine.validation.distributed.
k31_multinode_matrix``) on the ``k31_full93_ckpt`` fixture: released weights read
per rank slice, real token embeddings, real experts. Every cell replica is compared
bit for bit with the reference (selected logp, LSE, every op-boundary row
fingerprint, first drift localized to its owner) and gated by the item 38 ledger:
requested == observed TP/CP/PP/DP/EP, complete stage/layer coverage,
fallback-free trace, pinned checkpoint revision and one token digest.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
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

from benchmarks import kimi_k31_multinode_matrix as r37  # noqa: E402
from rl_engine.validation.distributed import k31_full_model as fm  # noqa: E402
from rl_engine.validation.distributed import k31_full_model_cells as fmc  # noqa: E402
from rl_engine.validation.distributed import k31_multinode_matrix as mm  # noqa: E402
from rl_engine.validation.distributed import k31_tp_matrix as tpm  # noqa: E402

REF_NAME = fmc.FIXTURE


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="", help="output dir of the one-GPU reference run")
    ap.add_argument("--tokens", default="", help="token fixture (.pt: input_ids, targets, cu)")
    ap.add_argument("--only", default="", help="comma list of substrings of cell ids to run")
    ap.add_argument("--seed", type=int, default=tpm.DEFAULT_BASE_SEED)
    ap.add_argument("--reference-bank-gib", type=float, default=100.0,
                    help="dense slices the streamed reference keeps on the GPU")  # fmt: skip
    ap.add_argument("--hash-slices", action="store_true", help="SHA-256 of every slice read")
    ap.add_argument(
        "--dump-dir",
        default="",
        help="reference: where layer dumps go (default OUT/dumps; 'none' = off)",
    )
    ap.add_argument("--layer-cells", default="", help="per-layer mode: directory of layer dumps")
    ap.add_argument("--layers", default="", help="per-layer mode: comma list (default: all dumped)")
    ap.add_argument(
        "--dsa-impl",
        default="auto",
        choices=("auto", "portable", "sm90", "both"),
        help="per-layer mode: DSA path (auto = both on SM90, portable elsewhere)",
    )
    return ap.parse_args()


def _configure(args, mode: str, *, sm90_dsa: bool = False) -> None:
    streamed = mode == "streamed_reference"
    dump_dir = "" if args.dump_dir == "none" else (args.dump_dir or str(Path(args.out) / "dumps"))
    fm.configure(
        checkpoint_dir=args.checkpoint,
        tokens=args.tokens,
        experts_resident=not streamed,
        bank_budget_bytes=int(args.reference_bank_gib * 2**30) if streamed else None,
        hash_slices=args.hash_slices,
        dump_layers=fm.DUMP_LAYERS if streamed and dump_dir else (),
        dump_dir=dump_dir if streamed else "",
        sm90_dsa=sm90_dsa,
    )


def main() -> None:
    args = _parse()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl", timeout=timedelta(minutes=90), device_id=torch.device("cuda", local_rank)
    )
    out = Path(args.out)
    if rank == 0:
        (out / "cells").mkdir(parents=True, exist_ok=True)
        (out / "reference").mkdir(parents=True, exist_ok=True)
    if world > 1 and not args.reference and not args.layer_cells:
        raise SystemExit("multi-GPU runs compare with --reference (the one-GPU run)")
    env = r37._environment(local_world)
    envs: list[Any] = [None] * world
    dist.all_gather_object(envs, {k: env[k] for k in ("gpu", "capability", "local_world_size")})
    if len({json.dumps(e, sort_keys=True) for e in envs}) != 1:
        raise mm.MeshError("inhomogeneous_nodes", f"ranks disagree on hardware: {envs}")

    if args.layer_cells:
        _layer_main(args, out, env, rank, world, local_world)
        dist.barrier()
        dist.destroy_process_group()
        return
    cells = fmc.runner_cells(world, local_world)
    if args.only:
        subs = [s for s in args.only.split(",") if s]
        cells = [(c, m) for c, m in cells if any(s in c.cell_id for s in subs)]
    cache = r37.GroupCache()
    reports: dict[str, Any] = {}
    t_all = time.perf_counter()
    for spec, mode in cells:
        t0 = time.perf_counter()
        _configure(args, mode)
        try:
            res = r37._run_cell(spec, args, cache, world, local_world, rank, out)
            res["rank"]["ckpt_ledger"] = fm.current_ledger()
            status = "ran"
        except mm.MeshError as exc:
            res = {"error": {"code": exc.code, "message": str(exc)}}
            status = "rejected"
        except Exception as exc:  # recorded, the plan goes on
            res = {"error": {"code": "exception", "message": repr(exc),
                             "traceback": traceback.format_exc()[-4000:]}}  # fmt: skip
            status = "error"
        gathered: list[Any] = [None] * world
        dist.all_gather_object(gathered, res)
        if rank == 0:
            errors = [g["error"] for g in gathered if "error" in g]
            reports[spec.cell_id] = {
                "spec": spec, "mode": mode,
                "status": "rejected" if status == "rejected" else ("error" if errors else "ran"),
                "errors": errors[:2], "info": gathered[0].get("info"),
                "ranks": [g.get("rank") for g in gathered if "rank" in g],
                "wall_s": time.perf_counter() - t0,
            }  # fmt: skip
            print(f"[k31-38] {spec.cell_id}: {reports[spec.cell_id]['status']} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)  # fmt: skip
        dist.barrier()
    if rank == 0:
        _summarize(args, out, cells, reports, env, world, local_world, time.perf_counter() - t_all)
    dist.barrier()
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Per-layer cells
# ---------------------------------------------------------------------------


def _dsa_impls(args, layer: int) -> list[str]:
    if tpm.layer_plan(93, tpm.K31TPGeometry())[layer].attention != "dsa":
        return ["portable"]
    if args.dsa_impl == "auto":
        return (
            ["portable", "sm90"] if torch.cuda.get_device_capability() == (9, 0) else ["portable"]
        )
    return ["portable", "sm90"] if args.dsa_impl == "both" else [args.dsa_impl]


def _run_layer_cell(spec, args, cache, world, local_world, rank, dump, head, cell_dir: Path):
    placement = mm.make_placement(spec.placement, world, local_world, layout=spec.layout)
    info = mm.validate_layout(spec.layout, spec.fixture, world, local_world, placement)
    r37._agree(spec, placement, rank, world)
    mesh = r37._build_mesh(spec, placement, info, cache, world, local_world, rank)
    if rank == 0:
        cell_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    report: dict[str, Any] = {"physical": rank, "logical": mesh.coords.logical,
                              "coords": mesh.coords.to_dict(), "runs": []}  # fmt: skip
    torch.cuda.reset_peak_memory_stats()
    for rep in range(spec.repeats):
        dist.barrier()
        res = mm.run_layer_cell(mesh, dump, head=head)
        c = mesh.coords
        if c.tp == 0 and c.cp == 0:
            torch.save(
                {"boundaries": res.records, "h_out": res.h_out.cpu(),
                 "blocks_out": res.blocks_out.cpu(),
                 "selected_logp": None if res.selected_logp is None else res.selected_logp.cpu(),
                 "lse": None if res.lse is None else res.lse.cpu(), "seconds": res.seconds},
                cell_dir / f"r{c.dp}_rep{rep}.pt",
            )  # fmt: skip
        report["runs"].append({"repeat": rep, "seconds": res.seconds,
                               "provenance": res.provenance})  # fmt: skip
        del res
        torch.cuda.empty_cache()
    report["peak_bytes"] = int(torch.cuda.max_memory_allocated())
    report["ckpt_ledger"] = fm.current_ledger()
    dist.barrier()
    return {"info": info, "rank": report}


def _layer_main(args, out: Path, env, rank: int, world: int, local_world: int) -> None:
    dumps = Path(args.layer_cells)
    layers = (
        [int(x) for x in args.layers.split(",") if x]
        if args.layers
        else [x for x in fmc.LAYER_CELL_LAYERS if fm.dump_path(x, str(dumps)).exists()]
    )
    head_file = dumps / "head.pt"
    cells = fmc.layer_cells(world, local_world)
    if args.only:
        subs = [s for s in args.only.split(",") if s]
        cells = [c for c in cells if c.layout == mm.REFERENCE_LAYOUT and c.strict
                 or any(s in c.cell_id for s in subs)]  # fmt: skip
    cache = r37.GroupCache()
    rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for layer in layers:
        dump = fm.read_dump(fm.dump_path(layer, str(dumps)))
        head = layer == 92 and head_file.exists()
        head_ref = torch.load(head_file, weights_only=False) if head else None
        for impl in _dsa_impls(args, layer):
            reports: dict[str, Any] = {}
            for spec in cells:
                if spec.case.fault is not None and spec.case.fault.layer != layer:
                    continue  # the bit-flip control belongs to its own layer only
                t0 = time.perf_counter()
                _configure(args, "resident", sm90_dsa=impl == "sm90")
                cell_dir = out / "layer_cells" / impl / f"L{layer:02d}" / spec.cell_id
                try:
                    res = _run_layer_cell(spec, args, cache, world, local_world, rank, dump,
                                          head, cell_dir)  # fmt: skip
                    status = "ran"
                except mm.MeshError as exc:
                    res, status = {"error": {"code": exc.code, "message": str(exc)}}, "rejected"
                except Exception as exc:  # recorded, the plan goes on
                    res = {"error": {"code": "exception", "message": repr(exc),
                                     "traceback": traceback.format_exc()[-4000:]}}  # fmt: skip
                    status = "error"
                gathered: list[Any] = [None] * world
                dist.all_gather_object(gathered, res)
                if rank == 0:
                    errors = [g["error"] for g in gathered if "error" in g]
                    reports[spec.cell_id] = {
                        "spec": spec, "dir": cell_dir, "info": gathered[0].get("info"),
                        "status": "rejected" if status == "rejected" else
                        ("error" if errors else "ran"),
                        "errors": errors[:2], "ranks": [g.get("rank") for g in gathered
                                                        if "rank" in g],
                        "wall_s": time.perf_counter() - t0,
                    }  # fmt: skip
                    print(f"[k31-38 layer {layer} {impl}] {spec.cell_id}: "
                          f"{reports[spec.cell_id]['status']} "
                          f"({time.perf_counter() - t0:.1f}s)", flush=True)  # fmt: skip
                dist.barrier()
            if rank == 0:
                rows.extend(_layer_rows(layer, impl, dump, head_ref, reports, world, local_world))
    if rank == 0:
        summary = {
            "schema": fmc.SCHEMA_VERSION + ".layer_cells",
            "checkpoint": {"repo": fmc.CHECKPOINT_REPO, "revision": fmc.CHECKPOINT_REVISION},
            "environment": env, "world_size": world, "layers": layers,
            "dump_meta": {str(x): fm.read_dump(fm.dump_path(x, str(dumps)))["meta"]
                          for x in layers},
            "total_seconds": time.perf_counter() - t_all, "cells": rows,
        }  # fmt: skip
        (out / "summary_layers.json").write_text(mm.stable_json(summary))
        strict = [r for r in rows if r["strict"] and r["status"] == "ran"]
        print(f"[k31-38 layers] strict cells {len(strict)}, all pass: "
              f"{all(r.get('pass') for r in strict)}")  # fmt: skip
        for r in rows:
            xd = (r.get("vs_dump") or {}).get("h_out", {})
            print(f"  L{r['layer']:02d} {r['dsa_impl']:8s} {r['cell_id']:60s} {r['status']:8s} "
                  f"pass={r.get('pass')} eq={r.get('bitwise_equal_all')} "
                  f"vs_dump_max={xd.get('max_abs_diff')} "
                  f"err={r['errors'][0]['message'][:160] if r['errors'] else ''}")  # fmt: skip


def _layer_rows(layer, impl, dump, head_ref, reports, world, local_world) -> list[dict[str, Any]]:
    ref_spec = mm.CellSpec(fmc.FIXTURE, mm.REFERENCE_LAYOUT, repeats=2)
    ref_rep = reports.get(ref_spec.cell_id)
    reference = None
    if ref_rep is not None and ref_rep["status"] == "ran":
        reference = torch.load(ref_rep["dir"] / "r0_rep0.pt", weights_only=False)
    cu = [int(x) for x in dump["meta"]["cu"]]
    rows = []
    for cell_id, rep in reports.items():
        spec = rep["spec"]
        row: dict[str, Any] = {
            "layer": layer, "dsa_impl": impl, "cell_id": cell_id,
            "layout": dataclasses.asdict(spec.layout), "layout_name": spec.layout.name,
            "placement": spec.placement, "case": spec.case.name, "strict": spec.strict,
            "status": rep["status"], "errors": rep["errors"], "wall_s": rep["wall_s"],
        }  # fmt: skip
        if rep["status"] == "ran":
            info = rep["info"]
            row["ledger"] = fmc.layer_ledger(spec.layout, info, rep["ranks"], world, spec.repeats)
            row["peak_gib_max_rank"] = round(
                max(r.get("peak_bytes", 0) for r in rep["ranks"]) / 2**30, 2
            )
            placement = mm.make_placement(spec.placement, world, local_world, layout=spec.layout)
            stage_map = mm.resolve_stage_map(spec.layout, 93)
            replicas = []
            for d in range(info["dp"]):
                for r in range(spec.repeats):
                    cand = torch.load(rep["dir"] / f"r{d}_rep{r}.pt", weights_only=False)
                    item: dict[str, Any] = {"replica": d, "repeat": r, "seconds": cand["seconds"]}
                    if reference is not None:
                        item |= fmc.compare_layer_cell(
                            reference, cand, layout=spec.layout, world=world,
                            local_world=local_world, placement=placement, stage_map=stage_map,
                            cu=cu, replica=d,
                        )  # fmt: skip
                    if d == 0 and r == 0:
                        row["vs_dump"] = fmc.compare_with_dump(dump, cand, head_ref)
                    replicas.append(item)
            row["replicas"] = replicas
            if reference is not None:
                row["bitwise_equal_all"] = all(x["bitwise_equal"] for x in replicas)
                row["first_drift"] = next(
                    (x["first_drift"] for x in replicas if x["first_drift"]), None
                )
            led = row["ledger"]
            gates = (led["no_silent_layout_change"], led["complete"],
                     led["checkpoint_revision_ok"], led["dump_agree"])  # fmt: skip
            if spec.strict:
                row["pass"] = bool(row.get("bitwise_equal_all")) and all(gates)
            else:
                row["pass"] = row.get("bitwise_equal_all") is False and (
                    row.get("first_drift") is not None
                )
        rows.append(row)
    return rows


def _reference(args, out: Path, reports, env) -> dict[str, Any] | None:
    if args.reference:
        ref = torch.load(Path(args.reference) / "reference" / f"{REF_NAME}.pt", weights_only=False)
        ref["source"] = "one_gpu_reference_file"
        return ref
    spec = mm.CellSpec(fmc.FIXTURE, mm.REFERENCE_LAYOUT, repeats=2)
    if reports.get(spec.cell_id, {}).get("status") != "ran":
        return None
    ref = r37._assemble(out / "cells" / spec.cell_id, 0, 1, 0)
    torch.save(ref, out / "reference" / f"{REF_NAME}.pt")
    (out / "reference" / f"{REF_NAME}.json").write_text(
        mm.stable_json(mm.payload_digests(ref) | {"environment": env})
    )
    return dict(ref, source="this_run")


def _summarize(args, out: Path, cells, reports, env, world, local_world, total_s) -> None:
    nodes = max(world // local_world, 1)
    reference = _reference(args, out, reports, env)
    summary: dict[str, Any] = {
        "schema": fmc.SCHEMA_VERSION,
        "manifest": mm.manifest(),
        "checkpoint": {"repo": fmc.CHECKPOINT_REPO, "revision": fmc.CHECKPOINT_REVISION},
        "environment": env,
        "world_size": world,
        "nodes": nodes,
        "plan": fmc.plan((nodes,)) if world > 1 else None,
        "reference_source": reference.get("source") if reference else None,
        "total_seconds": total_s,
        "cells": [],
    }
    spec_f = mm.fixture_spec(fmc.FIXTURE)
    cu = [0]
    for length in spec_f["seqlens"]:
        cu.append(cu[-1] + length)
    for spec, mode in cells:
        rep = reports.get(spec.cell_id)
        if rep is None:
            continue
        row: dict[str, Any] = {
            "cell_id": spec.cell_id, "mode": mode, "fixture": spec.fixture,
            "layout": dataclasses.asdict(spec.layout), "layout_name": spec.layout.name,
            "placement": spec.placement, "case": spec.case.name, "strict": spec.strict,
            "status": rep["status"], "errors": rep["errors"], "info": rep["info"],
            "wall_s": rep["wall_s"],
        }  # fmt: skip
        if rep["status"] != "ran":
            summary["cells"].append(row)
            continue
        info = rep["info"]
        row["ledger"] = fmc.ledger_checks(spec.layout, info, rep["ranks"], world, spec.repeats)
        row["provenance_checks"] = r37._provenance_checks(spec, rep["ranks"])
        row["peak_gib_max_rank"] = round(
            max(r.get("peak_bytes", 0) for r in rep["ranks"]) / 2**30, 2
        )
        if reference is not None:
            placement = mm.make_placement(spec.placement, world, local_world, layout=spec.layout)
            stage_map = mm.resolve_stage_map(spec.layout, spec_f["num_layers"])
            replicas = []
            for d in range(info["dp"]):
                for r in range(spec.repeats):
                    cand = r37._assemble(out / "cells" / spec.cell_id, d, spec.layout.pp, r)
                    cmp = mm.compare_cell(
                        reference, cand, layout=spec.layout, world=world,
                        local_world=local_world, placement=placement, stage_map=stage_map,
                        cu=cu, replica=d,
                    )  # fmt: skip
                    replicas.append({"replica": d, "repeat": r, "seconds": cand["seconds"]} | cmp)
            row["replicas"] = replicas
            row["bitwise_equal_all"] = all(x["bitwise_equal"] for x in replicas)
            row["first_drift"] = next(
                (x["first_drift"] for x in replicas if x["first_drift"]), None
            )
            row["max_logp_mismatch"] = max(x["logp_mismatched_tokens"] for x in replicas)
            row["seconds_median"] = sorted(x["seconds"] for x in replicas)[len(replicas) // 2]
        led = row["ledger"]
        gates = (led["no_silent_layout_change"], led["complete"], led["fallback_free"],
                 led["checkpoint_revision_ok"], led["token_digest_agree"])  # fmt: skip
        if spec.strict:
            row["pass"] = bool(row.get("bitwise_equal_all")) and all(gates)
        else:  # a control passes when the comparison catches it
            row["pass"] = (
                row.get("bitwise_equal_all") is False and row.get("first_drift") is not None
            )
        summary["cells"].append(row)
    (out / "summary.json").write_text(mm.stable_json(summary))
    strict = [c for c in summary["cells"] if c["strict"] and c["status"] == "ran"]
    print(f"[k31-38] world {world}: strict cells {len(strict)}, "
          f"all pass: {all(c.get('pass') for c in strict)}")  # fmt: skip
    for c in summary["cells"]:
        led = c.get("ledger") or {}
        drift = c.get("first_drift")
        print(
            f"  {c['cell_id']:70s} {c['status']:8s} pass={c.get('pass')} "
            f"eq={c.get('bitwise_equal_all')} mism={c.get('max_logp_mismatch')} "
            f"layout_ok={led.get('no_silent_layout_change')} complete={led.get('complete')} "
            f"fb_free={led.get('fallback_free')} peak={c.get('peak_gib_max_rank')} "
            f"drift={json.dumps(drift)[:160] if drift else '-'} "
            f"err={c['errors'][0]['message'][:160] if c['errors'] else ''}"
        )


if __name__ == "__main__":
    main()
