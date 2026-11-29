# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MiniMax-H3-Image six-step trajectory on a TP x CP grid against its single-GPU canonical run.

RFC #738 ``ws2_image_pdd_cp``. Launch one process per GPU (``srun --ntasks=N`` or ``torchrun``)::

    srun -N1 --ntasks=4 python tools/validation/models/h3_image_pdd_cp.py --root <H3-Image> \\
        --inputs <capture dir> --tp 2 --cp 2 --cp-mode ring --out evidence/pdd_cp_tp2_cp2_ring

``--inputs`` is the output of ``h3_image_step.py capture`` (the six step inputs of each fixture on
the released pipeline; step 0 is the trajectory's start: conditioned references and noise).

Every rank loads the released transformer and heads and runs, per fixture:

1. the canonical ``Grid(1, 1, 0, 0)`` (``h3_image_parallel.ParallelImageTransformer``): step 0 with
   every block recorded, then the six-step loop (``h3_image_trajectory.run_loop``, the strict
   Triton sampler);
2. with ``--ws1``, the WS1 strict transformer's six-step loop, compared with the canonical grid
   (reported, not a gate: the H3 parallel block adds O / down as the 8-unit tree);
3. the grid: step 0 with every block recorded, then the six-step loop.

Checks per rank, all bitwise against the canonical run: step-0 velocity, every block and the
head output (first drift with block, packed row, owning ranks and row kind), the six step
records (head, sigma pair, timestep table, velocity, generated velocity, reference rows, latent)
and the final rows; the per-row metadata after sharding (positions, AdaLN indices, timestep
indices, sequence-wide row ids gathered back from every rank) equal the full stream's. Every
rank's flags are gathered; rank 0 writes ``summary.json`` (no paths) and
``<fixture>.records.json``. Exit 1 if a check fails on any rank.

Each fixture first goes through ``h3_image_geometry.plan`` (``ws2_image_arbitrary_geometry``); its
artifact (every rank's rows by source) is in ``summary.json``. A fixture the grid refuses (e.g. SP
at an odd length) is recorded with its codes, after checking that the parallel transformer raises
those codes on every rank before any collective and that every rank built the same plan.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_image_geometry as geo
from rl_engine.validation.models import h3_image_parallel as hp
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_trajectory as ht
from rl_engine.validation.models import h3_parallel_model as pm
from rl_engine.validation.models import h3_tp

DEFAULT_FIXTURES = "t2i_upscaled,edit_two_refs"


def _tool(name: str) -> Any:
    """A sibling tool script as a module (tools are scripts, not a package)."""

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP_TOOL = _tool("h3_image_step")


def _sampler() -> vs.ImageVelocitySampler:
    from rl_engine.backends.shared.triton.flow.velocity_step import H3ImageVelocityStepTritonOp

    return vs.ImageVelocitySampler(op=H3ImageVelocityStepTritonOp(), device="cuda")


def _init() -> tuple[int, int, int]:
    """(rank, world, local rank) from ``srun`` or ``torchrun``; joins the NCCL group."""

    if "SLURM_PROCID" in os.environ and "RANK" not in os.environ:
        rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
        local = int(os.environ["SLURM_LOCALID"])
    else:
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group(
            "nccl",
            init_method=(
                f"tcp://{os.environ['MASTER_ADDR']}:{os.environ.get('MASTER_PORT', '29531')}"
            ),
            rank=rank,
            world_size=world,
            device_id=torch.device("cuda", local),
        )
    return rank, world, local


def _timed_loop(transformer: Any, start: ht.TrajectoryStart) -> tuple[ht.LoopRun, float]:
    torch.cuda.synchronize()
    began = time.perf_counter()
    run = ht.run_loop(transformer, start, sampler=_sampler, keep_inputs=True)
    torch.cuda.synchronize()
    return run, time.perf_counter() - began


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm()) if float(b.norm()) else float((a - b).norm())


def _ws1_distance(ws1: ht.LoopRun, canonical: ht.LoopRun, r: int) -> list[dict[str, float]]:
    """Per step: the generated-row state entering that step, relative to the canonical grid's."""

    out = []
    for i, (a, b) in enumerate(
        zip(
            ws1.step_inputs + [ws1.final_rows.cpu()],
            canonical.step_inputs + [canonical.final_rows.cpu()],
        )
    ):
        out.append({"after_step": i - 1, "latent_rel": _relative(a[:, r:], b[:, r:])})
    return out[1:]


def _metadata_check(model: hp.ParallelImageTransformer, inputs: hs.StepInputs) -> dict[str, bool]:
    """The per-row metadata each rank slices, gathered back, equals the full stream's."""

    grid, sp = model.grid, model.sp
    s = model.strict.stream(inputs)
    length = s.sequence_length
    shard = grid.seq_shard(length)
    held = hp.ownership(grid, length, sp)
    spans = pm.rank_spans(grid.tp, grid.cp, length, sp)
    lo, hi = spans[hp._rank(grid)]
    ids = torch.arange(length, device=s.hidden.device)
    pieces = {
        "row_ids": ids,
        "timestep_indices": s.timestep_indices,
        "adaln_indices": s.adaln,
        "rope_cos": s.rope[0],
        "rope_sin": s.rope[1],
    }
    out = {}
    for name, full in pieces.items():
        mine = par.coshard(shard, full, dim=0)[0][lo - shard.lo : hi - shard.lo].contiguous()
        back = par.gather_packed(mine, held.shard, held.group, dim=0)
        out[name] = bool(torch.equal(back, full))
    par.check_row_identity(ids[lo:hi], held.shard, held.group)  # raises on drift
    out["row_identity_check"] = True
    return out


def _same_on_every_rank(text: str, world: int) -> bool:
    if world == 1:
        return True
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, text)
    return len(set(gathered)) == 1


def _gather_flags(flags: dict[str, bool], world: int) -> list[dict[str, bool]]:
    names = sorted(flags)
    local = torch.tensor([int(flags[n]) for n in names], device="cuda")
    if world == 1:
        return [flags]
    parts = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(parts, local)
    return [{n: bool(v) for n, v in zip(names, p.tolist())} for p in parts]


# layout-independent refusals: ``h3_tp.make_grid`` raises on them before it makes a process group
GRID_CODES = {"tp_size", "cp_size", "cp_mode", "ring_attention", "ulysses_heads"}


def _grid_refused(args: argparse.Namespace, bare: Any, loaded: dict, rank: int, world: int) -> int:
    """A grid that cannot be built: every fixture's plan is refused and ``make_grid`` raises."""

    try:
        h3_tp.make_grid(args.tp, args.cp, attention="h3_full", cp_mode=args.cp_mode)
        raised = False
    except ValueError:
        raised = True
    summary: dict[str, Any] = {
        "schema": "rlkernel.h3_image.pdd_cp_evidence.v1",
        "contract": hp.CONTRACT,
        "rfc_row": hp.RFC_ROW,
        "environment": {**STEP_TOOL._environment(), "world_size": world},
        "grid": {"tp": args.tp, "cp": args.cp, "sp": bare.sp, "cp_mode": args.cp_mode},
        "grid_refused": True,
        "fixtures": {},
    }
    ok = True
    for name, (length, (meta, steps)) in loaded.items():
        plan = geo.plan(steps[0].layout, bare)
        per_rank = _gather_flags(
            {
                "refused_before_collective": raised and not plan.accepted,
                "same_plan_on_every_rank": _same_on_every_rank(plan.artifact()["sha256"], world),
            },
            world,
        )
        row = {
            "sequence_length": length,
            "layout_sha256": meta["layout_sha256"],
            "geometry": plan.artifact(),
            "accepted": plan.accepted,
            "refused": plan.codes,
            "per_rank": per_rank,
            "ok": all(all(f.values()) for f in per_rank),
        }
        ok &= row["ok"]
        summary["fixtures"][name] = row
        if rank == 0:
            print(name, json.dumps({"refused": plan.codes, "ok": row["ok"]}), flush=True)
    summary["ok"] = ok
    if rank == 0:
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print("ok", ok, flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--fixtures", default=DEFAULT_FIXTURES)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--sp", action="store_true")
    parser.add_argument("--cp-mode", choices=("ulysses", "ring"), default="ring")
    parser.add_argument("--local-size", type=int, default=8, help="GPUs per node")
    parser.add_argument("--ws1", action="store_true", help="also run the WS1 strict loop")
    parser.add_argument(
        "--block-tensors",
        action="store_true",
        help="keep step-0 block outputs on the host, so a drift names its row and owner ranks",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rank, world, _ = _init()
    if world != args.tp * args.cp:
        raise SystemExit(f"world {world} != tp {args.tp} x cp {args.cp}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    names = [n for n in args.fixtures.split(",") if n]
    loaded = {}
    for name in names:
        meta, steps = STEP_TOOL.load_inputs(args.inputs, name)
        loaded[name] = (steps[0].layout.sequence_length, (meta, steps))
    bare = geo.Topology(args.tp, args.cp, args.cp_mode, args.sp and args.tp > 1)
    if world > 1 and any(
        set(geo.plan(steps[0].layout, bare).codes) & GRID_CODES for _, (_, steps) in loaded.values()
    ):
        return _grid_refused(args, bare, loaded, rank, world)

    device = torch.device("cuda")
    began = time.perf_counter()
    model = STEP_TOOL._transformer(args.root, device)
    heads = ph.from_diffusers(model)
    strict = hs.StrictImageTransformer(
        dict(model.named_parameters()), heads, require_attention_row=True
    )
    load_seconds = time.perf_counter() - began
    grid = (
        h3_tp.make_grid(
            args.tp,
            args.cp,
            local_size=args.local_size if args.tp > args.local_size else None,
            attention="h3_full",
            cp_mode=args.cp_mode,
            max_size_bytes=hp.collective_bytes(args.cp, [n for n, _ in loaded.values()]),
        )
        if world > 1
        else hp.canonical_grid()
    )
    canonical = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    observed = hp.ParallelImageTransformer(strict, grid, sp=args.sp)

    summary: dict[str, Any] = {
        "schema": "rlkernel.h3_image.pdd_cp_evidence.v1",
        "contract": hp.CONTRACT,
        "rfc_row": hp.RFC_ROW,
        "environment": {**STEP_TOOL._environment(), "world_size": world},
        "grid": {
            "tp": args.tp,
            "cp": args.cp,
            "sp": observed.sp,
            "cp_mode": args.cp_mode,
            "collective_bytes": getattr(grid.tp_collective, "max_size_bytes", None),
        },
        "readback": observed.readback() if rank == 0 else None,
        "bindings": observed.bindings,
        "load_seconds": round(load_seconds, 1),
        "fixtures": {},
    }
    ok = True
    for name in names:
        meta, steps = loaded[name][1]
        first = steps[0]
        start = ht.TrajectoryStart(first.image_rows, first.prompt_embeds, first.layout)
        layout, length = first.layout, first.layout.sequence_length
        r = layout.num_reference_rows
        row: dict[str, Any] = {
            "sequence_length": length,
            "num_reference_rows": r,
            "layout_sha256": meta["layout_sha256"],
        }
        # ws2_image_arbitrary_geometry: accepted with every rank's rows, or refused on every rank
        plan = geo.plan(layout, geo.Topology.of(grid, sp=observed.sp))
        row["geometry"] = plan.artifact()
        row["accepted"] = plan.accepted
        if not plan.accepted:
            try:
                observed(first)
                raised = False
            except hp.TopologyError as exc:
                raised = all(code in str(exc) for code in plan.codes)
            per_rank = _gather_flags(
                {
                    "refused_before_collective": raised,
                    "same_plan_on_every_rank": _same_on_every_rank(
                        plan.artifact()["sha256"], world
                    ),
                },
                world,
            )
            row.update(
                refused=plan.codes,
                per_rank=per_rank,
                ok=all(all(f.values()) for f in per_rank),
            )
            ok &= row["ok"]
            summary["fixtures"][name] = row
            if rank == 0:
                print(name, json.dumps({"refused": plan.codes, "ok": row["ok"]}), flush=True)
            continue
        row["rank_spans"] = plan.spans()

        ref_trace = hs.StepTrace(keep_tensors=args.block_tensors)
        with torch.no_grad():
            want = canonical(first, trace=ref_trace)
        reference, ref_seconds = _timed_loop(canonical, start)
        if args.ws1:
            ws1, ws1_seconds = _timed_loop(strict, start)
            row["ws1_vs_canonical"] = {
                "records_equal": ht.first_record_drift(ws1.records[0], reference.records[0])
                is None,
                "first_record_drift": ht.first_record_drift(ws1.records[0], reference.records[0]),
                "per_step": _ws1_distance(ws1, reference, r),
                "ws1_seconds": round(ws1_seconds, 1),
            }
            del ws1

        torch.cuda.reset_peak_memory_stats()
        obs_trace = hs.StepTrace(keep_tensors=args.block_tensors)
        with torch.no_grad():
            got = observed(first, trace=obs_trace)
        drift = hp.block_first_drift(ref_trace, obs_trace, grid, length, observed.sp)
        step0_velocity_equal = bool(torch.equal(want, got))
        del want, got
        if drift is not None and "first_row" in drift:
            drift["row_kind"] = hs.row_group(layout, drift["node"], drift["first_row"])
        run, grid_seconds = _timed_loop(observed, start)
        record_drift = ht.first_record_drift(reference.records[0], run.records[0])
        flags = {
            "step0_velocity_equal": step0_velocity_equal,
            "step0_no_block_drift": drift is None,
            "records_equal": record_drift is None,
            "final_rows_equal": bool(torch.equal(reference.final_rows, run.final_rows)),
            "six_calls": run.calls == list(range(ph.NUM_HEADS)),
            **{f"metadata_{k}": v for k, v in _metadata_check(observed, first).items()},
        }
        per_rank = _gather_flags(flags, world)
        fixture_ok = all(all(f.values()) for f in per_rank)
        ok &= fixture_ok
        row.update(
            {
                "ok": fixture_ok,
                "per_rank": per_rank,
                "step0_first_drift": drift,
                "first_record_drift": record_drift,
                "canonical_seconds": round(ref_seconds, 1),
                "grid_seconds": round(grid_seconds, 1),
                "grid_peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                "head": obs_trace.head,
            }
        )
        summary["fixtures"][name] = row
        if rank == 0:
            (args.out / f"{name}.records.json").write_text(
                json.dumps(run.records[0], indent=1) + "\n"
            )
            print(name, json.dumps({k: row[k] for k in ("ok", "grid_seconds")}), flush=True)
        del ref_trace, obs_trace, reference, run
        torch.cuda.empty_cache()

    summary["ok"] = ok
    if rank == 0:
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print("ok", ok, flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
