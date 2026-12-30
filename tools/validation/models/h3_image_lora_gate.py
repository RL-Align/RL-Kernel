# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #738 ``h3_image_lora_gradient_gate`` on the released MiniMax-H3-Image weights.

One training step per (fixture, denoising step) with PDD head ``k`` (``h3-image-grad-v1``,
``rl_engine/validation/models/h3_image_lora_gate.py``): the recipe LoRA (r 64, alpha 128, B
normal) on all 50 blocks, the projection shards of the first and last block, the step's head,
``proj_in``, the text projection and both inputs. The loss is ``<velocity, upstream>`` with a
seeded cotangent on the generated rows.

**Canonical** (one process, ``--tp 1 --cp 1``, no ``--canonical``): runs every step on
``Grid(1, 1)`` and writes ``canonical.json`` with the digest of every gradient cut for TP 1 / 2 /
4 / 8, the gradient norms, the finite / nonzero checks, ``base_frozen`` and the train / rollout
checks (the training velocity equals the rollout of the same LoRA under ``no_grad``; head,
timesteps and layout shared). Controls on the first fixture's first step: a repeat (bitwise),
the same parameters without the LoRA against the plain rollout forward, and the recipe init
(``B = 0``: dA exactly zero, dB nonzero, velocity the rollout's).

**Grid** (``--canonical canonical.json``, one process per GPU via ``srun`` / ``torchrun``): runs
the same steps on the grid; every rank's gradients must have the digests of their cut of the
single-GPU gradients, the velocity the canonical one, and the rollout of the LoRA on the grid the
training velocity. Rank 0 writes ``summary.json`` (no paths). Exit 1 if a check fails anywhere.

``--lora-gemm fast`` runs the LoRA products of BF16 operands on the base GEMM program
(``h3-parallel-lora-fast-v1``). Its bytes differ from ``ieee``, so the canonical run and every
grid run of one comparison take the same value: ``canonical.json`` records it and a grid run
with another value is refused.

    torchrun --nproc_per_node 1 tools/validation/models/h3_image_lora_gate.py --root <H3-Image> \\
        --inputs <capture dir> --tp 1 --cp 1 --out evidence/canonical
    torchrun --nproc_per_node 4 tools/validation/models/h3_image_lora_gate.py --root <H3-Image> \\
        --inputs <capture dir> --tp 2 --cp 2 --cp-mode ring \\
        --canonical evidence/canonical/canonical.json --out evidence/tp2-cp2-ring
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.validation.models import h3_image_lora_gate as gate
from rl_engine.validation.models import h3_image_parallel as hp
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_tp

DEFAULT_STEPS = "t2i_upscaled:0,1,2,3,4,5;edit_two_refs:0,5"
TRAINABLE = (
    "image_rows",
    "prompt_embeds",
    "proj_in.weight",
    "proj_in.bias",
    "context_embedder.weight",
    *(f"pdd_proj_out.{i}.{p}" for i in range(ph.NUM_HEADS) for p in ("weight", "bias")),
)


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PDD = _tool("h3_image_pdd_cp")  # _init, _gather_flags, _same_on_every_rank, STEP_TOOL
STEP_TOOL = PDD.STEP_TOOL


def _spec(num_layers: int, **lora: Any) -> gate.TrainSpec:
    return gate.TrainSpec(trainable=TRAINABLE, train_blocks=frozenset({0, num_layers - 1}), **lora)


def _group(name: str) -> str:
    """The family a gradient belongs to, for the norms table."""

    if name.startswith("block."):
        leaf = name.split(".", 2)[2]
        if leaf.startswith("lora."):
            return "lora_A" if leaf.endswith(".A") else "lora_B"
        return "block_shards"
    if name.startswith("pdd_proj_out."):
        return "pdd_head"
    if name in gate.INPUTS:
        return name
    return "boundary"


def _norms(grads: dict[str, torch.Tensor]) -> dict[str, float]:
    sums: dict[str, float] = {}
    for name, g in grads.items():
        key = _group(name)
        sums[key] = sums.get(key, 0.0) + float(g.double().pow(2).sum())
    return {k: v**0.5 for k, v in sorted(sums.items())}


def _timed(fn: Any) -> tuple[Any, float]:
    torch.cuda.synchronize()
    began = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - began


def _served(strict, grid, sp, inputs, lora, spec) -> torch.Tensor:
    """The rollout of the same LoRA on ``grid`` (``no_grad``)."""

    training = hp.GridTraining(lora=gate.shard_lora(lora, spec, grid.tp, grid.tp_rank))
    with torch.no_grad():
        return hp.ParallelImageTransformer(strict, grid, sp=sp)(inputs, training=training)


def _step_record(run: dict[str, Any], inputs: hs.StepInputs, seconds: float) -> dict[str, Any]:
    checks = gate.finite_and_nonzero(run["grads"])
    return {
        "velocity_sha256": gate.digest(run["velocity"]),
        "gradients": len(run["grads"]),
        "not_finite": sorted(n for n, c in checks.items() if not c["finite"]),
        "zero": sorted(n for n, c in checks.items() if not c["nonzero"]),
        "norms": _norms(run["grads"]),
        "structure": gate.structure(inputs, run["head"]),
        "plan_sha256": run["plan"].artifact()["sha256"],
        "base_frozen": run["base_frozen"],
        "seconds": round(seconds, 1),
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
    }


def _controls(strict, inputs, spec, lora, upstream, first, lora_gemm="ieee") -> dict[str, Any]:
    """Repeat, no-LoRA training vs the plain rollout, and the recipe init (one GPU)."""

    canonical = hp.canonical_grid(lora_gemm=lora_gemm)
    again = gate.train_step(strict, canonical, inputs, spec, upstream, lora=lora)
    repeat = torch.equal(again["velocity"], first["velocity"]) and all(
        torch.equal(again["grads"][n], g) for n, g in first["grads"].items()
    )
    del again
    plain = gate.TrainSpec(trainable=spec.trainable, train_blocks=spec.train_blocks, lora=False)
    no_lora = gate.train_step(strict, canonical, inputs, plain, upstream)
    with torch.no_grad():
        rollout = hp.ParallelImageTransformer(strict, canonical)(inputs)
    plain_equal = torch.equal(no_lora["velocity"], rollout)
    del no_lora
    recipe = _spec(strict.num_layers, lora_b_zero=True)
    fresh = gate.train_step(
        strict, canonical, inputs, recipe, upstream, lora=gate.make_lora(recipe, strict.num_layers)
    )
    lora_grads = {n: g for n, g in fresh["grads"].items() if ".lora." in n}
    out = {
        "repeat_bitwise": repeat,
        "no_lora_training_equals_rollout": plain_equal,
        "recipe_init_dA_zero": all(not g.any() for n, g in lora_grads.items() if n.endswith(".A")),
        "recipe_init_dB_nonzero": all(
            bool(g.any()) for n, g in lora_grads.items() if not n.endswith(".A")
        ),
        "recipe_init_velocity_equals_rollout": torch.equal(fresh["velocity"], rollout),
    }
    out["ok"] = all(out.values())
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--steps", default=DEFAULT_STEPS, help="fixture:k,k;fixture:k")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--sp", action="store_true")
    parser.add_argument("--cp-mode", choices=("ulysses", "ring"), default="ring")
    parser.add_argument("--local-size", type=int, default=8, help="GPUs per node")
    parser.add_argument(
        "--lora-gemm",
        choices=("ieee", "fast"),
        default="ieee",
        help="LoRA products of BF16 operands (parallel_lora.GEMMS); the canonical run's value",
    )
    parser.add_argument("--canonical", type=Path, help="canonical.json of the single-GPU run")
    parser.add_argument("--no-controls", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rank, world, _ = PDD._init()
    if world != args.tp * args.cp:
        raise SystemExit(f"world {world} != tp {args.tp} x cp {args.cp}")
    canonical_mode = args.canonical is None
    if canonical_mode and world != 1:
        raise SystemExit("the canonical run is one process; grid runs take --canonical")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {
        name: [int(k) for k in ks.split(",")]
        for name, ks in (item.split(":") for item in args.steps.split(";") if item)
    }
    reference = None if canonical_mode else json.loads(args.canonical.read_text())
    if reference is not None and reference.get("lora_gemm", "ieee") != args.lora_gemm:
        raise SystemExit(
            f"--lora-gemm {args.lora_gemm} but the canonical run used "
            f"{reference.get('lora_gemm', 'ieee')}: the two give different bytes"
        )

    began = time.perf_counter()
    model = STEP_TOOL._transformer(args.root, torch.device("cuda"))
    heads = ph.from_diffusers(model)
    strict = hs.StrictImageTransformer(
        dict(model.named_parameters()), heads, require_attention_row=True
    )
    load_seconds = time.perf_counter() - began
    loaded = {name: STEP_TOOL.load_inputs(args.inputs, name) for name in plan}
    lengths = [steps[0].layout.sequence_length for _, steps in loaded.values()]
    grid = (
        h3_tp.make_grid(
            args.tp,
            args.cp,
            local_size=args.local_size if args.tp > args.local_size else None,
            attention="h3_full",
            cp_mode=args.cp_mode,
            max_size_bytes=hp.collective_bytes(args.cp, lengths),
            lora_gemm=args.lora_gemm,
        )
        if world > 1
        else hp.canonical_grid(lora_gemm=args.lora_gemm)
    )
    spec = _spec(strict.num_layers)
    lora = gate.make_lora(spec, strict.num_layers)
    summary: dict[str, Any] = {
        "schema": "rlkernel.h3_image.lora_gate_evidence.v1",
        "contract": gate.CONTRACT,
        "rfc_row": gate.RFC_ROW,
        "environment": {**STEP_TOOL._environment(), "world_size": world},
        "grid": {
            "tp": args.tp,
            "cp": args.cp,
            "sp": args.sp,
            "cp_mode": args.cp_mode,
            "lora_gemm": args.lora_gemm,
        },
        "spec": spec.artifact(),
        "load_seconds": round(load_seconds, 1),
        "readback": (
            hp.ParallelImageTransformer(strict, grid, sp=args.sp).readback() if rank == 0 else None
        ),
        "fixtures": {},
    }
    digests: dict[str, dict[str, str]] = {}
    ok = True
    for fixture, steps in plan.items():
        meta, inputs_by_step = loaded[fixture]
        rows: dict[str, Any] = {}
        for k in steps:
            inputs = inputs_by_step[k]
            upstream = gate.generated_upstream(inputs, 1000 * k + 17)
            torch.cuda.reset_peak_memory_stats()
            run, seconds = _timed(
                lambda: gate.train_step(strict, grid, inputs, spec, upstream, sp=args.sp, lora=lora)
            )
            record = _step_record(run, inputs, seconds)
            key = f"{fixture}.{k}"
            served = _served(strict, grid, args.sp, inputs, lora, spec)
            flags = {
                "finite": not record["not_finite"],
                "nonzero": not record["zero"],
                "base_frozen": record["base_frozen"],
                "head_is_step": run["head"]["head"] == k,
                "train_equals_rollout": bool(torch.equal(served, run["velocity"])),
                "same_plan_on_every_rank": PDD._same_on_every_rank(record["plan_sha256"], world),
            }
            del served
            if canonical_mode:
                digests[key] = gate.cut_digests(run["grads"])
                digests[key]["velocity"] = record["velocity_sha256"]
                if not args.no_controls and not summary.get("controls"):
                    summary["controls"] = _controls(
                        strict, inputs, spec, lora, upstream, run, args.lora_gemm
                    )
                    ok &= summary["controls"]["ok"]
            else:
                assert reference is not None
                want = reference["digests"][key]
                mine = gate.rank_digests(run["grads"], args.tp, grid.tp_rank)
                differ = sorted(n for n, d in mine.items() if want.get(n) != d)
                expected = {
                    n
                    for n in want
                    if n != "velocity"
                    and n.startswith(f"tp{args.tp}.")
                    and (
                        n.split(".", 2)[1] == str(grid.tp_rank)
                        if n.split(".", 2)[2].startswith("block.")
                        else n.split(".", 2)[1] == "0"
                    )
                }
                flags["gradients_equal_canonical"] = not differ and set(mine) == expected
                flags["velocity_equals_canonical"] = record["velocity_sha256"] == want["velocity"]
                record["first_differing"] = differ[:5]
            per_rank = PDD._gather_flags(flags, world)
            record["per_rank"] = per_rank
            record["ok"] = all(all(f.values()) for f in per_rank)
            ok &= record["ok"]
            if not canonical_mode:
                record.pop("norms")  # the canonical run reports them
            rows[str(k)] = record
            if rank == 0:
                print(
                    fixture, k, json.dumps({"ok": record["ok"], "s": record["seconds"]}), flush=True
                )
            del run
            torch.cuda.empty_cache()
        summary["fixtures"][fixture] = {"layout_sha256": meta["layout_sha256"], "steps": rows}
    summary["ok"] = ok
    if rank == 0:
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        if canonical_mode:
            (args.out / "canonical.json").write_text(
                json.dumps(
                    {"contract": gate.CONTRACT, "lora_gemm": args.lora_gemm, "digests": digests},
                    indent=0,
                )
                + "\n"
            )
        print("ok", ok, flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
