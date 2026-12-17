# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Prior art for RFC #738 ``ws2_image_pdd_cp``: the pinned Diffusers transformer under its own
parallelism, against itself on one GPU.

Diffusers ``MiniMaxH3ImageTransformer2DModel`` ships a context-parallel plan (``_cp_plan``: the
packed rows split at block 0 with their rotary, AdaLN and timestep indices, ``pdd_proj_out.*``
gathered on the sequence) and a tensor-parallel plan (``_tp_plan``), enabled with
``enable_parallelism``. This probe asks whether that path is bitwise: launch one process per GPU
(``torchrun --nproc_per_node=N``)::

    torchrun --standalone --nproc_per_node=2 \\
        tools/validation/models/h3_image_diffusers_parallel_probe.py \\
        --root <H3-Image> --inputs <capture dir> --mode ulysses --out evidence/diffusers_ulysses2

Every rank loads the released transformer, runs the captured step inputs of each fixture on its
own GPU twice (the single-GPU reference and its repeat), then enables ``--mode`` over all ranks
(``ulysses`` / ``ring``: ``ContextParallelConfig`` of degree N, with ``*_anything`` because the
released lengths are odd; ``tp``: ``TensorParallelConfig``) and runs the same steps twice. Every run
uses ``--attention-backend`` (default ``_native_cudnn``, the default run's kernel on B200; ring
needs a backend that returns the LSE). Rank 0
writes ``summary.json``: per fixture and step, whether the parallel velocity equals the single-GPU
one bit for bit, repeats, agrees across ranks, its relative L2 distance and the seconds. A mode
that Diffusers refuses is reported with its error. Nothing here is a gate.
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

from rl_engine.models.minimax_h3.trajectory import tensor_digest
from rl_engine.validation.models import h3_image_step as hs

SCHEMA = "rlkernel.h3_image.diffusers_parallel_probe.v1"
DEFAULT_FIXTURES = "t2i_upscaled,edit_two_refs"


def _load_step_tool():
    path = Path(__file__).with_name("h3_image_step.py")
    spec = importlib.util.spec_from_file_location("h3_image_step_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP_TOOL = _load_step_tool()


def _init() -> tuple[int, int, int]:
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    return rank, world, local


def _config(mode: str, world: int) -> Any:
    from diffusers.models._modeling_parallel import ContextParallelConfig, TensorParallelConfig

    if mode == "ulysses":
        return ContextParallelConfig(ulysses_degree=world, ulysses_anything=True)
    if mode == "ring":
        return ContextParallelConfig(ring_degree=world, ring_anything=True)
    if mode == "tp":
        return TensorParallelConfig(tp_degree=world)
    raise SystemExit(f"unknown mode {mode!r}")


def _timed(model: Any, inputs: hs.StepInputs) -> tuple[torch.Tensor, float]:
    torch.cuda.synchronize()
    began = time.perf_counter()
    velocity, _ = hs.run_provider(model, inputs)
    torch.cuda.synchronize()
    return velocity.float().cpu(), time.perf_counter() - began


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def _all_equal_across_ranks(digest: str) -> bool:
    gathered: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, digest)
    return len(set(gathered)) == 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--fixtures", default=DEFAULT_FIXTURES)
    parser.add_argument("--steps", default="0,5")
    parser.add_argument("--mode", required=True, choices=["ulysses", "ring", "tp"])
    parser.add_argument(
        "--attention-backend",
        default="_native_cudnn",
        help="Diffusers attention backend for every run (ring needs one that returns the LSE)",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rank, world, _ = _init()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    model = STEP_TOOL._transformer(args.root, device)
    model.set_attention_backend(args.attention_backend)
    steps = [int(s) for s in args.steps.split(",") if s]
    names = [n for n in args.fixtures.split(",") if n]
    loaded = {n: STEP_TOOL.load_inputs(args.inputs, n)[1] for n in names}

    single: dict[tuple[str, int], tuple[torch.Tensor, bool, float]] = {}
    for name in names:
        for step in steps:
            a, seconds = _timed(model, loaded[name][step])
            b, _ = _timed(model, loaded[name][step])
            single[(name, step)] = (a, torch.equal(a, b), seconds)

    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": args.mode,
        "world_size": world,
        "environment": {**STEP_TOOL._environment(), "world_size": world},
        "attention_backend": args.attention_backend,
        "fixtures": {},
    }
    try:
        model.enable_parallelism(config=_config(args.mode, world))
        summary["enabled"] = True
    except (
        Exception
    ) as exc:  # reported, not raised: a refused mode is a finding (no traceback: paths)
        summary["enabled"] = False
        summary["error"] = f"{type(exc).__name__}: {exc}"

    if summary["enabled"]:
        for name in names:
            rows = []
            for step in steps:
                ref, single_repeat, single_seconds = single[(name, step)]
                r = loaded[name][0].layout.num_reference_rows
                row: dict[str, Any] = {
                    "step": step,
                    "single_repeat_equal": single_repeat,
                    "single_seconds": round(single_seconds, 3),
                }
                try:
                    p, seconds = _timed(model, loaded[name][step])
                    q, _ = _timed(model, loaded[name][step])
                    row.update(
                        parallel_equal_single=torch.equal(p, ref),
                        parallel_repeat_equal=torch.equal(p, q),
                        ranks_agree=_all_equal_across_ranks(tensor_digest(p)),
                        rel_l2_to_single=_rel(p, ref),
                        generated_rel_l2_to_single=_rel(p[:, r:], ref[:, r:]),
                        reference_rel_l2_to_single=_rel(p[:, :r], ref[:, :r]) if r else None,
                        max_abs_to_single=float((p - ref).abs().max()),
                        parallel_seconds=round(seconds, 3),
                    )
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
            summary["fixtures"][name] = {
                "sequence_length": loaded[name][0].layout.sequence_length,
                "num_reference_rows": loaded[name][0].layout.num_reference_rows,
                "steps": rows,
            }

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k != "environment"}, indent=1))
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
