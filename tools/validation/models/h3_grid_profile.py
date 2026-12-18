# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Where the H3 grid spends its GPU time (RFC #420 ``cuda_perf_closeout``, step 0).

Runs the grid actor of ``final_distributed_h3_run`` on this rank's TP x CP grid, as G6 runs it
(weight-sharded model, LoRA on the six targets and the refiner, gradient checkpointing, provider
boundaries by default) and profiles two phases with ``torch.profiler``:

* ``train``: one forward + backward pass (what ``update_actor`` runs per micro-batch);
* ``forward``: one forward-only pass (``old_log_prob``; with ``--cp 1`` also the shape of one
  rollout DiT call on a TP-only grid).

Each phase runs once unprofiled (warm-up: Triton compiles, allocator) and then ``--repeats`` times
synchronized for the wall time, the last of them under the profiler. No model code changes: the
tool wraps the grid block's operators in ``record_function`` ranges (``rlk:<name>``), and every CUDA
kernel is attributed to its innermost range, to the autograd backward function that launched it,
and to forward / recompute (checkpointing) / backward. NCCL kernels are counted as communication
wherever they run. The raw attribution is written with the report, so categories can be redone
offline.

    srun --ntasks 8 python tools/validation/models/h3_grid_profile.py \\
        --checkpoint <dir with transformer/> --tp 4 --cp 2 --cp-mode ring --size recipe \\
        --refiner-lora --out <dir>
"""

from __future__ import annotations

import argparse
import functools
import gzip
import json
import os
import re
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.autograd.profiler import record_function

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.backends.cuda.model_specific.minimax_h3 import ring_attention as ring
from rl_engine.integrations.engines.train import h3_grid_actor as ga
from rl_engine.validation.models import h3_block as hb
from rl_engine.validation.models import h3_lora
from rl_engine.validation.models import h3_sharded_load as sl
from rl_engine.validation.models import h3_tp
from tools.validation.models.h3_grid_train_step import SIZES, _inputs, _loss_fn, _prepare

PREFIX = "rlk:"
BACKWARD = "autograd::engine::evaluate_function: "
CHECKPOINT = ("CheckpointFunctionBackward", "torch::autograd::CppNode<CheckpointFunction")

# innermost range -> category; ranges not listed are their own category
CATEGORIES = {
    "ring_attention": "attention",
    "local_attention": "attention",
    "ulysses_attention": "attention",
    "column_parallel_linear": "gemm (base)",
    "row_parallel_linear": "gemm (base)",
    "column_parallel_lora_linear": "gemm + lora",
    "row_parallel_lora_linear": "gemm + lora",
    "adaln_projection": "adaln projection",
    "norm": "norm + modulation",
    "qk_norm": "qk norm",
    "rope": "rope",
    "gate": "gate residual",
    "swiglu": "swiglu",
    "block": "block (other)",
}
# autograd function names (backward outside any range) -> category, first match, case-insensitive
BACKWARD_CATEGORIES = (
    (r"attention|ring", "attention"),
    (r"lora", "gemm + lora"),
    (r"addmm|^mm|bmm|linear|gemm|projection", "gemm (base)"),
    (r"swiglu", "swiglu"),
    (r"rope|rotary", "rope"),
    (r"qk.?norm", "qk norm"),
    (r"rmsnorm|norm", "norm + modulation"),
    (r"gate|residual", "gate residual"),
)


def _label(name: str, fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with record_function(PREFIX + name):
            return fn(*args, **kwargs)

    return wrapped


def _instrument(ops: hb.CandidateOps) -> None:
    """Wrap the grid block's operators (module attributes the block looks up per call)."""

    for module, names in (
        (par, ("column_parallel_linear", "row_parallel_linear", "ulysses_attention")),
        (pl, ("column_parallel_lora_linear", "row_parallel_lora_linear")),
        (ring, ("ring_attention", "local_attention")),
        (h3_tp, ("run_tp_block_rows",)),
    ):
        for name in names:
            label = "block" if name == "run_tp_block_rows" else name
            setattr(module, name, _label(label, getattr(module, name)))
    ops.norm.forward_modulated = _label("norm", ops.norm.forward_modulated)
    for attr, label in (
        ("projection", "adaln_projection"),
        ("qk_norm", "qk_norm"),
        ("rope", "rope"),
        ("gate", "gate"),
        ("swiglu", "swiglu"),
    ):
        op = getattr(ops, attr, None)  # the H3-Image bundle has no qk_norm or rope operator
        if op is not None:
            _label_calls(op, label)


def _label_calls(op, label: str) -> None:
    """Range every call of the operator object ``op``, keeping its type's name and module (the
    binding checks read them): its class becomes a subclass whose ``__call__`` opens the range."""

    cls = type(op)
    call = cls.__call__

    def __call__(self, *args, **kwargs):
        with record_function(PREFIX + label):
            return call(self, *args, **kwargs)

    op.__class__ = type(cls.__name__, (cls,), {"__module__": cls.__module__, "__call__": __call__})


def _attribute(prof) -> list[dict]:
    """Every CUDA kernel's time, keyed by (innermost range, backward function, part, kernel).

    Walking up from the op that launched a kernel: a ``rlk:`` range met before any autograd
    backward function is forward code, or recompute (checkpointing) when a backward function
    encloses it; a backward function met first means the kernel is that function's backward.
    """

    rows: dict[tuple, float] = defaultdict(float)
    counts: dict[tuple, int] = defaultdict(int)
    for evt in prof.events():
        kernels = getattr(evt, "kernels", None)
        if not kernels:
            continue
        label = backward = None
        inside_backward = False
        node = evt
        while node is not None:
            name = node.name
            if name.startswith(BACKWARD):
                inside_backward = True
                fn = name[len(BACKWARD) :]
                if label is None and backward is None and not any(c in fn for c in CHECKPOINT):
                    backward = fn
            elif name.startswith(PREFIX) and label is None and backward is None:
                label = name[len(PREFIX) :]
            node = node.cpu_parent
        if backward is not None:
            part = "backward"
        elif inside_backward:
            part = "recompute"
        else:
            part = "forward"
        for k in kernels:
            key = (label, backward, part, k.name)
            rows[key] += k.duration / 1e3  # us -> ms
            counts[key] += 1
    return [
        dict(label=k[0], backward=k[1], part=k[2], kernel=k[3], ms=v, calls=counts[k])
        for k, v in sorted(rows.items(), key=lambda kv: -kv[1])
    ]


def _category(row: dict) -> str:
    if re.search(r"nccl", row["kernel"], re.I):
        return "communication (NCCL)"
    if row["label"] and row["label"] != "block":
        return CATEGORIES.get(row["label"], row["label"])
    if row["backward"]:
        for pattern, cat in BACKWARD_CATEGORIES:
            if re.search(pattern, row["backward"], re.I):
                return cat
        return "backward (other autograd)"
    if row["label"] == "block":
        return CATEGORIES["block"]
    return "outside blocks"


def summarize(rows: list[dict]) -> dict:
    by_cat: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        by_cat[_category(r)][r["part"]] += r["ms"]
    total = sum(sum(p.values()) for p in by_cat.values())
    out = {
        cat: {**{k: round(v, 3) for k, v in parts.items()}, "total": round(sum(parts.values()), 3)}
        for cat, parts in sorted(by_cat.items(), key=lambda kv: -sum(kv[1].values()))
    }
    return {
        "kernel_ms_total": round(total, 3),
        # how launch-bound the pass is: kernel launches, and the copies to the host among them
        # (each one a point where the host waits for the GPU)
        "launches": sum(r["calls"] for r in rows),
        "host_copies": sum(r["calls"] for r in rows if "Memcpy DtoH" in r["kernel"]),
        "categories": out,
    }


def _phase(name, fn, repeats, out_dir, rank, trace):
    fn()  # warm-up
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    walls = []
    for i in range(repeats):
        last = i == repeats - 1
        if last:
            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            prof.__enter__()
        dist.barrier()
        torch.cuda.synchronize()
        began = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - began)
        if last:
            prof.__exit__(None, None, None)
    rows = _attribute(prof)
    if trace and rank == 0:
        path = out_dir / f"trace-{name}-rank0.json"
        prof.export_chrome_trace(str(path))
        with open(path, "rb") as src, gzip.open(str(path) + ".gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        path.unlink()
    summary = summarize(rows)
    return {
        "wall_s": walls,
        "wall_s_median": statistics.median(walls),
        "profiled_wall_s": walls[-1],
        # wall time of the unprofiled repeats that no kernel accounts for (host work and waiting)
        "host_ms": round(
            1e3 * statistics.median(walls[:-1] or walls) - summary["kernel_ms_total"], 3
        ),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        **summary,
        "rows": rows,
    }


def _setup_times(actor, repeats: int) -> dict:
    """Host time of what a pass sets up before its first kernel: building the operator set (the
    rollout's per-call ``CandidateOps()``) and entering and leaving the execution context."""

    def timed(fn):
        walls = []
        for _ in range(max(repeats, 3)):
            torch.cuda.synchronize()
            began = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            walls.append(time.perf_counter() - began)
        return round(1e3 * statistics.median(walls), 3)

    def context():
        with actor._execution():
            pass

    return {"candidate_ops_ms": timed(hb.CandidateOps), "execution_context_ms": timed(context)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--cp", type=int, default=1)
    ap.add_argument("--sp", action="store_true")
    ap.add_argument("--cp-mode", choices=("ulysses", "ring"), default="ring")
    ap.add_argument("--attention", choices=("h3_full", "fa4"), default="h3_full")
    ap.add_argument("--lora-gemm", choices=("ieee", "fast"), default="ieee")
    ap.add_argument("--size", choices=tuple(SIZES), default="recipe")
    ap.add_argument("--strict-boundaries", action="store_true")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--refiner-lora", action="store_true")
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--phases", default="train,forward")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--trace", action="store_true", help="rank 0's chrome traces, gzipped")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    phases = args.phases.split(",")
    if not set(phases) <= {"train", "forward"}:
        ap.error("--phases takes train and/or forward")

    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    local = int(os.environ["SLURM_LOCALID"])
    torch.cuda.set_device(local)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ.get('MASTER_PORT', '29521')}",
        rank=rank,
        world_size=world,
        device_id=torch.device("cuda", local),
    )
    if world != args.tp * args.cp:
        raise SystemExit(f"world {world} != tp {args.tp} x cp {args.cp}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)

    grid = h3_tp.make_grid(
        args.tp, args.cp, attention=args.attention, cp_mode=args.cp_mode, lora_gemm=args.lora_gemm
    )
    model = sl.load_sharded_model(
        args.checkpoint / "transformer", grid.tp, grid.tp_rank, "cuda"
    ).eval()
    _prepare(model)
    if args.no_checkpointing:
        model.disable_gradient_checkpointing()
    h3_lora.attach_lora(
        model,
        grid.tp,
        grid.tp_rank,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        seed=7,
        b_zero=False,
        refiner=args.refiner_lora,
    )
    ops = hb.CandidateOps()
    kernels = ops.backends()  # before the wrappers replace the operator objects
    _instrument(ops)
    actor = ga.H3GridActor(
        model, grid, sp=args.sp, strict_boundaries=args.strict_boundaries, ops=ops
    )
    inputs = _inputs(args.size, 0, 0)
    rows = int(inputs["token_tags"].numel())
    loss = _loss_fn(0, 0, 1)

    def train():
        actor.forward_backward(inputs, loss)
        actor.zero_grad()

    def forward():
        actor.forward(inputs)

    torch.cuda.reset_peak_memory_stats()
    report = {
        "tool": "h3_grid_profile",
        "rank": rank,
        "tp": args.tp,
        "cp": args.cp,
        "sp": args.sp,
        "cp_mode": args.cp_mode,
        "attention": args.attention,
        "lora_gemm": args.lora_gemm,
        "size": args.size,
        "rows": rows,
        "strict_boundaries": args.strict_boundaries,
        "gradient_checkpointing": not args.no_checkpointing,
        "repeats": args.repeats,
        "phases": {},
    }
    fns = {"train": train, "forward": forward}
    report["setup"] = _setup_times(actor, args.repeats)
    peak = torch.cuda.max_memory_allocated()  # each phase resets the counter for its own peak
    for name in phases:
        report["phases"][name] = _phase(name, fns[name], args.repeats, args.out, rank, args.trace)
    report["peak_bytes"] = max([peak] + [p["peak_bytes"] for p in report["phases"].values()])
    report["kernels"] = kernels
    everyone = [None] * world
    dist.all_gather_object(everyone, report)
    if rank == 0:
        (args.out / "report.json").write_text(json.dumps({"ranks": everyone}, indent=1))
        brief = {
            name: {
                "wall_s_median": [round(r["phases"][name]["wall_s_median"], 3) for r in everyone],
                "host_ms": everyone[0]["phases"][name]["host_ms"],
                "launches": everyone[0]["phases"][name]["launches"],
                "host_copies": everyone[0]["phases"][name]["host_copies"],
                "peak_gib": [round(r["phases"][name]["peak_bytes"] / 2**30, 1) for r in everyone],
                "rank0": {
                    c: v["total"] for c, v in everyone[0]["phases"][name]["categories"].items()
                },
            }
            for name in phases
        }
        print(json.dumps(brief))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
