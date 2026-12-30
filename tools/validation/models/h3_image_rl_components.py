# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Matched component timing for RFC #738 ``image_perf_closeout``: the strict RL-Kernel pieces of
one MiniMax-H3-Image FlowGRPO step, on the workload of verl-omni's H3-Image LoRA recipe.

The recipe (verl-project/verl-omni#912, examples/flowgrpo_trainer/minimax_h3_image): 4 GPUs,
8 prompts x 4 samples per step at 512 x 512 (no minimum-area upscale), six PDD steps, a CPS SDE
window of 2 steps in [0, 5], LoRA r 64 / alpha 128 on to_q / to_k / to_v / to_out.0 /
ff.net.0.proj / ff.net.2 of every block, gradient checkpointing, micro-batch 1, PPO mini-batch
4 prompts (2 optimizer steps per training step), AdamW lr 1e-4. verl-omni reports per step
``gen``, ``old_log_prob``, ``update_actor`` and ``update_weights``. This tool times the strict
counterpart of each:

``rollout`` (vLLM-Omni venv, one engine per process; the recipe runs 2 engines of TP 2)::

    python tools/validation/models/h3_image_rl_components.py rollout --root <serving view> \\
        --prompts <train.parquet> --first-prompt 0 --num-prompts 4 --tp 2 --text-encoder-tp 2 \\
        --mode strict --rounds 2 --out <DIR>/rollout-strict-a

serves ``num-prompts x n`` requests one after another (the recipe's ``max_num_seqs=1``) for
``--rounds`` rounds, with the DiT bound to the strict transformer (``--mode strict``, #884), the
engine's own DiT under the same timers (``--mode observe``), or no extension (``--bare``). The
server runs with ``min_generation_area`` disabled, as the recipe's rollout adapter does, and with
the text encoder's cuDNN attention off (``text_encoder_cudnn_sdp``): cuDNN picks its attention
plan per process, so with it on the same prompt can encode to different bytes in another job;
every rank's setting is read back into ``rollout.json`` (not with ``--bare``). Per round:
the wall time of all requests, each request and its six DiT calls. ``--mode strict`` also saves
the start rows and text states of every request (``tensors.pt``) for ``train``.

``train`` (RL-Kernel venv, one process per GPU)::

    torchrun --nproc_per_node 4 tools/validation/models/h3_image_rl_components.py train \\
        --root <H3-Image> --captures <DIR>/rollout-strict-a,<DIR>/rollout-strict-b \\
        --steps 3 --out <DIR>/train

splits the captured samples over the ranks (data parallel, one GPU each, ``Grid(1, 1)``),
replays each sample's six strict steps to get the inputs of its two SDE-window steps (not timed),
then per training step times: ``old_log_prob`` (a ``no_grad`` LoRA forward of every window
step), ``update_actor`` (per mini-batch: a checkpointed LoRA forward + backward of every window
step with a seeded cotangent on the generated rows, the gradients summed over ranks in rank
order, the exact global norm clip at 1.0 and AdamW on FP32 masters, BF16 adapters re-cast) and
``lora_export`` (the BF16 adapters copied to pinned host memory, the first half of a weight
sync). It also reports the rollout's LoRA cost per call (``no_grad`` forward with and without the
adapters). ``--lora-gemm fast`` (``train`` and ``consistency``) runs the actor's LoRA products
of BF16 operands on the base GEMM program (``h3-parallel-lora-fast-v1``) instead of ``ieee``;
``old_log_prob`` and the update then both run ``fast``. The FlowGRPO loss is replaced by a fixed
cotangent on the velocity: the cost of a forward + backward does not depend on the cotangent's
values. Nothing here is a gate. No path, host or user name is written to any output.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

SCHEMA = "rlkernel.h3_image.rl_components.v1"
E2E_EXTENSION = "rl_engine.validation.models.h3_image_e2e_vllm.H3ImageE2EOmniWorkerExtension"
NUM_STEPS = 6
LORA_GEMMS = ("ieee", "fast")  # parallel_lora.GEMMS
LORA_GEMM_HELP = "the actor's LoRA products of BF16 operands (rollout calls carry no LoRA)"


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def read_prompts(path: Path) -> list[str]:
    """The user turn of every row of a verl-style prompt parquet."""

    import pandas as pd

    frame = pd.read_parquet(path)
    out = []
    for chat in frame["prompt"]:
        turns = [t for t in list(chat) if t["role"] == "user"]
        out.append(str(turns[-1]["content"]))
    return out


def sample_plan(prompts: list[str], first: int, count: int, n: int, size: int) -> list[dict]:
    """``count`` prompts from ``first``, ``n`` samples each, a distinct seed per sample."""

    plan: list[dict[str, Any]] = []
    for p in range(first, first + count):
        for j in range(n):
            plan.append(
                {
                    "prompt_index": p,
                    "sample": j,
                    "seed": 1000 * p + j,
                    "height": size,
                    "width": size,
                }
            )
    for entry in plan:
        entry["prompt"] = prompts[entry["prompt_index"]]
    return plan


def window_steps(sample_id: int, size: int, lo: int, hi: int, seed: int) -> list[int]:
    """A contiguous SDE window of ``size`` steps inside ``[lo, hi]`` (the recipe's CPS window)."""

    g = torch.Generator().manual_seed(seed * 7919 + sample_id)
    start = int(torch.randint(lo, hi - size + 2, (1,), generator=g))
    return list(range(start, start + size))


def summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "total": round(sum(values), 4),
        "mean": round(sum(values) / len(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


# --- rollout (vLLM-Omni) -------------------------------------------------------------------------

# Off: the encoder's cuDNN attention plan is chosen per process (H100: one tree's text states
# differed across two jobs with it on, matched with it off).
ENGINE_CONFIG = {"min_generation_area": None, "text_encoder_cudnn_sdp": False}


def engine_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return dict(
        model=str(args.root),
        num_gpus=args.tp,
        tensor_parallel_size=args.tp,
        text_encoder_tp_size=args.text_encoder_tp,
        additional_config=dict(ENGINE_CONFIG),
        worker_extension_cls=None if args.bare else E2E_EXTENSION,
        stage_init_timeout=args.init_timeout,
        init_timeout=args.init_timeout,
    )


def text_encoder_cudnn(ranks: list[dict[str, Any]]) -> list[Any]:
    """Every rank's ``text_encoder.cudnn_sdp``; raises unless each is the configured value."""
    values = [(r.get("text_encoder") or {}).get("cudnn_sdp") for r in ranks]
    want = ENGINE_CONFIG["text_encoder_cudnn_sdp"]
    if not values or any(v is not want for v in values):
        raise RuntimeError(f"text encoder cudnn_sdp per rank {values}, configured {want}")
    return values


async def _rollout(args: argparse.Namespace) -> int:
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    vt = _tool("h3_image_omni_rollout")  # the #884 runner: request and RPC helpers
    prompts = read_prompts(args.prompts)
    plan = sample_plan(prompts, args.first_prompt, args.num_prompts, args.n, args.size)
    mode = "bare" if args.bare else args.mode
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "stage": "rollout",
        "mode": mode,
        "topology": {"tensor_parallel": args.tp, "text_encoder_tp": args.text_encoder_tp},
        "size": [args.size, args.size],
        "min_generation_area": None,
        "text_encoder_cudnn_sdp": ENGINE_CONFIG["text_encoder_cudnn_sdp"],
        "requests_per_round": len(plan),
        "plan": [{k: e[k] for k in ("prompt_index", "sample", "seed")} for e in plan],
        "environment": vt._environment(),
        "rounds": [],
    }
    engine = AsyncOmni(**engine_kwargs(args))
    code = 0
    try:
        if not args.bare:
            t0 = time.perf_counter()
            await vt._rpc(
                engine,
                "rlk_h3_image_install",
                kwargs=dict(
                    transformer_dir=str(args.root / "transformer_diffusers"),
                    mode=args.mode,
                    cp=1,
                    release_weights=args.mode == "strict",
                    keep_tensors=args.mode == "strict",
                    keep_steps=args.mode == "strict" and args.keep_steps,
                    attention=args.attention,
                ),
            )
            await vt._rpc(
                engine, "rlk_e2e_install", kwargs={"bundles": None, "profile_comm": False}
            )
            summary["install_seconds"] = round(time.perf_counter() - t0, 1)
        labels: list[str] = []
        for rnd in range(args.rounds):
            entries = []
            t_round = time.perf_counter()
            for i, e in enumerate(plan):
                label = f"r{rnd}:{i}"
                labels.append(label)
                if not args.bare:
                    await vt._rpc(engine, "rlk_e2e_next", args=(f"sample{i}", False, label))
                req = SimpleNamespace(
                    prompt=e["prompt"],
                    references=(),
                    height=e["height"],
                    width=e["width"],
                    seed=e["seed"],
                    generator_device="cpu",
                )
                t0 = time.perf_counter()
                out = await vt._request(engine, f"{label}-{mode}", {"request": req})
                seconds = time.perf_counter() - t0
                image = vt._output_images(out)[0]
                entries.append(
                    {"label": label, "seconds": round(seconds, 4), "image_size": list(image.size)}
                )
            wall = time.perf_counter() - t_round
            summary["rounds"].append(
                {"round": rnd, "wall_seconds": round(wall, 3), "requests": entries}
            )
            print(f"round {rnd}: {len(plan)} requests in {wall:.2f} s", flush=True)
        if not args.bare:
            report = await vt._rpc(engine, "rlk_e2e_report")
            timed = {r["label"]: r["timing"] for r in report[0]["requests"]}
            for rnd in summary["rounds"]:
                calls = []
                for entry in rnd["requests"]:
                    tim = timed.get(entry["label"]) or {}
                    each = tim.get("detail", {}).get("transformer", {}).get("each", [])
                    entry["dit_calls"] = [round(float(c), 5) for c in each]
                    entry["buckets"] = tim.get("buckets")
                    calls.extend(entry["dit_calls"])
                rnd["dit_calls"] = summarize(calls)
            bound = await vt._rpc(engine, "rlk_h3_image_report")
            summary["text_encoder_cudnn_sdp_per_rank"] = text_encoder_cudnn(bound)
            reqs = bound[0]["requests"]
            summary["layouts"] = sorted({json.dumps(r["layout"], sort_keys=True) for r in reqs})
            summary["six_in_order"] = all(bool(r["six_in_order"]) for r in reqs)
            if args.mode == "strict":
                summary["engine_rows_mismatches"] = sum(
                    len(r["engine_rows_mismatches"] or []) for r in reqs
                )
                await vt._rpc(engine, "rlk_h3_image_save", args=(str(args.out / "tensors.pt"),))
                summary["captured_requests"] = len(reqs)
    except Exception as exc:
        traceback.print_exc()
        summary["error"] = f"{type(exc).__name__}: {exc}"
        code = 1
    finally:
        engine.shutdown()
    _write(args.out / "rollout.json", summary)
    return code


def cmd_rollout(args: argparse.Namespace) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    return asyncio.run(_rollout(args))


# --- train (RL-Kernel, data parallel) ------------------------------------------------------------


def _sync() -> None:
    torch.cuda.synchronize()


def _timed_phase(fn: Any, world: int) -> tuple[Any, float]:
    import torch.distributed as dist

    _sync()
    if world > 1:
        dist.barrier()
    t0 = time.perf_counter()
    out = fn()
    _sync()
    if world > 1:
        dist.barrier()
    return out, time.perf_counter() - t0


def _load_samples(captures: list[Path]) -> list[dict[str, Any]]:
    """Every captured request: text tags, target grid, start rows and text states, in order."""

    samples = []
    for directory in captures:
        meta = json.loads((directory / "rollout.json").read_text())
        tensors = torch.load(directory / "tensors.pt", weights_only=False)
        n = meta["requests_per_round"]
        # rounds re-serve the same plan: take the last round's requests
        for blob in tensors[-n:]:
            samples.append(blob)
    return samples


def _scope_head_check_to_grid(rank: int, world: int) -> None:
    """Run ``pdd_head.check_ranks`` over this rank's own grid, not the world.

    Every data-parallel rank here is a one-GPU grid (``canonical_grid``) holding other samples,
    which may be at other window steps. ``h3_image_parallel`` checks the head over the default
    group, which is the grid only when the grid is the whole world; a DP replica's grid is its
    own singleton group.
    """

    import functools

    import torch.distributed as dist

    from rl_engine.models.minimax_h3_image import pdd_head as ph

    groups = [dist.new_group([r]) for r in range(world)]  # every rank creates every group
    ph.check_ranks = functools.partial(ph.check_ranks, group=groups[rank])


def cmd_train(args: argparse.Namespace) -> int:
    import torch.distributed as dist

    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk
    from rl_engine.models.minimax_h3_image import pdd_schedule as ps
    from rl_engine.validation.models import h3_full_model as hfm
    from rl_engine.validation.models import h3_image_lora_gate as gate
    from rl_engine.validation.models import h3_image_parallel as hp
    from rl_engine.validation.models import h3_image_step as hs
    from rl_engine.validation.models import h3_image_trajectory as ht

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
        _scope_head_check_to_grid(rank, world)
    out_dir = args.out
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "stage": "train",
        "world": world,
        "lora": {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "b_std": args.lora_b_std,
            "gemm": args.lora_gemm,
        },
        "optimizer": {"lr": args.lr, "weight_decay": args.weight_decay, "clip": args.clip},
        "window": {"size": args.window, "range": [args.window_lo, args.window_hi]},
        "mini_batches": args.mini_batches,
        "steps": [],
    }

    t0 = time.perf_counter()
    strict, _heads = wk.load_strict(str(args.root / "transformer_diffusers"), device)
    model = hp.ParallelImageTransformer(strict, hp.canonical_grid(args.attention, args.lora_gemm))
    report["load_seconds"] = round(time.perf_counter() - t0, 1)

    samples = _load_samples([Path(c) for c in args.captures.split(",")])
    mine = [i for i in range(len(samples)) if i % world == rank]
    report["samples"] = len(samples)
    report["samples_per_rank"] = len(mine)

    # inputs of each window step: replay the six strict steps from the captured start (not timed)
    t0 = time.perf_counter()
    work: list[tuple[int, int, hs.StepInputs]] = []
    layouts = set()
    for i in mine:
        blob = samples[i]
        layout = io.request_layout(
            blob["text_tags"], [tuple(g) for g in blob["reference_grids"]], *blob["target_grid"]
        )
        layouts.add((int(layout.num_reference_rows), tuple(blob["target_grid"])))
        start = ht.TrajectoryStart(blob["start_rows"][None], blob["prompt_embeds"][None], layout)
        loop = ht.run_loop(strict, start, sampler=wk.triton_sampler, keep_inputs=True)
        plan = ps.row_timestep_plan(layout)
        embeds = blob["prompt_embeds"][None].to(device)
        for k in window_steps(i, args.window, args.window_lo, args.window_hi, args.seed):
            unique, indices = plan[k]
            rows = loop.step_inputs[k].to(device)
            work.append((i, k, hs.StepInputs(rows, embeds, layout, unique, indices, k)))
    report["prepare_seconds"] = round(time.perf_counter() - t0, 1)
    report["target_grids"] = sorted({str(g) for _, g in layouts})
    report["window_calls_per_rank"] = len(work)

    spec = gate.TrainSpec(
        lora=True,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_seed=args.seed,
        lora_b_std=args.lora_b_std,
        checkpoint_blocks=True,
    )
    full = gate.make_lora(spec, strict.num_layers, device=device)
    held = gate.shard_lora(full, spec, 1, 0)  # Grid(1, 1): the whole adapters, BF16
    assert held is not None
    keys: list[tuple[int, str, str]] = []
    for b, block in enumerate(held):
        for target, parts in block["tensors"].items():
            for part in parts:
                keys.append((b, target, part))
    masters = {
        key: held[key[0]]["tensors"][key[1]][key[2]].float().clone().requires_grad_(True)
        for key in keys
    }
    optimizer = torch.optim.AdamW(
        list(masters.values()), lr=args.lr, weight_decay=args.weight_decay, foreach=True
    )
    lora_bytes = sum(t.numel() * 2 for t in masters.values())
    report["lora_tensors"] = len(masters)
    report["lora_bytes"] = lora_bytes

    def refresh() -> None:
        with torch.no_grad():
            for (b, target, part), master in masters.items():
                held[b]["tensors"][target][part].copy_(master.to(torch.bfloat16))

    def forward_no_grad(inputs: hs.StepInputs, with_lora: bool) -> torch.Tensor:
        training = hp.GridTraining(lora=held if with_lora else None)
        with torch.no_grad():
            return model(inputs, training=training)

    def old_log_prob() -> int:
        for _, _, inputs in work:
            forward_no_grad(inputs, True)
        return len(work)

    grads: dict[str, torch.Tensor] = {}

    def sink(block: int, name: str, grad: torch.Tensor) -> None:
        key = f"{block}:{name}"
        if key in grads:
            grads[key] += grad.float()
        else:
            grads[key] = grad.float().clone()

    def expected_name(key: tuple[int, str, str]) -> str:
        return f"{key[0]}:lora.{key[1]}.{key[2]}"

    names = [expected_name(k) for k in keys]
    flat_sizes = [masters[k].numel() for k in keys]

    def update_actor() -> dict[str, Any]:
        per_mb = max(1, len(mine) // args.mini_batches)
        stats: dict[str, Any] = {
            "optimizer_steps": 0,
            "passes": 0,
            "grad_norms": [],
            "reduce_seconds": 0.0,
        }
        for mb in range(args.mini_batches):
            ids = set(mine[mb * per_mb : (mb + 1) * per_mb])
            chunk = [w for w in work if w[0] in ids]
            if not chunk:  # fewer samples on this rank than mini-batches (a smoke run)
                raise RuntimeError(f"mini-batch {mb} is empty: {len(mine)} samples per rank")
            grads.clear()
            for i, k, inputs in chunk:
                training = hp.GridTraining(lora=held, grad_sink=sink, checkpoint_blocks=True)
                upstream = gate.generated_upstream(inputs, args.seed * 131 + i * 7 + k)
                upstream = upstream / max(1, len(chunk))
                with hfm._canonical_session(True):
                    velocity = model(inputs, training=training)
                    velocity.backward(upstream.to(velocity))
                stats["passes"] += 1
            missing = [n for n in names if n not in grads]
            extra = sorted(set(grads) - set(names))
            if missing or extra:
                raise RuntimeError(f"LoRA gradients: missing {missing[:4]}, unexpected {extra[:4]}")
            _sync()
            t_red = time.perf_counter()
            flat = torch.cat([grads[n].reshape(-1) for n in names])
            if world > 1:
                parts = [torch.empty_like(flat) for _ in range(world)]
                dist.all_gather(parts, flat)
                flat = parts[0].clone()
                for p in parts[1:]:  # rank order: the same bytes on every rank
                    flat += p
            _sync()
            stats["reduce_seconds"] += time.perf_counter() - t_red
            norm = float(flat.double().pow(2).sum().sqrt())
            coef = min(1.0, args.clip / (norm + 1e-6))
            for (key, size), g in zip(zip(keys, flat_sizes), torch.split(flat, flat_sizes)):
                masters[key].grad = (g * coef).view_as(masters[key])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            refresh()
            stats["optimizer_steps"] += 1
            stats["grad_norms"].append(round(norm, 6))
        stats["reduce_seconds"] = round(stats["reduce_seconds"], 4)
        return stats

    pinned = [
        torch.empty(held[b]["tensors"][t][p].shape, dtype=torch.bfloat16, pin_memory=True)
        for (b, t, p) in keys
    ]

    def lora_export() -> int:
        for buf, (b, t, p) in zip(pinned, keys):
            buf.copy_(held[b]["tensors"][t][p], non_blocking=True)
        return len(pinned)

    # the rollout's LoRA cost per call: no_grad forward with and without the adapters
    probe = work[0][2]
    for _ in range(2):
        forward_no_grad(probe, True)
        forward_no_grad(probe, False)
    lora_cost: dict[str, list[float]] = {"with_lora": [], "without_lora": []}
    for _ in range(args.probe_calls):
        for name, flag in (("with_lora", True), ("without_lora", False)):
            _sync()
            t0 = time.perf_counter()
            forward_no_grad(probe, flag)
            _sync()
            lora_cost[name].append(time.perf_counter() - t0)
    report["rollout_call_lora_cost"] = {k: summarize(v) for k, v in lora_cost.items()}

    torch.cuda.reset_peak_memory_stats(device)
    code = 0
    try:
        for step in range(args.steps):
            row: dict[str, Any] = {"step": step}
            _, row["old_log_prob"] = _timed_phase(old_log_prob, world)
            stats, row["update_actor"] = _timed_phase(update_actor, world)
            row["update_stats"] = stats
            _, row["lora_export"] = _timed_phase(lora_export, world)
            row["total"] = row["old_log_prob"] + row["update_actor"] + row["lora_export"]
            for key in ("old_log_prob", "update_actor", "lora_export", "total"):
                row[key] = round(row[key], 3)
            report["steps"].append(row)
            if rank == 0:
                print(json.dumps(row), flush=True)
    except Exception as exc:
        traceback.print_exc()
        report["error"] = f"{type(exc).__name__}: {exc}"
        code = 1
    peak = {
        "allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
        "reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 2),
    }
    if world > 1:
        gathered: list[Any] = [None] * world
        dist.all_gather_object(gathered, {"rank": rank, "peak": peak, "code": code})
        report["ranks"] = gathered
        code = max(g["code"] for g in gathered)
    else:
        report["ranks"] = [{"rank": 0, "peak": peak, "code": code}]
    if rank == 0:
        report["environment"] = {
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
        }
        _write(out_dir / "train.json", report)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return code


# --- consistency (RL-Kernel, data parallel): the actor's replay against the strict rollout ------


def compare(actor: torch.Tensor, rollout: torch.Tensor) -> dict[str, Any]:
    """Bit equality of two tensors, and how far apart they are when they are not equal."""

    a = actor.detach().float().cpu().reshape(-1)
    r = rollout.detach().float().cpu().reshape(-1)
    if a.shape != r.shape:
        return {"equal": False, "shape": [list(actor.shape), list(rollout.shape)]}
    equal = actor.dtype == rollout.dtype and bool(
        torch.equal(actor.detach().cpu(), rollout.detach().cpu())
    )
    d = (a - r).double()
    return {
        "equal": equal,
        "differing": int((d != 0).sum()),
        "elements": int(a.numel()),
        "rel_l2": float(d.norm() / r.double().norm().clamp_min(1e-30)),
        "max_abs": float(d.abs().max()) if a.numel() else 0.0,
        "dtypes": [str(actor.dtype), str(rollout.dtype)],
    }


def cmd_consistency(args: argparse.Namespace) -> int:
    """Every strict rollout step replayed through the actor's model, teacher-forced.

    The rollout (``rollout --keep-steps``, vLLM-Omni TP 2 with the strict DiT bound) saved each
    step's input rows, velocity and updated rows. Each rank takes its share of the samples and, for
    each step ``k``, feeds the rollout's own input rows to the actor's model (``Grid(1, 1)``, as
    ``train``) three ways: no LoRA; LoRA with ``B = 0`` (the adapters before the first update) under
    ``no_grad``, as ``old_log_prob``; and the same LoRA through the checkpointed training forward
    and backward, as ``update_actor``. Each velocity is compared with the rollout's, and the
    sampler's update of the old-log-prob velocity with the rollout's updated rows. This is the R/R
    counterpart of comparing verl-omni's rollout and actor velocities on the same inputs.
    """

    import torch.distributed as dist

    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk
    from rl_engine.models.minimax_h3_image import pdd_schedule as ps
    from rl_engine.validation.models import h3_full_model as hfm
    from rl_engine.validation.models import h3_image_lora_gate as gate
    from rl_engine.validation.models import h3_image_parallel as hp
    from rl_engine.validation.models import h3_image_step as hs

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
        _scope_head_check_to_grid(rank, world)

    strict, _heads = wk.load_strict(str(args.root / "transformer_diffusers"), device)
    model = hp.ParallelImageTransformer(strict, hp.canonical_grid(args.attention, args.lora_gemm))
    spec = gate.TrainSpec(
        lora=True,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_seed=args.seed,
        lora_b_zero=True,
        checkpoint_blocks=True,
    )
    held = gate.shard_lora(gate.make_lora(spec, strict.num_layers, device=device), spec, 1, 0)
    samples = _load_samples([Path(c) for c in args.captures.split(",")])
    mine = [i for i in range(len(samples)) if i % world == rank]

    def sink(block: int, name: str, grad: torch.Tensor) -> None:
        del block, name, grad  # the gradients are not compared here

    records: list[dict[str, Any]] = []
    code = 0
    try:
        for i in mine:
            blob = samples[i]
            steps = blob.get("steps") or []
            if len(steps) != NUM_STEPS:
                raise RuntimeError(f"sample {i}: {len(steps)} saved steps; rerun with --keep-steps")
            layout = io.request_layout(
                blob["text_tags"], [tuple(g) for g in blob["reference_grids"]], *blob["target_grid"]
            )
            plan = ps.row_timestep_plan(layout)
            embeds = blob["prompt_embeds"][None].to(device)
            r = layout.num_reference_rows
            sampler = wk.triton_sampler()
            for k in range(NUM_STEPS):
                source = blob["start_rows"] if k == 0 else steps[k - 1]["rows"]
                rows = source[None].to(device).clone()
                unique, indices = plan[k]
                inputs = hs.StepInputs(rows, embeds, layout, unique, indices, k)
                expected = steps[k]["velocity"]
                with torch.no_grad():
                    plain = model(inputs, training=hp.GridTraining(lora=None))
                    old = model(inputs, training=hp.GridTraining(lora=held))
                training = hp.GridTraining(lora=held, grad_sink=sink, checkpoint_blocks=True)
                upstream = gate.generated_upstream(inputs, args.seed * 131 + i * 7 + k)
                with hfm._canonical_session(True):
                    trained = model(inputs, training=training)
                    trained.backward(upstream.to(trained))
                updated = rows.clone()
                sampler.step(k, old[0].detach(), updated[0], r, pdd_head=k)
                records.append(
                    {
                        "sample": i,
                        "step": k,
                        "no_lora": compare(plain[0], expected),
                        "old_log_prob": compare(old[0], expected),
                        "update_actor": compare(trained.detach()[0], expected),
                        "rows_after_update": compare(updated[0], steps[k]["rows"]),
                    }
                )
            if rank == 0:
                print(f"sample {i}: done", flush=True)
    except Exception as exc:
        traceback.print_exc()
        records.append({"error": f"{type(exc).__name__}: {exc}"})
        code = 1
    gathered: list[Any] = [records]
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, records)
    if rank == 0:
        flat = [x for part in gathered for x in part]
        errors = [x["error"] for x in flat if "error" in x]
        flat = [x for x in flat if "error" not in x]
        kinds = ("no_lora", "old_log_prob", "update_actor", "rows_after_update")
        per_step = []
        for k in range(NUM_STEPS):
            at = [x for x in flat if x["step"] == k]
            row: dict[str, Any] = {"step": k, "pairs": len(at)}
            for kind in kinds:
                row[kind] = {
                    "equal": sum(bool(x[kind]["equal"]) for x in at),
                    "max_rel_l2": max((x[kind].get("rel_l2", 0.0) for x in at), default=None),
                }
            per_step.append(row)
        totals = {
            kind: {"equal": sum(bool(x[kind]["equal"]) for x in flat), "pairs": len(flat)}
            for kind in kinds
        }
        report = {
            "schema": SCHEMA,
            "stage": "consistency",
            "world": world,
            "samples": len(samples),
            "lora": {
                "rank": args.lora_rank,
                "alpha": args.lora_alpha,
                "b_zero": True,
                "gemm": args.lora_gemm,
            },
            "rollout_topology": "vLLM-Omni DiT TP 2, strict binding (#884)",
            "actor_topology": "Grid(1, 1), one GPU per rank",
            "attention": args.attention,
            "per_step": per_step,
            "totals": totals,
            "errors": errors,
            "records": flat,
            "environment": {
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(device),
                "capability": list(torch.cuda.get_device_capability(device)),
            },
        }
        _write(args.out / "consistency.json", report)
        print(json.dumps({"totals": totals, "errors": errors}), flush=True)
        code = max(code, 1 if errors else 0)
    if world > 1:
        codes: list[Any] = [None] * world
        dist.all_gather_object(codes, code)
        code = max(codes)
        dist.barrier()
        dist.destroy_process_group()
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rollout")
    r.add_argument("--root", required=True, type=Path)
    r.add_argument("--prompts", required=True, type=Path)
    r.add_argument("--first-prompt", type=int, default=0)
    r.add_argument("--num-prompts", type=int, default=4)
    r.add_argument("--n", type=int, default=4)
    r.add_argument("--size", type=int, default=512)
    r.add_argument("--tp", type=int, default=2)
    r.add_argument("--text-encoder-tp", type=int, default=2)
    r.add_argument("--mode", choices=["strict", "observe"], default="strict")
    r.add_argument("--bare", action="store_true")
    r.add_argument("--rounds", type=int, default=2)
    r.add_argument("--init-timeout", type=int, default=1800)
    r.add_argument(
        "--keep-steps",
        action="store_true",
        help="also save every step's velocity and rows (strict mode), for `consistency`",
    )
    r.add_argument("--attention", choices=("h3_full", "fa4"), default="h3_full")
    r.add_argument("--out", required=True, type=Path)
    t = sub.add_parser("train")
    t.add_argument("--root", required=True, type=Path)
    t.add_argument("--captures", required=True)
    t.add_argument("--steps", type=int, default=3)
    t.add_argument("--window", type=int, default=2)
    t.add_argument("--window-lo", type=int, default=0)
    t.add_argument("--window-hi", type=int, default=5)
    t.add_argument("--mini-batches", type=int, default=2)
    t.add_argument("--lora-rank", type=int, default=64)
    t.add_argument("--lora-alpha", type=int, default=128)
    t.add_argument("--lora-b-std", type=float, default=0.02)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--probe-calls", type=int, default=3)
    t.add_argument("--attention", choices=("h3_full", "fa4"), default="h3_full")
    t.add_argument("--lora-gemm", choices=LORA_GEMMS, default="ieee", help=LORA_GEMM_HELP)
    t.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("consistency")
    c.add_argument("--root", required=True, type=Path)
    c.add_argument("--captures", required=True)
    c.add_argument("--lora-rank", type=int, default=64)
    c.add_argument("--lora-alpha", type=int, default=128)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--attention", choices=("h3_full", "fa4"), default="h3_full")
    c.add_argument("--lora-gemm", choices=LORA_GEMMS, default="ieee", help=LORA_GEMM_HELP)
    c.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.command == "rollout":
        return cmd_rollout(args)
    if args.command == "consistency":
        return cmd_consistency(args)
    return cmd_train(args)


if __name__ == "__main__":
    sys.exit(main())
