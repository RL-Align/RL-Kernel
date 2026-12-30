#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Framework speed baselines for RFC #738 ``image_perf_closeout``: the pinned runtimes' own
MiniMax-H3-Image paths on the ``final_distributed_h3_image_run`` (#888) fixtures and grids.

#888 times the strict six-step transformer loop on one GPU and on CP8 ring, CP8 Ulysses,
TP2 x CP4 ring, TP4 x CP2 Ulysses and TP8. This tool times the same requests through each
runtime's own (production) transformer on the same grids, as far as the runtime supports them:

    # Diffusers 875373ac, one process per GPU; --mode one | ulysses | ring | tp
    # (enable_parallelism)
    torchrun --standalone --nproc_per_node=8 \\
        tools/validation/models/h3_image_framework_baseline.py diffusers --root <H3-Image> \\
        --text-encoder-root <MiniMax-H3> --mode ring --out <DIR>/diffusers-ring8
    # vLLM-Omni 6039984e (its venv): one engine per grid; the stage timers of the final_e2e worker
    # extension around the engine's own DiT (observe binding, nothing replaced)
    python tools/validation/models/h3_image_framework_baseline.py vllm --root <serving view> \\
        --tp 2 --ring 4 --out <DIR>/vllm-tp2-ring4
    #   --bare: the same engine and requests without any extension (request latency only)

Every fixture is served ``--repeats`` times in one process; the first request of a process
carries its warm-up, so the report quotes the last. Per request: the six transformer calls
(CUDA-synchronized), the request total and the per-rank peak memory. A grid the runtime refuses
is reported with its error. Diffusers cannot combine TP with CP (``ParallelConfig``); that
refusal is recorded by ``--mode tp_cp``. Nothing here is a gate. No path, host or user name is
written to any output.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

SCHEMA = "rlkernel.h3_image.framework_baseline.v1"
VLLM_EXTENSION = "rl_engine.validation.models.h3_image_e2e_vllm.H3ImageE2EOmniWorkerExtension"


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_baseline_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_names(arg: str | None) -> list[str]:
    fd = _tool("h3_image_final_distributed")
    return [n for n in (arg or fd.DEFAULT_FIXTURES).split(",") if n]


def fixtures(root: Path, names: list[str]) -> dict[str, Any]:
    """#888's requests (its canvases plus the released examples), by name."""

    found = _tool("h3_image_final_distributed").fixtures(root)
    missing = [n for n in names if n not in found]
    if missing:
        raise SystemExit(f"unknown fixtures {missing}; known: {sorted(found)}")
    return {n: found[n] for n in names}


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n")


def _environment(runtime: str) -> dict[str, Any]:
    env: dict[str, Any] = {
        "runtime": runtime,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count_visible": torch.cuda.device_count(),
    }
    for name in ("diffusers", "triton", "transformers", "vllm", "vllm_omni"):
        module = sys.modules.get(name)
        if module is not None:
            env[name] = getattr(module, "__version__", "?")
    return env


class CallTimer:
    """Forward pre / post hooks on a module: CUDA-synchronized seconds of every call."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.calls: list[float] = []
        self._t0 = 0.0
        self._handles = [
            module.register_forward_pre_hook(self._pre),
            module.register_forward_hook(self._post),
        ]

    def _pre(self, *_: Any) -> None:
        torch.cuda.synchronize()
        self._t0 = time.perf_counter()

    def _post(self, *_: Any) -> None:
        torch.cuda.synchronize()
        self.calls.append(time.perf_counter() - self._t0)

    def take(self) -> list[float]:
        out, self.calls = self.calls, []
        return out


def summarize_calls(calls: list[float]) -> dict[str, Any]:
    return {
        "transformer_seconds": round(sum(calls), 4),
        "transformer_calls": len(calls),
        "transformer_each": [round(c, 4) for c in calls],
    }


# --- Diffusers -----------------------------------------------------------------------------------


def _parallel_config(mode: str, world: int) -> Any:
    from diffusers.models._modeling_parallel import (
        ContextParallelConfig,
        ParallelConfig,
        TensorParallelConfig,
    )

    if mode == "ulysses":
        return ContextParallelConfig(ulysses_degree=world, ulysses_anything=True)
    if mode == "ring":
        return ContextParallelConfig(ring_degree=world, ring_anything=True)
    if mode == "tp":
        return TensorParallelConfig(tp_degree=world)
    if mode == "tp_cp":  # the #888 TP x CP grids; Diffusers refuses the combination
        return ParallelConfig(
            context_parallel_config=ContextParallelConfig(
                ring_degree=world // 2, ring_anything=True
            ),
            tensor_parallel_config=TensorParallelConfig(tp_degree=2),
        )
    raise SystemExit(f"unknown mode {mode!r}")


def _gather(obj: Any) -> list[Any]:
    import torch.distributed as dist

    if not dist.is_initialized():
        return [obj]
    out: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def cmd_diffusers(args: argparse.Namespace) -> int:
    import torch.distributed as dist
    from transformers import AutoProcessor, AutoTokenizer

    from rl_engine.models.minimax_h3 import qwen3vl_text as q
    from rl_engine.models.minimax_h3_image import full_chain as fc
    from rl_engine.models.minimax_h3_image import image_vae as iv

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    if (args.mode == "one") != (world == 1):
        raise SystemExit(f"--mode {args.mode} with {world} processes")
    device = torch.device("cuda")
    names = fixture_names(args.fixtures)
    found = fixtures(args.root, names)
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "runtime": "diffusers",
        "mode": args.mode,
        "world_size": world,
        "attention_backend": args.attention_backend,
        "repeats": args.repeats,
        "environment": _environment("diffusers"),
        "fixtures": {},
    }
    if args.mode == "tp_cp":
        try:
            _parallel_config(args.mode, world)
            summary["enabled"] = True
            summary["error"] = "ParallelConfig accepted TP x CP; this tool does not run it"
        except Exception as exc:
            summary["enabled"] = False
            summary["error"] = f"{type(exc).__name__}: {exc}"
        if rank == 0:
            _write(args.out / "summary.json", summary)
            print(json.dumps(summary, indent=1))
        if world > 1:
            dist.destroy_process_group()
        return 0
    # text conditions first (the text encoder leaves the GPU before the transformer loads)
    tokenizer = AutoTokenizer.from_pretrained(str(args.root / "tokenizer"))
    processor = AutoProcessor.from_pretrained(str(args.root / "processor"))
    full, _ = q.load_release_text_encoder(
        args.text_encoder_root / "text_encoder", device=device, num_layers=q.RELEASE_NUM_LAYERS
    )
    resize_pipe = fc.diffusers_pipeline()
    texts: dict[str, Any] = {}
    for name in names:
        request = found[name]["request"]
        vision = fc.diffusers_resize(resize_pipe, request)[1] if request.references else None
        text = fc.diffusers_text(request, vision, full, tokenizer, processor)
        text.prompt_embeds = text.prompt_embeds.cpu()
        texts[name] = text
    del full, resize_pipe
    gc.collect()
    torch.cuda.empty_cache()
    from diffusers import AutoencoderKLMiniMaxH3Image
    from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

    step_tool = _tool("h3_image_step")
    vae = iv.load_release_vae(AutoencoderKLMiniMaxH3Image, args.root / "vae_diffusers", device)
    model = step_tool._transformer(args.root, device)
    if args.attention_backend:
        model.set_attention_backend(args.attention_backend)
    try:
        if world > 1:
            model.enable_parallelism(config=_parallel_config(args.mode, world))
        summary["enabled"] = True
    except Exception as exc:  # a refused grid is a finding
        summary["enabled"] = False
        summary["error"] = f"{type(exc).__name__}: {exc}"
    timer = CallTimer(model)
    if summary["enabled"]:
        for name in names:
            request = found[name]["request"]
            runs = []
            for rep in range(args.repeats):
                scheduler = MiniMaxH3Scheduler.from_pretrained(str(args.root / "scheduler"))
                pipe = fc.diffusers_pipeline(vae=vae, transformer=model, scheduler=scheduler)
                torch.cuda.reset_peak_memory_stats()
                timer.take()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                try:
                    run = fc.run_diffusers(request, texts[name], pipe, label=f"{name}:r{rep}")
                    torch.cuda.synchronize()
                    entry: dict[str, Any] = {
                        "repeat": rep,
                        "run_seconds": round(time.perf_counter() - t0, 3),
                        **summarize_calls(timer.take()),
                        "final_rows_sha256": _final_digest(run),
                    }
                except Exception as exc:
                    traceback.print_exc()
                    entry = {"repeat": rep, "error": f"{type(exc).__name__}: {exc}"}
                entry["peak_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                per_rank = _gather(
                    {k: entry.get(k) for k in ("final_rows_sha256", "peak_memory_gib")}
                )
                entry["ranks_agree"] = len({p["final_rows_sha256"] for p in per_rank}) == 1
                entry["peak_memory_gib_per_rank"] = [p["peak_memory_gib"] for p in per_rank]
                runs.append(entry)
                if rank == 0:
                    print(
                        name,
                        json.dumps(
                            {
                                k: entry.get(k)
                                for k in ("repeat", "transformer_seconds", "run_seconds", "error")
                            }
                        ),
                        flush=True,
                    )
                del pipe
                gc.collect()
                torch.cuda.empty_cache()
            summary["fixtures"][name] = {"source": found[name]["source"], "runs": runs}
    if rank == 0:
        _write(args.out / "summary.json", summary)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


def _final_digest(run: Any) -> str:
    """The final latent digest of a ``ChainRun`` (every rank must hold the same)."""

    return str(run.artifact["trajectory"]["final_latent_sha256"])


# --- vLLM-Omni -----------------------------------------------------------------------------------


async def _vllm(args: argparse.Namespace) -> int:
    vt = _tool("h3_image_omni_rollout")  # the #884 runner: engine, requests, RPC
    vt.EXTENSION = None if args.bare else VLLM_EXTENSION
    names = fixture_names(args.fixtures)
    found = fixtures(args.root, names)
    world = args.tp * args.ulysses * args.ring
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "runtime": "vllm_omni",
        "grid": {"tp": args.tp, "ulysses": args.ulysses, "ring": args.ring, "world": world},
        "text_encoder_tp": args.text_encoder_tp,
        "bare": bool(args.bare),
        "repeats": args.repeats,
        "environment": {**vt._environment(), **_environment("vllm_omni")},
        "fixtures": {},
    }
    try:
        engine = vt._make_engine(args)
    except Exception as exc:
        traceback.print_exc()
        summary["enabled"] = False
        summary["error"] = f"{type(exc).__name__}: {exc}"
        _write(args.out / "summary.json", summary)
        return 1
    summary["enabled"] = True
    served: list[tuple[str, int, dict[str, Any]]] = []
    try:
        if not args.bare:
            cp = args.ulysses * args.ring
            await vt._rpc(
                engine,
                "rlk_h3_image_install",
                kwargs=dict(
                    transformer_dir=str(args.root / "transformer_diffusers"),
                    mode="observe",
                    cp=cp,
                    cp_mode="ulysses" if args.ulysses > 1 else "ring",
                    max_rows=args.max_rows,
                    release_weights=False,
                    keep_tensors=False,
                    keep_steps=False,
                ),
            )
            await vt._rpc(
                engine, "rlk_e2e_install", kwargs={"bundles": None, "profile_comm": False}
            )
        for name in names:
            for rep in range(args.repeats):
                label = f"{name}:r{rep}"
                if not args.bare:
                    await vt._rpc(engine, "rlk_e2e_next", args=(name, False, label))
                t0 = time.perf_counter()
                try:
                    await vt._request(engine, f"{name}-{rep}", found[name])
                    entry: dict[str, Any] = {
                        "repeat": rep,
                        "request_seconds": round(time.perf_counter() - t0, 3),
                    }
                except Exception as exc:
                    traceback.print_exc()
                    entry = {"repeat": rep, "error": f"{type(exc).__name__}: {exc}"}
                served.append((name, rep, entry))
                print(label, json.dumps(entry), flush=True)
        if not args.bare:
            report = await vt._rpc(engine, "rlk_e2e_report")
            timed = {r["label"]: r["timing"] for r in report[0]["requests"]}
            for name, rep, entry in served:
                tim = timed.get(f"{name}:r{rep}")
                if tim is None:
                    continue
                each = tim.get("detail", {}).get("transformer", {}).get("each", [])
                entry.update(summarize_calls(list(each)))
                entry["buckets"] = tim.get("buckets")
                entry["request_total_timed"] = tim.get("request_total")
    except Exception as exc:
        traceback.print_exc()
        summary["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        engine.shutdown()
    for name, rep, entry in served:
        summary["fixtures"].setdefault(name, {"source": found[name]["source"], "runs": []})
        summary["fixtures"][name]["runs"].append(entry)
    _write(args.out / "summary.json", summary)
    return 0 if "error" not in summary else 1


def cmd_vllm(args: argparse.Namespace) -> int:
    return asyncio.run(_vllm(args))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diffusers")
    d.add_argument("--root", required=True, type=Path)
    d.add_argument("--text-encoder-root", required=True, type=Path)
    d.add_argument("--mode", required=True, choices=["one", "ulysses", "ring", "tp", "tp_cp"])
    d.add_argument("--fixtures", default=None)
    d.add_argument("--repeats", type=int, default=2)
    d.add_argument(
        "--attention-backend",
        default="_native_cudnn",
        help="Diffusers attention backend on every grid (ring needs one that returns the LSE)",
    )
    d.add_argument("--out", required=True, type=Path)
    v = sub.add_parser("vllm")
    v.add_argument("--root", required=True, type=Path)
    v.add_argument("--tp", type=int, default=1)
    v.add_argument("--ulysses", type=int, default=1)
    v.add_argument("--ring", type=int, default=1)
    v.add_argument("--text-encoder-tp", type=int, default=1)
    v.add_argument("--init-timeout", type=int, default=1800)
    v.add_argument("--max-rows", type=int, default=20000)
    v.add_argument("--fixtures", default=None)
    v.add_argument("--repeats", type=int, default=2)
    v.add_argument("--bare", action="store_true")
    v.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    return {"diffusers": cmd_diffusers, "vllm": cmd_vllm}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
