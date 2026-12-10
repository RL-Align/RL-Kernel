#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Where the strict H3-Image transformer spends its GPU time (RFC #738 ``image_perf_closeout``,
step 0).

One GPU, ``Grid(1, 1)``: the strict transformer of the RL component timing and of
``final_distributed_h3_image_run`` (#888), with the H3 grid block's operators ranged as in
``h3_grid_profile.py`` (``rlk:<name>``; no model code changes). Each case is one denoise step's
input and is profiled in up to three phases:

* ``forward``: one forward without LoRA under ``no_grad`` (one rollout DiT call);
* ``old_log_prob``: the same with the LoRA (rank 64, alpha 128 on the six block targets);
* ``train``: the LoRA forward with checkpointed blocks and its backward (one ``update_actor``
  micro-batch).

Cases: ``rl`` is step 0 of one request of the verl-omni recipe workload (512 x 512, from a strict
rollout capture, ``--capture``); any other name is a #888 fixture, step 0 of its reference bundle
(``--reference``). Each phase runs once unprofiled (warm-up) and then ``--repeats`` times,
synchronized, the last under ``torch.profiler``. Kernel time is attributed as in
``h3_grid_profile.py`` (innermost range, backward function, forward / recompute / backward).
Nothing here is a gate; no path, host or user name is written.

    python tools/validation/models/h3_image_profile.py --root <H3-Image> \\
        --capture <rollout dir>/tensors.pt --reference <#888 reference dir> \\
        --cases rl,t2i_square_2048,edit_wide_two_refs --train-cases rl,t2i_square_2048 --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
import traceback
from pathlib import Path
from typing import Any

import torch

SCHEMA = "rlkernel.h3_image.profile.v1"
PHASES = ("forward", "old_log_prob", "train")


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def _rl_inputs(capture: Path, device: torch.device) -> Any:
    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
    from rl_engine.models.minimax_h3_image import pdd_schedule as ps
    from rl_engine.validation.models import h3_image_step as hs

    blob = torch.load(str(capture), map_location="cpu", weights_only=False)[0]
    layout = io.request_layout(
        blob["text_tags"], [tuple(g) for g in blob["reference_grids"]], *blob["target_grid"]
    )
    unique, indices = ps.row_timestep_plan(layout)[0]
    rows = blob["start_rows"][None].to(device)
    return hs.StepInputs(rows, blob["prompt_embeds"][None].to(device), layout, unique, indices, 0)


def _fixture_inputs(reference: Path, name: str, device: torch.device) -> Any:
    from safetensors.torch import load_file

    from rl_engine.models.minimax_h3_image import pdd_schedule as ps
    from rl_engine.validation.models import h3_image_final_run as fr
    from rl_engine.validation.models import h3_image_step as hs

    seal = json.loads((reference / "seal.json").read_text())
    chain = seal["fixtures"][name]["chain"]
    start = load_file(str(reference / f"{name}.start.safetensors"))
    layout = fr.check_start(chain, start)
    unique, indices = ps.row_timestep_plan(layout)[0]
    return hs.StepInputs(
        start["image_rows"][None].to(device),
        start["prompt_embeds"].to(device),
        layout,
        unique,
        indices,
        0,
    )


def _phase(fn: Any, repeats: int, gp: Any) -> dict[str, Any]:
    fn()  # warm-up
    torch.cuda.synchronize()
    walls: list[float] = []
    prof = None
    for i in range(repeats):
        if i == repeats - 1:
            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            prof.__enter__()
        torch.cuda.synchronize()
        began = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - began)
    assert prof is not None
    prof.__exit__(None, None, None)
    rows = gp._attribute(prof)
    return {
        "wall_s": walls,
        "wall_s_median": statistics.median(walls),
        "profiled_wall_s": walls[-1],
        **gp.summarize(rows),
        "rows": rows[:80],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="H3-Image download")
    ap.add_argument("--capture", type=Path, help="strict rollout tensors.pt (case rl)")
    ap.add_argument("--reference", type=Path, help="#888 reference bundle dir (fixtures)")
    ap.add_argument("--cases", default="rl")
    ap.add_argument("--train-cases", default="rl")
    ap.add_argument("--phases", default=",".join(PHASES))
    ap.add_argument("--attention", default="h3_full")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument(
        "--lora-gemm",
        choices=("ieee", "fast"),
        default="ieee",
        help="LoRA products of BF16 operands (parallel_lora.GEMMS); `forward` has no LoRA",
    )
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk
    from rl_engine.validation.models import h3_full_model as hfm
    from rl_engine.validation.models import h3_image_lora_gate as gate
    from rl_engine.validation.models import h3_image_parallel as hp
    from tools.validation.models import h3_grid_profile as gp

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    strict, _heads = wk.load_strict(str(args.root / "transformer_diffusers"), device)
    gp._instrument(strict.ops)
    model = hp.ParallelImageTransformer(strict, hp.canonical_grid(args.attention, args.lora_gemm))
    spec = gate.TrainSpec(
        lora=True, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, checkpoint_blocks=True
    )
    held = gate.shard_lora(gate.make_lora(spec, strict.num_layers, device=device), spec, 1, 0)
    phases = [p for p in args.phases.split(",") if p]
    train_cases = set(args.train_cases.split(","))
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "attention": args.attention,
        "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha, "gemm": args.lora_gemm},
        "repeats": args.repeats,
        "environment": {
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
        },
        "bindings": model.bindings,
        "cases": {},
    }
    grads: dict[str, torch.Tensor] = {}

    def sink(block: int, name: str, grad: torch.Tensor) -> None:
        """As the actor's update: each LoRA gradient accumulates in FP32."""

        key = f"{block}:{name}"
        if key in grads:
            grads[key] += grad.float()
        else:
            grads[key] = grad.float().clone()

    code = 0
    for case in [c for c in args.cases.split(",") if c]:
        entry: dict[str, Any] = {}
        try:
            if case == "rl":
                if args.capture is None:
                    raise SystemExit("case rl needs --capture")
                inputs = _rl_inputs(args.capture, device)
            else:
                if args.reference is None:
                    raise SystemExit(f"case {case} needs --reference")
                inputs = _fixture_inputs(args.reference, case, device)
            layout = inputs.layout
            entry["rows"] = int(layout.sequence_length)
            entry["image_rows"] = int(inputs.image_rows.shape[1])
            entry["reference_rows"] = int(layout.num_reference_rows)

            def forward(lora: Any = None, inputs: Any = inputs) -> None:
                with torch.no_grad():
                    model(inputs, training=hp.GridTraining(lora=lora))

            def train(inputs: Any = inputs) -> None:
                grads.clear()
                training = hp.GridTraining(lora=held, grad_sink=sink, checkpoint_blocks=True)
                upstream = gate.generated_upstream(inputs, 0)
                with hfm._canonical_session(True):
                    out = model(inputs, training=training)
                    out.backward(upstream.to(out))

            for phase in phases:
                if phase == "train" and case not in train_cases:
                    continue
                torch.cuda.reset_peak_memory_stats()
                fn = {
                    "forward": forward,
                    "old_log_prob": lambda: forward(held),
                    "train": train,
                }[phase]
                entry[phase] = _phase(fn, args.repeats, gp)
                entry[phase]["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
                cats = {k: v["total"] for k, v in entry[phase]["categories"].items()}
                print(
                    f"{case} {phase}: {entry[phase]['wall_s_median']:.3f} s, "
                    f"kernels {entry[phase]['kernel_ms_total']:.1f} ms, {cats}",
                    flush=True,
                )
            del inputs
        except Exception as exc:
            traceback.print_exc()
            entry["error"] = f"{type(exc).__name__}: {exc}"
            code = 1
        report["cases"][case] = entry
        gc.collect()
        torch.cuda.empty_cache()
        _write(args.out / "profile.json", report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
