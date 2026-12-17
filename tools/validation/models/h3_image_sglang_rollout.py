#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Released-weight evidence for RFC #738 ``h3_image_runtime_adapter_sglang`` (one GPU).

    # 1. SGLang serves the fixtures, in one mode per process (the plugin binds the workers)
    python tools/validation/models/h3_image_sglang_rollout.py serve --mode strict \\
        --model-path <SGLang model dir> --root <MiniMax-H3-Image> --out <DIR>/strict
    python tools/validation/models/h3_image_sglang_rollout.py serve --mode observe \\
        --model-path <SGLang model dir> --root <MiniMax-H3-Image> --out <DIR>/observe \\
        [--probe-steps 0] [--probe-blocks all|0,1,2,49]
    # 2. the stack replays and compares
    python tools/validation/models/h3_image_sglang_rollout.py replay --root <MiniMax-H3-Image> \\
        --strict <DIR>/strict --observe <DIR>/observe [--stack <ws1_full run dirs>] --out <DIR>

``serve`` runs SGLang's offline generator (``DiffGenerator``, one GPU, warmup off, AdaLN weights
kept, conditioning cache off) with ``RL_KERNEL_SGLANG_H3_IMAGE=<mode>``; the RL-Kernel plugin
(``sglang.multimodal_gen.plugins`` entry point) binds the image loop in SGLang's worker and
writes each request's readback and tensors. ``strict`` is the 7.4 ``P/R`` arm (SGLang's
preprocessing, the stack's transformer, SGLang's update read back against the stack's);
``observe`` is ``P/P`` (SGLang's own DiT), with SGLang's refiner / block / final-layer outputs
kept at ``--probe-steps``.

``replay`` (one GPU, the stack's transformer on ``transformer_diffusers``):

* ``h3_image_trajectory.run_loop`` from each strict request's start rows and text states; its
  step records must equal the bound loop's field by field (head, sigma pair, row-timestep table,
  velocity, generated velocity, reference rows, latent) and its final rows bit for bit;
* ``P/P`` against ``P/R`` per step (same start rows and text, checked): velocity and latent
  distance, split into reference and target rows, and the first drifting node of the probe step
  (refiner, packed rows, blocks, output) with each probed block also run on SGLang's own input;
* with ``--stack``: SGLang's preprocessing (text tags and states, layout, start rows) against the
  ``ws1_full`` chain artifacts of the same fixture, and, where they are equal, the bound loop's
  records against the chain's (``P/R`` = ``R/R``).

Writes ``summary.json`` (no paths). Exit 1 if a gated check fails.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import torch

FIXTURES = "t2i_upscaled,edit_two_refs"


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def requests(root: Path) -> dict[str, dict[str, Any]]:
    """The ``ws1_full`` fixtures as SGLang requests (same prompt, size, seed, references)."""

    chain = _tool("h3_image_full_chain")
    ex = root / "examples"
    t2i = json.loads((ex / "request.t2i.json").read_text())
    width, height = (int(v) for v in t2i["size"].split("x"))
    ref1, photo = ex / "reference1.png", root / "assets/showcase/photo.jpg"
    return {
        "t2i_example": {"prompt": t2i["prompt"], "size": (width, height), "seed": int(t2i["seed"])},
        "t2i_upscaled": {"prompt": t2i["prompt"], "size": (1024, 768), "seed": int(t2i["seed"])},
        "edit_example": {
            "prompt": (ex / "prompt.edit.txt").read_text(),
            "size": (4096, 4096),
            "seed": 1234,
            "images": [ref1],
        },
        "edit_two_refs": {
            "prompt": chain.EDIT2_PROMPT,
            "size": (2048, 2048),
            "seed": 7,
            "images": [ref1, photo],
        },
    }


def _environment() -> dict[str, Any]:
    from rl_engine.integrations.engines.rollout.sglang import h3_image as si

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "sglang_commit": si.sglang_commit(),
    }


# --- serve -------------------------------------------------------------------------------------


def serve(args: argparse.Namespace) -> int:
    from rl_engine.integrations.engines.rollout.sglang import plugin

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    os.environ[plugin.IMAGE] = args.mode
    os.environ[plugin.IMAGE_CAPTURE_DIR] = str(out / "capture")
    os.environ[plugin.IMAGE_KEEP_STEPS] = "1"
    os.environ[plugin.IMAGE_ROOT] = str(args.root)
    if args.mode == "observe" and args.probe_steps:
        os.environ[plugin.IMAGE_PROBE_STEPS] = args.probe_steps
        os.environ[plugin.IMAGE_PROBE_BLOCKS] = args.probe_blocks
    from sglang.multimodal_gen import DiffGenerator

    kwargs: dict[str, Any] = dict(
        model_path=str(args.model_path),
        num_gpus=1,
        warmup_mode="off",
        minimax_h3_adaln_online=False,
        disable_conditioning_cache=True,
        output_path=str(out / "images"),
    )
    if args.text_encoder:
        kwargs["component_paths"] = {"text_encoder": str(args.text_encoder)}
    started = time.perf_counter()
    gen = DiffGenerator.from_pretrained(**kwargs)
    load_seconds = time.perf_counter() - started
    table = requests(args.root)
    rows = {}
    for name in args.fixtures.split(","):
        req = table[name]
        width, height = req["size"]
        params: dict[str, Any] = {
            "prompt": req["prompt"],
            "width": width,
            "height": height,
            "seed": req["seed"],
            "generator_device": "cpu",
            "output_file_name": f"{name}.{args.mode}.png",
            "save_output": True,
        }
        if req.get("images"):
            params["image_path"] = [str(p) for p in req["images"]]
        t0 = time.perf_counter()
        result = gen.generate(sampling_params_kwargs=params)
        seconds = time.perf_counter() - t0
        metrics = getattr(result, "metrics", None)
        rows[name] = {
            "seconds": round(seconds, 2),
            "ok": result is not None,
            "metrics": metrics if isinstance(metrics, dict) else None,
        }
        print(name, args.mode, rows[name], flush=True)
    shutdown = getattr(gen, "shutdown", None)
    if callable(shutdown):
        shutdown()
    summary = {
        "mode": args.mode,
        "fixtures": args.fixtures.split(","),
        "load_seconds": round(load_seconds, 1),
        "requests": rows,
        "environment": _environment(),
    }
    (out / "serve.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if all(r["ok"] for r in rows.values()) else 1


# --- replay ------------------------------------------------------------------------------------


def _load(directory: Path, k: int) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    readback = json.loads((directory / "capture" / f"request{k}.json").read_text())
    tensors = torch.load(directory / "capture" / f"request{k}.pt", weights_only=True)
    return readback, tensors


def _layout(readback: dict[str, Any], tensors: dict[str, torch.Tensor]):
    from rl_engine.models.minimax_h3_image import packed_layout as pl

    lay = readback["layout"]
    layout = pl.build_layout(
        tensors["text_token_tags"].long(),
        [tuple(g) for g in lay["reference_grids"]],
        tuple(lay["target_grid"]),
    )
    if pl.layout_digest(layout) != lay["layout_sha256"]:
        raise SystemExit("the rebuilt layout is not the captured one")
    return layout


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    norm = float(b.norm())
    err = float((a - b).norm())
    return err / norm if norm else err


def _split(a: torch.Tensor, b: torch.Tensor, r: int) -> dict[str, Any]:
    out = {"all": _rel(a, b), "bitwise_equal": bool(torch.equal(a, b))}
    if r:
        out["reference"] = _rel(a[:r], b[:r])
    out["target"] = _rel(a[r:], b[r:])
    return out


def _replay_strict(strict, readback, tensors) -> dict[str, Any]:
    from rl_engine.integrations.engines.rollout.sglang import h3_image as si
    from rl_engine.models.minimax_h3_image import velocity_step as vs
    from rl_engine.validation.models import h3_image_trajectory as ht

    layout = _layout(readback, tensors)
    start = ht.TrajectoryStart(
        tensors["start_rows"][None].float(), tensors["prompt_embeds"][None], layout
    )
    t0 = time.perf_counter()
    run = ht.run_loop(strict, start, sampler=si.velocity_sampler)
    torch.cuda.synchronize()
    drift = ht.first_record_drift(readback["step_records"], run.records[0])
    final_equal = vs._same_bits(run.final_rows[0], tensors["final_rows"])
    return {
        "replay_seconds": round(time.perf_counter() - t0, 1),
        "records_equal": drift is None,
        "first_record_drift": drift,
        "final_rows_equal": final_equal,
        "bound_readback": {
            k: readback[k]
            for k in (
                "six_calls_in_order",
                "heads",
                "scheduler_equal_to_stack",
                "reference_rows_fixed",
                "complete",
            )
        },
        "problems": readback["engine"].get("problems", []),
        "gate": drift is None
        and final_equal
        and readback["six_calls_in_order"]
        and all(readback["scheduler_equal_to_stack"])
        and readback["reference_rows_fixed"] in (None, True),
    }


def _arms(strict_rb, strict_t, observe_rb, observe_t) -> dict[str, Any]:
    """``P/P`` (SGLang's DiT) against ``P/R`` (the stack's) on the same request."""

    r = strict_rb["layout"]["num_reference_rows"]
    same = {
        k: strict_rb["engine"][k] == observe_rb["engine"][k]
        for k in ("start_rows_sha256", "prompt_embeds_sha256")
    }
    same["layout"] = strict_rb["layout"]["layout_sha256"] == observe_rb["layout"]["layout_sha256"]
    steps = []
    for i in range(6):
        nxt = f"step{i + 1}.rows"
        lhs_rows = observe_t.get(nxt, observe_t["final_rows"])
        rhs_rows = strict_t.get(nxt, strict_t["final_rows"])
        steps.append(
            {
                "step": i,
                "velocity": _split(
                    observe_t[f"step{i}.velocity"], strict_t[f"step{i}.velocity"], r
                ),
                "latent_after": _split(lhs_rows, rhs_rows, r),
            }
        )
    return {
        "same_inputs": same,
        "observe_scheduler_equal_to_stack": observe_rb["scheduler_equal_to_stack"],
        "per_step": steps,
    }


def _probe(strict, strict_rb, observe_rb, observe_t, step: int) -> dict[str, Any]:
    """First drifting node of SGLang's DiT against the strict trace on the same step inputs."""

    from rl_engine.models.minimax_h3_image import pdd_schedule as ps
    from rl_engine.validation.models import h3_image_step as hs

    layout = _layout(observe_rb, observe_t)
    plan = ps.row_timestep_plan(layout)
    unique, indices = plan[step]
    inputs = hs.StepInputs(
        observe_t[f"step{step}.rows"][None].float(),
        observe_t["prompt_embeds"][None],
        layout,
        unique,
        indices,
        step,
    )
    _, trace = hs.run_strict(strict, inputs, keep_tensors=True)
    prefix = f"probe.step{step}."
    theirs = {k[len(prefix) :]: v for k, v in observe_t.items() if k.startswith(prefix)}
    pairs = [("token_refiner", "token_refiner"), ("packed", "packed")]
    blocks = sorted((int(n.split(".")[1]) for n in theirs if n.startswith("block.")), key=int)
    pairs += [(f"block.{i}", f"block.{i}") for i in blocks]
    pairs.append(("final_layer", "velocity"))
    nodes = []
    first = None
    for sg, ours in pairs:
        if sg not in theirs or ours not in trace.tensors:
            continue
        a = theirs[sg]
        b = trace.tensors[ours]
        b = b[0] if b.ndim == a.ndim + 1 else b
        if a.shape != b.shape:
            nodes.append({"node": sg, "shape": [list(a.shape), list(b.shape)]})
            continue
        d = hs.distance(sg, a[None].to(b.dtype), b[None], layout if a.ndim == 2 else None)
        d.pop("largest_error", None)
        nodes.append(d)
        if first is None and not d["bitwise_equal"]:
            first = sg
    isolated = []
    if "packed" in theirs:
        temb, adaln, rope = _block_inputs(strict, inputs, trace)
        dtype = trace.tensors["packed"].dtype
        prev = theirs["packed"]
        for i in range(max(blocks) + 1 if blocks else 0):
            if f"block.{i}" not in theirs:
                break
            with torch.no_grad():
                ours_i = strict._run_block(
                    i, prev[None].to(strict.device, dtype), temb, adaln, rope, None
                )[0].cpu()
            d = hs.distance(
                f"block.{i}", theirs[f"block.{i}"][None].to(ours_i.dtype), ours_i[None], layout
            )
            d.pop("largest_error", None)
            isolated.append(d)
            prev = theirs[f"block.{i}"]
    return {
        "step": step,
        "first_drift": first,
        "nodes": nodes,
        "isolated_blocks_on_sglang_input": isolated,
        "strict_bindings_sha256": hs.digest(
            torch.tensor(
                list(json.dumps(trace.bindings, sort_keys=True).encode()), dtype=torch.uint8
            )
        ),
    }


def _block_inputs(strict, inputs, trace):
    from rl_engine.models.minimax_h3_image import pdd_schedule as ps
    from rl_engine.validation.models import h3_provider as prov

    device = strict.device
    layout = inputs.layout
    tags = layout.token_tags.to(device)
    adaln = inputs.timestep_indices.to(device) * ps.MODALITY_NUM + tags
    rope = prov.provider_rope(layout.position_ids.to(device))
    return trace.tensors["time_embedder"].to(device), adaln, rope


def _stack_inputs(stack: list[Path], name: str, readback, tensors) -> dict[str, Any]:
    """SGLang's preprocessing against the ``ws1_full`` chain artifact of the same fixture."""

    from rl_engine.models.minimax_h3.trajectory import tensor_digest
    from rl_engine.validation.models import h3_image_trajectory as ht

    path = next(
        (d / f"{name}.strict.json" for d in stack if (d / f"{name}.strict.json").is_file()), None
    )
    if path is None:
        return {"artifact": None}
    art = json.loads(path.read_text())
    stages = {s["stage"]: s["tensors"] for s in art["stages"]}
    text = stages["text_conditions"]
    cond = stages["reference_conditioning"]
    lay = art["trajectory"]["inputs"]["layout"]
    ours = readback["layout"]
    embeds = tensors["prompt_embeds"]
    rows = tensors["start_rows"].float()
    candidates_embeds = {tensor_digest(embeds), tensor_digest(embeds[None])}
    candidates_rows = {tensor_digest(rows), tensor_digest(rows[None])}
    out = {
        "text_token_tags": tensor_digest(tensors["text_token_tags"].long())
        == text["text_token_tags"],
        "num_text_tokens": int(tensors["text_token_tags"].numel())
        == art["trajectory"]["inputs"]["presentation"]["num_text_tokens"],
        "prompt_embeds": text["prompt_embeds"] in candidates_embeds,
        "layout_positions": ours["position_sha256_fp64"] == lay["position_sha256_fp64"],
        "num_reference_rows": ours["num_reference_rows"] == lay["num_reference_rows"],
        "start_rows": cond["image_rows"] in candidates_rows,
    }
    if all(out.values()):
        chain = ht.chain_records(art)
        drift = ht.first_record_drift(readback["step_records"], chain)
        out["records_equal_to_ws1_chain"] = drift is None
        out["first_record_drift"] = drift
    return out


def replay(args: argparse.Namespace) -> int:
    from rl_engine.integrations.engines.rollout.sglang import h3_image as si

    strict = si.strict_denoiser(str(args.root))
    names = json.loads((args.strict / "serve.json").read_text())["fixtures"]
    summary: dict[str, Any] = {"fixtures": {}, "environment": _environment()}
    ok = True
    for k, name in enumerate(names):
        srb, st = _load(args.strict, k)
        row: dict[str, Any] = {"strict_vs_run_loop": _replay_strict(strict, srb, st)}
        row["strict_vs_run_loop_repeat"] = _replay_strict(strict, srb, st)["records_equal"]
        ok &= row["strict_vs_run_loop"]["gate"] and row["strict_vs_run_loop_repeat"]
        row["sequence_length"] = srb["layout"]["sequence_length"]
        row["num_reference_rows"] = srb["layout"]["num_reference_rows"]
        if args.observe is not None and (args.observe / "capture" / f"request{k}.json").is_file():
            orb, ot = _load(args.observe, k)
            row["observe_vs_strict"] = _arms(srb, st, orb, ot)
            probes = sorted(
                {int(key.split(".")[1][4:]) for key in ot if key.startswith("probe.step")}
            )
            row["probe"] = [_probe(strict, srb, orb, ot, s) for s in probes]
            del ot
        if args.stack is not None:
            row["vs_ws1_chain"] = _stack_inputs(args.stack, name, srb, st)
        summary["fixtures"][name] = row
        print(name, json.dumps(row["strict_vs_run_loop"])[:400], flush=True)
        del st
        gc.collect()
    summary["gate"] = ok
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("gate", ok)
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--mode", choices=("strict", "observe"), required=True)
    s.add_argument("--model-path", type=Path, required=True)
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--text-encoder", type=Path, default=None)
    s.add_argument("--fixtures", default=FIXTURES)
    s.add_argument("--probe-steps", default="")
    s.add_argument("--probe-blocks", default="all")
    s.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("replay")
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--strict", type=Path, required=True)
    r.add_argument("--observe", type=Path, default=None)
    r.add_argument("--stack", type=Path, nargs="+", default=None)
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return serve(args) if args.command == "serve" else replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
