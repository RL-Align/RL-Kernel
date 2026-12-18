#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Released-weight evidence for RFC #738 ``h3_image_runtime_adapter_vllm``.

Three stages, each writing ``<out>/<stage>.json`` (no paths):

``engine`` (vLLM-Omni installed; ``--tp x --ulysses x --ring`` GPUs)
    Starts vLLM-Omni's ``MiniMaxH3ImagePipeline`` on the release with
    ``H3ImageOmniWorkerExtension``, binds the image loop on every rank (``--mode strict``: the
    stack's transformer and sampler; ``--mode observe``: the engine's own, recorded the same
    way) and runs each fixture of ``h3_image_full_chain.py`` as one request. Writes every rank's
    readback (calls, PDD heads, row checks, step records, VAE calls), the output image digests
    and rank 0's start tensors (``tensors.pt``).

``replay`` (1 GPU, vLLM not imported)
    Loads the same strict transformer and runs ``h3_image_trajectory.run_loop`` from each
    request's start rows and text states on the stack's layout: every step record must equal
    the engine's, and the final rows too. With ``--observe DIR`` also reports the per-step
    distance of the engine's own DiT (an ``observe`` run with ``--keep-steps``) to the strict
    rollout on the same start (P/P against P/R).

``compare`` (CPU)
    The engine's conditioning artifacts against the stack's ``ws1_full`` chain artifacts
    (``<fixture>.strict.json`` of ``h3_image_trajectory.py``) of the same fixture: text tags,
    text states, layout, start rows, schedule and step records, final latent and output bytes,
    each equal or not. Reported, not gated: the engine's text encoder and VAE are its own.

Exit 1 if a gated check fails.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

EXTENSION = (
    "rl_engine.integrations.engines.rollout.vllm.h3_image_omni_worker.H3ImageOmniWorkerExtension"
)
DEFAULT_FIXTURES = "t2i_upscaled,edit_two_refs"


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixtures(root: Path, names: list[str]) -> dict[str, Any]:
    chain = _tool("h3_image_full_chain")
    found = {**chain.fixtures(root), **chain.geometry_fixtures(root)}
    return {n: found[n] for n in names}


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n")


def _environment() -> dict[str, Any]:
    import triton

    env = {
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "compute_capability": (
            list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
        ),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "vllm_imported": "vllm" in sys.modules,
    }
    for name in ("vllm", "vllm_omni", "diffusers", "transformers"):
        module = sys.modules.get(name)
        if module is not None:
            env[name] = getattr(module, "__version__", "?")
    return env


def _image_digest(image: Any) -> str:
    """``trajectory.tensor_digest`` of a PIL image as the chain records it ``(1, 3, H, W)``."""

    import numpy as np

    from rl_engine.models.minimax_h3_image import trajectory as tj

    array = np.array(image.convert("RGB"))
    return tj.tensor_digest(torch.from_numpy(array).permute(2, 0, 1)[None].contiguous())


# --- engine ---------------------------------------------------------------------------------------


class RpcError(RuntimeError):
    pass


def _flat(results: Any) -> list:
    out: list = []
    for r in results if isinstance(results, list) else [results]:
        if isinstance(r, list):
            out.extend(_flat(r))
        elif isinstance(r, dict) and r.get("todo"):
            continue
        else:
            out.append(r)
    return out


def _rpc_error(r: Any) -> str | None:
    if not isinstance(r, dict) or "error" not in r:
        return None
    if r["error"] is True:
        return str(r.get("reason"))
    if r.get("supported") is False:
        return str(r["error"])
    return None


async def _rpc(engine: Any, method: str, **kw: Any) -> list:
    results = _flat(await engine.collective_rpc(method, **kw))
    errors = [e for e in map(_rpc_error, results) if e is not None]
    if errors:
        raise RpcError(f"{method}: {errors}")
    return results


def _make_engine(args: argparse.Namespace) -> Any:
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    world = args.tp * args.ulysses * args.ring
    return AsyncOmni(
        model=str(args.root),
        num_gpus=world,
        tensor_parallel_size=args.tp,
        ulysses_degree=args.ulysses,
        ring_degree=args.ring,
        text_encoder_tp_size=args.text_encoder_tp,
        worker_extension_cls=EXTENSION,
        stage_init_timeout=args.init_timeout,
        init_timeout=args.init_timeout,
    )


async def _request(engine: Any, rid: str, fixture: dict[str, Any]) -> Any:
    import copy

    request = fixture["request"]
    params = copy.deepcopy(engine.default_sampling_params_list)
    p = params[0]
    p.width, p.height, p.seed = request.width, request.height, request.seed
    p.generator_device = request.generator_device
    prompt: Any = request.prompt
    if request.references:
        prompt = {"prompt": request.prompt, "multi_modal_data": {"image": list(request.references)}}
    last = None
    async for out in engine.generate(prompt=prompt, request_id=rid, sampling_params_list=params):
        if out.finished:
            last = out
    if last is None:
        raise RuntimeError(f"{rid} finished without an output")
    return last


def _output_images(out: Any) -> list[Any]:
    images = getattr(out, "images", None)
    if images:
        return list(images)
    for inner in getattr(out, "outputs", None) or []:
        nested = getattr(inner, "images", None)
        if nested:
            return list(nested)
    request_output = getattr(out, "request_output", None)
    if request_output is not None and request_output is not out:
        return _output_images(request_output)
    raise RuntimeError(f"no images in the engine output {type(out).__name__}")


async def _engine(args: argparse.Namespace) -> int:
    names = args.fixtures.split(",")
    fixtures = _fixtures(args.root, names)
    world = args.tp * args.ulysses * args.ring
    cp = args.ulysses * args.ring
    engine = _make_engine(args)
    report: dict[str, Any] = {
        "stage": "engine",
        "mode": args.mode,
        # request order: the ranks' requests and tensors.pt follow it (the JSON keys are sorted)
        "order": names,
        "topology": {
            "tensor_parallel": args.tp,
            "ulysses": args.ulysses,
            "ring": args.ring,
            "text_encoder_tp": args.text_encoder_tp,
            "world": world,
        },
        "environment": _environment(),
        "fixtures": {},
    }
    ok = True
    try:
        t0 = time.perf_counter()
        report["install"] = await _rpc(
            engine,
            "rlk_h3_image_install",
            kwargs=dict(
                transformer_dir=str(args.root / "transformer_diffusers"),
                mode=args.mode,
                cp=cp,
                cp_mode="ulysses" if args.ulysses > 1 else "ring",
                release_weights=args.mode == "strict",
                keep_tensors=True,
                keep_steps=args.keep_steps,
            ),
        )
        report["install_seconds"] = round(time.perf_counter() - t0, 1)
        for i, name in enumerate(names):
            t0 = time.perf_counter()
            out = await _request(engine, f"{name}-{i}", fixtures[name])
            seconds = time.perf_counter() - t0
            images = _output_images(out)
            images[0].save(args.out / f"{name}.{args.mode}.png")
            report["fixtures"][name] = {
                "source": fixtures[name]["source"],
                "task": fixtures[name]["request"].task,
                "size": [fixtures[name]["request"].height, fixtures[name]["request"].width],
                "seconds": round(seconds, 1),
                "output_sha256": _image_digest(images[0]),
                "output_size": [images[0].size[1], images[0].size[0]],
            }
            print(name, round(seconds, 1), "s", flush=True)
        ranks = await _rpc(engine, "rlk_h3_image_report")
        await _rpc(engine, "rlk_h3_image_save", args=(str(args.out / "tensors.pt"),))
    finally:
        engine.shutdown()
    report["ranks"] = ranks
    lead = ranks[0]
    requests = lead["requests"]
    if len(requests) != len(names):
        raise RuntimeError(f"{len(requests)} bound requests for {len(names)} fixtures")
    # every rank ran the same loop: the same step records, heads and row checks
    same = [
        [r["step_records"] for r in rank["requests"]] == [r["step_records"] for r in requests]
        for rank in ranks
    ]
    report["ranks_equal"] = all(same)
    ok &= report["ranks_equal"]
    for name, req in zip(names, requests):
        row = report["fixtures"][name]
        row["request"] = {k: req[k] for k in ("layout", "calls", "six_in_order")}
        row["reference_rows_fixed"] = req["reference_rows_fixed"]
        row["engine_rows_mismatches"] = req["engine_rows_mismatches"]
        row["heads"] = [h["head"] for h in req["heads"]]
        ok &= bool(req["six_in_order"]) and row["heads"] == list(range(6))
        if args.mode == "strict":
            ok &= not req["engine_rows_mismatches"]
            refs = req["layout"]["num_reference_rows"]
            ok &= req["reference_rows_fixed"] is (True if refs else None)
    if args.mode == "strict":
        ok &= bool(lead["heads_released"]) and bool(lead["engine_heads_equal"])
    report["ok"] = bool(ok)
    _write(args.out / "engine.json", report)
    print("ok", ok)
    return 0 if ok else 1


# --- replay ---------------------------------------------------------------------------------------


def _replay(args: argparse.Namespace) -> int:
    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk
    from rl_engine.validation.models import h3_image_trajectory as ht

    engine = json.loads((args.engine / "engine.json").read_text())
    tensors = torch.load(args.engine / "tensors.pt", weights_only=False)
    lead = engine["ranks"][0]
    strict, heads = wk.load_strict(str(args.root / "transformer_diffusers"), torch.device("cuda"))
    weights = wk.weights_digest(strict)
    denoiser: Any = strict
    if args.grid == "canonical":
        # a multi-rank engine arm runs ParallelImageTransformer: its reference is Grid(1, 1)
        from rl_engine.validation.models import h3_image_parallel as hp

        denoiser = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    out: dict[str, Any] = {
        "stage": "replay",
        "grid": args.grid,
        "environment": _environment(),
        "weights_equal_to_engine": weights == engine["install"][0]["weights_sha256"],
        "heads_equal_to_engine": heads.artifact()["sha256"] == lead["heads"],
        "fixtures": {},
    }
    ok = out["weights_equal_to_engine"] and out["heads_equal_to_engine"]
    ok &= not out["environment"]["vllm_imported"]
    observe = None
    if args.observe is not None:
        observe = (
            json.loads((args.observe / "engine.json").read_text()),
            torch.load(args.observe / "tensors.pt", weights_only=False),
        )
    for i, name in enumerate(engine["order"]):
        blob = tensors[i]
        req = lead["requests"][i]
        layout = io.request_layout(
            blob["text_tags"], [tuple(g) for g in blob["reference_grids"]], *blob["target_grid"]
        )
        start = ht.TrajectoryStart(blob["start_rows"][None], blob["prompt_embeds"][None], layout)
        t0 = time.perf_counter()
        loop = ht.run_loop(denoiser, start, sampler=wk.triton_sampler, keep_inputs=False)
        seconds = time.perf_counter() - t0
        row: dict[str, Any] = {
            "task_matches": _task_matches(engine, name, req),
            "layout_equal": pl_digest(layout) == req["layout"]["layout_sha256"],
            "start_rows_equal": io.digest(blob["start_rows"]) == req["start_rows_sha256"],
            "first_drift": ht.first_record_drift(loop.records[0], req["step_records"]),
            "final_rows_equal": io.digest(loop.final_rows[0]) == req["final_rows_sha256"],
            "calls": loop.calls,
            "seconds": round(seconds, 1),
        }
        row["ok"] = (
            row["task_matches"]
            and row["layout_equal"]
            and row["start_rows_equal"]
            and row["first_drift"] is None
            and row["final_rows_equal"]
            and row["calls"] == list(range(6))
        )
        ok &= row["ok"]
        if observe is not None:
            row["observe"] = _observe_distance(observe, i, req, blob, loop)
        out["fixtures"][name] = row
        print(
            name, json.dumps({k: row[k] for k in ("first_drift", "final_rows_equal")}), flush=True
        )
    out["ok"] = bool(ok)
    _write(args.out / "replay.json", out)
    print("ok", ok)
    return 0 if ok else 1


def _task_matches(engine: dict, name: str, req: dict) -> bool:
    """The named fixture is the request it is paired with (edit iff it has reference rows)."""

    task = "edit" if req["layout"]["num_reference_rows"] else "t2i"
    return bool(engine["fixtures"][name]["task"] == task)


def pl_digest(layout: Any) -> str:
    from rl_engine.models.minimax_h3_image import packed_layout as pl

    return pl.layout_digest(layout)


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    base = float(b.double().norm())
    err = float((a.double() - b.double()).norm())
    return err / base if base else err


def _observe_distance(observe: Any, i: int, req: dict, blob: dict, loop: Any) -> dict[str, Any]:
    """The engine's own DiT (``observe``) against the strict rollout, per step."""

    from rl_engine.validation.models import h3_image_trajectory as ht

    report, tensors = observe
    theirs_req = report["ranks"][0]["requests"][i]
    theirs = tensors[i]
    r = req["layout"]["num_reference_rows"]
    out: dict[str, Any] = {
        "same_start_rows": theirs_req["start_rows_sha256"] == req["start_rows_sha256"],
        "same_prompt_embeds": theirs_req["prompt_embeds_sha256"] == req["prompt_embeds_sha256"],
        "schedule_equal": [{k: s[k] for k in ht.SCHEDULE_KEYS} for s in theirs_req["step_records"]]
        == [{k: s[k] for k in ht.SCHEDULE_KEYS} for s in req["step_records"]],
        "first_drift": ht.first_record_drift(theirs_req["step_records"], req["step_records"]),
        "per_step": [],
    }
    steps = theirs.get("steps") or []
    mine = None
    if blob.get("steps"):
        mine = blob["steps"]
    for k, step in enumerate(steps):
        if mine is None:
            break
        v_a, v_b = step["velocity"], mine[k]["velocity"]
        x_a, x_b = step["rows"], mine[k]["rows"]
        out["per_step"].append(
            {
                "step": k,
                "velocity_target_rel_l2": _relative(v_a[r:], v_b[r:]),
                "velocity_target_max_abs": float((v_a[r:] - v_b[r:]).abs().max()),
                "latent_rel_l2": _relative(x_a[r:], x_b[r:]),
                "latent_max_abs": float((x_a[r:] - x_b[r:]).abs().max()),
            }
        )
    return out


# --- compare --------------------------------------------------------------------------------------


def _drift(ours: torch.Tensor, theirs: torch.Tensor) -> dict[str, Any]:
    """Bitwise, relative L2, max abs and the first differing row of two row tensors."""

    if ours.shape != theirs.shape or ours.dtype != theirs.dtype:
        return {"shape": [list(ours.shape), list(theirs.shape)], "dtype": [str(ours.dtype)]}
    diff = ours.double() - theirs.double()
    rows = (diff != 0).reshape(diff.shape[0], -1).any(dim=1).nonzero().flatten()
    return {
        "bitwise": not rows.numel(),
        "rel_l2": _relative(ours, theirs),
        "max_abs": float(diff.abs().max()) if diff.numel() else 0.0,
        "rows_differ": int(rows.numel()),
        "rows": int(diff.shape[0]),
        "first_row": int(rows[0]) if rows.numel() else None,
    }


def _value_drift(directory: Path, name: str, blob: dict, req: dict) -> dict[str, Any]:
    """The engine's text states and start rows against ``h3_image_step.py capture`` (the
    stack's text contract and reference conditioning) of the same fixture, by value."""

    from safetensors.torch import load_file

    path = directory / f"{name}.inputs.safetensors"
    if not path.is_file():
        return {"stack_inputs": "missing"}
    stack = load_file(str(path))
    r = req["layout"]["num_reference_rows"]
    rows, theirs = blob["start_rows"], stack["image_rows.0"]
    out = {
        "text_token_tags": bool(torch.equal(blob["text_tags"], stack["text_token_tags"])),
        "prompt_embeds": _drift(blob["prompt_embeds"], stack["prompt_embeds"][0]),
        "target_noise_rows": _drift(rows[r:], theirs[r:]),
    }
    if r:
        out["reference_rows"] = _drift(rows[:r], theirs[:r])
    return out


def _stage(artifact: dict, name: str) -> dict:
    return next(s for s in artifact["stages"] if s["stage"] == name)


def _compare(args: argparse.Namespace) -> int:
    from rl_engine.validation.models import h3_image_trajectory as ht

    engine = json.loads((args.engine / "engine.json").read_text())
    lead = engine["ranks"][0]
    tensors = (
        torch.load(args.engine / "tensors.pt", weights_only=False)
        if args.stack_inputs is not None
        else None
    )
    out: dict[str, Any] = {"stage": "compare", "against": "ws1_full strict chain", "fixtures": {}}
    for i, name in enumerate(engine["order"]):
        found = [
            d / f"{name}.strict.json" for d in args.stack if (d / f"{name}.strict.json").is_file()
        ]
        path = found[0] if found else None
        if path is None:
            out["fixtures"][name] = {"stack_artifact": "missing"}
            continue
        stack = json.loads(path.read_text())
        inputs = stack["trajectory"]["inputs"]
        req = lead["requests"][i]
        lay = req["layout"]
        text = _stage(stack, "text_conditions")["tensors"]
        cond = _stage(stack, "reference_conditioning")["tensors"]
        drift = ht.first_record_drift(req["step_records"], ht.chain_records(stack))
        out["fixtures"][name] = {
            "task_matches": _task_matches(engine, name, req),
            "token_tags": lay["token_tags_sha256"] == inputs["presentation"]["token_tags_sha256"],
            "num_text_tokens": lay["num_text_tokens"] == inputs["presentation"]["num_text_tokens"],
            "layout": all(
                lay[k] == inputs["layout"][k]
                for k in (
                    "sequence_length",
                    "num_reference_rows",
                    "position_sha256_fp64",
                    "image_indices_sha256",
                    "text_indices_sha256",
                )
            ),
            "prompt_embeds": req["prompt_embeds_sha256"] == text.get("prompt_embeds"),
            "start_image_rows": req["start_rows_sha256"] == cond.get("image_rows"),
            "schedule": [{k: s[k] for k in ht.SCHEDULE_KEYS} for s in req["step_records"]]
            == ht.schedule_records(stack),
            "step_records_first_drift": drift,
            "final_latent": req["final_rows_sha256"]
            == _stage(stack, "denoise")["tensors"]["final_image_rows"],
            "output_bytes": engine["fixtures"][name]["output_sha256"]
            == stack["trajectory"]["decoded"]["sha256"],
        }
        if args.stack_inputs is not None:
            out["fixtures"][name]["values"] = _value_drift(args.stack_inputs, name, tensors[i], req)
        print(name, json.dumps(out["fixtures"][name]), flush=True)
    _write(args.out / "compare.json", out)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("engine", "replay", "compare"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixtures", default=DEFAULT_FIXTURES)
    parser.add_argument("--mode", choices=("strict", "observe"), default="strict")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ulysses", type=int, default=1)
    parser.add_argument("--ring", type=int, default=1)
    parser.add_argument("--text-encoder-tp", type=int, default=1)
    parser.add_argument("--keep-steps", action="store_true")
    parser.add_argument("--init-timeout", type=int, default=1800)
    parser.add_argument("--engine", type=Path, help="replay / compare: an engine stage's --out")
    parser.add_argument("--observe", type=Path, help="replay: an observe engine stage's --out")
    parser.add_argument("--stack", type=Path, nargs="+", help="compare: ws1_full run directories")
    parser.add_argument(
        "--stack-inputs", type=Path, help="compare: an h3_image_step.py capture --out directory"
    )
    parser.add_argument(
        "--grid",
        choices=("ws1", "canonical"),
        default="ws1",
        help="replay: StrictImageTransformer (ws1) or ParallelImageTransformer on Grid(1, 1)",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "engine":
        return asyncio.run(_engine(args))
    if args.stage == "replay":
        return _replay(args)
    return _compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
