#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Released-weight evidence for RFC #738 ``h3_image_training_adapter``.

    PYTHONPATH=<checkout> python tools/validation/models/h3_image_training_adapter.py \
        --root <MiniMax-H3-Image> --text-encoder-root <MiniMax-H3 checkpoint> --out <DIR> \
        [--fixtures t2i_upscaled,edit_two_refs] [--train-steps t2i_upscaled=0-5,edit_two_refs=0,5] \
        [--loop-fixtures t2i_upscaled] [--bypass-step 2]

One GPU. Phase 1 runs the text contract on the released Qwen3-VL and frees it (as
``h3_image_trajectory.py``). Phase 2 loads the VAE and the transformer; per fixture:

* **rollout**: ``full_chain.run_chain`` with the strict transformer and the Triton velocity step
  (six calls, heads 0..5, edit reference rows fixed);
* **provider**: ``ImageTrainingProvider.from_chain`` on that run;
* **replay**: the provider's step inputs through the strict transformer at all six steps, each
  velocity's digest against the rollout record;
* **training**: a checkpointed ``training_step`` through the provider at the fixture's training
  steps. Its forward must be the rollout velocity, the step's head is the only head with
  gradients, and every gradient is finite and nonzero;
* **refusals**: a mismatched step, layout, timestep table and conditioning (edit), prompt and image
  rows (one ulp), head (heads ``k`` and ``k + 1`` swapped) and sigma (grid point 3 moved by
  0.1 %, as a schedule and as a head bank), each refused with its field before any model call;
* **bypass**: the refused head, layout, timestep table and conditioning (redrawn reference rows)
  run anyway, straight through the transformer, at ``--bypass-step``. The velocity distance says
  what each refusal keeps out of training; one-ulp changes are reported too;
* **state**: ``state_dict`` through ``torch.save`` / ``torch.load`` and back, with replays of steps
  0 and 5;
* **loop** (``--loop-fixtures``): the provider from ``run_loop`` on the chain's start equals the
  chain's.

Writes ``summary.json`` and ``<fixture>.provider.json`` (no paths). Exit 1 if a check fails.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import gc
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch

from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import trajectory as tj
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_training as htr
from rl_engine.validation.models import h3_image_trajectory as ht

DEFAULT_FIXTURES = "t2i_upscaled,edit_two_refs"
DEFAULT_TRAIN = "t2i_upscaled=0-5,edit_two_refs=0,5"


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAJ = _tool("h3_image_trajectory")
STEP_TOOL = TRAJ.STEP_TOOL
_timed = STEP_TOOL._timed


def _train_steps(spec: str) -> dict[str, list[int]]:
    """``"a=0-5,b=0,5"`` -> ``{"a": [0..5], "b": [0, 5]}``."""

    out: dict[str, list[int]] = {}
    name = None
    for part in spec.split(","):
        if "=" in part:
            name, part = part.split("=", 1)
        if name is None or not part:
            continue
        lo, _, hi = part.partition("-")
        out.setdefault(name, []).extend(range(int(lo), int(hi or lo) + 1))
    return out


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().cpu(), b.double().cpu()
    norm = float(b.norm())
    return float((a - b).norm()) / norm if norm else float((a - b).norm())


def _swapped(heads: ph.PDDHeads, k: int) -> ph.PDDHeads:
    order = list(range(ph.NUM_HEADS))
    order[k], order[k + 1] = order[k + 1], order[k]
    return ph.PDDHeads(
        [heads.weights[i] for i in order], [heads.biases[i] for i in order], sealed=False
    )


def _ulp(t: torch.Tensor, index: tuple[int, ...]) -> torch.Tensor:
    out = t.clone()
    out[index] = torch.nextafter(out[index], torch.full_like(out[index], float("inf")))
    return out


def _with(inputs: hs.StepInputs, **changes: Any) -> hs.StepInputs:
    names = ("image_rows", "prompt_embeds", "layout", "unique_timesteps", "timestep_indices")
    return hs.StepInputs(**{**{n: getattr(inputs, n) for n in names + ("step",)}, **changes})


def _mismatches(provider: htr.ImageTrainingProvider, k: int) -> dict[str, hs.StepInputs]:
    """One changed input per field, as a trainer would bring it (its own step inputs)."""

    inputs, layout = provider[k].inputs, provider[k].inputs.layout
    r = layout.num_reference_rows
    out = {"step": provider[k + 1].inputs}
    if len(layout.reference_grids) > 1:  # the references in the other order: same row counts
        tags = layout.token_tags[layout.text_indices]
        other = pl.build_layout(tags, layout.reference_grids[::-1], layout.target_grid)
        out["layout"] = _with(inputs, layout=other)
    else:  # a fully consistent permutation: the same request (I-C3), another artifact
        order = torch.randperm(layout.sequence_length, generator=torch.Generator().manual_seed(4))
        out["layout"] = hs.permute_inputs(inputs, order)
    if r:  # a T2I table has one value already
        shared = dataclasses.replace(layout, num_reference_rows=0)
        unique, indices = ps.row_timestep_table(shared, ps.released_schedule().timesteps[k])
        out["timestep_table"] = _with(inputs, unique_timesteps=unique, timestep_indices=indices)
        out["conditioning"] = _with(inputs, image_rows=_ulp(inputs.image_rows, (0, 1, 3)))
    out["prompt_embeds"] = _with(inputs, prompt_embeds=_ulp(inputs.prompt_embeds, (0, 2, 5)))
    out["image_rows"] = _with(inputs, image_rows=_ulp(inputs.image_rows, (0, r + 1, 5)))
    return out


def _refusals(ctx: Any, provider: htr.ImageTrainingProvider, k: int) -> dict[str, Any]:
    """Each mismatch through ``check``; refused with the expected field, before any model call."""

    out: dict[str, Any] = {}

    def refused(name: str, expected: str, call: Any) -> None:
        try:
            call()
        except htr.RolloutMismatch as exc:
            row = {"refused": True, "field": exc.field, "step": exc.step, "message": str(exc)}
        else:
            row = {"refused": False}
        row["ok"] = row["refused"] and row.get("field") == expected
        out[name] = row

    for name, bad in _mismatches(provider, k).items():
        refused(name, name, functools.partial(provider.check, k, inputs=bad))
    refused("head", "head", functools.partial(provider.check, k, heads=_swapped(ctx.heads, k)))
    grid = ps.config_sigmas()
    grid[3] *= 1.001
    other = ps.build_schedule(grid)
    refused("sigma", "sigma", functools.partial(provider.check, 3, schedule=other))
    bank = ph.PDDHeads(ctx.heads.weights, ctx.heads.biases, sealed=False, schedule=other)
    refused(
        "sigma_head_bank",
        "sigma",
        functools.partial(provider.check, 2, heads=bank, same_weights=False),
    )
    return out


def _bypass(ctx: Any, provider: htr.ImageTrainingProvider, k: int) -> dict[str, Any]:
    """Refused artifacts run anyway, straight through the transformer: the velocity distance.

    ``gated`` cases must change the velocity. Reported only: a T2I permutation (the same request,
    I-C3) and one-ulp changes, which the BF16 body can round away (the update would still see
    them, which is why the provider refuses them by digest).
    """

    ref = provider[k]
    r = provider.layout.num_reference_rows
    rollout = provider.forward(ctx.strict, k)
    bad = _mismatches(provider, k)
    runs: dict[str, tuple[Any, hs.StepInputs, bool]] = {
        "head": (
            hs.StrictImageTransformer(
                ctx.strict.weights, _swapped(ctx.heads, k), require_attention_row=True
            ),
            ref.inputs,
            True,
        ),
        "layout": (ctx.strict, bad["layout"], r > 0),
        "image_rows_ulp": (ctx.strict, bad["image_rows"], False),
    }
    if r:
        redrawn = ref.inputs.image_rows.clone()
        g = torch.Generator().manual_seed(7)
        redrawn[:, :r] = torch.randn(redrawn[:, :r].shape, generator=g)
        runs["timestep_table"] = (ctx.strict, bad["timestep_table"], True)
        runs["conditioning_redrawn"] = (ctx.strict, _with(ref.inputs, image_rows=redrawn), True)
        runs["conditioning_ulp"] = (ctx.strict, bad["conditioning"], False)
    cases: dict[str, Any] = {}
    for name, (model, inputs, gated) in runs.items():
        with torch.no_grad():
            velocity, seconds = _timed(functools.partial(model, inputs))
        row = {
            "gated": gated,
            "velocity_bitwise_to_rollout": tj.tensor_digest(velocity)
            == ref.record["velocity_sha256"],
            "generated_rel_l2": _relative(velocity[:, r:], rollout[:, r:]),
            "seconds": round(seconds, 1),
        }
        if r:
            row["reference_rel_l2"] = _relative(velocity[:, :r], rollout[:, :r])
        cases[name] = row
        del velocity
    return {
        "step": k,
        "cases": cases,
        "ok": not any(c["velocity_bitwise_to_rollout"] for c in cases.values() if c["gated"]),
    }


def _training(ctx: Any, provider: htr.ImageTrainingProvider, k: int) -> dict[str, Any]:
    g = torch.Generator().manual_seed(11)
    rows = provider[k].inputs.image_rows.shape[1]
    upstream = torch.randn((1, rows, ph.HEAD_WIDTH), generator=g)
    torch.cuda.reset_peak_memory_stats()
    run, seconds = _timed(
        lambda: provider.training_step(
            ctx.strict, k, STEP_TOOL.TRAINABLE, upstream, checkpoint_blocks=True
        )
    )
    grads = run["grads"]
    other = [n for n in grads if n.startswith("pdd_proj_out.") and f".{k}." not in n]
    used = {n: v for n, v in grads.items() if n not in other}
    out = {
        "head": run["head"]["head"],
        "forward_matches_rollout": run["forward_matches_rollout"],
        "other_heads_have_no_gradient": all(grads[n] is None for n in other),
        "finite_and_nonzero": {
            n: bool(torch.isfinite(v).all()) and bool((v != 0).any()) for n, v in used.items()
        },
        "gradient_norms": {n: float(v.double().norm()) for n, v in used.items()},
        "context_sha256": run["context"]["sha256"],
        "seconds": round(seconds, 1),
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
    }
    out["ok"] = (
        out["head"] == k
        and out["forward_matches_rollout"]
        and out["other_heads_have_no_gradient"]
        and all(out["finite_and_nonzero"].values())
    )
    return out


def _state(ctx: Any, provider: htr.ImageTrainingProvider, tmp: Path) -> dict[str, Any]:
    path = tmp / "provider.pt"
    torch.save(provider.state_dict(), path)
    size = path.stat().st_size
    again = htr.ImageTrainingProvider.from_state_dict(torch.load(path, weights_only=True))
    path.unlink()
    replay = again.replay(ctx.strict, steps=[0, 5])
    return {
        "bytes": size,
        "artifact_equal": again.artifact() == provider.artifact(),
        "replay_bitwise": [s["bitwise"] for s in replay],
        "ok": again.artifact() == provider.artifact() and all(s["bitwise"] for s in replay),
    }


def _loop(ctx: Any, provider: htr.ImageTrainingProvider, run: Any, text: Any) -> dict[str, Any]:
    start = ht.chain_start(run, text)
    loop, seconds = _timed(
        lambda: ht.run_loop(ctx.strict, start, sampler=TRAJ._sampler, keep_inputs=True)
    )
    looped = htr.ImageTrainingProvider.from_loop(start, loop, ctx.heads)
    same = [
        a.artifact()["inputs"] == b.artifact()["inputs"]
        and a.head == b.head
        and all(a.record[key] == b.record[key] for key in ht.RECORD_KEYS)
        for a, b in zip(provider, looped)
    ]
    return {"steps_equal": same, "seconds": round(seconds, 1), "ok": all(same)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--text-encoder-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fixtures", default=DEFAULT_FIXTURES)
    parser.add_argument("--train-steps", default=DEFAULT_TRAIN)
    parser.add_argument("--loop-fixtures", default="t2i_upscaled")
    parser.add_argument("--bypass-step", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))

    fixtures = STEP_TOOL._chain_fixtures(args.root)
    names = args.fixtures.split(",")
    train = _train_steps(args.train_steps)
    loops = set(filter(None, args.loop_fixtures.split(",")))
    texts = TRAJ._texts(args, fixtures, names)
    ctx = TRAJ._Context(args)
    summary: dict[str, Any] = {
        "schema": "rlkernel.h3_image.training_adapter_evidence.v1",
        "contract_id": htr.CONTRACT_ID,
        "rfc_row": htr.RFC_ROW,
        "environment": STEP_TOOL._environment(),
        "heads_released": ctx.heads.digests == ph.released_digests(),
        "sampler": TRAJ._sampler().provenance(),
        "trainable": list(STEP_TOOL.TRAINABLE),
        "fixtures": {},
    }
    ok = bool(summary["heads_released"])
    for name in names:
        request = fixtures[name]["request"]
        prepared, text = texts[name]
        run, rollout = TRAJ._strict_chain(ctx, request, prepared, text, f"{name}:rollout")
        provider, seconds = _timed(
            functools.partial(htr.ImageTrainingProvider.from_chain, run, text, ctx.heads)
        )
        replay, replay_seconds = _timed(functools.partial(provider.replay, ctx.strict))
        row: dict[str, Any] = {
            "task": request.task,
            "size": [request.height, request.width],
            "sequence_length": provider.layout.sequence_length,
            "num_reference_rows": provider.layout.num_reference_rows,
            "rollout": rollout,
            "provider_seconds": round(seconds, 2),
            "replay": replay,
            "replay_seconds": round(replay_seconds, 1),
            "replay_ok": all(s["bitwise"] and s["generated_bitwise"] for s in replay),
            "training": {str(k): _training(ctx, provider, k) for k in train.get(name, [])},
            "refusals": _refusals(ctx, provider, args.bypass_step),
            "bypass": _bypass(ctx, provider, args.bypass_step),
            "state": _state(ctx, provider, tmp),
        }
        if name in loops:
            row["loop"] = _loop(ctx, provider, run, text)
        row["ok"] = (
            rollout["denoiser"]["six_in_order"]
            and rollout["fixed_reference_rows"]["fixed"] in (True, None)
            and row["replay_ok"]
            and all(t["ok"] for t in row["training"].values())
            and all(v["ok"] for v in row["refusals"].values())
            and row["bypass"]["ok"]
            and row["state"]["ok"]
            and row.get("loop", {"ok": True})["ok"]
        )
        ok &= row["ok"]
        artifact = provider.artifact()
        (args.out / f"{name}.provider.json").write_text(json.dumps(artifact, indent=1) + "\n")
        summary["fixtures"][name] = row
        summary["ok"] = ok
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        print(name, "ok", row["ok"], "replay", row["replay_ok"], flush=True)
        del run, provider
        gc.collect()
        torch.cuda.empty_cache()
    tmp.rmdir()
    print("ok", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
