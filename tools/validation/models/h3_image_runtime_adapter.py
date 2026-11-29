#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Released-weight evidence for RFC #738 ``h3_image_runtime_adapter_diffusers``.

    PYTHONPATH=<checkout> python tools/validation/models/h3_image_runtime_adapter.py \
        --root <MiniMax-H3-Image> --text-encoder-root <MiniMax-H3 checkpoint> --out <DIR> \
        [--fixtures t2i_upscaled,edit_two_refs] [--audit t2i_upscaled]

One GPU. Phase 1 runs the released Qwen3-VL once per fixture through the RL-Kernel text contract
and through the pinned Diffusers text step, then frees it. Phase 2 loads the released VAE,
transformer and scheduler and runs, per fixture:

* ``R/R``: ``full_chain.run_chain`` with the contract text, the strict transformer of
  ``ws1_full_h3_image_*`` (every call traced node by node) and the Triton velocity step: the
  stack's strict chain.
* ``P/R``: the pinned modular pipeline, block by block (``full_chain.run_diffusers``), with the
  Diffusers text and :class:`H3ImageDiffusersAdapter` in ``strict`` mode bound around it, node
  digests on. Gate: every stage, every step record and every node digest of every call equal to
  ``R/R``; no submodule of the released forward ran; heads and updates 0..5 in order.
* ``P/P``: the pinned pipeline unbound, and again with the adapter in ``off`` mode: the two are
  equal, and the adapter is a no-op when it is off.
* ``audit`` (fixtures in ``--audit``): the adapter in ``audit`` mode binds (nothing is missing on
  this build), and its run equals the ``strict`` one.

Writes ``summary.json`` and ``<fixture>.<arm>.json`` artifacts (no paths). Exit 1 if a check fails.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
from typing import Any

import torch

from rl_engine.models.minimax_h3_image import full_chain as fc
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import runtime as rt
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_trajectory as ht

DEFAULT_FIXTURES = "t2i_upscaled,edit_two_refs"


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP_TOOL = _tool("h3_image_step")
_timed = STEP_TOOL._timed


class TracingDenoiser:
    """The strict denoiser of ``ws1_full_h3_image_*``, keeping every call's node digests."""

    backend_id = hs.StrictImageDenoiser.backend_id

    def __init__(self, strict: hs.StrictImageTransformer) -> None:
        self.strict = strict
        self.traces: list[hs.StepTrace] = []

    def __call__(self, image_rows, prompt_embeds, layout, unique_timesteps, timestep_indices, step):
        inputs = hs.StepInputs(
            image_rows[None], prompt_embeds, layout, unique_timesteps, timestep_indices, step
        )
        trace = hs.StepTrace()
        with torch.no_grad():
            velocity = self.strict(inputs, trace=trace)
        self.traces.append(trace)
        return velocity


def _texts(args: argparse.Namespace, fixtures: dict[str, Any], names: list[str]) -> dict:
    from transformers import AutoProcessor, AutoTokenizer

    from rl_engine.models.minimax_h3 import qwen3vl_text as q
    from rl_engine.models.minimax_h3_image import text_presentation as tp

    tokenizer = AutoTokenizer.from_pretrained(str(args.root / "tokenizer"))
    processor = AutoProcessor.from_pretrained(str(args.root / "processor"))
    tp.verify_presentation_files(args.root)
    full, _ = q.load_release_text_encoder(
        args.text_encoder_root / "text_encoder",
        device=torch.device("cuda"),
        num_layers=q.RELEASE_NUM_LAYERS,
    )
    encoder = q.Qwen3VLLayer50Encoder(full)
    resize_pipe = fc.diffusers_pipeline()
    out = {}
    for name in names:
        request = fixtures[name]["request"]
        prepared = [fc.prepare_reference(r) for r in request.references]
        vision = fc.diffusers_resize(resize_pipe, request)[1] if request.references else None
        ours = fc.contract_text(request, prepared, encoder, tokenizer, processor)
        theirs = fc.diffusers_text(request, vision, full, tokenizer, processor)
        for text in (ours, theirs):
            text.prompt_embeds = text.prompt_embeds.cpu()
        out[name] = (prepared, ours, theirs)
        print(name, "text rows", len(ours.token_ids), flush=True)
    del encoder, full
    gc.collect()
    torch.cuda.empty_cache()
    return out


class _Context:
    def __init__(self, args: argparse.Namespace) -> None:
        from diffusers import AutoencoderKLMiniMaxH3Image
        from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

        from rl_engine.models.minimax_h3_image import image_vae as iv

        device = torch.device("cuda")
        self.root = args.root
        self.vae = iv.load_release_vae(
            AutoencoderKLMiniMaxH3Image, args.root / "vae_diffusers", device
        )
        self.contract = iv.ImageVAEContract(self.vae)
        self.model = STEP_TOOL._transformer(args.root, device)
        self.heads = ph.from_diffusers(self.model)
        self.strict = hs.StrictImageTransformer(
            dict(self.model.named_parameters()), self.heads, require_attention_row=True
        )
        self._scheduler_cls = MiniMaxH3Scheduler

    def pipe(self) -> Any:
        scheduler = self._scheduler_cls.from_pretrained(str(self.root / "scheduler"))
        return fc.diffusers_pipeline(vae=self.vae, transformer=self.model, scheduler=scheduler)

    def strict_chain(self, request, prepared, text, label):
        from rl_engine.backends.shared.triton.flow.velocity_step import H3ImageVelocityStepTritonOp
        from rl_engine.models.minimax_h3_image import velocity_step as vs

        tracing = TracingDenoiser(self.strict)
        run = fc.run_chain(
            request,
            text,
            vae_contract=self.contract,
            denoiser=tracing,
            device=torch.device("cuda"),
            sampler=vs.ImageVelocitySampler(op=H3ImageVelocityStepTritonOp(), device="cuda"),
            prepared=prepared,
            label=label,
        )
        return run, tracing

    def adapted(self, request, text, mode, label, *, node_digests=False, keep_tensors=False):
        pipe = self.pipe()
        adapter = rt.H3ImageDiffusersAdapter(pipe, mode, node_digests=node_digests)
        with adapter.active():
            run = fc.run_diffusers(request, text, pipe, label=label, keep_tensors=keep_tensors)
        return run, adapter.report()


def _trajectory(run: fc.ChainRun) -> dict[str, Any]:
    t = run.artifact["trajectory"]
    return {
        "final_latent_sha256": t["final_latent_sha256"],
        "decoded_sha256": t["decoded"]["sha256"],
        "artifact_sha256": run.artifact["artifact_sha256"],
    }


def _same_run(lhs: fc.ChainRun, rhs: fc.ChainRun) -> bool:
    """Equal stages and trajectory (the artifacts differ in their label only)."""

    report = fc.compare(lhs.artifact, rhs.artifact)
    return bool(
        report["gate"]
        and report["secondary_equal"]
        and report["trajectory_first_drift"] is None
        and torch.equal(lhs.output, rhs.output)
    )


def _write(out: Path, name: str, arm: str, payload: Any) -> None:
    (out / f"{name}.{arm}.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def _fixture(ctx: _Context, name: str, fixture: dict, texts: tuple, audit: bool, out: Path):
    request = fixture["request"]
    prepared, ours, theirs = texts
    row: dict[str, Any] = {"source": fixture["source"], "task": request.task}

    torch.cuda.reset_peak_memory_stats()
    (rr, tracing), seconds = _timed(
        lambda: ctx.strict_chain(request, prepared, ours, f"{name}:R/R")
    )
    traj = rr.artifact["trajectory"]
    row.update(
        size=[request.height, request.width],
        canvas=traj["inputs"]["canvas"]["canvas"],
        sequence_length=traj["inputs"]["layout"]["sequence_length"],
        num_reference_rows=traj["inputs"]["layout"]["num_reference_rows"],
    )
    row["R/R"] = {**_trajectory(rr), "seconds": round(seconds, 1)}
    _write(out, name, "R-R", rr.artifact)

    (pr, report), seconds = _timed(
        lambda: ctx.adapted(
            request, theirs, "strict", f"{name}:P/R", node_digests=True, keep_tensors=True
        )
    )
    compared = fc.compare(rr.artifact, pr.artifact)
    calls = report["transformer"]["calls"]
    nodes_equal = [c["node_sha256"] == t.digests for c, t in zip(calls, tracing.traces)]
    row["P/R"] = {
        **_trajectory(pr),
        "seconds": round(seconds, 1),
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        "gate": compared["gate"],
        "secondary_equal": compared["secondary_equal"],
        "first_drift": compared["first_drift"],
        "trajectory_first_drift": compared["trajectory_first_drift"],
        "stages_equal": {s: v["equal"] for s, v in compared["stages"].items()},
        "output_equal": torch.equal(rr.output, pr.output),
        "calls": len(calls),
        "nodes_per_call": sorted({len(c["nodes"]) for c in calls}),
        "node_digests_equal_per_call": nodes_equal,
        "node_order_equal": [c["nodes"] for c in calls] == [t.order for t in tracing.traces],
        "readback_ok": rt.readback_ok(report),
        "provider_module_calls": report["transformer"]["provider_module_calls"],
        "heads": [c["head"]["head"] for c in calls],
        "head_digests_released": all(
            (c["head"]["weight_sha256"], c["head"]["bias_sha256"])
            == ph.released_digests()[c["head"]["head"]]
            for c in calls
        ),
        "updates": [
            {k: u[k] for k in ("step", "sigma", "sigma_next", "backend")}
            for u in report["scheduler"]["updates"]
        ],
        "vae_calls": [
            {"kind": c["kind"], "pixels": c["pixels"], "tiling": c["tiling"]["mode"]}
            for c in report["vae"]["calls"]
        ],
        "vae_runtime": report["vae"]["calls"][0]["runtime"] if report["vae"]["calls"] else None,
    }
    for c in report["transformer"]["calls"]:
        c.pop("node_sha256", None)  # the per-call equality above is the record kept
    _write(out, name, "P-R.readback", report)
    _write(out, name, "P-R", pr.artifact)
    del rr, tracing

    plain, seconds = _timed(
        lambda: fc.run_diffusers(request, theirs, ctx.pipe(), label="P/P", keep_tensors=True)
    )
    off, off_report = ctx.adapted(request, theirs, "off", "P/P", keep_tensors=True)
    r = row["num_reference_rows"]
    row["P/P"] = {
        **_trajectory(plain),
        "seconds": round(seconds, 1),
        "strict_vs_pinned": {
            "per_step": ht.trajectory_distance(pr.tensors, plain.tensors, r),
            "output_psnr_db": ht.psnr(pr.output, plain.output),
        },
        "off_equal_to_unbound": off.artifact == plain.artifact,
        "off_bound": off_report["bound"],
        "strict_trajectory_differs": plain.artifact["trajectory"] != pr.artifact["trajectory"],
    }
    del plain, off
    if audit:
        (au, au_report), seconds = _timed(lambda: ctx.adapted(request, theirs, "audit", "P/R"))
        row["audit"] = {
            "seconds": round(seconds, 1),
            "bound": au_report["bound"],
            "fell_back": au_report["fell_back"],
            "equal_to_strict": _same_run(au, pr),
            "readback_ok": rt.readback_ok(au_report),
        }
        del au
    p = row["P/R"]
    row["ok"] = bool(
        p["gate"]
        and p["secondary_equal"]
        and p["trajectory_first_drift"] is None
        and p["output_equal"]
        and p["calls"] == ph.NUM_HEADS
        and all(p["node_digests_equal_per_call"])
        and p["node_order_equal"]
        and p["readback_ok"]
        and p["provider_module_calls"] == 0
        and p["heads"] == list(range(ph.NUM_HEADS))
        and p["head_digests_released"]
        and row["P/P"]["off_equal_to_unbound"]
        and not row["P/P"]["off_bound"]
        and (not audit or (row["audit"]["equal_to_strict"] and row["audit"]["readback_ok"]))
    )
    del pr
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--text-encoder-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fixtures", default=DEFAULT_FIXTURES)
    parser.add_argument("--audit", default="t2i_upscaled")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    fixtures = STEP_TOOL._chain_fixtures(args.root)
    names = args.fixtures.split(",")
    audit = set(args.audit.split(",")) if args.audit else set()
    texts = _texts(args, fixtures, names)
    ctx = _Context(args)
    summary: dict[str, Any] = {
        "schema": "rlkernel.h3_image.runtime_adapter_evidence.v1",
        "contract": rt.CONTRACT,
        "environment": STEP_TOOL._environment(),
        "heads_released": ctx.heads.digests == ph.released_digests(),
        "bindings": ctx.strict.bindings,
        "binding_counts": {},
        "fixtures": {},
    }
    for b in ctx.strict.bindings.values():
        counts = summary["binding_counts"]
        counts[b["status"]] = counts.get(b["status"], 0) + 1
    ok = bool(summary["heads_released"])
    for name in names:
        row = _fixture(ctx, name, fixtures[name], texts[name], name in audit, args.out)
        ok &= row["ok"]
        summary["fixtures"][name] = row
        summary["ok"] = ok
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        print(name, "ok", row["ok"], row["R/R"]["seconds"], row["P/R"]["seconds"], flush=True)
    print("ok", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
