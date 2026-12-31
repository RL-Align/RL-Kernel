#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Released-weight evidence for RFC #738 ``h3_image_ablation_overlay``.

    PYTHONPATH=<checkout> python tools/validation/models/h3_image_ablation.py text \
        --root <MiniMax-H3-Image> --text-encoder-root <MiniMax-H3 checkpoint> --out <DIR>
    PYTHONPATH=<checkout> python tools/validation/models/h3_image_ablation.py run \
        --root <MiniMax-H3-Image> --out <DIR> [--fixtures t2i_upscaled,edit_two_refs] \
        [--arms all|I5:round64,...] [--shard K/N] [--chain] [--no-trace]
    python tools/validation/models/h3_image_ablation.py merge --out <DIR>

* ``text`` (one GPU): the released Qwen3-VL encodes, per fixture, the strict presentation and
  the presentations the text arms need (I19 truncation to 64 tokens and the edit presentation
  without labels, I23 the T2I presentation of an edit prompt, I24 a rewritten prompt), saved
  under ``<DIR>/texts``.
* ``run`` (one GPU per process): the VAE, the Diffusers transformer (whose tensors the strict
  transformer reads) and the strict transformer. Per fixture the overlay's strict run, then
  every arm of this shard: a guard arm runs the strict check it must be refused by; a run arm
  runs the chain under the ablation and is compared with the strict run (changed checkpoints,
  first drift, per-step distance, decoded distance, refusing guards), and the first differing
  step is rerun on the strict transformer with a node trace on both sides
  (``h3_image_step.first_drift``: first operator, packed row and row group). ``--chain`` also
  runs ``full_chain.run_chain`` with the strict transformer and checks the overlay's strict run
  against it bit for bit (A0). Writes ``<DIR>/<fixture>/<row>_<arm>.json`` and the output PNG.
  An arm that fails for any reason other than a declared strict refusal is recorded as
  ``error`` and fails the process; the other arms still run.
* ``merge``: every shard's rows into ``<DIR>/summary.json`` (no paths). Fails when a shard or a
  ``--fixtures`` fixture is missing, when the shards ran different environments or registries,
  when the shards of a fixture were cut from different ordered ``--arms`` lists or only some ran
  ``--no-trace``, or when a selected arm has no row. Shard files that do not record their
  selection are refused: rerun them.

Fixtures are ``h3_image_full_chain.py``'s.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import torch

from rl_engine.models.minimax_h3_image import full_chain as fc
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.validation.models import h3_image_ablation as ab
from rl_engine.validation.models import h3_image_step as hs

DEFAULT_FIXTURES = "t2i_upscaled,edit_two_refs"
REWRITE_SUFFIX = " Ultra-detailed, award-winning photograph, 8k resolution."
TEXT_VARIANTS = {
    "I19:truncate64": "truncate64",
    "I19:no_labels": "no_labels",
    "I23:edit_as_t2i": "as_t2i",
    "I24:rewrite": "rewrite",
}


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP_TOOL = _tool("h3_image_step")


def _sync() -> None:
    torch.cuda.synchronize()


# --- text --------------------------------------------------------------------------------------


def _no_labels(tp: Any, presentation: Any) -> Any:
    """The edit presentation with the ``Picture i:`` label segments removed."""

    ids: list[int] = []
    tags: list[int] = []
    segments = []
    for seg in presentation.segments:
        if seg.kind == tp.LABEL:
            continue
        rows = slice(seg.start, seg.start + seg.length)
        segments.append(dataclasses.replace(seg, start=len(ids)))
        ids += presentation.token_ids[rows]
        tags += presentation.token_tags[rows]
    return dataclasses.replace(
        presentation, token_ids=tuple(ids), token_tags=tuple(tags), segments=tuple(segments)
    )


def _save_text(path: Path, text: fc.TextConditions, extra: dict[str, Any]) -> dict[str, Any]:
    meta = {
        "prompt_sha256": text.presentation_block()["prompt_sha256"],
        "num_text_tokens": len(text.token_ids),
        **extra,
    }
    torch.save(
        {
            "prompt": text.prompt,
            "token_ids": list(text.token_ids),
            "prompt_embeds": text.prompt_embeds.cpu(),
            "text_token_tags": text.text_token_tags.cpu(),
            "provenance": dict(text.provenance),
            "meta": meta,
        },
        path,
    )
    return meta


def _load_text(path: Path) -> fc.TextConditions:
    d = torch.load(path, weights_only=True)
    return fc.TextConditions(
        "contract",
        d["prompt"],
        list(d["token_ids"]),
        d["prompt_embeds"],
        d["text_token_tags"],
        provenance=d["provenance"],
    )


def text_phase(args: argparse.Namespace) -> int:
    from transformers import AutoProcessor, AutoTokenizer

    from rl_engine.models.minimax_h3 import qwen3vl_text as q
    from rl_engine.models.minimax_h3_image import text_presentation as tp

    out = args.out / "texts"
    out.mkdir(parents=True, exist_ok=True)
    fixtures = STEP_TOOL._chain_fixtures(args.root)
    tokenizer = AutoTokenizer.from_pretrained(str(args.root / "tokenizer"))
    processor = AutoProcessor.from_pretrained(str(args.root / "processor"))
    tp.verify_presentation_files(args.root)
    full, _ = q.load_release_text_encoder(
        args.text_encoder_root / "text_encoder",
        device=torch.device("cuda"),
        num_layers=q.RELEASE_NUM_LAYERS,
    )
    encoder = q.Qwen3VLLayer50Encoder(full)
    summary: dict[str, Any] = {}

    def conditions(prompt: str, presentation: Any, vision: Any, variant: str) -> fc.TextConditions:
        feature = tp.encode(encoder, presentation, vision or None)
        return fc.TextConditions(
            "contract",
            prompt,
            list(presentation.token_ids),
            feature.prompt_embeds,
            feature.text_token_tags,
            provenance={"contract_id": tp.CONTRACT_ID, "variant": variant},
        )

    for name in args.fixtures.split(","):
        request = fixtures[name]["request"]
        prepared = [fc.prepare_reference(r) for r in request.references]
        vision_images = [r.vision_image for r in prepared]
        rows: dict[str, Any] = {}

        def present(prompt: str, limit: int = tp.MAX_SEQUENCE_LENGTH, as_t2i: bool = False):
            if request.task == "t2i" or as_t2i:
                return tp.present_text2image(tokenizer, prompt, max_sequence_length=limit), None
            return tp.present_edit_from_images(
                tokenizer, processor, prompt, vision_images, max_sequence_length=limit
            )

        strict_p, vision = present(request.prompt)
        variants = {
            "strict": (request.prompt, strict_p, vision),
            "truncate64": (request.prompt, *present(request.prompt, 64)),
            "rewrite": (request.prompt + REWRITE_SUFFIX, *present(request.prompt + REWRITE_SUFFIX)),
        }
        if request.task == "edit":
            variants["no_labels"] = (request.prompt, _no_labels(tp, strict_p), vision)
            variants["as_t2i"] = (request.prompt, *present(request.prompt, as_t2i=True))
        for variant, (prompt, presentation, vis) in variants.items():
            text = conditions(prompt, presentation, vis, variant)
            rows[variant] = _save_text(
                out / f"{name}.{variant}.pt",
                text,
                {"presentation": presentation.summary()["token_ids_sha256"]},
            )
        summary[name] = rows
        print(name, json.dumps({k: v["num_text_tokens"] for k, v in rows.items()}), flush=True)
    (out / "texts.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return 0


# --- run ---------------------------------------------------------------------------------------


class _Context:
    def __init__(self, root: Path) -> None:
        from diffusers import AutoencoderKLMiniMaxH3Image

        from rl_engine.backends.shared.triton.flow.velocity_step import H3ImageVelocityStepTritonOp
        from rl_engine.models.minimax_h3_image import image_vae as iv
        from rl_engine.models.minimax_h3_image import velocity_step as vs

        device = torch.device("cuda")
        vae = iv.load_release_vae(AutoencoderKLMiniMaxH3Image, root / "vae_diffusers", device)
        self.model = STEP_TOOL._transformer(root, device)
        self.heads = ph.from_diffusers(self.model)
        self.strict = hs.StrictImageTransformer(
            dict(self.model.named_parameters()), self.heads, require_attention_row=True
        )
        self.ab = ab.AblationContext(
            vae_contract=iv.ImageVAEContract(vae),
            denoiser=hs.StrictImageDenoiser(self.strict),
            device=device,
            sampler_factory=lambda s: vs.ImageVelocitySampler(
                s, op=H3ImageVelocityStepTritonOp(), device=device
            ),
            strict=self.strict,
        )


def _timed(fn: Any) -> tuple[Any, float]:
    _sync()
    start = time.perf_counter()
    out = fn()
    _sync()
    return out, time.perf_counter() - start


def _save_png(tensor: torch.Tensor | None, path: Path) -> None:
    if tensor is None:
        return
    from PIL import Image

    Image.fromarray(tensor[0].permute(1, 2, 0).contiguous().numpy()).save(path)


def _trace_step(report: dict[str, Any]) -> int | None:
    """The step whose transformer call first differs (inputs or output), or ``None``."""

    first = report["first_drift"]
    if first is None:
        return None
    if first["stage"] == "denoise":
        return int(first["step"])
    if first["stage"] in ("unpack", "decode", "resize"):
        return None
    return 0


def _parse_shard(shard: str) -> tuple[int, int]:
    """``"K/N"`` with ``0 <= K < N``."""

    try:
        k, n = (int(v) for v in shard.split("/"))
    except ValueError:
        raise SystemExit(f"--shard is K/N, got {shard!r}") from None
    if not 0 <= k < n:
        raise SystemExit(f"--shard K/N needs 0 <= K < N, got {shard!r}")
    return k, n


def _shard(arms: list[Any], shard: str) -> list[Any]:
    k, n = _parse_shard(shard)
    return arms[k::n]


def _write_arm(fdir: Path, ablation: ab.ImageAblation, out: dict[str, Any]) -> None:
    (fdir / f"{ablation.row}_{ablation.arm}.json").write_text(
        json.dumps(out, indent=1, sort_keys=True, default=str) + "\n"
    )


def run_phase(args: argparse.Namespace) -> int:
    _parse_shard(args.shard)
    fixtures = STEP_TOOL._chain_fixtures(args.root)
    names = args.fixtures.split(",")
    texts_dir = args.out / "texts"
    ctx = _Context(args.root)
    env = STEP_TOOL._environment()
    shard_name = args.shard.replace("/", "of")
    ok = ctx.heads.digests == ph.released_digests()
    rows: dict[str, Any] = {}
    for name in names:
        request = fixtures[name]["request"]
        prepared = [fc.prepare_reference(r) for r in request.references]
        texts = {
            p.name.split(".")[1]: _load_text(p) for p in sorted(texts_dir.glob(f"{name}.*.pt"))
        }
        fdir = args.out / name
        fdir.mkdir(parents=True, exist_ok=True)
        strict, seconds = _timed(
            lambda: ab.run(request, texts["strict"], ctx.ab, prepared=prepared)
        )
        strict_row: dict[str, Any] = {
            "seconds": round(seconds, 1),
            "guards": strict.guards,
            "final_latent_sha256": strict.trajectory["final_latent_sha256"],
            "decoded_sha256": strict.trajectory["decoded"]["sha256"],
            "sequence_length": strict.layout.sequence_length,
            "num_reference_rows": strict.layout.num_reference_rows,
            "canvas": strict.trajectory["inputs"]["canvas"]["canvas"],
        }
        _save_png(strict.output, fdir / f"strict.{shard_name}.png")
        if args.chain:
            chain = fc.run_chain(
                request,
                texts["strict"],
                vae_contract=ctx.ab.vae_contract,
                denoiser=ctx.ab.denoiser,
                device=ctx.ab.device,
                sampler=ctx.ab.sampler(None),
                prepared=prepared,
                label=f"{name}:strict",
            )
            fc.verify(chain.artifact)
            strict_row["a0_against_run_chain"] = ab.strict_equal(strict, chain.artifact)
            ok &= strict_row["a0_against_run_chain"]["equal"]
            del chain
        arms = (
            ab.all_arms(request.task)
            if args.arms == "all"
            else [a for a in map(ab.ImageAblation.parse, args.arms.split(",")) if a is not None]
        )
        fixture_rows: dict[str, Any] = {}
        base_traces: dict[int, hs.StepTrace] = {}
        for ablation in _shard(arms, args.shard):
            key = f"{ablation.row}:{ablation.arm}"
            out: dict[str, Any] = {"ablation": ablation.artifact()}
            probe: ab.AblationRun | None = None
            try:
                # an explicit --arms list may name arms of the other task
                ablation.check_task(request.task)
                if ablation.arm_spec.kind == "guard":
                    out["guard"] = ab.guard_refusal(ablation, ctx.heads)
                    ok &= bool(out["guard"]["refused"])
                else:
                    variant = TEXT_VARIANTS[key] if ablation.arm_spec.needs == "text" else "strict"
                    if variant not in texts:
                        raise FileNotFoundError(f"texts/{name}.{variant}.pt: run the text phase")
                    text = texts[variant]
                    probe, seconds = _timed(
                        lambda: ab.run(request, text, ctx.ab, ablation, prepared=prepared)
                    )
            except ab.NotApplicable as exc:
                out["not_applicable"] = str(exc)
            except Exception as exc:
                # not a declared refusal: this arm failed. Keep the other arms, fail the run.
                out["error"] = {"by": type(exc).__name__, "message": str(exc)[:300]}
                ok = False
                gc.collect()
                torch.cuda.empty_cache()
                print(name, key, "FAILED", out["error"]["by"], flush=True)
            if probe is not None:
                report = ab.compare(strict, probe)
                report["seconds"] = round(seconds, 1)
                step = _trace_step(report) if not args.no_trace else None
                if step is not None and probe.refused is None:
                    try:
                        if step not in base_traces:
                            base_traces.clear()  # one strict trace at a time: free it first
                            gc.collect()
                            torch.cuda.empty_cache()
                            base_traces[step] = ab.trace_step(ctx.ab, strict, step)
                        b = ab.trace_step(ctx.ab, probe, step)
                        drift = hs.first_drift(base_traces[step], b, probe.layout)
                        if drift is not None and drift.get("node"):
                            x, y = (
                                b.tensors[drift["node"]],
                                base_traces[step].tensors[drift["node"]],
                            )
                            if x.shape == y.shape:
                                drift["rel_l2"] = ab._relative(x.double() - y.double(), y.double())
                        report["node_first_drift"] = {"step": step, **(drift or {"node": None})}
                        del b
                    except Exception as exc:  # record, do not lose the arm
                        report["node_first_drift"] = {"step": step, "error": str(exc)[:200]}
                    gc.collect()
                out.update(report)
                out["artifact_sha256"] = probe.artifact()["artifact_sha256"]
                _save_png(probe.output, fdir / f"{ablation.row}_{ablation.arm}.png")
                ok &= probe.case_id == "ablation"
                del probe
                gc.collect()
                torch.cuda.empty_cache()
            _write_arm(fdir, ablation, out)
            fixture_rows[key] = out
            first = out.get("first_drift") or {}
            print(name, key, first.get("checkpoint"), out.get("seconds"), flush=True)
        rows[name] = {
            "source": fixtures[name]["source"],
            "task": request.task,
            "size": [request.height, request.width],
            "strict": strict_row,
            # what this shard was cut from, for merge: the whole ordered list, not its own slice
            "selection": {
                "arms": [f"{a.row}:{a.arm}" for a in arms],
                "trace": not args.no_trace,
            },
            "arms": fixture_rows,
        }
        del strict, base_traces
        gc.collect()
        torch.cuda.empty_cache()
        shard_summary = {
            "schema": "rlkernel.h3_image.ablation_evidence.v1",
            "contract_id": ab.CONTRACT_ID,
            "registry_sha256": ab.registry()["sha256"],
            "environment": env,
            "heads_released": ctx.heads.digests == ph.released_digests(),
            "shard": args.shard,
            "fixtures": rows,
            "ok": ok,
        }
        (args.out / f"shard-{shard_name}.json").write_text(
            json.dumps(shard_summary, indent=1, sort_keys=True, default=str) + "\n"
        )
    print("ok", ok)
    return 0 if ok else 1


def _merge_problems(shards: list[dict[str, Any]], fixtures: list[str]) -> list[str]:
    """Why these shards are not one complete run: a missing shard, fixture or arm, mixed setups."""

    problems = []
    for field in ("environment", "contract_id", "registry_sha256"):
        if any(s[field] != shards[0][field] for s in shards):
            problems.append(f"shards differ in {field}")
    if shards[0]["registry_sha256"] != ab.registry()["sha256"]:
        problems.append("the shards ran another registry than this checkout's")
    ran: dict[str, dict[int, set[int]]] = {name: {} for name in fixtures}
    selections: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for s in shards:
        k, n = _parse_shard(s["shard"])
        for name, row in s["fixtures"].items():
            ran.setdefault(name, {}).setdefault(n, set()).add(k)
            selection = row.get("selection")
            if selection is None:
                problems.append(f"{name}: shard {k}/{n} does not record its --arms selection")
                continue
            selections.setdefault((name, n), []).append(selection)
            lost = sorted(set(_shard(selection["arms"], s["shard"])) - set(row["arms"]))
            if lost:
                problems.append(f"{name}: shard {k}/{n} has no row for {lost}")
    for (name, n), cut in selections.items():
        for field, flag in (("arms", "--arms"), ("trace", "--no-trace")):
            if any(c[field] != cut[0][field] for c in cut):
                problems.append(f"{name}: the shards of {n} differ in {flag}")
    for name, parts in ran.items():
        if not parts:
            problems.append(f"{name}: no shard")
        for n, have in sorted(parts.items()):
            missing = sorted(set(range(n)) - have)
            if missing:
                problems.append(f"{name}: missing shards {missing} of {n}")
    return problems


def merge_phase(args: argparse.Namespace) -> int:
    shards = [json.loads(p.read_text()) for p in sorted(args.out.glob("shard-*.json"))]
    if not shards:
        raise SystemExit("merge: no shard-*.json under --out")
    problems = _merge_problems(shards, args.fixtures.split(","))
    summary: dict[str, Any] = {
        "registry": ab.registry(),
        "fixtures": {},
        "shards": len(shards),
        "environment": shards[0]["environment"],
        "heads_released": all(s["heads_released"] for s in shards),
    }
    if problems:
        summary["problems"] = problems
    ok = not problems and summary["heads_released"]
    strict_hashes: dict[str, set] = {}
    for s in shards:
        ok &= bool(s["ok"])
        for name, row in s["fixtures"].items():
            f = summary["fixtures"].setdefault(
                name, {k: row[k] for k in ("source", "task", "size")} | {"arms": {}}
            )
            if "a0_against_run_chain" in row["strict"] or "strict" not in f:
                f["strict"] = row["strict"]
            strict_hashes.setdefault(name, set()).add(
                (row["strict"]["final_latent_sha256"], row["strict"]["decoded_sha256"])
            )
            f["arms"].update(row["arms"])
    for name, hashes in strict_hashes.items():
        # every process's strict run is the same bytes (run-to-run and cross-process)
        summary["fixtures"][name]["strict_equal_across_processes"] = len(hashes) == 1
        ok &= len(hashes) == 1
    summary["ok"] = ok
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    for problem in problems:
        print("merge:", problem)
    print("ok", ok, {n: len(f["arms"]) for n, f in summary["fixtures"].items()})
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=("text", "run", "merge"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--text-encoder-root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fixtures", default=DEFAULT_FIXTURES)
    parser.add_argument("--arms", default="all")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--chain", action="store_true")
    parser.add_argument("--no-trace", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "merge":
        return merge_phase(args)
    if args.root is None:
        parser.error("--root is required")
    if args.phase == "text":
        if args.text_encoder_root is None:
            parser.error("--text-encoder-root is required for the text phase")
        return text_phase(args)
    return run_phase(args)


if __name__ == "__main__":
    raise SystemExit(main())
