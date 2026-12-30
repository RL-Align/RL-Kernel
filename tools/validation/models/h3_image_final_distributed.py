# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MiniMax-H3-Image six-step TP / CP runs, sealed, against a sealed single-rank reference.

RFC #738 ``final_distributed_h3_image_run`` (format and checks:
``rl_engine/validation/models/h3_image_final_run.py``). Four commands:

``prepare`` (one GPU, one process per fixture is fine)::

    python tools/validation/models/h3_image_final_distributed.py prepare --root <H3-Image> \\
        --text-encoder-root <ckpt> --fixtures t2i_square_2048 --out <ref dir> [--production-arm]

runs the released-weight chain (``full_chain.run_chain``: text presentation, reference encode and
conditioning, six steps, decode, resize) with the canonical ``Grid(1, 1)`` parallel transformer
as the denoiser, and writes per fixture ``<name>.part.json`` (the full-chain artifact, its
trajectory, the geometry plan, timings) and ``<name>.start.safetensors`` (what entered step 0).
``--production-arm`` also runs the chain with the Diffusers transformer (arm R/P of RFC #738 7.4)
and reports its per-step distance to the strict run (not a gate).

``merge --out <ref dir>`` seals every part into the reference envelope ``seal.json``.

``run`` (one process per GPU, ``torchrun`` or ``srun``)::

    torchrun --nproc_per_node 8 tools/validation/models/h3_image_final_distributed.py run \\
        --root <H3-Image> --reference <ref dir> --tp 2 --cp 4 --cp-mode ring --out <grid dir>

checks each fixture's start against the reference, plans it (``ws2_image_arbitrary_geometry``),
runs the six steps on the grid, decodes on rank 0, gathers every rank's last chain hash and
checks, and seals ``seal.json`` on rank 0. Exit 1 if a check fails or the seal differs from the
reference.

``verify --seal <grid dir>/seal.json --against <ref dir>/seal.json [...]`` is the second process:
it re-verifies the seal from disk and compares (CPU only). ``--tensors <dir>`` also recomputes
every step digest from ``<name>.steps.safetensors`` (written with ``--keep-tensors``).

No path, host or user name is written to any output.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from rl_engine.validation.models import h3_image_final_run as fr

# released canvas rule (minimum generation area 2048 x 2048, sides rounded to 32), new canvases
T2I_CANVASES = {
    "t2i_square_2048": (2048, 2048),  # the minimum-area canvas itself, no resize
    "t2i_wide_16x9": (1080, 1920),  # -> 1536 x 2720, resized back
    "t2i_tall_9x16": (1920, 1080),  # -> 2720 x 1536
    "t2i_ultrawide_21x9": (1080, 2520),  # -> 1344 x 3136
    "t2i_uhd_16x9": (2160, 3840),  # above the minimum area -> 2176 x 3840 (8,160 target rows)
}
EDIT_WIDE_PROMPT = (
    "Place the two hosts from <Picture 1> on the waterfront promenade shown in <Picture 2>, in a "
    "wide cinematic shot at golden hour, keeping their faces, clothes and the microphones "
    "unchanged."
)
DEFAULT_FIXTURES = (
    "t2i_square_2048,t2i_wide_16x9,t2i_tall_9x16,t2i_ultrawide_21x9,t2i_uhd_16x9,t2i_example,"
    "edit_wide_two_refs,edit_example"
)


def _tool(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"{name}_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP_TOOL = _tool("h3_image_step")


def fixtures(root: Path) -> dict[str, dict[str, Any]]:
    """The full-chain fixtures plus this row's canvases (T2I on the released prompt and seed)."""

    from PIL import Image

    from rl_engine.models.minimax_h3_image import full_chain as fc

    out = dict(STEP_TOOL._chain_fixtures(root))
    ex = root / "examples"
    t2i = json.loads((ex / "request.t2i.json").read_text())
    for name, (h, w) in T2I_CANVASES.items():
        out[name] = {
            "request": fc.ImageRequest(t2i["prompt"], h, w, seed=int(t2i["seed"])),
            "source": f"examples/request.t2i.json at {w}x{h} (width x height)",
        }
    ref1 = Image.open(ex / "reference1.png")
    photo = Image.open(root / "assets/showcase/photo.jpg")
    out["edit_wide_two_refs"] = {
        "request": fc.ImageRequest(EDIT_WIDE_PROMPT, 1440, 2560, seed=21, references=(ref1, photo)),
        "source": "reference1.png + assets/showcase/photo.jpg, 2560x1440 requested, seed 21",
    }
    return out


def _source() -> dict[str, Any]:
    """Commit and cleanliness of this checkout (no path)."""

    repo = Path(__file__).resolve().parents[3]

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "source_commit": git("rev-parse", "HEAD"),
            "source_dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"source_commit": None, "source_dirty": None}


def _environment() -> dict[str, Any]:
    env = {**STEP_TOOL._environment(), **_source()}
    try:
        env["cuda_driver"] = int(torch._C._cuda_getDriverVersion())
    except (AttributeError, RuntimeError):
        env["cuda_driver"] = None
    return env


def _sampler() -> Any:
    from rl_engine.backends.shared.triton.flow.velocity_step import H3ImageVelocityStepTritonOp
    from rl_engine.models.minimax_h3_image import velocity_step as vs

    return vs.ImageVelocitySampler(op=H3ImageVelocityStepTritonOp(), device="cuda")


def _strict(root: Path, device: torch.device) -> tuple[Any, Any]:
    """The released Diffusers transformer and the strict transformer on its parameters."""

    from rl_engine.models.minimax_h3_image import pdd_head as ph
    from rl_engine.validation.models import h3_image_step as hs

    model = STEP_TOOL._transformer(root, device)
    heads = ph.from_diffusers(model)
    strict = hs.StrictImageTransformer(
        dict(model.named_parameters()), heads, require_attention_row=True
    )
    return model, strict


def _vae(root: Path, device: torch.device) -> Any:
    from diffusers import AutoencoderKLMiniMaxH3Image

    from rl_engine.models.minimax_h3_image import image_vae as iv

    vae = iv.load_release_vae(AutoencoderKLMiniMaxH3Image, root / "vae_diffusers", device)
    return iv.ImageVAEContract(vae)


def _topology(tp: int, cp: int, cp_mode: str, sp: bool, world: int, local: int) -> dict[str, Any]:
    return {
        "tp": tp,
        "cp": cp,
        "cp_mode": cp_mode,
        "sp": sp,
        "world_size": world,
        "local_size": local,
    }


def _prepare_references(request: Any) -> list[Any]:
    from rl_engine.models.minimax_h3_image import full_chain as fc

    return [fc.prepare_reference(r) for r in request.references]


# --- prepare: the single-rank reference --------------------------------------------------------


def prepare(args: argparse.Namespace) -> int:
    from safetensors.torch import save_file
    from transformers import AutoProcessor, AutoTokenizer

    from rl_engine.models.minimax_h3 import qwen3vl_text as q
    from rl_engine.models.minimax_h3_image import full_chain as fc
    from rl_engine.models.minimax_h3_image import text_presentation as tp
    from rl_engine.models.minimax_h3_image import trajectory as tj
    from rl_engine.validation.models import h3_image_geometry as geo
    from rl_engine.validation.models import h3_image_parallel as hp
    from rl_engine.validation.models import h3_image_trajectory as ht

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    table = fixtures(args.root)
    names = [n for n in args.fixtures.split(",") if n]
    tokenizer = AutoTokenizer.from_pretrained(str(args.root / "tokenizer"))
    processor = AutoProcessor.from_pretrained(str(args.root / "processor"))
    tp.verify_presentation_files(args.root)
    began = time.perf_counter()
    full, _ = q.load_release_text_encoder(
        args.text_encoder_root / "text_encoder", device=device, num_layers=q.RELEASE_NUM_LAYERS
    )
    encoder = q.Qwen3VLLayer50Encoder(full)
    text_load = time.perf_counter() - began
    texts = {}
    for name in names:
        request = table[name]["request"]
        timer = fr.StageTimer(device)
        prepared = timer("reference_preprocess", _prepare_references, request)
        text = timer(
            "text_encode", fc.contract_text, request, prepared, encoder, tokenizer, processor
        )
        text.prompt_embeds = text.prompt_embeds.cpu()
        texts[name] = (prepared, text, timer)
    del encoder, full
    gc.collect()
    torch.cuda.empty_cache()

    began = time.perf_counter()
    vae = _vae(args.root, device)
    model, strict = _strict(args.root, device)
    load = time.perf_counter() - began
    canonical = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    denoiser = fr.GridDenoiser(canonical, fr.backend_id(1, 1, "ring", False))
    env = _environment()
    for name in names:
        request = table[name]["request"]
        prepared, text, timer = texts[name]
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        run = fc.run_chain(
            request,
            text,
            vae_contract=fr.TimedVAE(vae, timer),
            denoiser=fr.TimedDenoiser(denoiser, timer),
            device=device,
            sampler=fr.TimedSampler(_sampler(), timer),
            prepared=prepared,
            label=name,
            keep_tensors=True,
        )
        chain_seconds = time.perf_counter() - began
        trajectory = run.artifact["trajectory"]
        start = fr.start_tensors(run, text)
        layout = fr.check_start(run.artifact, start)
        plan = geo.plan(layout, geo.Topology.of(canonical.grid))
        steps = fr.chain_step_tensors(run.tensors)
        fr.check_tensors(trajectory, steps)
        flags = {
            "six_calls": timer.summary()["transformer"]["calls"] == 6,
            "start_matches_chain": True,
            "step_tensors_match_records": True,
        }
        timing = {
            **timer.summary(),
            "chain_total": round(chain_seconds, 3),
            "text_encoder_load": round(text_load, 1),
            "model_load": round(load, 1),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        }
        part: dict[str, Any] = {
            "fixture": name,
            "source": table[name]["source"],
            "environment": env,
            "readback": canonical.readback(),
            "bindings": canonical.bindings,
            "denoiser": denoiser.backend_id,
            "entry": fr.fixture_entry(
                trajectory,
                geometry=plan.artifact(),
                per_rank=[{"steps_sha256": fr.steps_sha256(trajectory), "flags": flags}],
                timing=timing,
                chain=run.artifact,
            ),
        }
        save_file(start, str(args.out / f"{name}.start.safetensors"))
        if args.keep_tensors:
            save_file(
                {k: v.contiguous() for k, v in steps.items()},
                str(args.out / f"{name}.steps.safetensors"),
            )
        if args.production_arm:
            rp_timer = fr.StageTimer(device)
            rp = fc.run_chain(
                request,
                text,
                vae_contract=vae,
                denoiser=fr.TimedDenoiser(fc.DiffusersTransformerDenoiser(model), rp_timer),
                device=device,
                sampler=_sampler(),
                prepared=prepared,
                label=name,
                keep_tensors=True,
            )
            r = layout.num_reference_rows
            part["entry"]["arms"] = {
                "R/P": {
                    "what": "RL-Kernel preprocessing, pinned Diffusers transformer, same sampler",
                    "denoiser": f"diffusers:{type(model).__name__}",
                    "first_drift": tj.first_drift(rp.artifact["trajectory"], trajectory),
                    "per_step_vs_rr": ht.trajectory_distance(rp.tensors, run.tensors, r),
                    "transformer_seconds": rp_timer.summary()["transformer"]["total"],
                    "decoded_sha256": rp.artifact["trajectory"]["decoded"]["sha256"],
                }
            }
            del rp
        (args.out / f"{name}.part.json").write_text(json.dumps(part, indent=1) + "\n")
        info = {
            "rows": layout.sequence_length,
            "reference_rows": layout.num_reference_rows,
            "canvas": trajectory["inputs"]["canvas"]["canvas"],
            "transformer_s": timing["transformer"]["total"],
            "final_latent": trajectory["final_latent_sha256"][:16],
        }
        print(name, json.dumps(info), flush=True)
        del run, steps
        gc.collect()
        torch.cuda.empty_cache()
    return 0


def merge(args: argparse.Namespace) -> int:
    parts = sorted(args.out.glob("*.part.json"))
    if not parts:
        raise SystemExit("no *.part.json")
    loaded = [json.loads(p.read_text()) for p in parts]
    first = loaded[0]
    for part in loaded[1:]:
        for key in ("environment", "denoiser", "bindings"):
            if part[key] != first[key]:
                raise SystemExit(f"{part['fixture']}: {key} differs from {first['fixture']}")
    mode = first["entry"]["geometry"]["topology"]["cp_mode"]
    run = {
        "topology": _topology(1, 1, mode, False, 1, 1),
        "denoiser": first["denoiser"],
        "readback": [first["readback"]],
        "bindings": first["bindings"],
        "environment": first["environment"],
        "sources": {p["fixture"]: p["source"] for p in loaded},
    }
    envelope = fr.seal("reference", run, {p["fixture"]: p["entry"] for p in loaded})
    fr.verify(envelope)
    (args.out / "seal.json").write_text(json.dumps(envelope, indent=1, sort_keys=True) + "\n")
    print("sealed", envelope["seal_sha256"], sorted(envelope["fixtures"]), flush=True)
    return 0


# --- run: one grid -------------------------------------------------------------------------


def _all_same(text: str, world: int) -> bool:
    import torch.distributed as dist

    if world == 1:
        return True
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, text)
    return len(set(gathered)) == 1


def _gather(obj: Any, world: int) -> list[Any]:
    import torch.distributed as dist

    if world == 1:
        return [obj]
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, obj)
    return gathered


def run(args: argparse.Namespace) -> int:
    import torch.distributed as dist
    from safetensors.torch import load_file

    from rl_engine.models.minimax_h3_image import pdd_schedule as ps
    from rl_engine.models.minimax_h3_image import trajectory as tj
    from rl_engine.validation.models import h3_image_geometry as geo
    from rl_engine.validation.models import h3_image_parallel as hp
    from rl_engine.validation.models import h3_image_step as hs
    from rl_engine.validation.models import h3_tp

    pdd_tool = _tool("h3_image_pdd_cp")
    rank, world, _ = pdd_tool._init()
    if world != args.tp * args.cp:
        raise SystemExit(f"world {world} != tp {args.tp} x cp {args.cp}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    reference = json.loads((args.reference / "seal.json").read_text())
    fr.verify(reference)
    if reference["role"] != "reference":
        raise SystemExit("--reference must hold a reference seal")
    names = [n for n in (args.fixtures or ",".join(reference["fixtures"])).split(",") if n]
    lengths = [
        reference["fixtures"][n]["trajectory"]["inputs"]["layout"]["sequence_length"] for n in names
    ]
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)

    began = time.perf_counter()
    _, strict = _strict(args.root, device)
    vae = _vae(args.root, device) if rank == 0 and not args.no_decode else None
    load_seconds = time.perf_counter() - began
    grid = (
        h3_tp.make_grid(
            args.tp,
            args.cp,
            local_size=args.local_size if args.tp > args.local_size else None,
            attention="h3_full",
            cp_mode=args.cp_mode,
            collective_bytes=hp.collective_bytes(args.cp, lengths),
        )
        if world > 1
        else hp.canonical_grid()
    )
    model = hp.ParallelImageTransformer(strict, grid, sp=args.sp)
    sp = model.sp
    denoiser = fr.GridDenoiser(model, fr.backend_id(args.tp, args.cp, args.cp_mode, sp))
    env = _environment()
    run_info = {
        "topology": _topology(args.tp, args.cp, args.cp_mode, sp, world, args.local_size),
        "denoiser": denoiser.backend_id,
        "readback": _gather(model.readback(), world),
        "bindings": model.bindings,
        "environment": env,
        "collective_bytes": geo.collective_capacity(grid.tp_collective),
        "load_seconds": round(load_seconds, 1),
        "reference_seal_sha256": reference["seal_sha256"],
    }
    same_env = _all_same(json.dumps(env, sort_keys=True), world)
    entries: dict[str, Any] = {}
    for name in names:
        ref = reference["fixtures"][name]
        chain = ref["chain"]
        start = load_file(str(args.reference / f"{name}.start.safetensors"))
        timer = fr.StageTimer(device)
        torch.cuda.reset_peak_memory_stats()
        layout = fr.check_start(chain, start)
        plan = geo.plan(layout, geo.Topology.of(grid, sp=sp))
        if not plan.accepted:
            raise SystemExit(f"{name}: the grid refuses this request: {plan.codes}")
        unique, indices = ps.row_timestep_plan(layout)[0]
        first = hs.StepInputs(
            start["image_rows"][None].to(device),
            start["prompt_embeds"].to(device),
            layout,
            unique,
            indices,
            0,
        )
        meta = pdd_tool._metadata_check(model, first)
        del first
        recorder, rows, _ = fr.run_trajectory(
            fr.TimedDenoiser(denoiser, timer),
            chain,
            start,
            sampler=fr.TimedSampler(_sampler(), timer),
            device=device,
            label=name,
            keep_tensors=args.keep_tensors and rank == 0,
        )
        decoded = None
        if vae is not None:
            fr.decode(recorder, rows, fr.TimedVAE(vae, timer))
            decoded = recorder.decoded
        decoded = _gather(decoded, world)[0]
        if decoded is not None and rank != 0:
            recorder.decoded = decoded  # rank 0 decodes; every rank seals the same artifact
        trajectory = recorder.seal()
        flags = {
            "six_calls": timer.summary()["transformer"]["calls"] == 6,
            "start_matches_reference": True,
            "same_plan_on_every_rank": _all_same(plan.artifact()["sha256"], world),
            "same_environment_on_every_rank": same_env,
            **{f"metadata_{k}": v for k, v in meta.items()},
        }
        timing = {
            **timer.summary(),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        }
        per_rank = _gather(
            {"steps_sha256": fr.steps_sha256(trajectory), "flags": flags, "timing": timing}, world
        )
        if rank == 0:
            if args.keep_tensors:
                recorder.save_tensors(args.out / f"{name}.steps.safetensors")
            entries[name] = fr.fixture_entry(
                trajectory,
                geometry=plan.artifact(),
                per_rank=[{k: p[k] for k in ("steps_sha256", "flags")} for p in per_rank],
                timing={
                    "rank0": timing,
                    "per_rank_transformer_total": [
                        p["timing"]["transformer"]["total"] for p in per_rank
                    ],
                },
            )
            drift = tj.first_drift(trajectory, ref["trajectory"])
            info = {
                "rows": layout.sequence_length,
                "transformer_s": timing["transformer"]["total"],
                "bitwise_to_reference": drift is None,
                "first_drift": drift,
            }
            print(name, json.dumps(info), flush=True)
        del recorder, rows, start
        torch.cuda.empty_cache()

    code = 0
    if rank == 0:
        envelope = fr.seal("grid", run_info, entries)
        (args.out / "seal.json").write_text(json.dumps(envelope, indent=1, sort_keys=True) + "\n")
        try:
            report = fr.compare(envelope, reference)
        except fr.SealError as exc:
            report = {"ok": False, "error": str(exc)}
        (args.out / "against_reference.json").write_text(json.dumps(report, indent=1) + "\n")
        print("sealed", envelope["seal_sha256"], "ok", report["ok"], flush=True)
        code = 0 if report["ok"] else 1
    if world > 1:
        status = torch.tensor([code], device=device)
        dist.broadcast(status, 0)
        code = int(status.item())
        dist.barrier()
        dist.destroy_process_group()
    return code


# --- verify: the second process ------------------------------------------------------------


def verify(args: argparse.Namespace) -> int:
    from safetensors.torch import load_file

    envelope = json.loads(args.seal.read_text())
    out: dict[str, Any] = {"seal_sha256": envelope.get("seal_sha256"), "verifies": False}
    try:
        fr.verify(envelope)
        out["verifies"] = True
    except fr.SealError as exc:
        out["error"] = str(exc)
    ok = out["verifies"]
    out["against"] = []
    for path in args.against if ok else []:
        other = json.loads(path.read_text())
        report = fr.compare(envelope, other)
        out["against"].append(report)
        ok &= report["ok"]
    if ok and args.tensors is not None:
        out["step_tensors"] = {}
        for name, entry in envelope["fixtures"].items():
            path = args.tensors / f"{name}.steps.safetensors"
            if not path.exists():
                out["step_tensors"][name] = "absent"
                continue
            try:
                fr.check_tensors(entry["trajectory"], load_file(str(path)))
                out["step_tensors"][name] = "match"
            except fr.SealError as exc:
                out["step_tensors"][name] = str(exc)
                ok = False
    out["ok"] = ok
    text = json.dumps(out, indent=1) + "\n"
    if args.report is not None:
        args.report.write_text(text)
    print(text, end="")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--text-encoder-root", required=True, type=Path)
    p.add_argument("--fixtures", default=DEFAULT_FIXTURES)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--production-arm", action="store_true")
    p.add_argument("--keep-tensors", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True, type=Path)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True, type=Path)
    r.add_argument("--reference", required=True, type=Path)
    r.add_argument("--fixtures", default="")
    r.add_argument("--tp", type=int, required=True)
    r.add_argument("--cp", type=int, default=1)
    r.add_argument("--sp", action="store_true")
    r.add_argument("--cp-mode", choices=("ulysses", "ring"), default="ring")
    r.add_argument("--local-size", type=int, default=8, help="GPUs per node")
    r.add_argument("--keep-tensors", action="store_true")
    r.add_argument("--no-decode", action="store_true")
    r.add_argument("--out", required=True, type=Path)
    v = sub.add_parser("verify")
    v.add_argument("--seal", required=True, type=Path)
    v.add_argument("--against", type=Path, nargs="*", default=[])
    v.add_argument("--tensors", type=Path)
    v.add_argument("--report", type=Path)
    args = parser.parse_args()
    return {"prepare": prepare, "merge": merge, "run": run, "verify": verify}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
