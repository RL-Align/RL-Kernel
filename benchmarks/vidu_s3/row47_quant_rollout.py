# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 47, rollout part: BF16 and quantized backbones in lockstep.

Runs inside the released Vidu S3 engine on four GPUs. One process holds the BF16 export and the
quantized export (W4A8 for Pro, INT8 for Mini) of one backbone, feeds both the same requests and
the same CPU noise generator state, and compares them chunk by chunk. Three arms:

* ``bf16``: the BF16 export with the released kernels, the reference;
* ``strict``: the same weights with the strict RL-Kernel kernels (row 55): the BF16 floor, what a
  change of BF16 kernel alone does;
* ``quant``: the quantized export with the released quantized kernels.

and four ways to compare an arm with the reference:

=========  =========================================================================
``free``   each arm streams on its own history: drift
``chunk``  the arm starts every chunk from the reference's history: one chunk's error
``step``   as ``chunk``, and every denoising step gets the reference's input latent
``layer``  as ``step``, and every block gets the reference's input: one block's error
=========  =========================================================================

The history is the KV of earlier chunks (video, and audio for Avatar). Caption and reference
streams of the current session are always the arm's own: they are part of what the arm computes.
Tensors stay in ``<out>/private``; the public rows hold norms, counts and equality flags only.

The upstream source is neither copied nor patched on disk. ``prepare`` runs the released offline
CLI up to its backbone loop and records the requests that loop builds, so prompts, audio, chunking
and prompt changes are the release's own.

Usage (upstream environment)::

    row47_quant_rollout.py prepare --upstream U --model-root M --out REQ.pt --resolution 512 \\
        -- avatar --variant mini --duration 30
    row47_quant_rollout.py run --upstream U --bf16 B --quantized Q --model avatar-mini \\
        --cases cases.json --out OUT --overlay O
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
SCHEMA = "vidu_s3.row47_rollout.v1"
WORLD = 4
MODELS = {
    "avatar-mini": ("mini", "avatar", "int8"),
    "editing-mini": ("mini", "editing", "int8"),
    "avatar-pro": ("pro", "avatar", "w4a8"),
    "editing-pro": ("pro", "editing", "w4a8"),
}
ARMS = ("strict", "quant")
MODES = ("free", "chunk", "step", "layer")
# What a streaming session holds between chunks. ``HISTORY`` is what a forced comparison takes
# from the reference; ``CONDITION`` stays the arm's own.
HISTORY = (
    "cache",
    "editing_cache",
    "history",
    "pending_i0_video_kv",
    "chunk_index",
    "grid",
)
CONDITION = (
    "prompt",
    "static_conditions",
    "caption_cache",
    "avatar_reference_inputs",
    "avatar_reference_cache",
    "references",
)


def _load_file(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------- state


@dataclasses.dataclass
class State:
    """One session between two chunks. Tensors are shared, never written in place."""

    history: dict[str, Any]
    condition: dict[str, Any]
    rng: Any  # bytes of the CPU generator, None before prefill


def get_state(model: Any) -> State:
    def grab(names: tuple[str, ...]) -> dict[str, Any]:
        return {n: getattr(model, n) for n in names if hasattr(model, n)}

    gen = model.generator
    return State(grab(HISTORY), grab(CONDITION), None if gen is None else gen.get_state())


def set_state(model: Any, history: State, condition: State) -> None:
    """History and noise state of one session, conditions of another (or the same)."""
    import torch

    for name, value in {**history.history, **condition.condition}.items():
        setattr(model, name, value)
    if history.rng is None:
        model.generator = None
    else:
        model.generator = torch.Generator(device="cpu")
        model.generator.set_state(history.rng)


# ----------------------------------------------------------------------------------------- taps


class Tap:
    """Records the reference's step and block outputs, or compares an arm with them.

    ``record`` keeps, per evaluation, the input latent, the velocity and every block's video
    output. ``compare`` accumulates squared distances and squared norms against that record;
    with ``force_step`` / ``force_layer`` it also replaces the arm's input by the recorded one.
    """

    def __init__(self) -> None:
        self.mode = "off"
        self.force_step = self.force_layer = False
        self.steps: list[int] = []
        self.inputs: list[Any] = []
        self.velocities: list[Any] = []
        self.blocks: list[list[Any]] = []
        self.sums: list[list[Any]] = []  # per evaluation: [velocity, block 0, ...] of (d2, r2)
        self.evaluation = -1
        self.last_input: Any = None  # of any arm: the latent whose KV a chunk commits
        self.first_input_equal: bool | None = None  # noise (or clean head) bitwise the reference's

    def start(self, mode: str, *, force_step: bool = False, force_layer: bool = False) -> None:
        self.mode, self.force_step, self.force_layer = mode, force_step, force_layer
        self.evaluation = -1
        if mode == "record":
            self.steps, self.inputs, self.velocities, self.blocks = [], [], [], []
        self.sums = []

    def stop(self) -> list[list[Any]]:
        self.mode = "off"
        self.force_step = self.force_layer = False
        return self.sums

    # model level: one call per evaluation
    def begin(self, video: Any, step: int) -> Any:
        if self.mode == "off":
            return video
        self.evaluation += 1
        self.last_input = video.clone()
        if self.mode == "record":
            self.steps.append(step)
            self.inputs.append(video.clone())
            self.blocks.append([])
            return video
        if self.steps[self.evaluation] != step:
            raise RuntimeError(
                f"evaluation {self.evaluation} is step {step}, not {self.steps[self.evaluation]}"
            )
        if self.evaluation == 0:
            import torch

            self.first_input_equal = torch.equal(video, self.inputs[0])
        self.sums.append([None])
        return self.inputs[self.evaluation].clone() if self.force_step else video

    def end(self, velocity: Any) -> None:
        if self.mode == "record":
            self.velocities.append(velocity.clone())
        elif self.mode == "compare":
            self.sums[-1][0] = distance(velocity, self.velocities[self.evaluation])

    # block level
    def block_input(self, layer: int, video: Any) -> Any:
        if self.mode == "compare" and self.force_layer and layer > 0:
            return self.blocks[self.evaluation][layer - 1].clone()
        return video

    def block_output(self, layer: int, video: Any) -> None:
        if self.mode == "record":
            self.blocks[-1].append(video.clone())
        elif self.mode == "compare":
            self.sums[-1].append(distance(video, self.blocks[self.evaluation][layer]))


def distance(x: Any, ref: Any) -> Any:
    """``[sum (x - ref)^2, sum ref^2]`` in FP64 on the device (rank slices add up)."""
    import torch

    a, b = x.detach().double(), ref.double()
    return torch.stack(((a - b).square().sum(), b.square().sum()))


def attach(model: Any, tap: Tap) -> None:
    """Put ``tap`` around the evaluation and the video stream of every block of ``model``."""
    name = "forward_step" if hasattr(model, "forward_step") else "forward"
    if name == "forward" and model.task == "editing":
        name = "editing_step"
    inner = getattr(model, name)
    # position of ``step`` after ``video``: forward(video, step), the other two (video, x, step)
    step_at = 0 if name == "forward" else 1

    def evaluate(video: Any, *args: Any, **kw: Any) -> Any:
        out = inner(tap.begin(video, args[step_at]), *args, **kw)
        tap.end(out[0])
        return out

    setattr(model, name, evaluate)
    for layer, block in enumerate(model.vidu_blocks):
        if model.KIND == "pro":
            method = model.task
        else:
            method = "forward_editing" if model.task == "editing" else "forward"
        _wrap_block(block, method, layer, tap)


def _wrap_block(block: Any, method: str, layer: int, tap: Tap) -> None:
    inner = getattr(block, method)

    def call(video: Any, *args: Any, **kw: Any) -> Any:
        out = inner(tap.block_input(layer, video), *args, **kw)
        tap.block_output(layer, out[0])
        return out

    setattr(block, method, call)


# ------------------------------------------------------------------------------------- counters


class KernelCount:
    """Calls of the released quantized and grouped BF16 GEMMs, and which layers they served."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        self.served: set[int] = set()

    def wrap(self, module: Any, name: str, label: str, weight_at: int) -> None:
        inner = getattr(module, name)

        def call(*args: Any, **kw: Any) -> Any:
            self.calls[label] = self.calls.get(label, 0) + 1
            self.served.add(args[weight_at].data_ptr())
            return inner(*args, **kw)

        setattr(module, name, call)

    def install(self) -> None:
        from engine.transformer.modules import moe as moe_modules
        from engine.transformer.triton_ops import int8, moe, w4a8

        self.wrap(int8, "int8_matmul", "int8", 2)
        self.wrap(w4a8, "packed_matmul_into", "w4a8", 2)
        self.wrap(moe, "grouped_w4a8_linear", "w4a8_experts", 1)
        self.wrap(moe_modules, "grouped_bf16_linear", "bf16_experts", 1)

    def take(self) -> dict[str, int]:
        out, self.calls = dict(self.calls), {}
        return out


def quantized_layers(model: Any) -> dict[int, str]:
    """``weight`` pointer to layer name of every layer that stores integer weights."""
    import torch

    return {
        b.data_ptr(): n.removesuffix(".weight")
        for n, b in model.named_buffers()
        if n.endswith(".weight") and b.dtype in (torch.int8, torch.uint8)
    }


def export_identity(bf16: Path, quantized: Path) -> dict[str, Any]:
    """Do both exports come from one checkpoint? Tensors stored as BF16 in both must be equal."""
    import torch
    from safetensors import safe_open

    manifests = [json.loads((p / "export_manifest.json").read_text()) for p in (bf16, quantized)]
    maps = [
        json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
        for p in (bf16, quantized)
    ]
    headers = [m.get("source_header_sha256") for m in manifests]
    shared = sorted(set(maps[0]) & set(maps[1]))
    compared, different, skipped = 0, [], 0
    handles: dict[Path, Any] = {}

    def handle(root: Path, file: str) -> Any:
        path = root / file
        if path not in handles:
            handles[path] = safe_open(str(path), framework="pt", device="cpu")
        return handles[path]

    for name in shared:
        source = handle(quantized, maps[1][name])
        if source.get_slice(name).get_dtype() in ("I8", "U8"):
            skipped += 1
            continue
        b, a = source.get_tensor(name), handle(bf16, maps[0][name]).get_tensor(name)
        compared += 1
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            different.append(name)
    return {
        "source_header_equal": None if None in headers else headers[0] == headers[1],
        "shared_tensors_compared": compared,
        "shared_tensors_different": len(different),
        "first_different": different[:3],
        "quantized_tensors": skipped,
    }


# ----------------------------------------------------------------------------------------- run


def load_requests(path: str, task: str) -> list[Any]:
    import torch
    from engine.transformer import ViduS3AvatarBackboneRequest, ViduS3EditingBackboneRequest

    cls = ViduS3AvatarBackboneRequest if task == "avatar" else ViduS3EditingBackboneRequest
    return [cls(**fields) for fields in torch.load(path, map_location="cpu", weights_only=True)]


class Lockstep:
    """The two backbones of one model and the arms on them."""

    def __init__(self, args: argparse.Namespace, device: Any) -> None:
        import torch.distributed as dist
        from engine.transformer import build_vidu_s3_model

        self.kind, self.task, self.backend = MODELS[args.model]
        group = {"tp_group" if self.kind == "pro" else "cp_group": dist.group.WORLD}

        def build(path: str, backend: str) -> Any:
            options = {
                "role": "backbone",
                "variant": self.kind,
                "path": path,
                "device": device,
                "dtype": "bf16",
                "gemm_backend": backend,
                **group,
            }
            return build_vidu_s3_model(options, task=self.task)

        self.bf16 = build(args.bf16, "bf16")
        self.quant = build(args.quantized, self.backend)
        self.count = KernelCount()
        self.count.install()
        self.tap = Tap()
        self.strict: Any = None

    def released(self, requests: list[Any], arm: str) -> list[Any]:
        """The untouched release (CUDA graph for Editing included): chunk latents."""
        model = self.bf16 if arm == "bf16" else self.quant
        model.reset()
        return [model.infer(r).video_latent.cpu() for r in requests]

    def instrument(self, overlay: str) -> list[str]:
        """Strict kernels behind a per-call switch, eager Editing, taps on both backbones."""
        if overlay:
            os.environ["VS3_OVERLAY"] = overlay
        baseline = _load_file("_vs3_baseline", HERE.parent / "native_baseline.py")
        self.strict = baseline._Strict("strict", False, False)
        patched = self.strict.install(self.bf16)
        self.strict.arm.mode = "native"
        for module in (self.strict.engine.dense_backbone, self.strict.engine.moe_backbone):
            self.strict.mod.disable_editing_graph(module)
        for model in (self.bf16, self.quant):
            model.editing_graph = None
            attach(model, self.tap)
        return patched

    def infer(self, arm: str, request: Any) -> tuple[Any, dict[str, int], float]:
        """One chunk of ``arm`` from the state its model holds: latent, kernel calls, seconds."""
        import torch

        self.count.take()
        before = dict(self.strict.arm.calls)
        self.strict.arm.mode = "strict" if arm == "strict" else "native"
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            out = (self.quant if arm == "quant" else self.bf16).infer(request).video_latent
        finally:
            self.strict.arm.mode = "native"
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        calls = self.count.take()
        if arm == "strict":
            after = self.strict.arm.calls
            calls["strict"] = sum(after.values()) - sum(before.values())
        return out, calls, seconds


def run_case(
    lock: Lockstep, requests: list[Any], detail_every: int, private: Path | None
) -> list[dict[str, Any]]:
    """All arms and modes over one session; its tensors go to ``private`` unless ``None``."""
    import torch
    import torch.distributed as dist

    tap = lock.tap
    models = {"bf16": lock.bf16, "strict": lock.bf16, "quant": lock.quant}
    for model in (lock.bf16, lock.quant):
        model.reset()
    states = {arm: get_state(models[arm]) for arm in models}
    rows: list[dict[str, Any]] = []
    latents: dict[str, list[Any]] = {}
    commits: dict[str, list[Any]] = {}

    def reduce(sums: list[list[Any]]) -> list[list[list[float]]]:
        total = torch.stack([torch.stack(row) for row in sums])
        dist.all_reduce(total)
        return total.tolist()

    def note(arm: str, mode: str, chunk: int, out: Any, ref: Any, calls: Any, sec: float) -> None:
        d2, r2 = distance(out, ref).tolist()
        row = {
            "arm": arm,
            "mode": mode,
            "chunk": chunk,
            "d2": d2,
            "r2": r2,
            "max_abs": float((out - ref).abs().max()),
            "finite": bool(torch.isfinite(out).all()),
            "calls": calls,
            "seconds": sec,
        }
        if arm != "bf16":
            row["steps"] = list(tap.steps)
            row["evaluations"] = tap.evaluation + 1
            row["first_input_equal"] = tap.first_input_equal
            row["sums"] = reduce(tap.stop())  # [evaluation][velocity, block 0, ...][d2, r2]
        rows.append(row)
        latents.setdefault(f"{arm}.{mode}", []).append(out.cpu())

    def commit_input(arm: str) -> None:
        """The latent whose KV the chunk committed: the input of its last evaluation."""
        commits.setdefault(arm, []).append(tap.last_input.cpu())

    for chunk, request in enumerate(requests):
        before = states["bf16"]
        set_state(lock.bf16, before, before)
        tap.start("record")
        ref, calls, sec = lock.infer("bf16", request)
        states["bf16"] = get_state(lock.bf16)
        tap.mode = "off"
        note("bf16", "free", chunk, ref, ref, calls, sec)
        commit_input("bf16")
        for arm in ARMS:
            model, own = models[arm], states[arm]
            set_state(model, own, own)
            tap.start("compare")
            out, calls, sec = lock.infer(arm, request)
            states[arm] = get_state(model)
            note(arm, "free", chunk, out, ref, calls, sec)
            commit_input(arm)
            for mode in MODES[1:]:
                if mode != "chunk" and chunk % detail_every:
                    continue
                set_state(model, before, own)
                tap.start(
                    "compare", force_step=mode in ("step", "layer"), force_layer=mode == "layer"
                )
                out, calls, sec = lock.infer(arm, request)
                note(arm, mode, chunk, out, ref, calls, sec)
    if private is not None:
        rank = dist.get_rank()
        torch.save(commits, private / f"commits-rank{rank}.pt")
        if rank == 0:
            torch.save(latents, private / "latents.pt")
    return rows


def digests(rows: list[dict[str, Any]]) -> list[Any]:
    """What two runs of one case must agree on, without the timings."""
    return [{k: v for k, v in row.items() if k != "seconds"} for row in rows]


def conditions_for_training(model: Any, requests: list[Any], task: str) -> dict[str, Any]:
    """Conditioning in the form the RL-Kernel replay takes (hidden states, video latents)."""
    import torch

    dev, bf = model.device, torch.bfloat16
    first = requests[0]

    def caption(r: Any) -> Any:
        mask = r.prompt_mask[0].bool()
        return model.c_embed(r.prompt[0][mask].to(dev, bf)).cpu()

    def tokens(latent: Any) -> Any:
        return latent[0].permute(1, 2, 3, 0).flatten(0, 2).float().cpu()

    if task == "editing":
        src = first.source_latent
        return {
            "grid": tuple(src.shape[-2:]),
            "source": [tokens(src[:, :, i : i + 1]) for i in range(len(requests))],
            "references": [tokens(x) for x in first.reference_latents],
            "reference_grids": [tuple(x.shape[2:]) for x in first.reference_latents],
            "caption": caption(first),
        }
    audio = []
    for i in range(len(requests)):
        a, b = (0, 8) if i == 0 else (8 + 25 * (i - 1), 8 + 25 * i)
        both = torch.cat([x[0, :, a:b].T for x in (first.audio_ref, first.speech_cond)], dim=-1)
        audio.append(model.a_embed(both.to(dev, bf)).cpu())
    return {
        "grid": tuple(s // 16 for s in first.resolution),
        "head": tokens(first.cond_video_latent),
        "audio": audio,
        "prompts": [None if r.prompt is None else caption(r) for r in requests],
    }


def worker(argv: list[str]) -> None:
    import torch
    import torch.distributed as dist

    args = run_parser().parse_args(argv)
    sys.path.insert(0, str(Path(args.upstream).resolve()))
    torch.set_num_threads(args.cpu_threads)
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    out, task = Path(args.out), MODELS[args.model][1]
    cases = json.loads(Path(args.cases).read_text())
    t0 = time.time()

    def say(text: str) -> None:
        if rank == 0:
            print(f"[row47 {time.time() - t0:7.1f}s] {text}", flush=True)

    with torch.inference_mode():
        lock = Lockstep(args, device)
        say("both backbones loaded")
        first = cases[0]
        requests = _session(first, task)[: args.repeat_chunks]
        released = {arm: lock.released(requests, arm) for arm in ("bf16", "quant")}
        say("released pass done")
        patched = lock.instrument(args.overlay)
        summary: dict[str, Any] = {"repeats": {}, "cases": []}
        kept: list[dict[str, Any]] = []
        layers = quantized_layers(lock.quant)
        for i, case in enumerate(cases):
            name = f"{case['name']}-s{case['seed']}"
            private = out / "private" / name
            if rank == 0:
                private.mkdir(parents=True, exist_ok=True)
            dist.barrier()
            session = _session(case, task)
            lock.count.served.clear()
            rows = run_case(lock, session, args.detail_every, private)
            served = {layers[p] for p in lock.count.served if p in layers}
            say(f"{name}: {len(session)} chunks")
            if rank == 0:
                torch.save(
                    conditions_for_training(lock.bf16, session, task), private / "conditions.pt"
                )
            dist.barrier()
            kept += [{"case": case["name"], "seed": case["seed"], **row} for row in rows]
            if i == 0:
                n = len(requests)
                again = run_case(lock, requests, args.detail_every, None)
                want = digests([r for r in rows if r["chunk"] < n])
                summary["repeats"]["rows_equal"] = digests(again) == want
                if rank == 0:
                    lat = torch.load(private / "latents.pt", weights_only=True)
                    for arm in ("bf16", "quant"):
                        summary["repeats"][f"{arm}_equals_release"] = all(
                            torch.equal(a, b)
                            for a, b in zip(released[arm], lat[f"{arm}.free"][:n], strict=True)
                        )
                summary["repeats"]["chunks"] = n
                summary["quantized_layers"] = len(layers)
                summary["not_served"] = sorted(set(layers.values()) - served)
            summary["cases"].append(
                {**{k: v for k, v in case.items() if k != "requests"}, "chunks": len(session)}
            )
        if rank == 0 and not args.skip_identity:
            summary["exports"] = export_identity(Path(args.bf16), Path(args.quantized))
        say("exports compared")
    summary |= {
        "schema": SCHEMA,
        "rank": rank,
        "model": args.model,
        "backend": MODELS[args.model][2],
        "detail_every": args.detail_every,
        "cpu_threads": torch.get_num_threads(),
        "patched_sites": len(patched),
        "strict_readback": lock.strict.report()["kernels"],
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        "env": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
        },
        "rows": kept if rank == 0 else [_calls_only(r) for r in kept],
    }
    (out / f"rollout-rank{rank}.json").write_text(json.dumps(summary) + "\n")
    dist.barrier()
    dist.destroy_process_group()


def _calls_only(row: dict[str, Any]) -> dict[str, Any]:
    """The rows of ranks other than 0: what every rank must confirm for itself."""
    keys = ("case", "seed", "arm", "mode", "chunk", "calls", "finite", "first_input_equal")
    return {k: row[k] for k in keys if k in row}


def _session(case: dict[str, Any], task: str) -> list[Any]:
    requests = load_requests(case["requests"], task)[: case.get("chunks")]
    return [dataclasses.replace(r, seed=case["seed"]) for r in requests]


# ------------------------------------------------------------------------------------- prepare


class _Recorder:
    """Stands in for the backbone in the released loop and keeps the requests it is given."""

    def __init__(self, channels: int = 48) -> None:
        self.requests: list[Any] = []
        self.channels = channels

    def infer(self, request: Any) -> Any:
        import torch
        from engine.transformer import ViduS3BackboneOutput

        self.requests.append(request)
        return ViduS3BackboneOutput(torch.zeros(1, self.channels, 1, 2, 2))

    def release(self) -> None:
        pass


def prepare_worker(argv: list[str]) -> None:
    import torch
    import torch.distributed as dist

    sys.path.insert(0, os.environ["VS3_UPSTREAM"])
    from engine.apps import validate_transformers as vt

    loop = vt.generate_low_res

    def generate(args: Any, data: dict[str, Any], device: Any, report: dict[str, Any]) -> Any:
        recorder = _Recorder()
        vt.build_vidu_s3_model = lambda options, task: recorder
        loop(args, data, device, report)
        if dist.get_rank() == 0:
            fields = [
                {f.name: getattr(r, f.name) for f in dataclasses.fields(r)}
                for r in recorder.requests
            ]
            torch.save(fields, os.environ["VS3_REQUESTS"])
            print(f"[row47] {len(fields)} requests", flush=True)
        dist.barrier()
        dist.destroy_process_group()
        sys.stdout.flush()
        os._exit(0)  # the refiner and the decoder are not part of this row

    vt.generate_low_res = generate
    sys.argv = ["validate_transformers", *argv]
    vt.main()


def prepare(args: argparse.Namespace, cli: list[str]) -> int:
    baseline = _load_file("_vs3_baseline", HERE.parent / "native_baseline.py")
    upstream = Path(args.upstream).resolve()
    out = Path(args.out).resolve()
    if out.exists():
        print(f"{out} exists", file=sys.stderr)
        return 4
    cli = [*cli, "--model-root", str(Path(args.model_root).resolve())]
    cmd = baseline._spawn_command(upstream, [*cli, "--output", str(out.with_suffix(".mp4"))])
    at = cmd.index("worker")
    cmd = [*cmd[: at - 1], str(HERE), "prepare-worker", *cmd[at + 1 :]]
    cmd += ["--resolution", args.resolution, "--cpu-threads", str(args.cpu_threads)]
    env = dict(
        os.environ, VS3_UPSTREAM=str(upstream), VS3_REQUESTS=str(out), PYTHONPATH=str(upstream)
    )
    rc = subprocess.call(cmd, env=env, cwd=str(upstream))
    return rc if rc else 0 if out.exists() else 1


# ------------------------------------------------------------------------------------ launcher


def run_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run", allow_abbrev=False)
    p.add_argument("--upstream", required=True)
    p.add_argument("--bf16", required=True, help="BF16 backbone export directory")
    p.add_argument("--quantized", required=True, help="quantized backbone export directory")
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--cases", required=True, help="JSON list of {name, seed, requests, chunks}")
    p.add_argument("--out", required=True)
    p.add_argument("--overlay", default="", help="site directory with the packages FA4 needs")
    p.add_argument("--detail-every", type=int, default=3, help="step and layer modes: every Nth")
    p.add_argument("--repeat-chunks", type=int, default=9, help="chunks of the repeat checks")
    p.add_argument("--cpu-threads", type=int, default=16)
    p.add_argument("--skip-identity", action="store_true", help="smoke: do not compare the exports")
    return p


def run(argv: list[str]) -> int:
    args = run_parser().parse_args(argv)
    baseline = _load_file("_vs3_baseline", HERE.parent / "native_baseline.py")
    rev = baseline.upstream_revision(Path(args.upstream).resolve())
    if rev != baseline.UPSTREAM_CODE_REVISION:
        print(f"upstream is at {rev}, expected {baseline.UPSTREAM_CODE_REVISION}", file=sys.stderr)
        return 5
    out = Path(args.out)
    if list(out.glob("rollout-rank*.json")):
        print(f"{out} holds a finished run", file=sys.stderr)
        return 4
    (out / "private").mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    cmd += ["--local-addr=127.0.0.1", f"--nproc_per_node={WORLD}", str(HERE), "worker", *argv]
    env = dict(os.environ, PYTHONPATH=str(Path(args.upstream).resolve()))
    env["OMP_NUM_THREADS"] = str(args.cpu_threads)
    return subprocess.call(cmd, env=env)


def main() -> int:
    argv = sys.argv[1:]
    cmd = argv[0] if argv else ""
    if cmd == "worker":
        worker(argv[1:])
        return 0
    if cmd == "prepare-worker":
        prepare_worker(argv[2:] if argv[1:2] == ["--"] else argv[1:])
        return 0
    if cmd == "run":
        return run(argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", add_help=False)
    p = sub.add_parser("prepare")
    p.add_argument("--upstream", required=True)
    p.add_argument("--model-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--resolution", default="512")
    p.add_argument("--cpu-threads", type=int, default=16)
    cli: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cli = argv[:i], argv[i + 1 :]
    return prepare(parser.parse_args(argv), cli)


if __name__ == "__main__":
    sys.exit(main())
