# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Step time, memory and condition of three unmodified VACE pipelines (RFC #1353, row 03(a)).

``run`` measures one arm in one process. ``report`` checks and joins the runs of one job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from rl_engine.models.wan.checkpoint_identity import verify_snapshot
from rl_engine.models.wan.fixtures import fixture_fingerprint, reference_images, require_fixture
from rl_engine.moe.contract import tensor_sha256
from rl_engine.validation.models.native_reference import environment
from tools.validation.models import vace_native_common as common

FIXTURE, CHECKPOINT = "vace-recipe", "wan2.1-vace-1.3b"
ARMS = ("recipe", "diffusers", "omni", "omni-compiled")
WARMUP, REPEATS, ROUNDS = 5, 20, 3
RUN_FIELDS = {
    *("schema_version", "run_id", "job", "arm", "round", "started_at", "command"),
    *("inputs", "sources", "environment", "settings", "attention", "pair_ms", "memory"),
    *("condition_sha256", "load_average"),
}
INPUT_FIELDS = {
    *("fixture", "fixture_sha256", "reference_image_sha256", "initial_latents_sha256"),
    *("checkpoint", "checkpoint_revision", "runner_sha256"),
}
MEMORY_FIELDS = {
    f"{phase}_peak_{kind}_bytes"
    for phase in ("encode", "denoise")
    for kind in ("allocated", "reserved")
}
REPORT_FIELDS = {
    *("schema_version", "verdict", "profile_id", "machine", "torch", "job", "inputs", "arms"),
    *("timing", "condition_difference", "condition_repeat"),
}
ARM_FIELDS = {"sources", "settings", "attention", "versions", "commands", "run_ids", "memory"}
TIMING_FIELDS = {
    *("step", "warmup", "repeats", "rounds", "order", "median_ms", "round_median_ms"),
    *("ratio_to_diffusers_by_round", "pair_ms", "load_average"),
}
# Channels of the condition: content to keep, content to change, mask.
PARTS = {"kept": slice(0, 16), "changed": slice(16, 32), "mask": slice(32, 96)}


class Meter:
    """Hooks on the transformer: time of each CFG pair, peak memory, and the inputs it receives.

    A step is one CFG pair with synchronization on both sides. The scheduler step between two
    pairs is not in it. ``trace_pair`` runs one pair under the profiler; its time is not used.
    """

    def __init__(self, transformer, condition: str, trace_pair: int | None = None):
        self.condition, self.trace_pair, self.profiler = condition, trace_pair, None
        self.calls: list[tuple] = []
        self.pair_ms: list[float] = []
        self.memory: dict[str, int] = {}
        self.received: dict[str, Any] = {}
        self.hooks = [
            transformer.register_forward_pre_hook(self.before, with_kwargs=True),
            transformer.register_forward_hook(self.after),
        ]
        torch.cuda.reset_peak_memory_stats()

    def peak(self, phase: str) -> None:
        self.memory[f"{phase}_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        self.memory[f"{phase}_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()

    def before(self, module, args, kwargs) -> None:
        if not self.calls:
            self.peak("encode")
            self.received = {
                key: value.to("cpu", copy=True) if torch.is_tensor(value) else value
                for key, value in kwargs.items()
                if key in (self.condition, f"{self.condition}_scale", "timestep")
            }
            torch.cuda.reset_peak_memory_stats()
        self.calls.append((kwargs["timestep"], kwargs["encoder_hidden_states"]))
        if len(self.calls) % 2:
            torch.cuda.synchronize()
            if len(self.pair_ms) == self.trace_pair:
                self.profiler = torch.profiler.profile(record_shapes=True)
                self.profiler.start()
            self.start = perf_counter()

    def after(self, module, args, output) -> None:
        if len(self.calls) % 2:
            return
        torch.cuda.synchronize()
        self.pair_ms.append((perf_counter() - self.start) * 1000)
        if len(self.pair_ms) - 1 == self.trace_pair:
            self.profiler.stop()
        self.peak("denoise")

    def close(self) -> list[float]:
        """Remove the hooks and return the timestep of each step."""
        for hook in self.hooks:
            hook.remove()
        steps = [timestep.item() for timestep, _ in self.calls]
        texts = [text for _, text in self.calls]
        if steps[::2] != steps[1::2] or any(
            torch.equal(*pair) for pair in zip(texts[::2], texts[1::2])
        ):
            raise RuntimeError("two calls in a row are not one CFG pair")
        return steps[::2]


def load_recipe_arm(args, fixture):
    recipe = common.load_recipe(args.recipe, args.model)

    def sample(steps, images, latents):
        embeds = [recipe.encode_prompt(fixture[k]) for k in ("prompt", "negative_prompt")]
        return recipe.sample(
            recipe.pipeline,
            prompt_embeds=embeds[0],
            negative_prompt_embeds=embeds[1],
            reference_images=[images],
            num_inference_steps=steps,
            guidance_scale=fixture["sampler"]["cfg_scale"],
            conditioning_scale=fixture["sampler"]["conditioning_scale"],
            output_type="latent",
            return_dict=False,
            num_frames=fixture["pixels"]["frames"],
            height=fixture["pixels"]["height"],
            width=fixture["pixels"]["width"],
            latents=latents,
        )[0]

    return recipe.pipeline, sample, recipe.sources, "control_hidden_states"


def load_diffusers_arm(args, fixture):
    from diffusers import AutoencoderKLWan, WanVACEPipeline

    sources = {"diffusers": common.check_source("diffusers==0.43.0")}
    # As in the example of the pipeline: the VAE in FP32, the rest in BF16.
    vae = AutoencoderKLWan.from_pretrained(
        str(args.model), subfolder="vae", torch_dtype=torch.float32
    )
    pipeline = WanVACEPipeline.from_pretrained(str(args.model), vae=vae, torch_dtype=torch.bfloat16)
    pipeline.to("cuda")

    def sample(steps, images, latents):
        return pipeline(
            prompt=fixture["prompt"],
            negative_prompt=fixture["negative_prompt"],
            reference_images=images,
            num_inference_steps=steps,
            guidance_scale=fixture["sampler"]["cfg_scale"],
            conditioning_scale=fixture["sampler"]["conditioning_scale"],
            output_type="latent",
            num_frames=fixture["pixels"]["frames"],
            height=fixture["pixels"]["height"],
            width=fixture["pixels"]["width"],
            latents=latents,
        ).frames

    return pipeline, sample, sources, "control_hidden_states"


def load_omni_arm(args, fixture):
    """The engine's own worker, in this process, so that hooks can reach the transformer."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig, parse_attention_config
    from vllm_omni.diffusion.registry import get_diffusion_pre_process_func
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    sources = {name: common.check_source(name) for name in ("vllm_omni", "diffusers==0.43.0")}
    config = OmniDiffusionConfig(
        model=str(args.model),
        model_class_name="WanVACEPipeline",
        # The engine's own default on this card is a cuDNN backend.
        diffusion_attention_config=parse_attention_config(attention_backend="TORCH_SDPA"),
        enforce_eager=args.arm == "omni",
    )
    worker = DiffusionWorker(local_rank=0, rank=0, od_config=config, set_proc_title=False)
    pipeline = worker.model_runner.pipeline
    pre_process = get_diffusion_pre_process_func(config)

    def sample(steps, images, latents):
        request = OmniDiffusionRequest(
            prompt={
                "prompt": fixture["prompt"],
                "negative_prompt": fixture["negative_prompt"],
                "multi_modal_data": {"reference_images": images},
            },
            sampling_params=OmniDiffusionSamplingParams(
                height=fixture["pixels"]["height"],
                width=fixture["pixels"]["width"],
                num_frames=fixture["pixels"]["frames"],
                num_inference_steps=steps,
                guidance_scale=fixture["sampler"]["cfg_scale"],
                guidance_scale_provided=True,
                seed=fixture["seeds"]["rollout"],
                latents=latents,
                output_type="latent",
            ),
            request_id=uuid4().hex,
        )
        result = worker.execute_model(pre_process(request), config)
        if result.error:
            raise RuntimeError(result.error)
        return result.output

    return pipeline, sample, sources, "vace_context"


LOADERS = {
    "recipe": load_recipe_arm,
    "diffusers": load_diffusers_arm,
    "omni": load_omni_arm,
    "omni-compiled": load_omni_arm,
}


def image_sha256(image) -> str:
    """Digest of an RGB PIL image, as in the fixture. The pipelines get exactly these objects."""
    pixels = np.asarray(image)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"expected uint8 RGB, got {pixels.dtype} {pixels.shape}")
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def runner_sha256() -> str:
    names = ("vace_native_pipelines.py", "vace_native_common.py", "vace_native_sources.json")
    folder = Path(__file__).parent
    return hashlib.sha256(b"".join((folder / name).read_bytes() for name in names)).hexdigest()


def run(args, cache: Path) -> None:
    from PIL import Image
    from safetensors.torch import save_file

    unset = common.check_environment()
    # Each process compiles from an empty cache.
    os.environ["TRITON_CACHE_DIR"] = str(cache / "triton")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "inductor")
    fixture = require_fixture(FIXTURE, CHECKPOINT)
    checkpoint = verify_snapshot(args.model, CHECKPOINT)
    images = [Image.fromarray(image) for image in reference_images(fixture)]
    shape = [fixture["latent"][k] for k in ("channels", "frames", "height", "width")]
    data = torch.Generator().manual_seed(fixture["seeds"]["data"])
    latents = torch.randn((1, *shape), generator=data)
    started_at = datetime.now(timezone.utc).isoformat()

    pipeline, sample, sources, condition = LOADERS[args.arm](args, fixture)
    transformer = pipeline.transformer
    # What stays on the card is part of both memory peaks.
    on_card = {
        name: sum(p.nbytes for p in getattr(pipeline, name).parameters() if p.is_cuda)
        for name in ("transformer", "text_encoder", "vae")
    }
    torch.manual_seed(fixture["seeds"]["rollout"])
    with torch.no_grad():
        load = [os.getloadavg()[0]]
        meter = Meter(transformer, condition)
        output = sample(fixture["sampler"]["num_inference_steps"], images, latents.cuda())
        timesteps = meter.close()
        load.append(os.getloadavg()[0])
        if output.shape != latents.shape or not output.isfinite().all():
            raise RuntimeError("the pipeline did not return finite latents of the fixture's shape")
        # The same inputs again, so that the profiler does not touch the timed steps.
        trace = Meter(transformer, condition, trace_pair=1)
        sample(2, images, latents.cuda())
        trace.close()
    blocks = len(transformer.blocks) + len(transformer.vace_blocks)
    compiled = args.arm == "omni-compiled"
    attention = common.check_attention(
        trace.profiler.events(), 4 * blocks, regions=2 * blocks if compiled else 0
    )
    if compiled and not any(path.is_file() for path in cache.rglob("*")):
        raise RuntimeError("the compiled run did not use its own cache")

    received = meter.received
    scale = received[f"{condition}_scale"]
    record = {
        "schema_version": "vace-native-pipelines-v1",
        "run_id": uuid4().hex,
        "job": args.job,
        "arm": args.arm,
        "round": args.round,
        "started_at": started_at,
        "command": (
            "python -m tools.validation.models.vace_native_pipelines run"
            f" --arm {args.arm} --round {args.round} --job $JOB --model $MODEL --out $OUT"
            + (" --recipe $IDENTITY_GRPO" if args.arm == "recipe" else "")
        ),
        "inputs": {
            "fixture": FIXTURE,
            "fixture_sha256": fixture_fingerprint(fixture),
            "reference_image_sha256": [image_sha256(image) for image in images],
            "initial_latents_sha256": tensor_sha256(latents),
            "checkpoint": CHECKPOINT,
            "checkpoint_revision": checkpoint["revision"],
            "runner_sha256": runner_sha256(),
        },
        "sources": sources,
        "environment": environment(
            packages=("torch", "diffusers", "transformers", "accelerate"), sources=()
        ),
        "settings": {
            "unset_variables": list(unset),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "transformer_dtypes": Counter(str(p.dtype) for p in transformer.parameters()),
            "vae_dtype": str(pipeline.vae.dtype),
            "text_encoder_dtype": str(pipeline.text_encoder.dtype),
            "modules_on_card_bytes": on_card,
            "condition_dtype": str(received[condition].dtype),
            "hint_scale_dtype": str(getattr(scale, "dtype", type(scale).__name__)),
            "hint_scale": scale.tolist() if torch.is_tensor(scale) else scale,
            "timestep_dtype": str(received["timestep"].dtype),
            "timesteps": timesteps,
        },
        "attention": attention,
        "pair_ms": meter.pair_ms,
        "load_average": load,
        "memory": meter.memory,
        "condition_sha256": tensor_sha256(received[condition]),
    }
    check_run(record)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.round}-{args.arm}"
    save_file({"condition": received[condition].contiguous()}, f"{stem}.safetensors")
    Path(f"{stem}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(args.arm, args.round, median(meter.pair_ms[WARMUP:]), meter.memory, flush=True)


def _fields(label: str, value: Any, expected: set[str]) -> None:
    if not isinstance(value, Mapping) or set(value) != expected:
        found = set(value) if isinstance(value, Mapping) else set()
        raise ValueError(f"{label}: fields differ: {sorted(found ^ expected)}")


def check_run(record: Mapping[str, Any]) -> None:
    """Refuse a run that is incomplete or did not use the declared attention."""
    label = f"{record.get('arm')} round {record.get('round')}"
    _fields(label, record, RUN_FIELDS)
    _fields(f"{label} inputs", record["inputs"], INPUT_FIELDS)
    _fields(f"{label} memory", record["memory"], MEMORY_FIELDS)
    for name in ("run_id", "job", "command", "started_at", "sources", "condition_sha256"):
        if not record[name]:
            raise ValueError(f"{label}: empty {name}")
    if not all(record["inputs"].values()):
        raise ValueError(f"{label}: empty input digest")
    if record["arm"] not in ARMS:
        raise ValueError(f"unknown arm {record['arm']!r}")
    pairs = record["pair_ms"]
    if len(pairs) != WARMUP + REPEATS or not all(math.isfinite(t) and t > 0 for t in pairs):
        raise ValueError(f"{label}: expected {WARMUP + REPEATS} positive step times")
    if len(record["load_average"]) != 2:
        raise ValueError(f"{label}: expected the load average before and after the steps")
    if not all(type(value) is int and value > 0 for value in record["memory"].values()):
        raise ValueError(f"{label}: memory must be positive")
    attention = record["attention"]
    if (attention["backend"], attention["query_dtype"]) != ("flash", "c10::BFloat16"):
        raise ValueError(f"{label}: unexpected attention {attention}")
    # A digest of the results does not show the dtype that the weights were loaded in.
    dtypes = record["settings"]["transformer_dtypes"]
    want = "torch.float32" if record["arm"] == "recipe" else "torch.bfloat16"
    if max(dtypes, key=dtypes.get) != want:
        raise ValueError(f"{label}: the weights are {dtypes}, not {want}")
    if (record["arm"] == "omni-compiled") != bool(attention["compiled_regions"]):
        raise ValueError(f"{label}: {attention['compiled_regions']} compiled regions")


def check_job(runs: Sequence[Mapping[str, Any]]) -> None:
    """Refuse runs that cannot be compared: other inputs or machine, missing or repeated runs."""
    for record in runs:
        check_run(record)
    expected = [(r, ARMS[(i + r) % len(ARMS)]) for r in range(ROUNDS) for i in range(len(ARMS))]
    order = [(r["round"], r["arm"]) for r in sorted(runs, key=lambda r: r["started_at"])]
    if order != expected:
        raise ValueError(f"expected the runs {expected} in this order, got {order}")
    if len({record["run_id"] for record in runs}) != len(runs):
        raise ValueError("one process is counted twice")
    fixture = require_fixture(FIXTURE, CHECKPOINT)
    for name, value in (
        ("fixture_sha256", fixture_fingerprint(fixture)),
        ("reference_image_sha256", fixture["reference_images"]),
        ("runner_sha256", runner_sha256()),
    ):
        if any(record["inputs"][name] != value for record in runs):
            raise ValueError(f"{name} differs from {FIXTURE} or from this tool")

    def shared(record):
        found = record["environment"]
        machine = {k: found[k] for k in ("gpu", "sm", "driver", "cuda")}
        return record["job"], record["inputs"], machine, found["versions"]["torch"]

    if any(shared(record) != shared(runs[0]) for record in runs):
        raise ValueError("the runs differ in job, inputs, machine or torch")
    for arm in ARMS:
        found = [r for r in runs if r["arm"] == arm]
        for name in ("sources", "environment", "settings", "attention"):
            if any(record[name] != found[0][name] for record in found):
                raise ValueError(f"{arm}: {name} changed between rounds")


def _difference(reference: torch.Tensor, actual: torch.Tensor) -> dict[str, float]:
    reference, actual = reference.double(), actual.double()
    norm = reference.norm().item()
    if not norm:
        raise ValueError("the relative error of a zero reference is undefined")
    delta = actual - reference
    return {
        "max_abs": delta.abs().max().item(),
        "relative_l2": delta.norm().item() / norm,
        "unequal_values": int(delta.count_nonzero()),
        "values": delta.numel(),
    }


def condition_difference(
    reference: torch.Tensor, actual: torch.Tensor, references: int
) -> dict[str, dict[str, float]]:
    """Compare two conditions after one cast to BF16, by part and by latent reference frame.

    The first ``references`` latent frames hold the reference images, the last image first.
    Their content is in the kept channels; the changed channels and the mask are zero there.
    """
    if reference.shape != actual.shape or reference.ndim != 5 or reference.shape[1] != 96:
        raise ValueError(f"conditions differ in shape: {reference.shape}, {actual.shape}")
    if not (reference.isfinite().all() and actual.isfinite().all()):
        raise ValueError("a condition has a value that is not finite")
    reference, actual = reference.bfloat16(), actual.bfloat16()
    slices = {name: (slice(None), channels) for name, channels in PARTS.items()}
    for frame in range(references):
        slices[f"kept_reference_frame_{frame}"] = (slice(None), PARTS["kept"], frame)
    return {name: _difference(reference[s], actual[s]) for name, s in slices.items()}


def build_report(
    runs: Sequence[Mapping[str, Any]], conditions: Mapping[tuple[str, int], torch.Tensor]
) -> dict[str, Any]:
    check_job(runs)
    by_arm = {
        arm: sorted((r for r in runs if r["arm"] == arm), key=lambda r: r["round"]) for arm in ARMS
    }
    for record in runs:
        found = tensor_sha256(conditions[record["arm"], record["round"]])
        if found != record["condition_sha256"]:
            raise ValueError(f"{record['arm']} round {record['round']}: condition digest differs")
    medians = {arm: [median(r["pair_ms"][WARMUP:]) for r in found] for arm, found in by_arm.items()}
    fixture = require_fixture(FIXTURE, CHECKPOINT)
    references = len(fixture["reference_images"])
    first = runs[0]
    machine = {k: first["environment"][k] for k in ("gpu", "sm", "driver", "cuda")}
    torch_version = first["environment"]["versions"]["torch"]
    return {
        "schema_version": "vace-native-pipelines-report-v1",
        "verdict": {"valid": True, "runs": len(runs), "checked_by": ["check_job", "check_report"]},
        "profile_id": f"cuda-sm{''.join(map(str, machine['sm']))}-torch{torch_version}",
        "machine": machine,
        "torch": torch_version,
        "job": first["job"],
        "inputs": first["inputs"],
        "arms": {
            arm: {
                **{k: found[0][k] for k in ("sources", "settings", "attention")},
                "versions": found[0]["environment"]["versions"],
                "commands": [r["command"] for r in found],
                "run_ids": [r["run_id"] for r in found],
                "memory": {k: max(r["memory"][k] for r in found) for k in sorted(MEMORY_FIELDS)},
            }
            for arm, found in by_arm.items()
        },
        "timing": {
            "step": "one CFG pair, wall time in ms, without the scheduler step",
            "warmup": WARMUP,
            "repeats": REPEATS,
            "rounds": ROUNDS,
            "order": [[ARMS[(i + r) % len(ARMS)] for i in range(len(ARMS))] for r in range(ROUNDS)],
            "median_ms": {
                arm: median(t for r in found for t in r["pair_ms"][WARMUP:])
                for arm, found in by_arm.items()
            },
            "round_median_ms": medians,
            "ratio_to_diffusers_by_round": {
                arm: [a / b for a, b in zip(medians[arm], medians["diffusers"])] for arm in ARMS
            },
            "pair_ms": {arm: [r["pair_ms"] for r in found] for arm, found in by_arm.items()},
            # One-minute load of the host before and after the steps. A busy host slows the launches.
            "load_average": {
                arm: [r["load_average"] for r in found] for arm, found in by_arm.items()
            },
        },
        "condition_difference": {
            f"{arm}_vs_recipe": condition_difference(
                conditions["recipe", 0], conditions[arm, 0], references
            )
            for arm in ARMS[1:]
        },
        "condition_repeat": {
            arm: {
                "sha256": [r["condition_sha256"] for r in found],
                "max_abs": max(
                    (conditions[arm, 0].double() - conditions[arm, r].double()).abs().max().item()
                    for r in range(1, ROUNDS)
                ),
            }
            for arm, found in by_arm.items()
        },
    }


def check_report(report: Mapping[str, Any]) -> None:
    """Refuse a report with a missing or an unknown field at the levels that hold results.

    Row 03(a) gives time, memory and the condition. The arms encode and sample on their own, so
    a velocity, a hint or a log-probability from them cannot be compared and has no field here.
    """
    _fields("report", report, REPORT_FIELDS)
    _fields("inputs", report["inputs"], INPUT_FIELDS)
    _fields("arms", report["arms"], set(ARMS))
    for arm, found in report["arms"].items():
        _fields(arm, found, ARM_FIELDS)
        _fields(f"{arm} memory", found["memory"], MEMORY_FIELDS)
        if len(found["commands"]) != ROUNDS or not all(found["commands"]):
            raise ValueError(f"{arm}: missing command")
    _fields("timing", report["timing"], TIMING_FIELDS)
    _fields("condition", report["condition_difference"], {f"{a}_vs_recipe" for a in ARMS[1:]})
    _fields("condition repeat", report["condition_repeat"], set(ARMS))
    if report["verdict"].get("valid") is not True:
        raise ValueError("no verdict")


def write_report(report: Mapping[str, Any], path: Path) -> None:
    check_report(report)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    one = commands.add_parser("run", help="measure one arm in this process")
    one.add_argument("--arm", required=True, choices=ARMS)
    one.add_argument("--round", required=True, type=int, choices=range(ROUNDS))
    one.add_argument("--job", required=True, help="one name for all runs that are compared")
    one.add_argument("--model", required=True, type=Path, help="snapshot of Wan2.1-VACE-1.3B")
    one.add_argument("--recipe", type=Path, help="checkout of Identity-GRPO, for the recipe arm")
    one.add_argument("--out", required=True, type=Path)
    join = commands.add_parser("report", help="check and join the runs of one job")
    join.add_argument("--runs", required=True, type=Path)
    join.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "run":
        if args.arm == "recipe" and args.recipe is None:
            parser.error("--arm recipe needs --recipe")
        with tempfile.TemporaryDirectory() as cache:
            run(args, Path(cache))
        return

    from safetensors.torch import load_file

    paths = sorted(args.runs.glob("*.json"))
    runs = [json.loads(path.read_text()) for path in paths]
    conditions = {
        (r["arm"], r["round"]): load_file(path.with_suffix(".safetensors"))["condition"]
        for path, r in zip(paths, runs)
    }
    write_report(build_report(runs, conditions), args.out)


if __name__ == "__main__":
    main()
