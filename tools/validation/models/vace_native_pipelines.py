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
TORCH = "2.14.0"
ARM_SOURCES = {
    "recipe": {"identity-grpo", "diffusers==0.35.0"},
    "diffusers": {"diffusers==0.43.0"},
    "omni": {"vllm_omni", "diffusers==0.43.0"},
    "omni-compiled": {"vllm_omni", "diffusers==0.43.0"},
}
# Parameters by dtype. Diffusers keeps 140 in FP32. The engine fuses q, k and v.
ARM_DTYPES = {
    "recipe": {"torch.float32": 1264},
    "diffusers": {"torch.bfloat16": 1124, "torch.float32": 140},
    "omni": {"torch.bfloat16": 1084},
    "omni-compiled": {"torch.bfloat16": 1084},
}
# Self and cross attention of 30 main and 15 control blocks, in two CFG branches.
CALLS = 2 * (30 + 15) * 2
# Channels of the condition: content to keep, content to change, mask.
PARTS = {"kept": slice(0, 16), "changed": slice(16, 32), "mask": slice(32, 96)}

# The fields of each level. A name without a mapping holds a value that is not empty.
CHECKED_APART = object()
MACHINE_FIELDS = dict.fromkeys(("gpu", "gpu_count", "sm", "driver", "cuda"))
VERSION_FIELDS = dict.fromkeys(("torch", "diffusers", "transformers", "accelerate"))
INPUT_FIELDS = dict.fromkeys(
    (
        *("fixture", "fixture_sha256", "reference_image_sha256", "initial_latents_sha256"),
        *("checkpoint", "checkpoint_revision", "runner_sha256"),
    )
)
MEMORY_FIELDS = dict.fromkeys(
    f"{phase}_peak_{kind}_bytes"
    for phase in ("encode", "denoise")
    for kind in ("allocated", "reserved")
)
# ``check_program`` compares the sources and the parameters with the tables above.
PROGRAM_FIELDS = {
    "sources": CHECKED_APART,
    "settings": {
        **dict.fromkeys(
            (
                *("unset_variables", "matmul_allow_tf32", "cudnn_allow_tf32", "vae_dtype"),
                *("text_encoder_dtype", "condition_dtype", "hint_scale_dtype", "hint_scale"),
                *("timestep_dtype", "timesteps"),
            )
        ),
        "transformer_dtypes": CHECKED_APART,
        "modules_on_card_bytes": dict.fromkeys(("transformer", "text_encoder", "vae")),
    },
    "attention": dict.fromkeys(("backend", "query_dtype", "calls", "compiled_regions")),
}
RUN_FIELDS = {
    **dict.fromkeys(("schema_version", "run_id", "job", "arm", "round", "started_at", "command")),
    **dict.fromkeys(("pair_ms", "condition_sha256", "load_average")),
    **PROGRAM_FIELDS,
    "inputs": INPUT_FIELDS,
    "environment": {**MACHINE_FIELDS, "versions": VERSION_FIELDS, "revisions": {}},
    "memory": MEMORY_FIELDS,
}
DIFFERENCE_FIELDS = dict.fromkeys(("max_abs", "relative_l2", "unequal_values", "values"))
REPORT_FIELDS = {
    **dict.fromkeys(("schema_version", "profile_id", "torch", "job")),
    "verdict": dict.fromkeys(("valid", "runs")),
    "machine": MACHINE_FIELDS,
    "inputs": INPUT_FIELDS,
    "arms": dict.fromkeys(
        ARMS,
        {
            **PROGRAM_FIELDS,
            **dict.fromkeys(("commands", "run_ids")),
            "versions": VERSION_FIELDS,
            "memory": MEMORY_FIELDS,
        },
    ),
    "timing": {
        **dict.fromkeys(("step", "warmup", "repeats", "rounds", "order")),
        **dict.fromkeys(("median_ms", "round_median_ms"), dict.fromkeys(ARMS)),
        **dict.fromkeys(("ratio_to_diffusers_by_round", "pair_ms"), dict.fromkeys(ARMS)),
        "load_average": dict.fromkeys(ARMS),
    },
    "condition_difference": dict.fromkeys(
        (f"{arm}_vs_recipe" for arm in ARMS[1:]),
        # Both reference images of the fixture have a latent frame.
        dict.fromkeys(
            (*PARTS, "kept_reference_frame_0", "kept_reference_frame_1"), DIFFERENCE_FIELDS
        ),
    ),
    "condition_repeat": dict.fromkeys(ARMS, dict.fromkeys(("sha256", "max_abs"))),
}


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

    sources = {"diffusers==0.43.0": common.check_source("diffusers==0.43.0")}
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
    config.enrich_config()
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
    check_condition(args.arm, received[condition], fixture)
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
        "environment": {
            **environment(packages=tuple(VERSION_FIELDS), sources=()),
            "gpu_count": torch.cuda.device_count(),
        },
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


def check_fields(label: str, value: Any, expected: Any) -> None:
    """Refuse a missing, an unknown or an empty field, at each level that ``expected`` names."""
    if expected is CHECKED_APART:
        if not isinstance(value, Mapping) or not value:
            raise ValueError(f"{label}: expected fields, got {value!r}")
    elif isinstance(expected, Mapping):
        found = set(value) if isinstance(value, Mapping) else set()
        if not isinstance(value, Mapping) or found != set(expected):
            raise ValueError(f"{label}: fields differ: {sorted(found ^ set(expected))}")
        for name, fields in expected.items():
            check_fields(f"{label} {name}", value[name], fields)
    elif isinstance(value, Mapping):
        raise ValueError(f"{label}: expected a value, got the fields {sorted(value)}")
    elif value is None or value in ("", [], ()):
        raise ValueError(f"{label}: empty")
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_fields(label, item, None)


def check_program(label: str, arm: str, found: Mapping[str, Any], torch_version: str) -> None:
    """Refuse an arm that did not run the pinned program with the declared weights and kernels."""
    if torch_version != TORCH:
        raise ValueError(f"{label}: torch {torch_version}, expected {TORCH}")
    sources = found["sources"]
    if set(sources) != ARM_SOURCES[arm] or any(
        sources[name] not in common.source_records(name) for name in sources
    ):
        raise ValueError(f"{label}: the sources are not the pinned ones: {sources}")
    dtypes = found["settings"]["transformer_dtypes"]
    if dtypes != ARM_DTYPES[arm]:
        raise ValueError(f"{label}: the weights are {dtypes}, not {ARM_DTYPES[arm]}")
    attention = found["attention"]
    kernel = tuple(attention[name] for name in ("backend", "query_dtype", "calls"))
    if kernel != ("flash", "c10::BFloat16", CALLS):
        raise ValueError(f"{label}: unexpected attention {attention}")
    regions = CALLS // 2 if arm == "omni-compiled" else 0
    if attention["compiled_regions"] != regions:
        raise ValueError(
            f"{label}: expected {regions} compiled regions, got {attention['compiled_regions']}"
        )


def check_condition(label: str, value: torch.Tensor, fixture: Mapping[str, Any]) -> None:
    shape = (1, 96, *(fixture["latent"][k] for k in ("frames", "height", "width")))
    if value.shape != shape:
        raise ValueError(f"{label}: condition of shape {tuple(value.shape)}, expected {shape}")
    if not value.isfinite().all():
        raise ValueError(f"{label}: the condition has a value that is not finite")


def check_run(record: Mapping[str, Any]) -> None:
    """Refuse a run that is incomplete or did not use the declared program and attention."""
    label = f"{record.get('arm')} round {record.get('round')}"
    check_fields(label, record, RUN_FIELDS)
    if record["arm"] not in ARMS:
        raise ValueError(f"unknown arm {record['arm']!r}")
    pairs = record["pair_ms"]
    if len(pairs) != WARMUP + REPEATS or not all(math.isfinite(t) and t > 0 for t in pairs):
        raise ValueError(f"{label}: expected {WARMUP + REPEATS} positive step times")
    if len(record["load_average"]) != 2:
        raise ValueError(f"{label}: expected the load average before and after the steps")
    if not all(type(value) is int and value > 0 for value in record["memory"].values()):
        raise ValueError(f"{label}: memory must be positive")
    check_program(label, record["arm"], record, record["environment"]["versions"]["torch"])


def check_job(runs: Sequence[Mapping[str, Any]]) -> None:
    """Refuse runs that cannot be compared: other inputs or machine, missing or repeated runs."""
    for record in runs:
        check_run(record)
    expected = [(r, arm) for r in range(ROUNDS) for arm in ARMS[r:] + ARMS[:r]]
    ordered = sorted(runs, key=lambda r: r["started_at"])
    order = [(r["round"], r["arm"]) for r in ordered]
    if order != expected:
        raise ValueError(f"expected the runs {expected} in this order, got {order}")
    if len({record["run_id"] for record in runs}) != len(runs):
        raise ValueError("one process is counted twice")
    # A run lasts at least as long as its timed steps.
    starts = [datetime.fromisoformat(record["started_at"]) for record in ordered]
    for record, start, following in zip(ordered, starts, starts[1:]):
        if (following - start).total_seconds() * 1000 < sum(record["pair_ms"]):
            raise ValueError(f"{record['arm']} round {record['round']}: runs overlap in time")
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
        machine = {k: found[k] for k in MACHINE_FIELDS}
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
    fixture = require_fixture(FIXTURE, CHECKPOINT)
    for record in runs:
        label = f"{record['arm']} round {record['round']}"
        value = conditions[record["arm"], record["round"]]
        check_condition(label, value, fixture)
        if tensor_sha256(value) != record["condition_sha256"]:
            raise ValueError(f"{label}: condition digest differs")
    medians = {arm: [median(r["pair_ms"][WARMUP:]) for r in found] for arm, found in by_arm.items()}
    references = len(fixture["reference_images"])
    first = runs[0]
    machine = {k: first["environment"][k] for k in MACHINE_FIELDS}
    torch_version = first["environment"]["versions"]["torch"]
    return {
        "schema_version": "vace-native-pipelines-report-v1",
        "verdict": {"valid": True, "runs": len(runs)},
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
            "order": [list(ARMS[r:] + ARMS[:r]) for r in range(ROUNDS)],
            "median_ms": {
                arm: median(t for r in found for t in r["pair_ms"][WARMUP:])
                for arm, found in by_arm.items()
            },
            "round_median_ms": medians,
            "ratio_to_diffusers_by_round": {
                arm: [a / b for a, b in zip(medians[arm], medians["diffusers"])] for arm in ARMS
            },
            "pair_ms": {arm: [r["pair_ms"] for r in found] for arm, found in by_arm.items()},
            # One-minute load of the host around the steps. A busy host slows the launches.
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
    """Refuse a report with a missing, an unknown or an empty field at any level.

    Row 03(a) gives time, memory and the condition. The arms encode and sample on their own, so
    a velocity, a hint or a log-probability from them cannot be compared and has no field here.
    """
    check_fields("report", report, REPORT_FIELDS)
    for arm, found in report["arms"].items():
        check_program(arm, arm, found, found["versions"]["torch"])
        if len(found["commands"]) != ROUNDS:
            raise ValueError(f"{arm}: missing command")
    if report["verdict"]["valid"] is not True:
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
