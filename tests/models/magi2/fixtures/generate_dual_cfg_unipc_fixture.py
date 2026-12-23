# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Generate the pinned official MAGI-2 Preview dual-CFG fixture (RFC #1114 row 09).

The pinned SandAI sampler imports ``diffusers`` and SandAI inference packages that are
unused by its CFG/scheduler path. Minimal import shims are installed before loading
the pinned source file; all computations run the official classes and methods.

Usage (from the repository root)::

    python3 tests/models/magi2/fixtures/generate_dual_cfg_unipc_fixture.py \\
        --sampler-source /path/to/MAGI-2-preview/inference/pipeline/sampler.py
"""

from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import importlib.util
import inspect
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PINNED_SOURCE_REVISION = "073c84f2102ec3c9287623113a103c14402770ad"
PINNED_SAMPLER_SHA256 = "6e927a1cbb226528fb10761262c03d6d52e8d7ef085f13051324fa6edcd6f3a3"
VIDEO_CFG_SCALE = 5.0
AUDIO_CFG_SCALE = 7.0
NUM_INFERENCE_STEPS = 100
SOLVER_ORDER = 2
SOLVER_TYPE = "bh2"
SHIFT = 7.0
SEED = 20261223
TARGET_STEPS = (0, 50, 99)
VIDEO_SHAPE = (1, 2, 2, 2)
AUDIO_SHAPE = (1, 1, 3)

_DEFAULT_OUTPUT = Path(__file__).with_name("dual_cfg_unipc_official_fixture.json")


class _Config:
    def __init__(self, **values: object) -> None:
        self.__dict__.update(values)


def _register_to_config(init):
    signature = inspect.signature(init)

    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = dict(bound.arguments)
        values.pop("self")
        init(self, *args, **kwargs)
        self.config = _Config(**values)

    return wrapper


@dataclass
class _SchedulerOutput:
    prev_sample: torch.Tensor


@dataclass
class _CFGConfig:
    video_txt_guidance_scale: float
    audio_txt_guidance_scale: float
    use_cfg_trick: bool = False
    cfg_trick_start_frame: int = 0
    cfg_trick_value: float = 0.0
    use_dynamic_cfg: bool = False
    dynamic_cfg_start_t: int = 0
    dynamic_cfg_cutoff_value: float = 0.0
    use_skimmed_cfg_linear: bool = False
    skimmed_cfg_scale: float = 0.0
    cfg_rescale: float = 0.0


class _SchedulerMixin:
    pass


class _ConfigMixin:
    pass


class _KarrasSchedulersMeta(type):
    def __iter__(cls):
        return iter(())


class _KarrasSchedulers(metaclass=_KarrasSchedulersMeta):
    pass


def _install_shims() -> None:
    def module(name: str, **attrs: object) -> None:
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        sys.modules[name] = mod

    module("diffusers")
    module("diffusers.schedulers")
    module(
        "diffusers.schedulers.scheduling_utils",
        SchedulerMixin=_SchedulerMixin,
        SchedulerOutput=_SchedulerOutput,
        KarrasDiffusionSchedulers=_KarrasSchedulers,
    )
    module(
        "diffusers.configuration_utils",
        ConfigMixin=_ConfigMixin,
        register_to_config=_register_to_config,
    )
    module("diffusers.utils", deprecate=lambda *a, **k: None)
    module(
        "diffusers.utils.torch_utils",
        randn_tensor=lambda shape, generator=None, device=None, dtype=None: torch.randn(
            shape, generator=generator, device=device, dtype=dtype
        ),
    )
    module("tqdm", tqdm=lambda iterable, **kwargs: iterable)
    module("inference")
    module("inference.infra")
    module("inference.infra.distributed", psm=object())
    module("inference.pipeline")
    module(
        "inference.pipeline.preview_data_proxy",
        CFGConfig=_CFGConfig,
        Magi2DataProxy=object,
        ModelInput=object,
        SamplerInput=object,
    )


def _load_official_sampler(path: Path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PINNED_SAMPLER_SHA256:
        raise SystemExit(f"sampler sha256 mismatch: expected {PINNED_SAMPLER_SHA256}, got {digest}")
    _install_shims()
    spec = importlib.util.spec_from_file_location("inference.pipeline.sampler", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load sampler source at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["inference.pipeline.sampler"] = module
    spec.loader.exec_module(module)
    return module


def _encode_tensor(tensor: torch.Tensor) -> dict[str, object]:
    cpu = tensor.detach().to("cpu").contiguous()
    if cpu.dtype != torch.float32:
        raise ValueError(f"fixture encoding expects float32 tensors, got {cpu.dtype}")
    array = np.asarray(cpu.numpy(), dtype="<f4")
    return {
        "dtype": "float32",
        "shape": list(cpu.shape),
        "data": base64.b64encode(array.tobytes()).decode("ascii"),
    }


def _encode_optional(tensor: torch.Tensor | None) -> dict[str, object] | None:
    return None if tensor is None else _encode_tensor(tensor)


def _capture_state(scheduler, *, started: bool) -> dict[str, object]:
    step_index = scheduler.step_index if started else 0
    this_order = getattr(scheduler, "this_order", None)
    return {
        "step_index": int(step_index),
        "lower_order_nums": int(scheduler.lower_order_nums),
        "this_order": int(this_order) if this_order is not None else None,
        "last_sample": _encode_optional(scheduler.last_sample),
        "model_outputs": [_encode_optional(item) for item in scheduler.model_outputs],
        "timestep_list": [
            int(item.item()) if item is not None else None for item in scheduler.timestep_list
        ],
    }


def build_fixture(sampler_source: Path) -> dict[str, object]:
    official = _load_official_sampler(sampler_source)
    generator = torch.Generator().manual_seed(SEED)

    def randn(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float32)

    video_latent = randn(VIDEO_SHAPE)
    audio_latent = randn(AUDIO_SHAPE)
    inputs = [
        {
            "video_cond": randn(VIDEO_SHAPE),
            "video_uncond": randn(VIDEO_SHAPE),
            "audio_cond": randn(AUDIO_SHAPE),
            "audio_uncond": randn(AUDIO_SHAPE),
        }
        for _ in range(NUM_INFERENCE_STEPS)
    ]

    video_scheduler = official.FlowUniPCMultistepScheduler()
    audio_scheduler = official.FlowUniPCMultistepScheduler()
    video_scheduler.set_timesteps(NUM_INFERENCE_STEPS, shift=SHIFT)
    audio_scheduler.set_timesteps(NUM_INFERENCE_STEPS, shift=SHIFT)
    if not torch.equal(video_scheduler.sigmas, audio_scheduler.sigmas):
        raise RuntimeError("official schedule mismatch between video and audio schedulers")

    sampler = official.Magi2PreviewSampler.__new__(official.Magi2PreviewSampler)
    sampler.device = torch.device("cpu")
    cfg_config = official.CFGConfig(
        video_txt_guidance_scale=VIDEO_CFG_SCALE,
        audio_txt_guidance_scale=AUDIO_CFG_SCALE,
    )
    timestep_tensors = list(video_scheduler.timesteps)
    video_scales, audio_scales = sampler.precalculate_cfg(
        timestep_tensors, latent_length=VIDEO_SHAPE[0], cfg_config=cfg_config
    )

    timesteps = [int(t.item()) for t in video_scheduler.timesteps]
    recorded: dict[str, list[torch.Tensor]] = {
        key: []
        for key in (
            "video_cond",
            "video_uncond",
            "audio_cond",
            "audio_uncond",
            "guided_video_velocity",
            "guided_audio_velocity",
            "next_video_latent",
            "next_audio_latent",
        )
    }
    target_steps: list[dict[str, object]] = []
    current_video, current_audio = video_latent.clone(), audio_latent.clone()

    for index, step_inputs in enumerate(inputs):
        timestep = video_scheduler.timesteps[index]
        model_output = (
            torch.stack([step_inputs["video_cond"][0], step_inputs["video_uncond"][0]], dim=0),
            torch.stack([step_inputs["audio_cond"][0], step_inputs["audio_uncond"][0]], dim=0),
        )
        pre_state = None
        if index in TARGET_STEPS:
            pre_state = {
                "video": _capture_state(video_scheduler, started=index > 0),
                "audio": _capture_state(audio_scheduler, started=index > 0),
            }

        video_scale = video_scales[index]
        audio_scale = audio_scales[index]
        guided_video, guided_audio = sampler.cfg_velocity(
            model_output,
            video_scale,
            audio_scale,
            cfg_config,
            current_video,
            current_audio,
        )
        next_video, next_audio, _, _ = sampler.step(
            model_output,
            current_video,
            current_audio,
            video_scale,
            audio_scale,
            video_scheduler,
            audio_scheduler,
            timestep,
            cfg_config,
        )
        for key, value in (
            ("video_cond", step_inputs["video_cond"]),
            ("video_uncond", step_inputs["video_uncond"]),
            ("audio_cond", step_inputs["audio_cond"]),
            ("audio_uncond", step_inputs["audio_uncond"]),
            ("guided_video_velocity", guided_video),
            ("guided_audio_velocity", guided_audio),
            ("next_video_latent", next_video),
            ("next_audio_latent", next_audio),
        ):
            recorded[key].append(value)
        current_video, current_audio = next_video, next_audio

        if pre_state is not None:
            target_steps.append(
                {
                    "step_index": index,
                    "timestep": timesteps[index],
                    "pre_state": pre_state,
                    "post_state": {
                        "video": _capture_state(video_scheduler, started=True),
                        "audio": _capture_state(audio_scheduler, started=True),
                    },
                }
            )

    return {
        "meta": {
            "row": "RFC #1114 row 09 dual_cfg_unipc",
            "source_revision": PINNED_SOURCE_REVISION,
            "sampler_source_sha256": PINNED_SAMPLER_SHA256,
            "video_cfg_scale": VIDEO_CFG_SCALE,
            "audio_cfg_scale": AUDIO_CFG_SCALE,
            "cfg_scales_from": "Magi2PreviewSampler.precalculate_cfg",
            "solver_order": SOLVER_ORDER,
            "solver_type": SOLVER_TYPE,
            "shift": SHIFT,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "num_train_timesteps": 1000,
            "seed": SEED,
            "video_latent_shape": list(VIDEO_SHAPE),
            "audio_latent_shape": list(AUDIO_SHAPE),
            "target_steps": list(TARGET_STEPS),
            "torch_version": torch.__version__,
        },
        "sigmas": _encode_tensor(video_scheduler.sigmas),
        "timesteps": timesteps,
        "initial_video_latent": _encode_tensor(video_latent),
        "initial_audio_latent": _encode_tensor(audio_latent),
        "steps": {
            key: _encode_tensor(torch.stack(values, dim=0)) for key, values in recorded.items()
        },
        "target_steps": target_steps,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    fixture = build_fixture(args.sampler_source)
    args.output.write_text(
        json.dumps(fixture, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
