# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPS transition, score and trace of the LTX FlowGRPO recipe (RFC #1208 row 37).

Reference: verl-project/verl-omni at ``CODE_REVISION`` (Apache-2.0 code), the ``cps`` branch of
``FlowMatchSDEDiscreteScheduler`` and the ``ltx2_flow_grpo`` adapters for rollout and training.
The tensor operations keep the reference's order, because it changes bits.

Provisional: revisions, checkpoint and settings are those of the LTX-2.3 recipe. When verl-omni
#537 ships the LTX-2.5 recipe, they change together with ``CPS_VERSION``.
"""

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

import torch

from rl_engine.models.ltx.evidence import (
    EvidenceManifest,
    EvidenceTrace,
    Stream,
    TensorRecord,
    _at,
    _input_key,
    _require,
    _require_equal,
    _require_finite,
)
from rl_engine.models.ltx.schedule import STREAM_NAMES, compute_sigma_schedule

CPS_VERSION = "verl-omni-ltx-2.3-cps-v1"
CODE_REVISION = "db64a0c7f94825f39304039ce09158c3d7027302"
CHECKPOINT = ("dg845/LTX-2.3-Diffusers", "01fc4e67e5c88bf8c44f5217b9669b7e496fb985")

# Settings of the launch script ``run_ltx2_3_t2av_lora_v1.sh``. The sigma grid is
# ``compute_sigma_schedule(NUM_STEPS)``, and three of the first twelve steps get a score.
NUM_STEPS = 20
NOISE_LEVEL = 0.8
WINDOW_STEPS = 12
WINDOW_SIZE = 3
WINDOW_SEED = 42

# What an official run records in ``runtime``: the rollout and the training runtime that the
# reference pins, and the settings of the script that the tensors do not show.
OFFICIAL_RUNTIME = {
    "vllm_omni_revision": "6039984e397d3b4b28afd4538fa0207594e3ecba",
    "verl_revision": "f4fb2b63fd00af9bf4c9f584c336436e3cdbc72c",
    "height": 256,
    "width": 384,
    "num_frames": 81,
    "frame_rate": 24.0,
    "guidance_scale": 4.0,
}

# Name, stream, dtype and layout of every tensor of a CPS trace. Axes: S scored steps, B samples,
# N generated rows of both streams, V and A all rows of the video and the audio, C channels.
# The inputs are the transitions of a rollout, so all runs that score them share them. The reference
# rounds a sampled state to BF16 and widens it again before it stores it. It does not store the
# noise.
TensorFormat = tuple[str, Stream | None, str, str]
CPS_INPUTS: tuple[TensorFormat, ...] = (
    ("cps.step", None, "int64", "S"),
    ("cps.sigma", None, "float32", "S"),
    ("cps.sigma_next", None, "float32", "S"),
    ("cps.rows", "video", "bool", "V"),
    ("cps.rows", "audio", "bool", "A"),
    ("cps.latent", None, "float32", "BSNC"),
    ("cps.noise", None, "float32", "BSNC"),
    ("cps.next_latent", None, "float32", "BSNC"),
)
CPS_OUTPUTS: tuple[TensorFormat, ...] = (
    ("cps.velocity", None, "float32", "BSNC"),
    ("cps.mean", None, "float32", "BSNC"),
    ("cps.std", None, "float32", "S"),
    ("cps.score", None, "float32", "BS"),
    ("cps.score", "video", "float32", "BS"),
    ("cps.score", "audio", "float32", "BS"),
)


def scored_steps(global_step: int) -> torch.Tensor:
    """Return the steps that add noise and get a score. The first update has ``global_step`` 1."""
    generator = torch.Generator().manual_seed(WINDOW_SEED + global_step - 1)
    return torch.randperm(WINDOW_STEPS, generator=generator)[:WINDOW_SIZE].sort().values


def generated_rows(
    streams: Mapping[str, torch.Tensor], rows: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """Join the rows ``[B, T, C]`` that a bool mask ``[T]`` selects, video first, in FP32.

    The masks leave out conditioned video rows and audio padding, which get no noise and no score.
    """
    return torch.cat([streams[stream][:, rows[stream]] for stream in STREAM_NAMES], dim=1).float()


def _require_format(shape: torch.Size, **tensors: torch.Tensor) -> None:
    """The reference asserts FP32. A broadcast would compute, but on other values."""
    for name, tensor in tensors.items():
        _require(
            tensor.dtype == torch.float32 and tensor.shape == shape,
            name,
            f"must be torch.float32 {tuple(shape)}, got {tensor.dtype} {tuple(tensor.shape)}",
        )


def _transition_std(sigma_next: torch.Tensor, noise_level: float) -> torch.Tensor:
    return sigma_next * math.sin(noise_level * math.pi / 2)


def cps_transition(
    latent: torch.Tensor,
    velocity: torch.Tensor,
    noise: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the mean, the standard deviation and the next latent of the generated rows.

    ``velocity`` is the guided one, and both sigmas are FP32 and broadcast to ``latent``. The
    rollout uses the noise level 0 for a step that it does not score. The reference draws ``noise``
    for such a step as well.
    """
    _require_format(latent.shape, latent=latent, velocity=velocity, noise=noise)
    std = _transition_std(sigma_next, noise_level)
    clean = latent - sigma * velocity
    noise_estimate = latent + velocity * (1 - sigma)
    mean = clean * (1 - sigma_next) + noise_estimate * torch.sqrt(sigma_next**2 - std**2)
    return mean, std, mean + std * noise


def cps_score(next_latent: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """Return minus the mean squared residual over rows and channels, the recipe's ``log_prob``.

    The rollout scores the sampled state and the trainer the stored one, which was rounded to BF16.
    So the two scores can differ even for equal means.
    """
    _require_format(mean.shape, next_latent=next_latent, mean=mean)
    return (-((next_latent.detach() - mean) ** 2)).mean(dim=(-2, -1))


def stream_scores(
    next_latent: torch.Tensor, mean: torch.Tensor, counts: tuple[int, int]
) -> tuple[torch.Tensor, ...]:
    """Return the score of the video and of the audio alone, which the recipe does not compute.

    ``counts`` holds the number of generated rows of each stream.
    """
    parts = zip(next_latent.split(counts, dim=-2), mean.split(counts, dim=-2))
    return tuple(cps_score(*part) for part in parts)


def joint_score(scores: Sequence[torch.Tensor], counts: tuple[int, int]) -> torch.Tensor:
    """Rebuild the recipe's score from ``stream_scores``.

    Both streams have the same number of channels, so rows weigh like elements.
    """
    weighted = [score * count for score, count in zip(scores, counts)]
    return torch.stack(weighted).sum(dim=0) / sum(counts)


def build_trace(manifest: EvidenceManifest, tensors: Mapping[str, torch.Tensor]) -> EvidenceTrace:
    """Record ``tensors`` in the format of this contract. A stream's key is ``"video.cps.rows"``."""
    inputs, captures = (
        tuple(
            TensorRecord.capture(
                tensors[_input_key(name, stream)], name=name, layout=layout, stream=stream
            )
            for name, stream, _, layout in formats
        )
        for formats in (CPS_INPUTS, CPS_OUTPUTS)
    )
    return EvidenceTrace.seal(replace(manifest, inputs=inputs), captures=captures)


def check_trace(trace: EvidenceTrace, global_step: int) -> None:
    """Check the format, the pinned settings and the scored steps of a trace.

    The recipe fixes the steps, their sigmas and ``cps.std``, so these have to match bit for bit.
    """
    manifest = trace.manifest
    transformer = manifest.components["transformer"]
    checkpoint = transformer.repo, transformer.revision
    with _at("manifest"):
        _require_equal("fixture_version", manifest.fixture_version, CPS_VERSION)
        _require_equal("components.transformer", checkpoint, CHECKPOINT)
        if manifest.producer == "official":
            _require_equal("code_revision", manifest.code_revision, CODE_REVISION)
            for key, value in OFFICIAL_RUNTIME.items():  # 24 and 24.0 differ in a digest
                _require_equal(f"runtime.{key}", repr(manifest.runtime.get(key)), repr(value))

    for path, records, formats in (
        ("manifest.inputs", manifest.inputs, CPS_INPUTS),
        ("captures", trace.captures, CPS_OUTPUTS),
    ):
        for i, (record, expected) in enumerate(itertools.zip_longest(records, formats)):
            actual = record and (record.name, record.stream, record.dtype, record.layout)
            _require_equal(f"{path}[{i}]", actual, expected)

    steps, sigmas = scored_steps(global_step), compute_sigma_schedule(NUM_STEPS)
    window = {"cps.step": steps, "cps.sigma": sigmas[steps], "cps.sigma_next": sigmas[steps + 1]}
    window["cps.std"] = _transition_std(window["cps.sigma_next"], NOISE_LEVEL)
    sizes = {"N": sum(manifest.input("cps.rows", s).nonzero_count for s in STREAM_NAMES)}
    for path, record in trace.tensors():
        _require_finite(path, record)
        for axis, size in zip(record.layout, record.shape):
            _require_equal(f"{path}.shape", size, sizes.setdefault(axis, size))
        if record.name in window:
            expected = TensorRecord.capture(window[record.name], name=record.name, layout="S")
            _require_equal(record.name, record, expected)
