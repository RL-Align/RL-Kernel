# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SANA-Video 2.5 trajectory ledger, replay and raw denoiser callback (RFC #1177 row 20)."""

from collections.abc import Callable
from pathlib import Path

import torch

from rl_engine.models.sana_video25.evidence import (
    INITIAL_LATENT_INPUTS,
    ArtifactRef,
    EvidenceManifest,
    NoiseDraw,
    StepGuidance,
    StepLedger,
    StepRecord,
    StreamGuidance,
    StreamPair,
    TensorStore,
    load_evidence,
    tensor_digest,
    verify_tensors,
)
from rl_engine.reference.sana_video25 import base_schedule_rng as base

Pair = tuple[torch.Tensor, torch.Tensor]
# ``denoise(video, audio, sigma_v, sigma_a, step, null) -> (velocity_v, velocity_a)``. Raw
# velocities, before guidance, with the shape and device of the latents. ``null`` selects the
# empty-text call. Each call returns new tensors and leaves its inputs alone. The rollout and the
# training entry point each bind their text, mask and frame rate and then share this signature.
DenoiseFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, bool], Pair]
# ``guide(step, sigma_v, sigma_a, velocity, call_null) -> (velocity_v, velocity_a)`` owns the
# guidance arithmetic (row 16) and leaves the sigmas alone. At a step that guides a stream it
# calls ``call_null(guided)`` once, where ``guided`` names the streams it guides.
GuideFn = Callable[[int, torch.Tensor, torch.Tensor, Pair, Callable[[StreamGuidance], Pair]], Pair]


def write(root: Path, manifest: EvidenceManifest, ledger: StepLedger) -> None:
    """Write both documents next to the tensor store that ``record`` filled."""
    (root / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    (root / "ledger.json").write_text(ledger.to_json(), encoding="utf-8")


def read(root: Path):
    """Return the manifest and the ledger. ``replay`` checks that they belong together."""
    return load_evidence(root / "manifest.json"), load_evidence(root / "ledger.json")


def _run_rollout(denoise, guide, manifest, store, on_pair, **options):
    """Row 04 rollout of the manifest's case. ``on_pair(step, name, pair)`` gets every pair."""
    schedule = manifest.schedule
    tables = [tuple(table.tolist()) for table in base.sigma_tables(schedule.num_steps, "cpu")]
    if [schedule.video_sigmas, schedule.audio_sigmas] != tables:
        raise ValueError(f"the schedule's sigmas are not those of {schedule.num_steps} steps")

    def check_guidance(step, guided):
        if guided != (planned := schedule.guidance[step]):
            raise ValueError(f"step {step}: {guided}, the schedule has {planned}")

    def velocity_fn(video, audio, sigma_v, sigma_a, step):
        null = None

        def call_null(guided):
            nonlocal null
            check_guidance(step, guided)
            null = denoise(video, audio, sigma_v, sigma_a, step, True)
            on_pair(step, "null_velocity", null)
            return null

        last, name = (step - 1, "latent_after") if step else (0, "latent_before")
        on_pair(last, name, (video, audio))
        velocity = denoise(video, audio, sigma_v, sigma_a, step, False)
        on_pair(step, "cond_velocity", velocity)
        velocity = guide(step, sigma_v, sigma_a, velocity, call_null)
        if null is None:
            check_guidance(step, StreamGuidance(False, False))
        on_pair(step, "guided_velocity", velocity)
        return velocity

    initial = (store.load(manifest.inputs[name]) for name in INITIAL_LATENT_INPUTS.values())
    video, audio, draws = base.rollout(velocity_fn, *initial, steps=schedule.num_steps, **options)
    on_pair(schedule.num_steps - 1, "latent_after", (video, audio))
    return (video, audio), draws


def record(
    denoise: DenoiseFn,
    guide: GuideFn,
    manifest: EvidenceManifest,
    store: TensorStore,
    **options,
) -> StepLedger:
    """Run the rollout, put every tensor into ``store`` and return the sealed ledger.

    ``options`` are ``seed``, ``draws`` and ``eta`` of the row 04 ``rollout``.
    """
    schedule = manifest.schedule
    assert schedule is not None
    steps: list[dict] = [{"null_velocity": None} for _ in range(schedule.num_steps)]

    def on_pair(step: int, name: str, pair: Pair) -> None:
        steps[step][name] = StreamPair(store.put(pair[0]), store.put(pair[1]))

    _, draws = _run_rollout(denoise, guide, manifest, store, on_pair, **options)
    records: list[StepRecord] = []
    for i, (fields, guided) in enumerate(zip(steps, schedule.guidance, strict=True)):
        noise = (NoiseDraw(stream, store.put(draw)) for step, stream, draw in draws if step == i)
        called = fields["null_velocity"] is not None
        if records:
            fields["latent_before"] = records[-1].latent_after
        records.append(
            StepRecord(
                step=i,
                sigma_video=(schedule.video_sigmas[i], schedule.video_sigmas[i + 1]),
                sigma_audio=(schedule.audio_sigmas[i], schedule.audio_sigmas[i + 1]),
                guidance=StepGuidance(guided.video, guided.audio, called),
                renoise_draws=tuple(noise),
                **fields,
            )
        )
    return StepLedger.create(manifest=manifest, steps=records)


def replay(
    denoise: DenoiseFn,
    guide: GuideFn,
    manifest: EvidenceManifest,
    ledger: StepLedger,
    store: TensorStore,
    *,
    checkpoint: ArtifactRef,
    eta: float = base.ETA,
) -> Pair:
    """Replay ``ledger`` through ``denoise`` and return the final latents.

    The checkpoint, both seals and the stored tensors are checked before the first call. Then
    each recomputed pair is compared with its record at once, and the first difference raises.
    """
    recorded = manifest.artifacts[manifest.adapter.base_artifact]
    if recorded != checkpoint:
        raise ValueError(f"the ledger's checkpoint is {recorded}, not {checkpoint}")
    manifest.validate()
    ledger.validate(manifest)
    verify_tensors(manifest, store)
    verify_tensors(ledger, store)

    def on_pair(step: int, name: str, pair: Pair) -> None:
        want = getattr(ledger.steps[step], name)
        for stream, tensor in zip(base.STREAMS, pair, strict=True):
            if tensor_digest(tensor) != getattr(want, stream).sha256:
                raise ValueError(f"step {step}: {stream} {name} differs from the ledger")

    draws = [
        (step.step, draw.stream, store.load(draw.noise))
        for step in ledger.steps
        for draw in step.renoise_draws
    ]
    return _run_rollout(denoise, guide, manifest, store, on_pair, draws=draws, eta=eta)[0]
