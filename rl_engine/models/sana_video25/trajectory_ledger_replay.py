# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SANA-Video 2.5 trajectory ledger, replay and raw denoiser callback (RFC #1177 row 20).

``record`` runs the row 04 rollout through the callback, stores every tensor and returns the
sealed row 02 ledger. ``replay`` feeds the recorded draws back, recomputes every model output
through the callback and raises at the first tensor that differs from its record.
"""

from collections.abc import Callable
from pathlib import Path

import torch

from rl_engine.models.sana_video25.evidence import (
    ArtifactRef,
    EvidenceManifest,
    NoiseDraw,
    Schedule,
    StepGuidance,
    StepLedger,
    StepRecord,
    StreamPair,
    TensorStore,
    load_evidence,
    tensor_digest,
    verify_tensors,
)
from rl_engine.reference.sana_video25 import base_schedule_rng as base

Pair = tuple[torch.Tensor, torch.Tensor]
# ``denoise(video, audio, sigma_v, sigma_a, step, null) -> (velocity_v, velocity_a)``. Raw
# velocities, before guidance, shaped like the latents. ``null`` selects the empty-text call.
# Each call returns new tensors and leaves its inputs alone. The rollout and the training entry
# point both reach the denoiser through this signature.
DenoiseFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, bool], Pair]
# ``guide(step, sigma_v, sigma_a, velocity, call_null) -> (velocity_v, velocity_a)`` owns the
# guidance arithmetic (row 16). It calls ``call_null()`` once when the manifest's schedule
# guides a stream at this step, and not at all otherwise.
GuideFn = Callable[[int, torch.Tensor, torch.Tensor, Pair, Callable[[], Pair]], Pair]


def write(root: Path, manifest: EvidenceManifest, ledger: StepLedger) -> None:
    """Write both documents next to the tensor store that ``record`` filled."""
    (root / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    (root / "ledger.json").write_text(ledger.to_json(), encoding="utf-8")


def read(root: Path) -> tuple[EvidenceManifest, StepLedger]:
    manifest, ledger = (load_evidence(root / name) for name in ("manifest.json", "ledger.json"))
    ledger.validate(manifest)
    return manifest, ledger


def _check_sigmas(schedule: Schedule) -> None:
    tables = base.sigma_tables(schedule.num_steps)
    for stream, table in zip(base.STREAMS, tables, strict=True):
        if getattr(schedule, f"{stream}_sigmas") != tuple(table.tolist()):
            raise ValueError(f"schedule.{stream}_sigmas: not the sigma table of the sampler")


def _wrap_denoiser(denoise: DenoiseFn, guide: GuideFn | None, on_pair: Callable, on_flag: Callable):
    """Row 04 ``velocity_fn`` that hands each pair to ``on_pair(step, name, pair)`` as it appears.

    ``on_flag(step, True)`` runs before the null call and ``on_flag(step, False)`` when a
    step ends without one.
    """

    def velocity_fn(video, audio, sigma_v, sigma_a, step):
        ran = False

        def call_null() -> Pair:
            nonlocal ran
            on_flag(step, True)
            ran = True
            null = denoise(video, audio, sigma_v, sigma_a, step, True)
            on_pair(step, "null_velocity", null)
            return null

        on_pair(step, "latent_before", (video, audio))
        velocity = denoise(video, audio, sigma_v, sigma_a, step, False)
        on_pair(step, "cond_velocity", velocity)
        if guide is not None:
            velocity = guide(step, sigma_v, sigma_a, velocity, call_null)
        if not ran:
            on_flag(step, False)
        on_pair(step, "guided_velocity", velocity)
        return velocity

    return velocity_fn


def record(
    denoise: DenoiseFn,
    manifest: EvidenceManifest,
    store: TensorStore,
    seed: int = 0,
    *,
    guide: GuideFn | None = None,
    eta: float = base.ETA,
) -> StepLedger:
    """Run the rollout from the manifest's initial latents and return its sealed ledger."""
    schedule = manifest.schedule
    _check_sigmas(schedule)
    steps: list[dict] = [{"null_velocity": None} for _ in range(schedule.num_steps)]

    def on_pair(step: int, name: str, pair: Pair) -> None:
        steps[step][name] = StreamPair(store.put(pair[0]), store.put(pair[1]))

    velocity_fn = _wrap_denoiser(denoise, guide, on_pair, lambda step, ran: None)
    initial = (store.load(manifest.inputs[f"{stream}_latent_init"]) for stream in base.STREAMS)
    *final, draws = base.rollout(velocity_fn, *initial, seed, steps=schedule.num_steps, eta=eta)
    on_pair(-1, "latent_after", final)
    for fields, following in zip(steps, steps[1:], strict=False):
        fields["latent_after"] = following["latent_before"]
    records = [
        StepRecord(
            step=i,
            sigma_video=schedule.video_sigmas[i : i + 2],
            sigma_audio=schedule.audio_sigmas[i : i + 2],
            guidance=StepGuidance(flags.video, flags.audio, fields["null_velocity"] is not None),
            renoise_draws=tuple(
                NoiseDraw(stream, store.put(noise)) for step, stream, noise in draws if step == i
            ),
            **fields,
        )
        for i, (fields, flags) in enumerate(zip(steps, schedule.guidance, strict=True))
    ]
    return StepLedger.create(manifest=manifest, steps=records)


def replay(
    denoise: DenoiseFn,
    manifest: EvidenceManifest,
    ledger: StepLedger,
    store: TensorStore,
    *,
    checkpoint: ArtifactRef,
    guide: GuideFn | None = None,
    eta: float = base.ETA,
) -> Pair:
    """Replay ``ledger`` through ``denoise`` and return the final latents.

    Before the first denoiser call the manifest must name ``checkpoint`` and the sampler's
    sigmas, the ledger must be complete, in order and sealed for the manifest, and the store
    must hold every tensor. Each step then compares its latents before the call and each
    recomputed pair as it appears with the record. A null call the record does not have is
    refused before it runs. The first difference raises.
    """
    recorded = manifest.artifacts[manifest.adapter.base_artifact]
    if recorded != checkpoint:
        raise ValueError(f"the ledger's checkpoint is {recorded}, not {checkpoint}")
    _check_sigmas(manifest.schedule)
    ledger.validate(manifest)
    verify_tensors(ledger, store)

    def on_flag(step: int, ran: bool) -> None:
        if ledger.steps[step].guidance.null_call_executed != ran:
            raise ValueError(f"step {step}: guidance flag differs from the ledger")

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
    velocity_fn = _wrap_denoiser(denoise, guide, on_pair, on_flag)
    start, last = ledger.steps[0].latent_before, ledger.num_steps - 1
    initial = store.load(start.video), store.load(start.audio)
    final = base.rollout(velocity_fn, *initial, draws=draws, steps=ledger.num_steps, eta=eta)[:2]
    on_pair(last, "latent_after", final)
    return final
