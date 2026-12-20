# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SANA-Video 2.5 trajectory ledger, replay and raw denoiser callback (RFC #1177 row 20).

``record`` runs the row 04 rollout through the callback and returns the ledger. ``replay`` feeds
the recorded draws back, recomputes every model output through the callback and raises at the
first tensor that differs from its record. The ledger lives in memory: the file reader and
writer, which also validate the structure of a ledger, build on the row 02 schema and follow it.
"""

from collections.abc import Callable
from itertools import zip_longest

import torch

from rl_engine.reference.sana_video25 import base_schedule_rng as base

VERSION = 1  # trajectory ledger schema
Pair = tuple[torch.Tensor, torch.Tensor]
# ``denoise(video, audio, sigma_v, sigma_a, step, null) -> (velocity_v, velocity_a)``. Raw
# velocities, before guidance, shaped like the latents. ``null`` selects the empty-text call.
# Each call returns new tensors and leaves its inputs alone. The rollout and the training entry
# point both reach the denoiser through this signature.
DenoiseFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, bool], Pair]
# ``guide(step, sigma_v, sigma_a, conditional, call_null) -> (velocity_v, velocity_a)`` owns the
# guidance arithmetic (row 16). It calls ``call_null()`` at most once, when a stream needs the
# empty-text velocities. Whether it called is the guidance flag of the step.
GuideFn = Callable[[int, torch.Tensor, torch.Tensor, Pair, Callable[[], Pair]], Pair]


def _header(checkpoint: str, steps: int, eta: float) -> dict:
    header = {"version": VERSION, "checkpoint": checkpoint, "steps": steps, "eta": eta}
    return header | {"shifts": (base.VIDEO_SHIFT, base.AUDIO_SHIFT)}


def _match(where: str, name: str, want: Pair, got: Pair) -> None:
    for stream, w, g in zip(base.STREAMS, want, got, strict=True):
        # Bytes, not values: 0.0 and -0.0 are equal numbers.
        same = torch.equal(w.unsqueeze(-1).view(torch.uint8), g.unsqueeze(-1).view(torch.uint8))
        if w.dtype != g.dtype or not same:
            raise ValueError(f"{where}: {stream} {name} differs from the ledger")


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
            on_pair(step, "null", null)
            return null

        on_pair(step, "latents", (video, audio))
        velocity = denoise(video, audio, sigma_v, sigma_a, step, False)
        on_pair(step, "conditional", velocity)
        if guide is not None:
            velocity = guide(step, sigma_v, sigma_a, velocity, call_null)
        if not ran:
            on_flag(step, False)
        on_pair(step, "guided", velocity)
        return velocity

    return velocity_fn


def record(
    denoise: DenoiseFn,
    video: torch.Tensor,
    audio: torch.Tensor,
    seed: int = 0,
    *,
    checkpoint: str,
    guide: GuideFn | None = None,
    steps: int = base.STEPS,
    eta: float = base.ETA,
) -> dict:
    """Run the rollout and return its ledger.

    The header binds the schema version, checkpoint ID, step count, ``eta`` and both shifts.
    Each of ``records`` holds copies, taken as each pair appears, of one step's ``latents`` and
    ``conditional``, ``null`` and ``guided`` velocities. ``null`` is ``None`` when that call did
    not run. ``draws`` is the row 04 draw ledger and ``final`` the latents after the last update.
    """
    records: list[dict] = [{"null": None} for _ in range(steps)]

    def on_pair(step: int, name: str, pair: Pair) -> None:
        records[step][name] = pair[0].clone(), pair[1].clone()  # a guide may work in place

    velocity_fn = _wrap_denoiser(denoise, guide, on_pair, lambda step, ran: None)
    video, audio, draws = base.rollout(velocity_fn, video, audio, seed, steps=steps, eta=eta)
    ledger = {"records": records, "draws": draws, "final": (video, audio)}
    return _header(checkpoint, steps, eta) | ledger


def replay(
    denoise: DenoiseFn,
    ledger: dict,
    *,
    checkpoint: str,
    guide: GuideFn | None = None,
    steps: int = base.STEPS,
    eta: float = base.ETA,
) -> Pair:
    """Replay ``ledger`` through ``denoise`` and return the final latents.

    Before the first denoiser call the header must equal ``checkpoint``, ``steps``, ``eta`` and
    the sampler's shifts, and the draws must be complete and in order. Each step
    then compares its latents before the call and each recomputed pair as it appears with the
    record. A null call the record does not have is refused before it runs. The first difference
    raises.
    """
    for key, want in _header(checkpoint, steps, eta).items():
        if ledger[key] != want:
            raise ValueError(f"ledger {key} is {ledger[key]!r}, not {want!r}")
    records, draws = ledger["records"], ledger["draws"]
    # Row 04 draws video then audio at every update but the last.
    order = ((i, s) for i in range(steps - 1) for s in base.STREAMS)
    found = (draw[:2] for draw in draws)
    for k, (got, want) in enumerate(zip_longest(found, order, fillvalue="nothing")):
        if got != want:
            raise ValueError(f"draw {k}: expected {want}, found {got}")

    def on_flag(step: int, ran: bool) -> None:
        if (records[step]["null"] is not None) != ran:
            raise ValueError(f"step {step}: guidance flag differs from the ledger")

    def on_pair(step: int, name: str, pair: Pair) -> None:
        _match(f"step {step}", name, records[step][name], pair)

    velocity_fn = _wrap_denoiser(denoise, guide, on_pair, on_flag)
    final = base.rollout(velocity_fn, *records[0]["latents"], draws=draws, steps=steps, eta=eta)[:2]
    _match("after the last step", "latents", ledger["final"], final)
    return final
