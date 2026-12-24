# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Capture a run of NVIDIA's pinned SANA-Video 2.5 sampler as evidence (RFC #1177 row 06).

The sampler runs unchanged from the initial to the final latents, so no media VAE is needed. A
wrapper of the model sees neither guidance nor noise. So a profile hook reads the guided
velocities, the scales and the draws that the sampler used at every latent update.
"""

import hashlib
import sys
from pathlib import Path
from types import ModuleType

import torch

from rl_engine.models.sana_video25.checkpoint_identity import CHECKPOINT
from rl_engine.models.sana_video25.evidence import (
    INITIAL_LATENT_INPUTS,
    STREAMS,
    Comparison,
    ComparisonMetrics,
    EvidenceManifest,
    EvidenceReport,
    NoiseDraw,
    Schedule,
    SourceRevision,
    StepGuidance,
    StepLedger,
    StepRecord,
    StreamGuidance,
    StreamPair,
    TensorStore,
)
from rl_engine.reference.sana_video25.base_schedule_rng import RENOISE_SEED_OFFSET

# The git blob of diffusion/scheduler/sana_video25_sampler.py in the source that row 01 pins.
BLOB_SHA = "d8b981ac57a916b1eecc02da24763198e025b018"
CALL_TENSORS = (
    ("video", "latent"),
    ("audio", "latent"),
    ("video", "sigma"),
    ("audio", "sigma"),
    ("shared", "text_features"),
    ("shared", "text_mask"),
    ("shared", "fps"),
    ("video", "velocity"),
    ("audio", "velocity"),
)


def load_sampler(path: Path) -> ModuleType:
    """Run the pinned sampler file. An import through its package would load the video VAEs."""
    source = path.read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(source) + source).hexdigest()
    if blob != BLOB_SHA:
        raise ValueError(f"{path} has the git blob {blob}, not {BLOB_SHA}")
    sampler = ModuleType(path.stem)
    exec(source, sampler.__dict__)
    return sampler


def _make_step(loop, calls, updates, store) -> StepRecord:
    """``loop`` holds the locals of ``sample_av``, ``updates`` those of both updates and results."""

    def make_pair(name):
        return StreamPair(*(store.put(update[name]) for update in updates))

    video, audio = updates
    cond, *null = (StreamPair(*call[-2:]) for call in calls)
    return StepRecord(
        step=loop["i"],
        sigma_video=(video["s0"], video["s1"]),
        sigma_audio=(audio["s0"], audio["s1"]),
        guidance=StepGuidance(loop["wv"], loop["wa"], bool(null)),
        cond_velocity=cond,
        null_velocity=null[0] if null else None,
        guided_velocity=make_pair("velocity"),
        latent_before=StreamPair(*calls[0][:2]),
        latent_after=make_pair("result"),
        renoise_draws=tuple(
            NoiseDraw(stream, store.put(update["noise"]))
            for stream, update in zip(STREAMS, updates)
            if "noise" in update
        ),
    )


def capture(path: Path, model, *args, store: TensorStore, **identity) -> EvidenceReport:
    """Run the pinned ``sample_av`` without and with hooks and report whether both runs agree.

    ``args`` are its arguments after the model, ``identity`` those of ``EvidenceManifest.create``
    that a run does not show. ``model`` changes neither the settings nor a tensor that it has
    received or returned.
    The report has the manifest and the ledger of the run with hooks. It compares what the sampler
    passes to the model and gets back in every call, the final latents and the states of the global
    generators with the plain run. The sampler draws from its own generator, so every draw and the
    last state are compared with a fresh generator of the same seed.
    """
    if sys.getprofile() is not None:
        raise RuntimeError("another profiler is active")
    sample_av = load_sampler(path).sample_av
    constants = sample_av.__wrapped__.__code__.co_consts
    (update_code,) = (x for x in constants if getattr(x, "co_name", None) == "step")
    device = args[1].device  # that of the audio latents, as in ``sample_av``
    devices = [device] if device.type == "cuda" else []
    expected_calls, loop, steps, updates, comparisons = [], {}, [], [], []
    calls: list = [[]]  # one list for each step

    def generator_states():
        cuda = {"cuda": torch.cuda.get_rng_state(device)} if devices else {}
        return {"cpu": torch.get_rng_state(), **cuda}

    def call_model(*inputs):  # keeps references only, so that no recording acts on the plain run
        velocity = model(*inputs)
        expected_calls.append((*inputs, *velocity))
        return velocity

    def denoise(*inputs):
        velocity = model(*inputs)
        calls[-1].append([*map(store.put, (*inputs, *velocity))])
        return velocity

    def on_event(frame, event, result):
        if event != "return" or frame.f_code is not update_code:
            return
        updates.append({**frame.f_locals, "result": result})
        if len(updates) == len(STREAMS):
            loop.update(frame.f_back.f_locals)
            steps.append(_make_step(loop, calls[-1], updates, store))
            calls.append([])
            updates.clear()

    with torch.random.fork_rng(devices):
        expected_latents = sample_av(call_model, *args)
        expected_states = generator_states()
    expected_calls = [[*map(store.put, call)] for call in expected_calls]  # frees the tensors
    sys.setprofile(on_event)
    try:
        latents = sample_av(denoise, *args)
    finally:
        sys.setprofile(None)
    if sum(map(len, calls)) != len(expected_calls) or max(map(len, calls)) > 2:
        raise RuntimeError("the hooks changed the number of model calls")
    states = {**generator_states(), "sampler": loop["generator"].get_state()}

    def compare(boundary, stream, step, name, lhs, rhs):
        """``lhs`` is a record of the run with hooks and ``rhs`` the expected one."""
        same = lhs.same_tensor(rhs)
        finite = (x.numel - x.nan_count - x.posinf_count - x.neginf_count for x in (lhs, rhs))
        comparison = Comparison(
            boundary=boundary,
            stream=stream,
            tensor=name,
            step=step,
            lhs_role="transformed_config",
            rhs_role="canonical_config",
            lhs=lhs,
            rhs=rhs,
            metrics=ComparisonMetrics(lhs.numel, None, None, None, *finite, same),
            verdict="pass" if same and lhs.finite else "fail",
        )
        comparisons.append(comparison)

    fresh = torch.Generator(device).manual_seed(int(loop["seed"]) + RENOISE_SEED_OFFSET)
    for step, step_calls in zip(steps, calls):
        for boundary, call in zip(("cond_call", "null_call"), step_calls):
            for (stream, name), *records in zip(CALL_TENSORS, call, expected_calls.pop(0)):
                compare(boundary, stream, step.step, name, *records)
        for draw in step.renoise_draws:
            noise = torch.randn(
                draw.noise.shape, device=device, dtype=torch.float32, generator=fresh
            )
            compare("renoise_draw", draw.stream, step.step, "noise", draw.noise, store.put(noise))
    for stream, *latent in zip(STREAMS, latents, expected_latents):
        compare("final_latent", stream, None, "latent", *map(store.put, latent))
    expected_states["sampler"] = fresh.get_state()
    for name, state in states.items():
        compare("rng_state", "shared", None, name, *map(store.put, (state, expected_states[name])))

    inputs = dict(zip(INITIAL_LATENT_INPUTS.values(), calls[0][0]))
    for prefix, call in zip(("", "null_"), max(calls, key=len)):  # a guided step has both calls
        inputs |= {f"{prefix}text_features": call[4], f"{prefix}text_mask": call[5]}
    cfg = loop["cfg"]
    manifest = EvidenceManifest.create(
        reference=SourceRevision(**CHECKPOINT["source"]),
        inputs=inputs,
        schedule=Schedule(
            num_steps=cfg.steps,
            video_sigmas=loop["video_sigmas"].tolist(),
            audio_sigmas=loop["audio_sigmas"].tolist(),
            guidance=tuple(StreamGuidance(x.guidance.video, x.guidance.audio) for x in steps),
            video_cfg_rescale=cfg.video_cfg_rescale,
            eta=cfg.eta,
        ),
        fps=loop["fps"][0].item(),
        **identity,
    )
    return EvidenceReport.create(
        report_kind="forward_invariance",
        manifest=manifest,
        ledger=StepLedger.create(manifest=manifest, steps=steps),
        comparisons=comparisons,
    )
