# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the LTX-2.5 trajectory ledger and its replay (RFC #1208 row 22).

Both callbacks are deterministic stubs, so a passing replay is not model evidence. The rollout is
written out here and shares neither ``model_calls`` nor the loop with the module under test.

To also compare against the reference loop, point ``LTX2_REF`` at a checkout of Lightricks/LTX-2
at ``PINNED_COMMIT`` with its ltx-pipelines dependencies installed.
"""

from __future__ import annotations

import itertools
import json
import os
import pathlib
import subprocess
import sys
from dataclasses import dataclass, fields, replace

import pytest
import torch

from rl_engine.models.ltx import ledger as ledger_module
from rl_engine.models.ltx.evidence import (
    EvidenceError,
    EvidenceManifest,
    EvidenceTrace,
    TensorRecord,
)
from rl_engine.models.ltx.guidance import (
    ONE_STAGE_AUDIO_GUIDANCE,
    ONE_STAGE_VIDEO_GUIDANCE,
    GuidanceParams,
)
from rl_engine.models.ltx.ledger import (
    LedgerWriter,
    ModelCall,
    StreamInput,
    model_calls,
    read_ledger,
    replay,
    write_ledger,
)
from rl_engine.models.ltx.schedule import (
    ONE_STAGE_SIGMAS,
    NoiseDraw,
    ScheduleError,
    StreamState,
    apply_denoise_mask,
    apply_initial_noise,
    euler_step,
)
from tests.models.ltx.test_evidence_schema import OTHER_SHA, _input_index, _manifest, _reseal, _set

PINNED_COMMIT = "c3a7efb18256cba2d76cc32f5b47811d7c9ad642"
STREAMS = ("video", "audio")
SHAPES = {"video": (4, 3), "audio": (3, 2)}
MASKS = ("context_mask", "attention_mask", "keyframes_mask")


# Stub callbacks


def _signal(tensors, rows):
    """Reduce each row to one number. The weights differ by argument and by element."""
    total = torch.zeros(rows)
    for k, tensor in enumerate(tensors, 1):
        if tensor is None:
            total += 0.37 * k
        else:
            flat = tensor.float().reshape(rows, -1)
            total += (flat * torch.linspace(k, 2 * k, flat.shape[1])).sum(1) / flat.shape[1]
    return total


def _velocities(video, audio, keep_mask, shift=0.0):
    """A bounded velocity per stream. Every input, of either stream, reaches both outputs.

    ``video`` and ``audio`` list the latent, then the rest of the stream's input.
    """
    rows = keep_mask.shape[-1]
    keep = _signal([keep_mask.movedim(-1, 0)], rows) * 50 + shift
    signals = _signal(video, rows), 2 * _signal(audio, rows)
    outputs = []
    for (latent, *_), own, other in ((video, *signals), (audio, *reversed(signals))):
        x, pattern = latent.float(), torch.arange(latent[0].numel()).reshape(latent.shape[1:])
        phase = (keep + own + 0.7 * other).reshape(-1, 1, 1) + pattern
        outputs.append((0.5 * x - 0.25 * x.roll(1, 1) + torch.sin(phase)).to(latent.dtype))
    return tuple(outputs)


def _denoise(call, shift=0.0):
    def inputs(x):
        timesteps = x.denoise_mask * x.sigma.reshape(-1, 1, 1)
        enabled = torch.full_like(x.sigma, x.enabled)
        masks = (x.context_mask, x.attention_mask, x.keyframes_mask)
        return (x.latent, x.sigma, timesteps, x.positions, x.context, *masks, enabled)

    return _velocities(inputs(call.video), inputs(call.audio), call.keep_mask, shift)


def _guide(state, velocities, params, sigma):
    """The reference's ``to_denoised`` and ``MultiModalGuider.calculate``, written out."""
    dtype, x, timesteps = state.latent.dtype, state.latent.float(), state.denoise_mask * sigma
    clean = {k: (x - v.float() * timesteps).to(dtype) for k, v in velocities.items()}
    cond = clean["cond"].float()
    uncond, ptb, mod = (clean[k].float() if k in clean else 0.0 for k in ("uncond", "ptb", "mod"))
    pred = (
        cond
        + (params.cfg_scale - 1) * (cond - uncond)
        + params.stg_scale * (cond - ptb)
        + (params.modality_scale - 1) * (cond - mod)
    )
    if params.rescale_scale != 0:
        active = (state.denoise_mask != 0).expand_as(cond)
        factor = _masked_std(cond, active) / _masked_std(pred, active)
        pred = pred * (params.rescale_scale * factor + (1 - params.rescale_scale))
    return clean, pred.to(dtype)


def _masked_std(x, active):
    count = active.sum()
    mean = torch.where(active, x, 0.0).sum() / count
    return torch.where(active, x, mean).std() * ((x.numel() - 1) / (count - 1)).sqrt()


def _reduce(state, velocities, params, sigma):
    """``_guide`` plus the inputs that the reference's reducer leaves out."""
    clean, guided = _guide(state, velocities, params, sigma)
    blocks = -1 if params.stg_blocks is None else sum(params.stg_blocks)
    unused = blocks + 3 * params.skip_step + state.clean_latent.float()
    return clean, (guided.float() + torch.sin(unused) / 4).to(guided.dtype)


# A hand-written rollout


@dataclass(frozen=True)
class Case:
    manifest: EvidenceManifest
    inputs: dict


def _starting_states(inputs):
    states = []
    for stream in STREAMS:
        clean = inputs[f"{stream}.clean_latent"]
        states.append(StreamState(clean, clean, inputs[f"{stream}.denoise_mask"]))
    draws = tuple(NoiseDraw(stream, inputs[f"{stream}.initial_noise"]) for stream in STREAMS)
    return dict(zip(STREAMS, apply_initial_noise(*states, draws)))


def _case(
    batch=1,
    max_batch_size=1,
    steps=4,
    masks=("video.keyframes_mask",),
    video=ONE_STAGE_VIDEO_GUIDANCE,
    audio=ONE_STAGE_AUDIO_GUIDANCE,
    force_uncond_pass=False,
):
    """Build inputs and a manifest. The first latent frame of the video is two tokens."""
    generator = torch.Generator().manual_seed(17)

    def draw(*size, dtype=torch.bfloat16):
        return torch.randn(size, generator=generator).to(dtype)

    inputs, records = {}, []
    for stream, (tokens, channels) in SHAPES.items():
        # Each stream holds one token, moves one halfway and denoises the rest.
        denoise_mask = torch.ones(batch, tokens, 1)
        denoise_mask[:, 0], denoise_mask[:, 1] = 0.0, 0.5
        keyframes = torch.zeros(batch, tokens, 1)
        keyframes[:, :2] = 1.0
        tensors = {
            "initial_noise": ("BTC", draw(batch, tokens, channels)),
            "clean_latent": ("BTC", draw(batch, tokens, channels)),
            "denoise_mask": ("BTC", denoise_mask),
            "positions": ("BATE", draw(batch, 3 if stream == "video" else 1, tokens, 2).float()),
            "context_positive": ("BTC", draw(batch, 5, 4)),
            "context_negative": ("BTC", draw(batch, 5, 4)),
            "context_mask": ("BT", torch.tensor([[1, 1, 1, 0, 0]] * batch)),
            "attention_mask": ("BTS", draw(batch, tokens, tokens).float().sigmoid()),
            "keyframes_mask": ("BTC", keyframes),
        }
        for name, (layout, tensor) in tensors.items():
            if name not in MASKS or f"{stream}.{name}" in masks:
                inputs[f"{stream}.{name}"] = tensor
                records.append(
                    TensorRecord.capture(tensor, name=name, layout=layout, stream=stream)
                )
    for stream, state in _starting_states(inputs).items():
        records.append(
            TensorRecord.capture(state.latent, name="initial_latent", layout="BTC", stream=stream)
        )
    optional = [f"{stream}.{name}" for stream in STREAMS for name in MASKS]
    manifest = _manifest(
        inputs=tuple(records),
        absent_inputs=tuple(key for key in optional if key not in masks),
        run_id="rollout",
    )
    plan = replace(
        manifest.plan,
        sigmas=ONE_STAGE_SIGMAS[: steps + 1],
        video_guidance=video,
        audio_guidance=audio,
        force_uncond_pass=force_uncond_pass,
    )
    runtime = {**manifest.runtime, "max_batch_size": max_batch_size}
    return Case(replace(manifest, plan=plan, runtime=runtime), inputs)


def _whole_batch(stream, state, inputs, step, sigma):
    """Batch every pass of one stream first, as the reference does before it splits."""
    count, batch = len(step.passes), state.latent.shape[0]

    def tiled(tensor):
        return None if tensor is None else torch.cat([tensor] * count)

    names = [f"context_{'negative' if p.negative_context else 'positive'}" for p in step.passes]
    return StreamInput(
        latent=tiled(state.latent),
        sigma=sigma.repeat(count * batch),
        denoise_mask=tiled(state.denoise_mask),
        positions=tiled(inputs[f"{stream}.positions"]),
        context=torch.cat([inputs[f"{stream}.{name}"] for name in names]),
        context_mask=tiled(inputs.get(f"{stream}.context_mask")),
        attention_mask=tiled(inputs.get(f"{stream}.attention_mask")),
        keyframes_mask=tiled(inputs.get(f"{stream}.keyframes_mask")),
        enabled=getattr(step, f"{stream}_enabled"),
    )


def _slice(stream_input, rows):
    values = {f.name: getattr(stream_input, f.name) for f in fields(stream_input)}
    return StreamInput(
        **{k: v[rows] if isinstance(v, torch.Tensor) else v for k, v in values.items()}
    )


def _rollout(case, sink=None, denoise=_denoise, reduce=_reduce, spoil=None, grids=None):
    """Run the case and return its trace.

    A faulty run may change the velocities with ``spoil(step_index, velocities)``, or advance a
    stream on another sigma grid with ``grids``, while it records what the manifest declares.
    """
    manifest, plan, inputs = case.manifest, case.manifest.plan, case.inputs
    sigmas, limit = torch.tensor(plan.sigmas), manifest.runtime["max_batch_size"]
    params = {"video": plan.video_guidance, "audio": plan.audio_guidance}
    grids = {**dict.fromkeys(STREAMS, sigmas), **(grids or {})}
    writer, states, guided = LedgerWriter(manifest, sink), _starting_states(inputs), {}
    for i in range(plan.num_steps):
        step = plan.guidance(i)
        writer.record("latent", {s: states[s].latent for s in STREAMS})
        batch = states["video"].latent.shape[0]
        rows = [(p.pass_id, sample) for p in step.passes for sample in range(batch)]
        outputs, calls = [], []
        if rows:
            whole = [_whole_batch(s, states[s], inputs, step, sigmas[i]) for s in STREAMS]
            keep_mask = step.keep_mask(batch)
        for start in range(0, len(rows), limit):
            part = slice(start, start + limit)
            calls.append(tuple(rows[part]))
            streams = [_slice(x, part) for x in whole]
            outputs.append(denoise(ModelCall(i, calls[-1], *streams, keep_mask[:, :, part])))

        velocities = {p.pass_id: {} for p in step.passes}
        active = [s for s in STREAMS if getattr(step, f"{s}_enabled")]
        for s in active:
            joined = torch.cat([output[STREAMS.index(s)] for output in outputs])
            for j, pass_id in enumerate(velocities):
                velocities[pass_id][s] = joined[j * batch : (j + 1) * batch]
        if spoil is not None:
            spoil(i, velocities)
        for pass_id, tensors in velocities.items():
            writer.record("velocity", tensors, pass_id)
        for s in active:
            own = {pass_id: tensors[s] for pass_id, tensors in velocities.items()}
            clean, guided[s] = reduce(states[s], own, params[s], sigmas[i])
            for pass_id, tensor in clean.items():
                writer.record("clean", {s: tensor}, pass_id)
        writer.record("guided", guided)
        writer.record("blended", {s: apply_denoise_mask(states[s], guided[s]) for s in STREAMS})
        states = {s: euler_step(states[s], guided[s], grids[s], i) for s in STREAMS}
        writer.record("next_latent", {s: states[s].latent for s in STREAMS})
        writer.end_step(step, sigmas, calls)
    return writer.close()


NEUTRAL = GuidanceParams()
CASES = {
    "one-stage": dict(steps=30),
    "all masks": dict(masks=tuple(f"{s}.{name}" for s in STREAMS for name in MASKS)),
    # Steps 1 and 5 skip both streams, 2 and 4 the audio, 3 the video.
    "skipped steps": dict(
        steps=6,
        video=replace(ONE_STAGE_VIDEO_GUIDANCE, skip_step=1),
        audio=replace(ONE_STAGE_AUDIO_GUIDANCE, skip_step=2),
    ),
    "forced uncond": dict(video=NEUTRAL, audio=NEUTRAL, force_uncond_pass=True),
    "microbatches": dict(batch=2, max_batch_size=3),
}
every_case = pytest.mark.parametrize("case", [_case(**c) for c in CASES.values()], ids=CASES)


# The callbacks


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def _first_call():
    """A call in which every optional mask is present and the two streams have equal shapes."""
    generator = torch.Generator().manual_seed(3)

    def stream(sigma):
        return StreamInput(
            latent=torch.randn(2, 4, 3, generator=generator).bfloat16(),
            sigma=torch.full((2,), sigma),
            denoise_mask=torch.rand(2, 4, 1, generator=generator),
            positions=torch.randn(2, 3, 4, 2, generator=generator),
            context=torch.randn(2, 5, 4, generator=generator).bfloat16(),
            context_mask=torch.rand(2, 5, generator=generator),
            attention_mask=torch.rand(2, 4, 4, generator=generator),
            keyframes_mask=torch.rand(2, 4, 1, generator=generator),
            enabled=sigma > 0.6,
        )

    keep_mask = torch.ones(4, 48, 2, dtype=torch.bfloat16)
    return ModelCall(0, (("cond", 0), ("ptb", 0)), stream(0.75), stream(0.5), keep_mask)


@pytest.mark.parametrize("name", [f.name for f in fields(StreamInput)])
def test_denoiser_stub_depends_on_every_input(name):
    call = _first_call()
    before = _denoise(call)
    assert _same(before, _denoise(_first_call()))
    values = {s: getattr(getattr(call, s), name) for s in STREAMS}

    def output(**changes):
        streams = {s: replace(getattr(call, s), **{name: v}) for s, v in changes.items()}
        return _denoise(replace(call, **streams))

    variants = [output(video=values["audio"], audio=values["video"])]
    for s, value in values.items():
        variants.append(output(**{s: not value if name == "enabled" else value * 0.5}))
        if name in MASKS:
            none, ones = output(**{s: None}), output(**{s: torch.ones_like(value)})
            variants += [none, ones]
            assert not torch.equal(none[0], ones[0]) and not torch.equal(none[1], ones[1])
    for variant in variants:
        assert not torch.equal(variant[0], before[0]) and not torch.equal(variant[1], before[1])


def test_denoiser_stub_depends_on_every_perturbed_site():
    call = _first_call()
    outputs = [_denoise(call)]
    for kind, block in itertools.product(range(4), (0, 28, 47)):
        keep_mask = call.keep_mask.clone()
        keep_mask[kind, block] = 0
        outputs.append(_denoise(replace(call, keep_mask=keep_mask)))
    for a, b in itertools.combinations(outputs, 2):
        assert not torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])


def test_reducer_stub_depends_on_every_input():
    generator = torch.Generator().manual_seed(5)

    def draw():
        return torch.randn(1, 6, 4, generator=generator).bfloat16()

    state = StreamState(draw(), draw(), torch.rand(1, 6, 1, generator=generator))
    velocities = {pass_id: draw() for pass_id in ("cond", "uncond", "ptb", "mod")}
    # The one-stage video plan weighs uncond and mod equally, so swapping them would not show.
    params, sigma = replace(ONE_STAGE_VIDEO_GUIDANCE, cfg_scale=2.5), torch.tensor(0.75)
    guided = _reduce(state, velocities, params, sigma)[1]
    variants = [(state, velocities, params, sigma / 2)]
    for f in fields(StreamState):
        changed = replace(state, **{f.name: getattr(state, f.name) * 0.5})
        variants.append((changed, velocities, params, sigma))
    for pass_id in velocities:
        variants.append((state, {**velocities, pass_id: draw()}, params, sigma))
    for a, b in itertools.combinations(velocities, 2):
        swapped = {**velocities, a: velocities[b], b: velocities[a]}
        variants.append((state, swapped, params, sigma))
    for f in fields(GuidanceParams):
        value = (3,) if f.name == "stg_blocks" else getattr(params, f.name) + 1
        variants.append((state, velocities, replace(params, **{f.name: value}), sigma))
    for variant in variants:
        assert not torch.equal(_reduce(*variant)[1], guided)


def test_model_calls_match_the_reference_batch_order():
    """Two samples and four passes in calls of three rows, written out by hand."""
    case = _case(batch=2, max_batch_size=3)
    states, sigma = _starting_states(case.inputs), torch.tensor(0.75)
    calls = list(model_calls(case.manifest.plan.guidance(2), states, case.inputs, sigma, 3))
    assert [call.rows for call in calls] == [
        (("cond", 0), ("cond", 1), ("uncond", 0)),
        (("uncond", 1), ("ptb", 0), ("ptb", 1)),
        (("mod", 0), ("mod", 1)),
    ]
    for call, samples in zip(calls, ([0, 1, 0], [1, 0, 1], [0, 1]), strict=True):
        assert call.step_index == 2
        for s in STREAMS:
            x = getattr(call, s)
            assert x.sigma.tolist() == [0.75] * len(samples) and x.sigma.dtype == torch.float32
            assert x.enabled is True and x.context_mask is None and x.attention_mask is None
            for row, (sample, (pass_id, _)) in enumerate(zip(samples, call.rows, strict=True)):
                polarity = "negative" if pass_id == "uncond" else "positive"
                expected = case.inputs[f"{s}.context_{polarity}"][sample]
                assert torch.equal(x.context[row], expected)
                assert torch.equal(x.latent[row], states[s].latent[sample])
                for name in ("denoise_mask", "positions"):
                    assert torch.equal(getattr(x, name)[row], case.inputs[f"{s}.{name}"][sample])
        assert call.video.keyframes_mask[:, :, 0].tolist() == [[1.0, 1.0, 0.0, 0.0]] * len(samples)
        assert call.audio.keyframes_mask is None
        perturbed = [
            {(int(k), int(b)) for k, b in (call.keep_mask[:, :, row] == 0).nonzero()}
            for row in range(len(samples))
        ]
        sites = {"ptb": {(0, 28), (1, 28)}, "mod": {(k, b) for k in (2, 3) for b in range(48)}}
        assert perturbed == [sites.get(pass_id, set()) for pass_id, _ in call.rows]


@pytest.mark.parametrize("name", ["positions", "context_negative"])
def test_model_calls_reject_an_input_of_another_batch_size(name):
    case = _case(batch=2)
    inputs = {**case.inputs, f"audio.{name}": case.inputs[f"audio.{name}"][:1]}
    states, step = _starting_states(inputs), case.manifest.plan.guidance(0)
    with pytest.raises(EvidenceError, match=f"audio.{name}: has batch size 1, expected 2"):
        list(model_calls(step, states, inputs, torch.tensor(1.0), 1))


# The writer


def _step_records(trace):
    return {path: record for path, record in trace.tensors() if path.startswith("steps")}


@every_case
def test_sink_gets_every_step_tensor_once(case):
    received = []
    trace = _rollout(case, sink=lambda path, tensor: received.append((path, tensor.clone())))
    records = _step_records(trace)
    assert sorted(path for path, _ in received) == sorted(records)
    for path, tensor in received:
        record = records[path]
        assert record == TensorRecord.capture(
            tensor, name=path.split(".")[-2], layout="BTC", stream=path.split(".")[-1]
        )
    assert trace == _rollout(case)


def _spoiled(kind, stream):
    """Change what one stream's velocities say, under correct labels."""

    def spoil(index, velocities):
        if index != 2:
            return
        a, b = velocities["uncond"], velocities["ptb"]
        if kind == "swapped passes":
            a[stream], b[stream] = b[stream], a[stream]
        else:
            velocities["cond"][stream] = velocities["cond"][stream].flip(0)

    return spoil


def test_record_is_taken_before_the_tensor_changes():
    def reduce(state, velocities, params, sigma):
        result = _reduce(state, velocities, params, sigma)
        for velocity in velocities.values():
            velocity.zero_()
        return result

    assert _rollout(_case(), reduce=reduce) == _rollout(_case())


def _step_by_hand(manifest, plan=None, order=None, split=None, sigmas=None, skip=(), extra=()):
    """Record one step of random tensors, which only the plan checks can reject."""
    generator = torch.Generator().manual_seed(1)
    case = _case()
    plan = plan or manifest.plan.guidance(0)
    writer = LedgerWriter(manifest)

    def record(name, pass_id=None):
        if name not in skip:
            tensors = {
                s: torch.randn(1, *SHAPES[s], generator=generator).bfloat16() for s in SHAPES
            }
            writer.record(name, tensors, pass_id)

    writer.record("latent", {s: x.latent for s, x in _starting_states(case.inputs).items()})
    for name in ("velocity", "clean"):
        for pass_id in order or plan.pass_ids:
            record(name, pass_id)
    for name in ("guided", "blended", "next_latent", *extra):
        record(name)
    grid = torch.tensor(manifest.plan.sigmas) if sigmas is None else sigmas
    writer.end_step(plan, grid, split or plan.microbatches())
    return writer


def _shifted_grid():
    grid = torch.tensor(ONE_STAGE_SIGMAS[:5])
    grid[1] = grid[2]
    return grid


@pytest.mark.parametrize(
    "fault, path, reason",
    [
        (dict(order=("cond", "ptb", "uncond", "mod")), "steps[0].passes[1].pass_id", "'ptb'"),
        (dict(order=("cond", "uncond", "ptb")), "steps[0].passes[3]", "missing"),
        (dict(order=("cond", "extra")), "steps[0].passes[1].pass_id", "not a pass of the plan"),
        (dict(split=(tuple((p, 0) for p in ("cond", "uncond", "ptb", "mod")),)), "", "model_calls"),
        (dict(split=((("uncond", 0),), (("cond", 0),))), "steps[0].model_calls", ""),
        (dict(sigmas=torch.tensor(ONE_STAGE_SIGMAS[1:5])), "steps[0].sigma", "expected 0.99"),
        (dict(sigmas=_shifted_grid()), "steps[0].sigma_next", ""),
        (dict(sigmas=torch.ones(1)), "steps[0].sigma_next", "past the end"),
        (dict(skip=("clean",)), "steps[0].passes[0].clean.video", "missing"),
        (dict(skip=("blended",)), "steps[0].blended.video", "missing"),
        (dict(extra=("guided",)), "steps[0].guided.video", "recorded twice"),
        (dict(extra=("velocity",)), "steps[0].velocity.video", "not a boundary"),
    ],
)
def test_writer_refuses_a_step_that_is_not_the_plan(fault, path, reason):
    manifest = _case().manifest
    with pytest.raises(EvidenceError) as caught:
        _step_by_hand(manifest, **fault)
    assert caught.value.path == path or not path, caught.value
    assert reason in str(caught.value)


def test_writer_checks_the_step_index_and_the_end_of_the_run():
    manifest = _case().manifest
    with pytest.raises(EvidenceError, match=r"steps\[0\].index: is 1, expected 0"):
        _step_by_hand(manifest, plan=manifest.plan.guidance(1))
    writer = _step_by_hand(manifest)
    with pytest.raises(EvidenceError, match=r"steps\[1\]: is missing"):
        writer.close()
    writer.record("latent", {"video": torch.zeros(1, 4, 3)})
    with pytest.raises(EvidenceError, match=r"steps\[1\]: was not ended"):
        writer.close()


# The replay

every_stream = pytest.mark.parametrize("stream", STREAMS)
DIFFERS = "differs from the record"
WRONG_SIGMA = torch.tensor(0.98).item()  # sigmas[3] is 0.9839, and the grid must still decrease


def _caller(manifest, **changes):
    """The manifest of a replay: the same run, executed again."""
    return replace(manifest, **{"run_id": "replay", "entry_point": "replay", **changes})


def _recording(calls, denoise=_denoise):
    def callback(call):
        calls.append(call)
        return denoise(call)

    return callback


def _document(case, **options):
    return json.loads(_rollout(case, **options).to_json())


def _replay_rejects(document, inputs, path, reason=DIFFERS, calls=None, **options):
    """Reseal the edited ledger, check that row 02 accepts it, and expect the replay to fail.

    ``calls`` is the number of model calls that the replay may make first.
    """
    _reseal(document)
    ledger, made = EvidenceTrace.from_json(json.dumps(document)), []
    manifest = options.get("manifest", _caller(ledger.manifest))
    denoise = _recording(made, options.get("denoise", _denoise))
    with pytest.raises(EvidenceError) as caught:
        replay(ledger, inputs, manifest, denoise, options.get("reduce", _reduce))
    assert caught.value.path == path and reason in caught.value.reason, caught.value
    assert calls is None or len(made) == calls


@every_case
def test_replay_makes_the_calls_and_the_records_of_the_rollout(case):
    expected, actual = [], []
    ledger = _rollout(case, denoise=_recording(expected))
    manifest = _caller(case.manifest)
    result = replay(ledger, case.inputs, manifest, _recording(actual), _reduce)
    assert result.manifest == manifest and result.steps == ledger.steps
    for ours, theirs in zip(actual, expected, strict=True):
        assert (ours.step_index, ours.rows) == (theirs.step_index, theirs.rows)
        assert torch.equal(ours.keep_mask, theirs.keep_mask)
        for s, f in itertools.product(STREAMS, fields(StreamInput)):
            a, b = getattr(getattr(ours, s), f.name), getattr(getattr(theirs, s), f.name)
            if isinstance(b, torch.Tensor):
                assert a.dtype == b.dtype and torch.equal(a, b), f"{s}.{f.name}"
            else:
                assert a is b, f"{s}.{f.name}"


@every_stream
@pytest.mark.parametrize("field, value", [("sha256", OTHER_SHA), ("nonzero_count", 1)])
@pytest.mark.parametrize(
    "where", ["passes[1].velocity", "passes[1].clean", "guided", "blended", "next_latent"]
)
def test_edited_record_is_found_by_the_replay(where, field, value, stream):
    case = _case()
    document = _document(case)
    path = f"steps[1].{where}.{stream}"
    _set(document, f"{path}.{field}", value)
    if where == "next_latent":
        _set(document, f"steps[2].latent.{stream}.{field}", value)
    _replay_rejects(document, case.inputs, path, calls=8)


@every_stream
@pytest.mark.parametrize("fault", ["swapped passes", "swapped rows"])
def test_values_in_another_order_are_found_by_the_replay(fault, stream):
    """The rollout went on from the wrong values, so its ledger has no other fault."""
    case = _case(batch=2, max_batch_size=3)
    document = _document(case, spoil=_spoiled(fault, stream))
    row = 1 if fault == "swapped passes" else 0
    _replay_rejects(document, case.inputs, f"steps[2].passes[{row}].velocity.{stream}", calls=9)


def test_changed_sigma_in_plan_and_steps():
    case = _case()
    document, sigma = _document(case), WRONG_SIGMA
    for path in ("manifest.plan.sigmas[3]", "steps[2].sigma_next", "steps[3].sigma"):
        _set(document, path, sigma)
    own = _caller(case.manifest)
    _replay_rejects(document, case.inputs, "manifest", "'plan' differs", calls=0, manifest=own)
    # A caller with the same wrong grid finds the first value that depends on it.
    _replay_rejects(document, case.inputs, "steps[2].next_latent.video", calls=12)


@every_stream
def test_stream_that_ran_on_another_sigma(stream):
    case = _case()
    wrong = list(case.manifest.plan.sigmas)
    wrong[3] = WRONG_SIGMA
    document = _document(case, grids={stream: torch.tensor(wrong)})
    _replay_rejects(document, case.inputs, f"steps[2].next_latent.{stream}", calls=12)


@pytest.mark.parametrize(
    "paths",
    list(
        itertools.permutations(
            [
                "steps[1].passes[2].clean.audio",
                "steps[1].passes[3].velocity.video",
                "steps[3].guided.video",
            ]
        )
    ),
)
def test_first_of_several_faults_is_reported(paths):
    case = _case()
    document = _document(case)
    for path in paths:
        _set(document, f"{path}.sha256", OTHER_SHA)
    _replay_rejects(document, case.inputs, "steps[1].passes[2].clean.audio", calls=8)


def test_nan_does_not_hide_an_earlier_mismatch():
    def denoise(call):
        video, audio = _denoise(call)
        if call.step_index == 1:
            audio = audio + (call.rows[0][0] == "uncond")
            video = video * (float("nan") if call.rows[0][0] == "mod" else 1)
        return video, audio

    case = _case()
    path = "steps[1].passes[1].velocity.audio"
    _replay_rejects(_document(case), case.inputs, path, denoise=denoise)


@every_stream
def test_replay_starts_from_the_noise(stream):
    """Row 02 does not connect the noise with the starting latent; only a replay can."""
    case = _case()
    noise = case.inputs[f"{stream}.initial_noise"] + 1
    record = TensorRecord.capture(noise, name="initial_noise", layout="BTC", stream=stream)
    document = _document(case)
    index = _input_index(document["manifest"], stream, "initial_noise")
    document["manifest"]["inputs"][index] = json.loads(record.to_json())
    start = _input_index(document["manifest"], stream, "initial_latent")
    inputs = {**case.inputs, f"{stream}.initial_noise": noise}
    _replay_rejects(document, inputs, f"manifest.inputs[{start}]", calls=0)

    # The same for a starting latent that the noise does not give.
    document = _document(case)
    _set(document, f"manifest.inputs[{start}].sha256", OTHER_SHA)
    _set(document, f"steps[0].latent.{stream}.sha256", OTHER_SHA)
    _replay_rejects(document, case.inputs, f"manifest.inputs[{start}]", calls=0)


def test_replay_goes_on_from_its_own_state(monkeypatch):
    """Without the comparison, a change at step 0 must reach every later step."""

    def denoise(call):
        return _denoise(call, shift=1.0 if call.step_index == 0 else 0.0)

    case = _case()
    ledger, changed = _rollout(case), _rollout(case, denoise=denoise)
    monkeypatch.setattr(ledger_module, "_compare_step", lambda *_: None)
    result = replay(ledger, case.inputs, _caller(case.manifest), denoise, _reduce)
    assert result.steps == changed.steps
    for ours, recorded in zip(result.steps[1:], ledger.steps[1:], strict=True):
        for s in STREAMS:
            assert not ours.latent.get(s).same_tensor(recorded.latent.get(s))


def test_another_model_or_reducer_is_found_at_its_first_tensor():
    def velocity_guidance(state, velocities, params, sigma):
        """Combine the velocities instead of the clean predictions."""
        clean, _ = _reduce(state, velocities, params, sigma)
        zero = replace(state, latent=torch.zeros_like(state.latent))
        _, guided = _reduce(zero, velocities, params, sigma)
        return clean, (state.latent.float() + guided.float()).to(guided.dtype)

    case = _case()
    document = _document(case)
    path = "steps[0].passes[0].velocity.video"
    _replay_rejects(
        document, case.inputs, path, calls=4, denoise=lambda call: _denoise(call, shift=0.1)
    )
    _replay_rejects(document, case.inputs, "steps[0].guided.video", reduce=velocity_guidance)


@pytest.mark.parametrize(
    "changes, path, reason",
    [
        ("adapter file", "manifest", "'adapter' differs"),
        ("adapter id", "manifest", "'profiles' differs"),
        ("runtime", "manifest", "'runtime' differs"),
        (dict(seed=18), "manifest", "'seed' differs"),
        (dict(run_id="rollout"), "manifest.run_id", "is the ledger's own"),
        (dict(entry_point="rollout"), "manifest.entry_point", "'rollout'"),
        (dict(state_source="reference"), "manifest.state_source", "'reference'"),
    ],
)
def test_stale_adapter_or_other_run_is_rejected_before_any_call(changes, path, reason):
    case = _case()
    manifest = case.manifest
    changes = {
        "adapter file": dict(adapter=replace(manifest.adapter, sha256=OTHER_SHA)),
        "adapter id": dict(profiles=replace(manifest.profiles, adapter="older-lora")),
        "runtime": dict(runtime={**manifest.runtime, "attention_route": "flash"}),
    }.get(str(changes), changes)
    own = _caller(manifest, **changes)
    _replay_rejects(_document(case), case.inputs, path, reason, calls=0, manifest=own)


def test_fed_run_is_not_replayed():
    case = _case()
    fed = replace(case, manifest=replace(case.manifest, state_source="reference"))
    own = _caller(case.manifest)
    path, reason = "ledger.manifest.state_source", "'reference'"
    _replay_rejects(_document(fed), case.inputs, path, reason, calls=0, manifest=own)


def test_captures_are_not_accepted_unchecked():
    case, record = _case(), None
    document = _document(case)
    record = {**document["steps"][1]["latent"]["video"], "name": "hidden"}
    document["steps"][1]["passes"][0]["captures"] = [record]
    path, reason = "steps[1].passes[0].captures[0]", "not recomputed"
    _replay_rejects(document, case.inputs, path, reason)
    document["steps"][1]["passes"][0]["captures"] = []
    document["captures"] = [record]
    _replay_rejects(document, case.inputs, "captures[0]", reason, calls=0)


@every_stream
def test_replay_checks_its_inputs_first(stream):
    case = _case()
    document, key = _document(case), f"{stream}.positions"
    index = _input_index(document["manifest"], stream, "positions")
    path = f"manifest.inputs[{index}]"
    inputs = {**case.inputs, key: case.inputs[key] + 1}
    _replay_rejects(document, inputs, path, "bytes do not match", calls=0)
    del inputs[key]
    _replay_rejects(document, inputs, path, f"{key} is missing", calls=0)
    # In particular, no saved state can be handed over.
    for extra in (f"{stream}.initial_latent", f"steps[1].latent.{stream}"):
        inputs = {**case.inputs, extra: case.inputs[f"{stream}.clean_latent"]}
        _replay_rejects(document, inputs, extra, "not an input", calls=0)


def test_velocity_must_have_the_shape_of_the_call():
    case = _case()

    def denoise(call):
        return tuple(torch.cat([v, v]) for v in _denoise(call))

    path, reason = (
        "steps[0].model_calls[0].video.velocity.shape",
        "is (2, 4, 3), expected (1, 4, 3)",
    )
    _replay_rejects(_document(case), case.inputs, path, reason, denoise=denoise)


def test_training_callback_can_use_autograd():
    weight = torch.ones((), requires_grad=True)
    gradients = []

    def denoise(call):
        with torch.enable_grad():
            video, audio = (v * weight for v in _denoise(call))
            gradients.append(torch.autograd.grad(video.float().sum(), weight, retain_graph=True))
        assert not call.video.latent.requires_grad
        return video, audio

    case = _case()
    manifest = _caller(case.manifest, entry_point="training")
    result = replay(_rollout(case), case.inputs, manifest, denoise, _reduce)
    assert result.manifest.entry_point == "training" and len(gradients) == 16


def test_denoise_mask_blend_is_what_the_euler_update_uses():
    clean = torch.tensor([[[8.0], [8.0], [8.0]]], dtype=torch.bfloat16)
    mask = torch.tensor([[[1.0], [0.0], [0.5]]])
    state = StreamState(torch.zeros_like(clean), clean, mask)
    guided = torch.full_like(clean, 2.0)
    assert apply_denoise_mask(state, guided).flatten().tolist() == [2.0, 8.0, 5.0]
    # From sigma 1 to 0 the update lands on the blended prediction.
    sigmas = torch.tensor([1.0, 0.0])
    assert euler_step(state, guided, sigmas, 0).latent.flatten().tolist() == [2.0, 8.0, 5.0]
    with pytest.raises(ScheduleError, match="denoised must match"):
        apply_denoise_mask(state, guided.float())


# The files


def _saved(tmp_path, case=None):
    case = case or _case()
    write_ledger(tmp_path, _rollout(case), case.inputs)
    return tmp_path, case


def _read_fails(directory, path, reason):
    with pytest.raises(EvidenceError) as caught:
        read_ledger(directory)
    assert caught.value.path == path and reason in caught.value.reason, caught.value


def _edit_steps(directory, path, value, reseal=True):
    file = directory / "ledger.json"
    document = json.loads(file.read_text())
    _set(document, path, value)
    if reseal:
        _reseal(document)
    file.write_text(json.dumps(document))


@every_case
def test_ledger_round_trip_and_replay(case, tmp_path):
    trace = _rollout(case)
    write_ledger(tmp_path / "run", trace, case.inputs)
    ledger, inputs = read_ledger(tmp_path / "run")
    assert ledger == trace and inputs.keys() == case.inputs.keys()
    assert all(torch.equal(inputs[key], tensor) for key, tensor in case.inputs.items())
    result = replay(ledger, inputs, _caller(case.manifest), _denoise, _reduce)
    assert result.steps == trace.steps
    stored = torch.load(tmp_path / "run" / "inputs.pt", weights_only=True)
    assert not any("initial_latent" in key or "steps" in key for key in stored)


def test_another_process_replays_the_ledger(tmp_path):
    directory, _ = _saved(tmp_path)
    code = f"""
from tests.models.ltx.test_trajectory_ledger import _caller, _denoise, _reduce
from rl_engine.models.ltx.ledger import read_ledger, replay
ledger, inputs = read_ledger({str(directory)!r})
assert replay(ledger, inputs, _caller(ledger.manifest), _denoise, _reduce).steps == ledger.steps
"""
    root = pathlib.Path(__file__).parents[3]
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)


@pytest.mark.parametrize("name", ["inputs.pt", "ledger.json"])
@pytest.mark.parametrize("damage", ["truncated", "empty", "text", "missing"])
def test_damaged_file(name, damage, tmp_path):
    directory, _ = _saved(tmp_path)
    file = directory / name
    data = file.read_bytes()
    if damage == "missing":
        file.unlink()
    else:
        file.write_bytes(
            {"truncated": data[: len(data) // 2], "empty": b"", "text": b"\xff"}[damage]
        )
    if name == "ledger.json" and damage in ("truncated", "empty"):
        _read_fails(directory, "", "invalid JSON")
    else:
        _read_fails(directory, name, "cannot be read")


def test_input_file_must_hold_the_recorded_tensors(tmp_path):
    directory, case = _saved(tmp_path)
    file, key = directory / "inputs.pt", "audio.initial_noise"
    index = _input_index(json.loads(case.manifest.to_json()), "audio", "initial_noise")
    path = f"manifest.inputs[{index}]"
    data = file.read_bytes()
    raw = case.inputs[key].view(torch.uint8).numpy().tobytes()
    assert data.count(raw) == 1
    flipped = bytearray(data)
    flipped[data.index(raw)] ^= 1
    file.write_bytes(flipped)
    _read_fails(directory, path, "bytes do not match")

    missing = {k: v for k, v in case.inputs.items() if k != key}
    saved_state = {**case.inputs, "steps[3].next_latent.video": case.inputs["video.clean_latent"]}
    for stored, path, reason in [
        (missing, path, "is missing"),
        ({**case.inputs, key: [1.0]}, path, "is missing"),
        (saved_state, "steps[3].next_latent.video", "not an input"),
        ([1.0], "inputs.pt", "does not hold a dict"),
    ]:
        torch.save(stored, file)
        _read_fails(directory, path, reason)


@pytest.mark.parametrize(
    "path, value, reseal, reported, reason",
    [
        ("steps[2].sigma", ONE_STAGE_SIGMAS[1], True, "steps[2].sigma", "expected 0.98"),
        ("steps[2].profiles.adapter", "older-lora", True, "steps[2].profiles.adapter", "older"),
        ("steps[2].passes[1].pass_id", "ptb", True, "steps[2].passes[1].pass_id", "'uncond'"),
        ("steps[2].model_calls[1]", [["ptb", 0]], True, "steps[2].model_calls", "'uncond'"),
        ("steps[2].next_latent.audio.sha256", OTHER_SHA, True, "steps[3].latent.audio", "is not"),
        ("steps[2].next_latent.audio.sha256", OTHER_SHA, False, "steps[2]", "its digest is not"),
    ],
)
def test_reader_rejects_a_step_that_contradicts_the_ledger(
    path, value, reseal, reported, reason, tmp_path
):
    directory, _ = _saved(tmp_path)
    _edit_steps(directory, path, value, reseal)
    _read_fails(directory, reported, reason)


def test_writer_does_not_store_a_state(tmp_path):
    case = _case()
    inputs = {**case.inputs, "video.initial_latent": case.inputs["video.clean_latent"]}
    with pytest.raises(EvidenceError, match="video.initial_latent: is not an input"):
        write_ledger(tmp_path / "run", _rollout(case), inputs)
    assert not (tmp_path / "run").exists()


# The pinned reference


@pytest.fixture
def ltx_ref(monkeypatch):
    root = os.environ.get("LTX2_REF")
    if not root:
        pytest.skip("LTX2_REF does not point at a Lightricks/LTX-2 checkout")
    head = subprocess.run(
        ["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == PINNED_COMMIT
    for package in ("ltx-core", "ltx-pipelines"):
        monkeypatch.syspath_prepend(str(pathlib.Path(root) / "packages" / package / "src"))


def _reference_loop(case, calls):
    """Run the reference's loop, guiders, batch split and noiser around the same stub."""
    from ltx_core.batch_split import BatchSplitAdapter
    from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.model.transformer.model import X0Model
    from ltx_core.types import DenoiseMask, LatentState
    from ltx_pipelines.utils.denoisers import GuidedDenoiser
    from ltx_pipelines.utils.samplers import euler_denoising_loop

    class VelocityStub(torch.nn.Module):
        num_blocks = 48

        def forward(self, video, audio, perturbations):
            calls.append((video, audio, perturbations.block_masks))

            def inputs(x):
                masks = (x.context_mask, x.attention_mask, x.keyframes_mask)
                enabled = torch.full_like(x.sigma, x.enabled)
                timesteps = x.timesteps.per_token()
                return (x.latent, x.sigma, timesteps, x.positions, x.context, *masks, enabled)

            return _velocities(inputs(video), inputs(audio), perturbations.block_masks)

    inputs, plan = case.inputs, case.manifest.plan
    states, guiders = [], []
    for s in STREAMS:
        noiser = GaussianNoiser(torch.Generator())
        noiser._sample_noise = lambda _state, noise=inputs[f"{s}.initial_noise"]: noise
        clean = inputs[f"{s}.clean_latent"]
        state = LatentState(
            clean.clone(),
            DenoiseMask(inputs[f"{s}.denoise_mask"]).compact(torch.device("cpu")),
            inputs[f"{s}.positions"],
            clean,
            inputs.get(f"{s}.attention_mask"),
            inputs.get(f"{s}.keyframes_mask"),
        )
        states.append(noiser(state))
        params = getattr(plan, f"{s}_guidance")
        values = {f.name: getattr(params, f.name) for f in fields(params)}
        values["stg_blocks"] = list(params.stg_blocks)
        negative = inputs[f"{s}.context_negative"]
        guiders.append(MultiModalGuider(MultiModalGuiderParams(**values), negative))
    limit = case.manifest.runtime["max_batch_size"]
    final = euler_denoising_loop(
        torch.tensor(plan.sigmas),
        *states,
        BatchSplitAdapter(X0Model(VelocityStub()), limit),
        GuidedDenoiser(*guiders, force_uncond_pass=plan.force_uncond_pass),
        *(inputs[f"{s}.context_positive"] for s in STREAMS),
    )
    return {s: getattr(final, s).latent for s in STREAMS}


REFERENCE_CASES = {
    **{name: options for name, options in CASES.items() if name != "all masks"},
    # The reference rollout passes no context mask.
    "attention masks": dict(masks=tuple(f"{s}.{name}" for s in STREAMS for name in MASKS[1:])),
}


@pytest.mark.parametrize("name", REFERENCE_CASES)
def test_replay_equals_the_reference_loop(ltx_ref, name):
    case, expected, actual = _case(**REFERENCE_CASES[name]), [], []
    final = _reference_loop(case, expected)
    ledger = _rollout(case, reduce=_guide)
    result = replay(ledger, case.inputs, _caller(case.manifest), _recording(actual), _guide)
    for s, latent in final.items():
        record = TensorRecord.capture(latent, name="next_latent", layout="BTC", stream=s)
        assert result.steps[-1].next_latent.get(s) == record
    names = [f.name for f in fields(StreamInput) if f.name != "denoise_mask"]
    for ours, (*theirs, keep_mask) in zip(actual, expected, strict=True):
        assert torch.equal(ours.keep_mask, keep_mask)
        for x, modality in zip((ours.video, ours.audio), theirs, strict=True):
            timesteps = x.denoise_mask * x.sigma.reshape(-1, 1, 1)
            assert torch.equal(timesteps, modality.timesteps.per_token())
            for a, b in ((getattr(x, n), getattr(modality, n)) for n in names):
                tensors = isinstance(b, torch.Tensor)
                assert (a.dtype == b.dtype and torch.equal(a, b)) if tensors else a is b
