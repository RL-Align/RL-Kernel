# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the LTX-2.5 trajectory ledger and its replay (RFC #1208 row 22).

Both callbacks are deterministic stubs, so a passing replay is not model evidence. The rollout is
written out here and shares neither ``model_calls`` nor the loop with the module under test.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, fields, replace

import pytest
import torch

from rl_engine.models.ltx.evidence import EvidenceError, EvidenceManifest, TensorRecord
from rl_engine.models.ltx.guidance import (
    ONE_STAGE_AUDIO_GUIDANCE,
    ONE_STAGE_VIDEO_GUIDANCE,
    GuidanceParams,
)
from rl_engine.models.ltx.ledger import LedgerWriter, ModelCall, StreamInput, model_calls
from rl_engine.models.ltx.schedule import (
    ONE_STAGE_SIGMAS,
    NoiseDraw,
    ScheduleError,
    StreamState,
    apply_denoise_mask,
    apply_initial_noise,
    euler_step,
)
from tests.models.ltx.test_evidence_schema import _manifest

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
