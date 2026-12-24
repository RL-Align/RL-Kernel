# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 multimodal guidance reducer (RFC #1208 row 21).

An FP64 oracle grades each operator on its own inputs, value and gradients, in the WS1 tier that
``guidance_combine`` names. ``guide_stream`` has no tier in BF16: there it is compared with the
bits of the reference. Set ``LTX2_REF`` for that, as for row 05's tests. The GPU tests need row
07's approved card.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.ltx.evidence import EvidenceError, TensorRecord
from rl_engine.models.ltx.guidance import (
    ONE_STAGE_AUDIO_GUIDANCE,
    ONE_STAGE_VIDEO_GUIDANCE,
    PASS_IDS,
    GuidanceParams,
    plan_guidance,
)
from rl_engine.models.ltx.guidance_combine import (
    GuidanceCombineError,
    combine_clean,
    guide_stream,
    velocity_to_clean,
)
from rl_engine.models.ltx.ledger import replay
from rl_engine.models.ltx.schedule import ONE_STAGE_STEPS, StreamState, one_stage_sigmas
from rl_engine.models.ltx.strict_profile import check_strict_run, record_routes, strict_environment
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401
from tests.models.ltx.test_strict_cuda_profile import (
    DECLARED,
    manifest,
    needs_approved_gpu,
    rejected,
)
from tests.models.ltx.test_trajectory_ledger import (
    REFERENCE_CASES,
    _caller,
    _case,
    _denoise,
    _guide,
    _reference_loop,
    _rollout,
)

CONTRACT = load_contract()
SHAPES = {"video": (1, 96, 128), "audio": (1, 40, 128)}
P0_SHAPES = {"video": (1, 6144, 128), "audio": (1, 126, 128)}
PARAMS = {"video": ONE_STAGE_VIDEO_GUIDANCE, "audio": ONE_STAGE_AUDIO_GUIDANCE}
NEUTRAL = GuidanceParams()
# The scale that gives a pass a weight of zero.
NEUTRAL_SCALES = {
    "uncond": {"cfg_scale": 1.0},
    "ptb": {"stg_scale": 0.0},
    "mod": {"modality_scale": 1.0},
}
MID_SIGMA = one_stage_sigmas()[ONE_STAGE_STEPS // 2]
# One value per equal run of tokens: all active, half held, fractional, and none active.
# 0.3 is no power of two, so it shows the order of ``velocity * (mask * sigma)``.
MASKS = {"full": (1.0,), "half": (0.0, 1.0), "fraction": (0.0, 0.3, 0.5, 1.0), "zero": (0.0,)}


def _mask(stream, *values, shapes=SHAPES):
    """Give each equal run of tokens one mask value; the last run takes the remainder."""
    tokens = shapes[stream][1]
    index = (torch.arange(tokens) * len(values)) // tokens
    return torch.tensor(values, dtype=torch.float32)[index].reshape(1, tokens, 1)


def _branches(stream, dtype=torch.bfloat16, shapes=SHAPES):
    """Four close but distinct predictions with RMS near 1, always rounded to BF16.

    The spread grows with the token index, so the rescale factor depends on which tokens count.
    """
    generator = torch.Generator().manual_seed(shapes[stream][1])
    spread = torch.linspace(0.1, 0.15, shapes[stream][1]).reshape(1, -1, 1)
    base = torch.randn(shapes[stream], generator=generator)
    noise = {pass_id: torch.randn(shapes[stream], generator=generator) for pass_id in PASS_IDS}
    return {pass_id: (base + spread * x).bfloat16().to(dtype) for pass_id, x in noise.items()}


def _model_inputs(stream, mask, sigma=MID_SIGMA, dtype=torch.bfloat16, shapes=SHAPES):
    """A noised latent and four raw velocities around ``noise - x0``."""
    velocities = _branches(stream, shapes=shapes)
    generator = torch.Generator().manual_seed(17)
    x0, noise = torch.randn((2, *shapes[stream]), generator=generator)
    latent = torch.lerp(x0, noise, sigma).bfloat16().to(dtype)
    velocities = {
        pass_id: (x.float() + noise - x0).bfloat16().to(dtype) for pass_id, x in velocities.items()
    }
    return StreamState(latent, torch.zeros_like(latent), mask), velocities


def _to(device, state, velocities):
    tensors = (state.latent, state.clean_latent, state.denoise_mask)
    state = StreamState(*(x.to(device) for x in tensors))
    return state, {pass_id: v.to(device) for pass_id, v in velocities.items()}


def _oracle_combine(clean, mask, params, detach_rescale=False):
    """Combine in FP64 from the closed-form weights, selecting active tokens by indexing."""
    clean = {pass_id: x.double() for pass_id, x in clean.items()}
    weights = {
        "uncond": params.cfg_scale - 1,
        "ptb": params.stg_scale,
        "mod": params.modality_scale - 1,
    }
    guided = (1 + sum(weights.values())) * clean["cond"]
    for pass_id, weight in weights.items():
        guided = guided - weight * clean[pass_id]
    active = mask[..., 0] != 0
    if params.rescale_scale and clean["cond"][active].numel() > 1:
        ratio = clean["cond"][active].std() / guided[active].std()
        ratio = ratio.detach() if detach_rescale else ratio
        guided = guided * (1 + params.rescale_scale * (ratio - 1))
    return guided


def _oracle_guide(state, velocities, params, sigma, detach_rescale=False):
    timesteps = state.denoise_mask.double() * sigma.double()
    clean = {k: state.latent.double() - v.double() * timesteps for k, v in velocities.items()}
    return clean, _oracle_combine(clean, state.denoise_mask, params, detach_rescale)


def _bf16_sum(clean, params):
    """Negative control: the unrescaled sum without the FP32 upcast."""
    cond, uncond, ptb, mod = (clean[pass_id].bfloat16() for pass_id in PASS_IDS)
    return (
        cond
        + (params.cfg_scale - 1) * (cond - uncond)
        + params.stg_scale * (cond - ptb)
        + (params.modality_scale - 1) * (cond - mod)
    )


def _tier_ratio(actual, expected, op_class, judgment="forward_accuracy"):
    """Largest error over the allowed one, with ``expected`` scaled to RMS 1. Above 1 fails."""
    tolerance = resolve_tolerance(
        CONTRACT, judgment=judgment, op_class=op_class, dtype=actual.dtype
    )
    rms = expected.square().mean().sqrt()
    error = (actual.double() - expected).abs() / rms
    return (error / (tolerance.atol + tolerance.rtol * expected.abs() / rms)).max().item()


def _tier_ratios(function, oracle, inputs, cotangent, op_class):
    """Grade the value and the gradient of every input. ``function`` and ``oracle`` take a dict."""

    def run(call, leaves):
        leaves = {name: x.detach().clone().requires_grad_() for name, x in leaves.items()}
        value = call(leaves)
        gradients = torch.autograd.grad(value, list(leaves.values()), cotangent.to(value.dtype))
        return value.detach(), dict(zip(leaves, gradients))

    value, gradients = run(function, inputs)
    expected, expected_gradients = run(oracle, {name: x.double() for name, x in inputs.items()})
    ratios = {"value": _tier_ratio(value, expected, op_class)}
    for name, gradient in gradients.items():
        assert gradient.dtype == inputs[name].dtype
        # A mask value or sigma serves many elements, so its gradient is a sum over them.
        summed = "reduction" if name in ("mask", "sigma") else op_class
        ratios[name] = _tier_ratio(gradient, expected_gradients[name], summed, "gradient_accuracy")
    return ratios


def _same_bits(actual, expected):
    """Unlike ``torch.equal``, this tells -0.0 from 0.0 and accepts equal NaNs."""
    same = actual.dtype == expected.dtype and actual.shape == expected.shape
    return same and torch.equal(*(x.contiguous().view(torch.uint8) for x in (actual, expected)))


def _changed(actual, expected):
    """Fraction of elements that differ."""
    return (actual != expected).double().mean().item()


@pytest.mark.parametrize("stream", SHAPES)
def test_fp32_sum_matches_fp64_oracle(stream):
    clean, mask = _branches(stream, torch.float32), _mask(stream, 1.0)
    params = replace(PARAMS[stream], rescale_scale=0.0)
    expected = _oracle_combine(clean, mask, params)
    assert _tier_ratio(combine_clean(clean, mask, params), expected, "elementwise") <= 1

    swapped = {**clean, "uncond": clean["ptb"], "ptb": clean["uncond"]}
    assert _tier_ratio(combine_clean(swapped, mask, params), expected, "elementwise") > 1
    assert _tier_ratio(_bf16_sum(clean, params).float(), expected, "elementwise") > 1


def _weighted_rescale(clean, mask, params):
    """Negative control: weigh each token by its mask value in the std."""
    guided = _oracle_combine(clean, mask, replace(params, rescale_scale=0.0))
    weight = mask.double().expand_as(guided)

    def deviation(x):
        mean = (weight * x).sum() / weight.sum()
        return (weight * (x - mean).square()).sum().sqrt()  # the count cancels in the ratio

    ratio = deviation(clean["cond"].double()) / deviation(guided)
    return guided * (1 + params.rescale_scale * (ratio - 1))


@pytest.mark.parametrize("values", ["half", "fraction"])
@pytest.mark.parametrize("stream", SHAPES)
def test_rescale_uses_only_active_tokens(stream, values):
    """A token is active if its mask is not zero, and then counts fully."""
    clean, mask = _branches(stream, torch.float32), _mask(stream, *MASKS[values])
    params = PARAMS[stream]
    expected = _oracle_combine(clean, mask, params)
    assert _tier_ratio(combine_clean(clean, mask, params), expected, "reduction") <= 1

    all_tokens = combine_clean(clean, torch.ones_like(mask), params)
    assert _tier_ratio(all_tokens, expected, "reduction") > 1
    no_rescale = combine_clean(clean, mask, replace(params, rescale_scale=0.0))
    assert _tier_ratio(no_rescale, expected, "reduction") > 1
    if values == "fraction":
        only_full = combine_clean(clean, (mask == 1).float(), params)
        assert _tier_ratio(only_full, expected, "reduction") > 1
        weighted = _weighted_rescale(clean, mask, params).float()
        assert _tier_ratio(weighted, expected, "reduction") > 1


@pytest.mark.parametrize("tokens, channels", [(0, 1), (0, 128), (1, 1), (2, 1), (1, 128)])
@pytest.mark.parametrize("stream", SHAPES)
def test_rescale_needs_two_active_elements(stream, tokens, channels):
    """The count is over elements, so one token is enough unless it has only one channel.

    The four clean predictions differ here. Through ``guide_stream`` a zero mask makes them all
    equal to the latent, which hides a wrong rescale.
    """
    clean = {k: x[..., :channels] for k, x in _branches(stream, torch.float32).items()}
    mask, params = _mask(stream, 0.0), PARAMS[stream]
    mask[:, [3, 20][:tokens]] = 1.0
    guided = combine_clean(clean, mask, params)
    no_rescale = combine_clean(clean, mask, replace(params, rescale_scale=0.0))
    expected = _oracle_combine(clean, mask, params)
    assert _tier_ratio(guided, expected, "reduction") <= 1
    if tokens * channels > 1:
        assert _tier_ratio(no_rescale, expected, "reduction") > 1
    else:
        assert guided.isfinite().all() and _same_bits(guided, no_rescale)
        all_tokens = combine_clean(clean, torch.ones_like(mask), params)
        assert _tier_ratio(all_tokens, expected, "reduction") > 1


@pytest.mark.parametrize("rescale", [0.0, 0.7])
@pytest.mark.parametrize("pass_id, neutral", NEUTRAL_SCALES.items(), ids=NEUTRAL_SCALES)
def test_nan_of_a_zero_weight_pass_reaches_the_output(pass_id, neutral, rescale):
    clean, mask = _branches("video"), _mask("video", 1.0)
    params = replace(PARAMS["video"], **neutral, rescale_scale=rescale)
    assert combine_clean(clean, mask, params).isfinite().all()
    clean[pass_id][0, 3, 5] = float("nan")
    guided = combine_clean(clean, mask, params)
    # Every element depends on the standard deviation of the rescale.
    expected = torch.full_like(guided, bool(rescale), dtype=torch.bool)
    expected[0, 3, 5] = True
    assert torch.equal(guided.isnan(), expected)


@pytest.mark.parametrize("stream", SHAPES)
def test_output_is_rounded_once_to_the_latent_dtype(stream):
    clean, mask = _branches(stream), _mask(stream, *MASKS["half"])
    fp32_clean = _branches(stream, torch.float32)
    for params in (PARAMS[stream], replace(PARAMS[stream], rescale_scale=0.0)):
        guided = combine_clean(clean, mask, params)
        fp32 = combine_clean(fp32_clean, mask, params)
        assert guided.dtype == torch.bfloat16 and fp32.dtype == torch.float32
        assert torch.equal(guided, fp32.bfloat16())
    assert _changed(_bf16_sum(clean, params), guided) > 0.1


@pytest.mark.parametrize("stream", SHAPES)
def test_clean_uses_per_token_timesteps(stream):
    mask = _mask(stream, *MASKS["fraction"])
    state, velocities = _model_inputs(stream, mask)
    timesteps = mask.numpy() * MID_SIGMA.numpy()
    latent = state.latent.float().numpy()
    unrounded = {
        pass_id: torch.from_numpy(latent - v.float().numpy() * timesteps)
        for pass_id, v in velocities.items()
    }
    rounded = {pass_id: x.bfloat16() for pass_id, x in unrounded.items()}
    one_sigma = replace(state, denoise_mask=torch.ones_like(mask))
    for pass_id, velocity in velocities.items():
        clean = velocity_to_clean(state, velocity, MID_SIGMA)
        assert clean.dtype == torch.bfloat16
        assert torch.equal(clean, rounded[pass_id])
        assert _changed(velocity_to_clean(one_sigma, velocity, MID_SIGMA), clean) > 0.5

    # Guidance reads the rounded predictions, not the FP32 values behind them.
    params = PARAMS[stream]
    clean, guided = guide_stream(state, velocities, params, MID_SIGMA)
    assert clean.keys() == rounded.keys()
    assert all(_same_bits(clean[pass_id], rounded[pass_id]) for pass_id in rounded)
    assert torch.equal(guided, combine_clean(rounded, mask, params))
    assert _changed(combine_clean(unrounded, mask, params).bfloat16(), guided) > 0.05


@pytest.mark.parametrize(
    "device, shapes, values",
    [
        ("cpu", SHAPES, "full"),
        pytest.param("cuda", P0_SHAPES, "fraction", marks=needs_approved_gpu),
    ],
    ids=["cpu", "cuda-p0"],
)
@pytest.mark.parametrize("stream", SHAPES)
def test_velocity_space_combination_fails(stream, device, shapes, values):
    """Ablation A06. Without the rescale both orders agree, because the weights add up to 1."""
    mask, params = _mask(stream, *MASKS[values], shapes=shapes), PARAMS[stream]
    for step, sigma in enumerate(one_stage_sigmas()[:-1]):
        # FP32 inputs give the FP32 result before the output cast, where the difference shows.
        state, velocities = _to(device, *_model_inputs(stream, mask, sigma, torch.float32, shapes))
        expected_clean, expected = _oracle_guide(state, velocities, params, sigma)
        clean, guided = guide_stream(state, velocities, params, sigma)
        for pass_id, x in expected_clean.items():
            assert _tier_ratio(clean[pass_id], x, "elementwise") <= 1, (step, pass_id)
        assert _tier_ratio(guided, expected, "reduction") <= 1, step
        guided_velocity = combine_clean(velocities, state.denoise_mask, params)
        velocity_space = velocity_to_clean(state, guided_velocity, sigma)
        assert _tier_ratio(velocity_space, expected, "reduction") > 1, step


def test_needed_and_unknown_passes_are_checked():
    mask, params = _mask("video", 1.0), PARAMS["video"]
    state, velocities = _model_inputs("video", mask)
    for pass_id in PASS_IDS:
        fewer = {k: v for k, v in velocities.items() if k != pass_id}
        with pytest.raises(GuidanceCombineError, match=f"needs the '{pass_id}' pass"):
            guide_stream(state, fewer, params, MID_SIGMA)
    with pytest.raises(GuidanceCombineError, match="unknown.*'other'"):
        guide_stream(state, {**velocities, "other": velocities["cond"]}, params, MID_SIGMA)


@pytest.mark.parametrize("pass_id, neutral", NEUTRAL_SCALES.items(), ids=NEUTRAL_SCALES)
@pytest.mark.parametrize("stream", SHAPES)
def test_pass_is_optional_where_its_scale_is_neutral(stream, pass_id, neutral):
    params = replace(PARAMS[stream], **neutral)
    state, velocities = _model_inputs(stream, _mask(stream, *MASKS["half"]), dtype=torch.float32)
    fewer = {k: v for k, v in velocities.items() if k != pass_id}
    clean, guided = guide_stream(state, fewer, params, MID_SIGMA)
    assert clean.keys() == fewer.keys()
    expected = _oracle_guide(state, velocities, params, MID_SIGMA)[1]
    assert _tier_ratio(guided, expected, "reduction") <= 1
    # The plan runs the pass if the other stream needs it, and the ledger records its prediction.
    all_clean, same = guide_stream(state, velocities, params, MID_SIGMA)
    assert _same_bits(all_clean[pass_id], velocity_to_clean(state, velocities[pass_id], MID_SIGMA))
    assert torch.equal(guided, same)


def test_inputs_that_would_broadcast_or_move_a_cast_are_rejected():
    mask, params = _mask("video", 1.0), PARAMS["video"]
    state, velocities = _model_inputs("video", mask)
    cond = velocities["cond"]
    for bad in (cond.int(), cond[:, :1]):
        with pytest.raises(GuidanceCombineError, match="velocity must be a floating-point"):
            velocity_to_clean(state, bad, MID_SIGMA)
    for bad in (cond.float(), cond[:, :1]):
        with pytest.raises(GuidanceCombineError, match="'mod' must match"):
            combine_clean({**velocities, "mod": bad}, mask, params)
    # The reference takes 0.0 for an absent pass.
    for bad in (None, 0.0):
        with pytest.raises(GuidanceCombineError, match="velocity must be a tensor"):
            guide_stream(state, {**velocities, "mod": bad}, params, MID_SIGMA)
        for pass_id in ("cond", "mod"):
            with pytest.raises(GuidanceCombineError, match=f"'{pass_id}' must be a tensor"):
                combine_clean({**velocities, pass_id: bad}, mask, params)
        with pytest.raises(GuidanceCombineError, match="denoise_mask must be a tensor"):
            combine_clean(velocities, bad, params)
    for bad in (MID_SIGMA.double(), MID_SIGMA.reshape(1), MID_SIGMA.item()):
        with pytest.raises(GuidanceCombineError, match="sigma must be"):
            velocity_to_clean(state, cond, bad)
    # NaN, the terminal zero of the grid, and a sigma in the model's units of 1000.
    for value in (float("nan"), 0.0, -0.5, 1000.0):
        with pytest.raises(GuidanceCombineError, match=r"sigma must be in \(0, 1\]"):
            velocity_to_clean(state, cond, torch.tensor(value))
    velocity_to_clean(state, cond, torch.tensor(1.0))  # the upper end is allowed
    integers = {pass_id: v.to(torch.int32) for pass_id, v in velocities.items()}
    with pytest.raises(GuidanceCombineError, match="must be floating-point"):
        combine_clean(integers, mask, params)
    _, other_stream = _model_inputs("audio", _mask("audio", 1.0))
    with pytest.raises(GuidanceCombineError, match="velocity must be a floating-point"):
        guide_stream(state, {**velocities, "ptb": other_stream["ptb"]}, params, MID_SIGMA)
    for bad in (mask.bfloat16(), mask[..., 0], mask[:, :1]):
        with pytest.raises(GuidanceCombineError, match="denoise_mask must be"):
            combine_clean(velocities, bad, params)


def test_batch_is_rejected_only_when_the_rescale_would_couple_samples():
    video = _branches("video")
    clean = {pass_id: torch.cat([x, x.flip(1)]) for pass_id, x in video.items()}
    mask = _mask("video", *MASKS["half"])
    params = PARAMS["video"]
    reason = "got 2: .* one standard deviation over the whole batch"
    with pytest.raises(GuidanceCombineError, match=reason):
        combine_clean(clean, mask.repeat(2, 1, 1), params)
    params = replace(params, rescale_scale=0.0)
    batched = combine_clean(clean, mask.repeat(2, 1, 1), params)
    for i in range(2):
        single = {pass_id: x[i : i + 1] for pass_id, x in clean.items()}
        assert torch.equal(batched[i : i + 1], combine_clean(single, mask, params))


@pytest.mark.parametrize("rescale", [0.0, 0.7])
@pytest.mark.parametrize("empty", [(0, 96, 128), (1, 0, 128), (1, 96, 0)])
def test_empty_predictions_are_rejected(empty, rescale):
    clean, mask = {pass_id: torch.zeros(empty) for pass_id in PASS_IDS}, torch.ones(*empty[:2], 1)
    with pytest.raises(GuidanceCombineError, match=r"must not be empty, got \("):
        combine_clean(clean, mask, replace(PARAMS["video"], rescale_scale=rescale))


def test_neutral_stream_returns_cond_when_the_other_stream_is_guided():
    pass_ids = plan_guidance(NEUTRAL, PARAMS["audio"], 0).pass_ids
    assert pass_ids == PASS_IDS
    state, velocities = _model_inputs("video", _mask("video", *MASKS["fraction"]))
    clean, guided = guide_stream(state, velocities, NEUTRAL, MID_SIGMA)
    assert torch.equal(guided, clean["cond"])
    only_cond = {"cond": velocities["cond"]}
    assert torch.equal(guided, guide_stream(state, only_cond, NEUTRAL, MID_SIGMA)[1])


@pytest.mark.parametrize("stream", SHAPES)
def test_autocast_does_not_change_the_bits(stream):
    state, velocities = _model_inputs(stream, _mask(stream, *MASKS["half"]))
    args = (state, velocities, PARAMS[stream], MID_SIGMA)
    clean, guided = guide_stream(*args)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        autocast_clean, autocast_guided = guide_stream(*args)
    assert _same_bits(autocast_guided, guided)
    assert all(_same_bits(autocast_clean[pass_id], x) for pass_id, x in clean.items())


every_dtype = pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"]
)
every_rescale = pytest.mark.parametrize(
    "rescale, op_class", [(0.0, "elementwise"), (0.7, "reduction")], ids=["sum", "rescaled"]
)


@every_dtype
@pytest.mark.parametrize("stream", SHAPES)
def test_velocity_to_clean_meets_its_tier(stream, dtype):
    mask = _mask(stream, *MASKS["fraction"])
    for step, sigma in enumerate(one_stage_sigmas()[:-1]):
        state, velocities = _model_inputs(stream, mask, sigma, dtype)
        inputs = {
            "latent": state.latent,
            "velocity": velocities["cond"],
            "mask": mask,
            "sigma": sigma,
        }

        def convert(x):
            state = StreamState(x["latent"], torch.zeros_like(x["latent"]), x["mask"])
            return velocity_to_clean(state, x["velocity"], x["sigma"])

        def oracle(x):
            return x["latent"] - x["velocity"] * (x["mask"] * x["sigma"])

        ratios = _tier_ratios(convert, oracle, inputs, velocities["uncond"], "elementwise")
        assert max(ratios.values()) <= 1, (step, ratios)


@every_dtype
@every_rescale
@pytest.mark.parametrize("stream", SHAPES)
def test_combine_clean_meets_its_tier(stream, rescale, op_class, dtype):
    mask = _mask(stream, *MASKS["fraction"])
    params = replace(PARAMS[stream], rescale_scale=rescale)
    for step, sigma in enumerate(one_stage_sigmas()[:-1]):
        state, velocities = _model_inputs(stream, mask, sigma, dtype)
        clean = {pass_id: velocity_to_clean(state, v, sigma) for pass_id, v in velocities.items()}

        def grade(**kwargs):
            # The cotangent follows the output, so the rescale factor's gradient carries weight.
            return _tier_ratios(
                lambda x: combine_clean(x, mask, params),  # noqa: B023
                lambda x: _oracle_combine(x, mask, params, **kwargs),  # noqa: B023
                clean,  # noqa: B023
                clean["cond"],  # noqa: B023
                op_class,
            )

        ratios = grade()
        assert max(ratios.values()) <= 1, (step, ratios)
        if rescale:
            detached = grade(detach_rescale=True)
            assert min(detached[pass_id] for pass_id in PASS_IDS) > 1, (step, detached)


@every_rescale
@pytest.mark.parametrize("stream", SHAPES)
def test_fp32_guide_stream_meets_the_tier(stream, rescale, op_class):
    mask = _mask(stream, *MASKS["fraction"])
    params = replace(PARAMS[stream], rescale_scale=rescale)
    for step, sigma in enumerate(one_stage_sigmas()[:-1]):
        state, velocities = _model_inputs(stream, mask, sigma, torch.float32)

        def guided(reduce, inputs):
            velocities = {pass_id: inputs[pass_id] for pass_id in PASS_IDS}
            latent = inputs["latent"]
            state = StreamState(latent, torch.zeros_like(latent), mask)
            return reduce(state, velocities, params, sigma)[1]  # noqa: B023

        ratios = _tier_ratios(
            functools.partial(guided, guide_stream),
            functools.partial(guided, _oracle_guide),
            {"latent": state.latent, **velocities},
            velocities["cond"],
            op_class,
        )
        assert max(ratios.values()) <= 1, (step, ratios)


# The batch of two needs both rescales off.
NO_RESCALE = {stream: replace(PARAMS[stream], rescale_scale=0.0) for stream in SHAPES}
LEDGER_CASES = {
    **REFERENCE_CASES,
    "microbatches": {**REFERENCE_CASES["microbatches"], **NO_RESCALE},
}
every_ledger_case = pytest.mark.parametrize("name", LEDGER_CASES)


@every_ledger_case
def test_ledger_records_and_replays_the_reducer(name):
    case = _case(**LEDGER_CASES[name])
    ledger = _rollout(case, reduce=guide_stream)
    # ``_guide`` is row 22's own copy of the pinned arithmetic.
    assert ledger == _rollout(case, reduce=_guide)
    result = replay(ledger, case.inputs, _caller(case.manifest), _denoise, guide_stream)
    assert result.steps == ledger.steps


def test_velocities_may_have_the_dtype_of_the_model():
    def denoise(call):
        return tuple(v.float() + 1e-6 for v in _denoise(call))

    case = _case()
    ledger = _rollout(case, denoise=denoise, reduce=guide_stream)
    assert ledger == _rollout(case, denoise=denoise, reduce=_guide)
    assert ledger.steps[0].passes[0].velocity.get("video").dtype == "float32"
    assert ledger.steps[0].passes[0].clean.get("video").dtype == "bfloat16"
    result = replay(ledger, case.inputs, _caller(case.manifest), denoise, guide_stream)
    assert result.steps == ledger.steps


def test_ledger_rejects_what_the_reducer_does_not_check():
    case = _case()

    def add_nan(step, velocities):
        velocities["mod"]["audio"][0, 1, 0] = float("nan")

    with pytest.raises(EvidenceError, match=r"velocity\.audio\.nonfinite_count"):
        _rollout(case, reduce=guide_stream, spoil=add_nan)

    def swap_passes(state, velocities, params, sigma):
        swapped = {**velocities, "uncond": velocities["ptb"], "ptb": velocities["uncond"]}
        return guide_stream(state, swapped, params, sigma)

    ledger = _rollout(case, reduce=swap_passes)
    with pytest.raises(EvidenceError, match=r"^steps\[0\]\.passes\[1\]\.clean\.video"):
        replay(ledger, case.inputs, _caller(case.manifest), _denoise, guide_stream)


@every_ledger_case
def test_replayed_run_equals_the_reference_loop(ltx_ref, name):  # noqa: F811
    case = _case(**LEDGER_CASES[name])
    ledger = _rollout(case, reduce=guide_stream)
    result = replay(ledger, case.inputs, _caller(case.manifest), _denoise, guide_stream)
    for stream, latent in _reference_loop(case, []).items():
        record = TensorRecord.capture(latent, name="next_latent", layout="BTC", stream=stream)
        assert result.steps[-1].next_latent.get(stream) == record


def _reference_guider(params, device="cpu"):
    from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams

    reference_params = MultiModalGuiderParams(**dataclasses.asdict(params))
    return MultiModalGuider(reference_params, torch.full((1, 1, 1), -1.0, device=device))


def test_live_reference_guider_agrees_on_edge_cases(ltx_ref):  # noqa: F811
    """At most two active elements, constant inputs, a negative rescale, and NaN at weight zero."""
    for stream, tokens in itertools.product(SHAPES, (0, 1, 2)):
        clean, mask = {k: x[..., :1] for k, x in _branches(stream).items()}, _mask(stream, 0.0)
        mask[:, [3, 20][:tokens]] = 0.5
        reference = _reference_guider(PARAMS[stream]).calculate(*clean.values(), mask)
        assert _same_bits(combine_clean(clean, mask, PARAMS[stream]), reference)
    mask = _mask("video", 1.0)
    for value in (0.1, 1.0, 1.7):  # Rounding decides whether the std of a constant is zero.
        clean = dict.fromkeys(PASS_IDS, torch.full(SHAPES["video"], value).bfloat16())
        reference = _reference_guider(PARAMS["video"]).calculate(*clean.values(), mask)
        assert _same_bits(combine_clean(clean, mask, PARAMS["video"]), reference)
    clean, params = _branches("video"), replace(PARAMS["video"], rescale_scale=-0.5)
    reference = _reference_guider(params).calculate(*clean.values(), mask)
    assert _same_bits(combine_clean(clean, mask, params), reference)
    for (pass_id, neutral), rescale in itertools.product(NEUTRAL_SCALES.items(), (0.0, 0.7)):
        clean, mask = _branches("video"), _mask("video", 1.0)
        clean[pass_id][0, 3, 5] = float("nan")
        params = replace(PARAMS["video"], **neutral, rescale_scale=rescale)
        reference = _reference_guider(params).calculate(*clean.values(), mask)
        assert reference.isnan().any()
        assert _same_bits(combine_clean(clean, mask, params), reference)


def _reference_denoiser(params, device="cpu"):
    """Return the pinned denoiser as ``run(inputs, sigmas, step)`` around given velocities.

    ``inputs`` holds a ``StreamState`` and the velocities by pass ID for each stream.
    """
    from ltx_core.batch_split import BatchSplitAdapter
    from ltx_core.model.transformer import X0Model
    from ltx_core.types import DenoiseMask, LatentState
    from ltx_pipelines.utils.denoisers import GuidedDenoiser

    current = {}

    class FakeVelocityModel(torch.nn.Module):
        num_blocks = 48

        def forward(self, video, audio, perturbations):
            # Name the pass from what the model receives, not from the call order.
            assert video.latent.shape[0] == 1
            _, _, a2v, _ = (site.min() == 0 for site in perturbations.block_masks)
            if video.context.item() < 0:
                pass_id = "uncond"
            elif a2v:
                pass_id = "mod"
            else:
                pass_id = "ptb" if perturbations.block_masks.min() == 0 else "cond"
            return tuple(current[stream][1][pass_id] for stream in SHAPES)

    def reference_state(state):
        mask = DenoiseMask(state.denoise_mask.cpu()).compact(torch.device(device))
        positions = torch.zeros(1, 1, state.latent.shape[1], 2, device=device)
        return LatentState(state.latent, mask, positions, state.clean_latent)

    denoiser = GuidedDenoiser(*(_reference_guider(params[stream], device) for stream in SHAPES))
    model = BatchSplitAdapter(X0Model(FakeVelocityModel()), max_batch_size=1)
    context = torch.ones(1, 1, 1, device=device)

    def run(inputs, sigmas, step):
        current.update(inputs)
        states = [reference_state(inputs[stream][0]) for stream in SHAPES]
        result = denoiser(model, *states, sigmas.to(device), step, context, context)
        return {"video": result.video, "audio": result.audio}

    return run


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_live_reference_matches_bits(ltx_ref, dtype):  # noqa: F811
    """Compare every guided step over scale, rescale, skip and mask combinations."""
    sigmas = one_stage_sigmas()
    # P0, each term alone, each term off, no rescale, and neutral.
    off = tuple(NEUTRAL_SCALES.values())
    changes = [{}, {"rescale_scale": 0.0}, *off]
    changes += [{**a, **b} for a, b in itertools.combinations(off, 2)]
    cases = [
        (replace(PARAMS["video"], **v), replace(PARAMS["audio"], **a))
        for v, a in itertools.product(changes, changes)
    ]
    cases += [(NEUTRAL, PARAMS["audio"]), (PARAMS["video"], NEUTRAL), (NEUTRAL, NEUTRAL)]
    cases += [
        (replace(PARAMS["video"], skip_step=v), replace(PARAMS["audio"], skip_step=a))
        for v, a in ((1, 0), (0, 2), (1, 2))
    ]
    compared = 0
    for values, (video, audio) in itertools.product(MASKS.values(), cases):
        params = {"video": video, "audio": audio}
        denoise, guided = _reference_denoiser(params), {}
        for step in range(6) if video.skip_step or audio.skip_step else (15,):
            inputs = {
                stream: _model_inputs(stream, _mask(stream, *values), sigmas[step], dtype)
                for stream in SHAPES
            }
            plan = plan_guidance(video, audio, step)
            for stream, reference in denoise(inputs, sigmas, step).items():
                where = (stream, step, params)
                if getattr(plan, f"{stream}_enabled"):
                    state, velocities = inputs[stream]
                    velocities = {pass_id: velocities[pass_id] for pass_id in plan.pass_ids}
                    clean, guided[stream] = guide_stream(
                        state, velocities, params[stream], sigmas[step]
                    )
                    for pass_id, x in clean.items():
                        assert _same_bits(x, getattr(reference, pass_id)), (*where, pass_id)
                assert _same_bits(guided[stream], reference.denoised), where
                compared += 1
    assert compared == len(MASKS) * 2 * (len(cases) - 3 + 3 * 6)


def _leaves(device, shapes, sigma=MID_SIGMA, dtype=torch.bfloat16, pass_ids=PASS_IDS, packed=False):
    """Inputs of both streams whose latent and velocities require a gradient.

    A packed latent is a transposed view, as row 03's ``pack_video`` returns it.
    """
    inputs = {}
    for stream in SHAPES:
        mask = _mask(stream, *MASKS["fraction"], shapes=shapes)
        state, velocities = _to(device, *_model_inputs(stream, mask, sigma, dtype, shapes))
        if packed:
            view = state.latent.transpose(1, 2).contiguous().transpose(1, 2)
            state = replace(state, latent=view)
        velocities = {pass_id: velocities[pass_id] for pass_id in pass_ids}
        for x in (state.latent, *velocities.values()):
            x.requires_grad_()
        inputs[stream] = state, velocities
    return inputs


def _with_gradients(clean, guided, state, velocities):
    """List the clean predictions, the guided one, and its latent and velocity gradients."""
    leaves, cotangent = [state.latent, *velocities.values()], velocities["cond"].detach().clone()
    cotangent[:, 0] = -0.0  # Its sign shows whether the passes are added as in the reference.
    gradients = torch.autograd.grad(guided, leaves, cotangent)
    return [*(clean[pass_id] for pass_id in velocities), guided, *gradients]


def _forward_and_backward(inputs, params=PARAMS, sigma=MID_SIGMA):
    assert sigma.device.type == "cpu"  # as the ledger passes it
    return {
        stream: _with_gradients(*guide_stream(*own, params[stream], sigma), *own)
        for stream, own in inputs.items()
    }


# Plans of four, four, three, two and one pass: the sum over the passes may depend on their number.
GRADIENT_CASES = {
    "rescaled": PARAMS,
    "sum": NO_RESCALE,
    "no-mod": {stream: replace(p, modality_scale=1.0) for stream, p in PARAMS.items()},
    "cfg-only": {
        stream: replace(p, modality_scale=1.0, stg_scale=0.0) for stream, p in PARAMS.items()
    },
    "neutral": dict.fromkeys(SHAPES, NEUTRAL),
}


@every_dtype
@pytest.mark.parametrize("packed", [False, True], ids=["contiguous", "packed"])
@pytest.mark.parametrize("params", GRADIENT_CASES.values(), ids=GRADIENT_CASES)
@pytest.mark.parametrize(
    "device, shapes",
    [("cpu", SHAPES), pytest.param("cuda", P0_SHAPES, marks=needs_approved_gpu)],
    ids=["cpu", "cuda-p0"],
)
def test_live_reference_matches_gradient_bits(
    ltx_ref, monkeypatch, device, shapes, params, packed, dtype  # noqa: F811
):
    """Values and gradients at all steps. FP32 shows differences that the BF16 rounding hides."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sigmas = one_stage_sigmas()
    with strict_environment() if device == "cuda" else contextlib.nullcontext():
        denoise = _reference_denoiser(params, device)
        for step, sigma in enumerate(sigmas[:-1]):
            pass_ids = plan_guidance(params["video"], params["audio"], step).pass_ids
            inputs = _leaves(device, shapes, sigma, dtype, pass_ids, packed)
            actual = _forward_and_backward(inputs, params, sigma)
            for stream, reference in denoise(inputs, sigmas, step).items():
                clean = {pass_id: getattr(reference, pass_id) for pass_id in pass_ids}
                expected = _with_gradients(clean, reference.denoised, *inputs[stream])
                for i, (x, y) in enumerate(zip(actual[stream], expected, strict=True)):
                    assert x.device.type == y.device.type == device
                    assert _same_bits(x, y), (stream, step, i)


@needs_approved_gpu
def test_cuda_strict_run_repeats_and_refuses_tf32(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with strict_environment():
        inputs = _leaves("cuda", P0_SHAPES)
        with record_routes() as recorder:
            first, second = _forward_and_backward(inputs), _forward_and_backward(inputs)
        check_strict_run(manifest(recorder.runtime(**DECLARED)), operators=())
        for stream in SHAPES:
            assert all(x.isfinite().all() for x in first[stream])
            assert all(map(_same_bits, first[stream], second[stream]))

        torch.backends.cuda.matmul.allow_tf32 = True  # ``strict_environment`` restores it
        with record_routes() as recorder:
            _forward_and_backward(inputs)
        rejected(recorder.runtime(**DECLARED), "tf32", "is True", operators=())
