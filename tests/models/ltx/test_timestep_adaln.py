# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 timestep embedding and AdaLN values (RFC #1208 row 10).

An FP64 oracle grades each operation on the tensors that it received, for its value and its
gradients, in the WS1 tier that ``adaln.py`` names. Set ``LTX2_REF`` to also compare bits with the
pinned code, as for row 05's tests. The GPU tests need row 07's approved card and run at the shapes
of the first milestone; the CPU tests use smaller widths. ``-s`` shows the ratios.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial, reduce

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.ltx import adaln
from rl_engine.models.ltx.adaln import (
    AdaLNInputError,
    MaskTable,
    StreamEmbedders,
    TimestepEmbedder,
    apply_shift_scale,
    compact_mask,
    prepare_stream,
    state_rms_norm,
)
from rl_engine.models.ltx.schedule import one_stage_sigmas
from rl_engine.models.ltx.strict_probe import run_probe
from rl_engine.models.ltx.strict_profile import check_strict_run, record_routes, strict_environment
from tests.models.ltx import test_strict_cuda_profile as profile
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits, _tier_ratio

BF16, FP32, EPS = torch.bfloat16, torch.float32, 1e-6
# Width and tokens of each stream.
SIZES = {
    "cpu": {"video": (256, 48), "audio": (128, 21)},
    "cuda": {"video": (4096, 6144), "audio": (2048, 126)},
}
STREAMS = ("video", "audio")
OTHER = {"video": "audio", "audio": "video"}
SCALES = {"timestep_scale": 1000, "av_gate_scale": 1}
# Unequal, because equal sigmas hide a gate that reads the wrong stream.
SIGMAS = {"video": 0.725, "audio": 0.421875}
# With these sigmas mask * (sigma * 1000) is another FP32 timestep than (mask * sigma) * 1000. For
# most masks the BF16 sinusoid hides that. For this one the live comparison can show it too.
ORDER_MASK = 0.454
ROW_COUNTS = {"block": 9, "prompt": 2, "output": 2, "av": 5}
# Where the values of a site come from: the learned table, the field of ``StreamModulation``, and
# the rows of the shift, the scale and the gate. Read from the pinned block, whose audio-video
# tables hold the scale before the shift.
SITES = {
    "self_attention": ("block", "block", (0, 1, 2)),
    "feed_forward": ("block", "block", (3, 4, 5)),
    "text_query": ("block", "block", (6, 7, 8)),
    "text_context": ("prompt", "prompt", (0, 1)),
    "output": ("output", "embedding", (0, 1)),
    "audio_to_video": ("av", "av_scale_shift", (1, 0)),
    "video_to_audio": ("av", "av_scale_shift", (3, 2)),
    "av_gate": ("av", "av_gate", (4,)),
}
DIRECTIONS = (("audio_to_video", "video", "audio"), ("video_to_audio", "audio", "video"))
# The modulated tensors of one block, in the order in which the pinned forward uses them.
WALK = [(s, site) for s in STREAMS for site in ("self_attention", "text_query", "text_context")]
WALK += [(s, direction) for direction, *pair in DIRECTIONS for s in pair]
WALK += [(s, "feed_forward") for s in STREAMS]

every_stream = pytest.mark.parametrize("stream", STREAMS)
every_dtype = pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
CUDA = pytest.param("cuda", marks=profile.needs_approved_gpu)
on_cuda = pytest.mark.parametrize("device", [CUDA], indirect=True)


@pytest.fixture(params=["cpu", CUDA])
def device(request, monkeypatch):
    if request.param == "cpu":
        yield "cpu"
        return
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with strict_environment():
        yield "cuda"
    torch.cuda.empty_cache()


def _normal(shape, seed, device, dtype=BF16):
    """Normal BF16 values, also for an FP32 run."""
    generator = torch.Generator(device).manual_seed(seed)
    return torch.randn(shape, generator=generator, device=device).bfloat16().to(dtype)


def _embedder(width, rows, seed, device, dtype=BF16):
    """Weights that keep the output of each linear near an RMS of 1."""
    tensors, columns, scale = [], 256, 2**0.5
    for i, out in enumerate((width, width, rows * width)):
        weight = _normal((out, columns), 10 * seed + i, device) * (scale * columns**-0.5)
        tensors += [weight.to(dtype), (_normal((out,), 10 * seed + i + 5, device) * 0.1).to(dtype)]
        columns, scale = width, 1.7
    return TimestepEmbedder(*tensors)


def _embedders(stream, device, dtype=BF16, cross=True, prompt=True):
    width, seed = SIZES[device][stream][0], 10 * STREAMS.index(stream)
    rows = (9 if cross else 6, 4, 1, 2 if cross and prompt else 0)
    new = partial(_embedder, width, device=device, dtype=dtype)
    return StreamEmbedders(*(new(n, seed + i) if n else None for i, n in enumerate(rows)))


def _table(stream, name, device, dtype=BF16, cross=True):
    rows = ROW_COUNTS[name] if cross or name != "block" else 6
    seed = 100 + 10 * STREAMS.index(stream) + list(ROW_COUNTS).index(name)
    return _normal((rows, SIZES[device][stream][0]), seed, device, dtype)


def _mask(tokens, *samples, device="cpu"):
    """One tuple of values per sample. Each value covers an equal run of tokens."""
    rows = [torch.tensor(v)[torch.arange(tokens) * len(v) // tokens] for v in samples]
    return torch.stack(rows).unsqueeze(-1).to(device)


def _sigma(*values, device="cpu"):
    return torch.tensor(values, dtype=FP32, device=device)


def _stream(stream, device, *samples, dtype=BF16, sigmas=SIGMAS, scales=SCALES, **flags):
    """Sample ``i`` has the sigma of its stream over ``i + 1``."""
    own, other = (
        _sigma(*(sigmas[name] / (i + 1) for i in range(len(samples))), device=device)
        for name in (stream, OTHER[stream])
    )
    tokens = compact_mask(_mask(SIZES[device][stream][1], *samples, device=device))
    embedders = _embedders(stream, device, dtype, **flags)
    return prepare_stream(embedders, tokens, sigma=own, other_sigma=other, **scales)


def _values(site, table, stream):
    if site == "av_gate":
        return adaln.av_values(table, stream, "audio_to_video").gate[:, :, None]
    if site in adaln.AV_DIRECTIONS:
        return adaln.av_values(table, stream, site)
    named = {"text_context": adaln.prompt_values, "output": adaln.output_values}
    return named[site](table, stream) if site in named else adaln.block_values(table, stream, site)


def _exact_values(site, table, rows, index):
    """``[B, T, n, D]`` in FP64: the shift, the scale and the gate, or only the AV gate."""
    _, field, selected = SITES[site]
    rows = rows.double().reshape(len(rows), -1, table.shape[-1])
    rows = rows if field in ("embedding", "av_gate") else rows[:, list(selected)]
    sample = field in ("prompt", "av_gate")
    return table.double()[list(selected)] + (rows[:, None] if sample else rows[index])


def _grade(function, oracle, inputs, cotangent, value="elementwise", summed=()):
    """Return the ratio of the value and of each input's gradient. Above 1 misses the tier.
    The gradients of the inputs in ``summed`` are a reduction. Zeros, half and 110 % of each
    reference must miss the tier, or the limit says nothing.
    """

    def run(call, leaves):
        leaves = {name: x.detach().clone().requires_grad_() for name, x in leaves.items()}
        result = call(**leaves)
        gradients = torch.autograd.grad(result, list(leaves.values()), cotangent.to(result.dtype))
        return {"value": result.detach(), **dict(zip(leaves, gradients))}

    actual = run(function, inputs)
    expected = run(oracle, {name: x.double() for name, x in inputs.items()})
    ratios, dtype = {}, next(iter(inputs.values())).dtype
    for name, reference in expected.items():
        judgment = "forward_accuracy" if name == "value" else "gradient_accuracy"
        kind = ("reduction" if name in summed else value, judgment)
        assert actual[name].dtype == dtype
        ratios[name] = _tier_ratio(actual[name], reference, *kind)
        for factor in (0, 0.5, 1.1):
            assert _tier_ratio((reference * factor).to(dtype), reference, *kind) > 1, (name, factor)
    return ratios


def _check(label, *runs, only=None):
    """Print the largest ratio of each tensor. Compare each one, or those of the tensor ``only``,
    because ``max`` can skip a NaN.
    """
    print(label, {n: f"{max(run.get(n, 0) for run in runs):.3g}" for n in runs[0]})
    each = [(i, *item) for i, run in enumerate(runs) for item in run.items()]
    missed = [(i, name, x) for i, name, x in each if only in (None, name) and not x <= 1]
    assert not missed, (label, missed)


def _check_wrong(label, ratios):
    print(f"wrong {label}", {name: f"{ratio:.3g}" for name, ratio in ratios.items()})
    assert all(ratio > 1 for ratio in ratios.values()), (label, ratios)


def _rejects(message, call, *values):
    for value in values:
        with pytest.raises(AdaLNInputError, match=message):
            call(value)


# --- timesteps, sinusoid and embedding ---------------------------------------------------------


@pytest.mark.parametrize(
    "samples, count",
    [([(1.0,)], 1), ([(0.0, 1.0)], 2), ([(0.0, 0.3, 1.0)], 3), ([(0.0, 1.0), (1.0, 0.3)], 3)],
)
def test_mask_table_rebuilds_the_mask(device, samples, count):
    mask = _mask(48, *samples, device=device)
    table = compact_mask(mask)
    assert table.values.dtype == FP32 and table.values.shape == (count,)
    assert _same_bits(table.values[table.index], mask[..., 0])
    if count > 1:
        shifted = table.values[table.index.roll(1, 1)]
        fewer = table.values[:-1][table.index.clamp(max=count - 2)]
        assert not any(torch.equal(wrong, mask[..., 0]) for wrong in (shifted, fewer))


def _exact_sinusoid(angles):
    return torch.cat([angles.double().cos(), angles.double().sin()], -1)


def _exact_angles(timesteps, frequency_shift=0):
    steps = torch.arange(128, dtype=torch.float64, device=timesteps.device)
    return timesteps.double()[:, None] / 10000 ** (steps / (128 - frequency_shift))


def test_sinusoid_meets_its_tier(device):
    """FP32 cos and sin are graded on the FP32 angles that they receive, which near 1,000 are only
    exact to about 3e-5. The rounded result, which the model uses, is graded from the timestep.
    """
    timesteps = one_stage_sigmas().to(device) * 1000
    angles, exact = adaln._angles(timesteps), _exact_angles(timesteps)
    fp32, bf16 = (adaln._sinusoid(timesteps, dtype) for dtype in (FP32, BF16))
    ratios = {
        "angles": _tier_ratio(angles, exact, "elementwise"),
        "cos and sin": _tier_ratio(fp32, _exact_sinusoid(angles), "elementwise"),
        "bf16": _tier_ratio(bf16, _exact_sinusoid(exact), "elementwise"),
    }
    _check(f"sinusoid {device}", ratios)
    from_timestep = _tier_ratio(fp32, _exact_sinusoid(exact), "elementwise")
    _check_wrong(f"sinusoid {device}", {"cos and sin from the timestep": from_timestep})
    assert _same_bits(bf16, fp32.bfloat16())


def _exact_embedding(sinusoid, parameters):
    """The modulation and the embedding in FP64, without the kernels of the module."""

    def silu(x):
        return x / (1 + torch.exp(-x))

    w1, b1, w2, b2, w3, b3 = (x.double() for x in parameters)
    embedding = silu(sinusoid.double() @ w1.T + b1) @ w2.T + b2
    return silu(embedding) @ w3.T + b3, embedding


def _timesteps(field, values, sigma, other_sigma):
    """The timesteps of a field of ``StreamModulation``, in the order of the pinned products."""
    if field == "av_gate":
        return other_sigma * 1000 * (1 / 1000)
    return sigma * 1000 if field == "prompt" else (values * sigma[:, None] * 1000).flatten()


def _linears(monkeypatch, function, parameters, cotangent):
    """Run an embedder through ``function``. Return for each linear the input, the output and their
    gradients, with one row per call, and then its two parameters and their gradients.
    """
    calls, linear = [], F.linear

    def record(x, weight, bias):
        if not weight.requires_grad:  # another embedder
            return linear(x, weight, bias)
        x = x if x.requires_grad else x.detach().requires_grad_()
        calls.extend([x, linear(x, weight, bias)])
        return calls[-1]

    leaves = [x.detach().requires_grad_() for x in parameters.values()]
    with monkeypatch.context() as patch:
        patch.setattr(F, "linear", record)
        value = function(**dict(zip(parameters, leaves)))
    assert [len(x) for x in calls] == [1] * 6 * len(value)
    sums, given = torch.autograd.grad(value, [*leaves, *calls], cotangent), [*parameters.values()]
    rows = [torch.cat(part[i::6]).detach() for part in (calls, sums[6:]) for i in range(6)]
    parts = (rows, rows[6:], given, sums)
    return [[x for part in parts for x in part[i : i + 2]] for i in (0, 2, 4)]


def _grade_linears(linears):
    """Grade each call of a linear on what it received, and the sums over the calls. Also return
    the ratios of sums that miss a call or pair the rows of two calls wrongly.
    """
    ratios, wrong, gradient = {}, {}, ("reduction", "gradient_accuracy")
    for i, (x, y, grad_x, grad_y, weight, bias, *sums) in enumerate(linears, 1):
        x, g, w = x.double(), grad_y.double(), weight.double()
        exact, pairs, less = g.T @ x, g.roll(1, 0).T @ x, g[1:].T @ x[1:]
        graded = {"value": (y, x @ w.T + bias.double()), "input": (grad_x, g @ w)}
        graded |= {"weight": (sums[0][None], exact[None]), "bias": (sums[1][None], g.sum(0)[None])}
        for name, (actual, reference) in graded.items():
            kind = ("reduction", "forward_accuracy") if name == "value" else gradient
            each = [_tier_ratio(*x, *kind) for x in zip(actual, reference, strict=True)]
            ratios[f"{name}_{i}"] = torch.tensor(each).max().item()  # unlike max(), keeps a NaN
            assert actual.dtype == BF16
            for factor in (0, 0.5, 1.1):
                assert _tier_ratio((reference * factor).bfloat16(), reference, *kind) > 1, name
        wrong[f"weight_{i}, wrong pairs"] = _tier_ratio(pairs.bfloat16(), exact, *gradient)
        wrong[f"weight_{i}, a call less"] = _tier_ratio(less.bfloat16(), exact, *gradient)
        wrong[f"bias_{i}, a call less"] = _tier_ratio(g[1:].sum(0).bfloat16(), g.sum(0), *gradient)
    return ratios, wrong


@every_dtype
@every_stream
@pytest.mark.parametrize("samples, count", [(1, 1), (1, 2), (2, 1), (1, 3), (2, 3), (4, 4)])
def test_embedding_meets_its_tier(device, monkeypatch, stream, samples, count, dtype):
    """The whole MLP is one reduction. With several timesteps its BF16 weight gradients can miss the
    tier, in the reference too. They are only printed then, and each linear is graded as well.
    """
    values = (0.3, 0.126, 0.0, 1.0)[-count:]
    table, runs = compact_mask(_mask(4, *[values] * samples, device=device)), []
    label, linears = f"embedding {device} {stream} {dtype}, {samples} x {count}", []
    for i, first in enumerate((1.0, 0.9937, 0.909375, 0.725, 0.421875, 0.1, 0.0007, 0.0)):
        embedders = _embedders(stream, device, dtype, cross=i % 2 == 0)
        sigmas = ((first, 0.6, 0.25, 0.9), (0.3, 1, 0.8, 0.45))
        sigma, other = (_sigma(*x[:samples], device=device) for x in sigmas)
        for field in ("block", "embedding", "av_scale_shift", "av_gate", "prompt"):
            name = "block" if field == "embedding" else field
            if getattr(embedders, name) is None:
                continue
            every = vars(getattr(embedders, name))
            sinusoid = adaln._sinusoid(_timesteps(field, table.values, sigma, other), dtype)
            # The embedding is the output of the second linear, so the third has no gradient.
            used = {k: x for k, x in every.items() if field != "embedding" or k[-1] != "3"}

            def rows(**leaves):
                new = replace(embedders, **{name: TimestepEmbedder(**{**every, **leaves})})
                rows = prepare_stream(new, table, sigma=sigma, other_sigma=other, **SCALES)
                return getattr(rows, field)

            def oracle(**leaves):
                rows = _exact_embedding(sinusoid, {**every, **leaves}.values())
                return rows[field == "embedding"]

            cotangent = _normal((len(sinusoid), len([*used.values()][-1])), 7 + i, device)
            runs.append(_grade(rows, oracle, used, cotangent, "reduction"))
            if dtype == BF16 and field != "embedding":
                ratios, wrong = _grade_linears(_linears(monkeypatch, rows, used, cotangent))
                linears.append(ratios)
                if i == 0 and len(sinusoid) > 1:
                    _check_wrong(f"{label} {field}", wrong)
    _check(label, *runs, only="value" if dtype == BF16 and samples * count > 1 else None)
    if dtype == BF16:
        _check(f"{label}, per linear", *linears)


@every_stream
def test_gradients_of_the_calls_are_added_in_fp32(device, monkeypatch, stream):
    """One large gradient between small ones, which a BF16 sum drops one after another. The tier
    shows such a sum only for some inputs, so this compares the bits.
    """
    embedder, steps = _embedders(stream, device).block, torch.arange(1, 17, device=device) * 62.5
    n, small = len(embedder.bias_3), [2.0**-9] * 8 + [1] + [2.0**-9] * 7
    # The calls of the second case are equal up to a factor. FP32 in call order gives 0, but the
    # reversed order and FP64 give the gradient of the first call.
    cases = [(steps, 16, small, [(BF16, 1), (BF16, -1)])]
    cases += [(steps[:1].expand(3), 1, [1, 2.0**25, -(2.0**25)], [(FP32, -1), (torch.float64, 1)])]

    def added(terms, dtype):
        return reduce(torch.add, (term.to(dtype) for term in terms)).bfloat16()

    for steps, count, scale, wrong in cases:
        scaled = _normal((count, n), 1, device) * torch.tensor(scale).to(device, BF16)[:, None]
        rows, given = lambda **x: adaln._embed(steps, TimestepEmbedder(**x))[0], vars(embedder)
        for x, _, _, g, _, _, *sums in _linears(monkeypatch, rows, given, scaled):
            # Each product is exact in FP32 and rounded once, as in a BF16 call with one row.
            products = [(b.float()[:, None] * a.float()).bfloat16() for a, b in zip(x, g)]
            for actual, terms in zip(sums, (products, list(g))):
                assert _same_bits(actual, added(terms, FP32))
                assert bool(actual.any()) == (count > 1)
                for dtype, order in wrong:
                    assert (added(terms[::order], dtype) != actual).double().mean() > 0.2


@every_stream
def test_frozen_stream_has_the_rows_of_timestep_zero(device, stream):
    """A frozen stream has sigma 0 and a mask of zeros. Its gate follows the other stream."""
    frozen = _stream(stream, device, (0.0,), sigmas={**SIGMAS, stream: 0.0})
    moving, embedders = _stream(stream, device, (1.0,)), _embedders(stream, device)
    sinusoid = (torch.arange(256, device=device) < 128)[None]  # cos 0 and sin 0
    for field in ("block", "av_scale_shift", "prompt"):
        exact = _exact_embedding(sinusoid, vars(getattr(embedders, field)).values())[0]
        ratios = [_tier_ratio(getattr(x, field), exact, "reduction") for x in (frozen, moving)]
        _check(f"frozen {device} {stream}", {field: ratios[0]})
        _check_wrong(f"frozen {device} {stream}", {field: ratios[1]})
    assert _same_bits(frozen.av_gate, moving.av_gate)


@every_stream
def test_wrong_timesteps_fail_the_embedding(device, monkeypatch, stream):
    """Each variant runs through ``prepare_stream`` and is graded against the right timestep."""
    embedders, table = _embedders(stream, device), compact_mask(_mask(4, (1.0,), device=device))
    sigma, sinusoid = _sigma(0.725, device=device), adaln._sinusoid
    exact = _exact_embedding(sinusoid(sigma * 1000, BF16), vars(embedders.block).values())[0]

    def ratio(sigma=sigma, function=sinusoid, **scales):
        monkeypatch.setattr(adaln, "_sinusoid", function)
        scales = {**SCALES, **scales}
        rows = prepare_stream(embedders, table, sigma=sigma, other_sigma=sigma, **scales).block
        return _tier_ratio(rows, exact, "reduction")

    assert ratio() <= 1
    wrong = {
        "sine first": ratio(function=lambda t, dtype: sinusoid(t, dtype).roll(128, -1)),
        "frequency shift": ratio(function=lambda t, d: _exact_sinusoid(_exact_angles(t, 1)).to(d)),
        "no factor 1,000": ratio(timestep_scale=1),
        "sigma + 1 %": ratio(sigma * 1.01),
        "timestep 0": ratio(sigma * 0),
        "sigma rounded to bf16": ratio(sigma.bfloat16().float()),
    }
    _check_wrong(f"embedding {device} {stream}", wrong)


@every_stream
def test_streams_use_the_right_sigma(monkeypatch, device, stream):
    """Two samples with different sigmas and three mask values, so that neither count can stand in
    for the other. Only the gate uses the sigma of the other stream."""
    seen, sinusoid = [], adaln._sinusoid
    monkeypatch.setattr(adaln, "_sinusoid", lambda t, dtype: seen.append(t) or sinusoid(t, dtype))
    masks, count = [(ORDER_MASK,), (0.0, 0.3, ORDER_MASK)], SIZES[device][stream][1]
    right = _stream(stream, device, *masks)
    own, other = (_sigma(x, x / 2, device=device) for x in (SIGMAS[stream], SIGMAS[OTHER[stream]]))
    values, embedders = _sigma(0, 0.3, ORDER_MASK, device=device), _embedders(stream, device)
    tokens = _mask(count, *masks, device=device)[..., 0]
    timesteps = _timesteps("block", values, own, other)
    assert _same_bits(timesteps[right.index], tokens * own[:, None] * 1000)
    assert _same_bits(torch.cat(seen[:6]), timesteps)  # ``block`` comes first, one row per call
    assert not _same_bits(timesteps, (values * (own[:, None] * 1000)).flatten())
    for field in ("block", "av_scale_shift", "av_gate", "prompt"):
        embedder, rows = getattr(embedders, field), getattr(right, field)
        assert _same_bits(rows, adaln._embed(_timesteps(field, values, own, other), embedder)[0])
        swapped, _ = adaln._embed(_timesteps(field, values, other, own), embedder)
        ratio = _tier_ratio(swapped, rows.double(), "reduction")
        _check_wrong(f"{field} {device} {stream}", {"sigma of the other stream": ratio})


def test_sigma_must_be_fp32():
    """BF16 is what FSDP hands over silently. The rounded value itself cannot be recognized."""
    embedders, good = _embedders("video", "cpu"), _sigma(0.725)
    one, two = (compact_mask(_mask(4, *[(1.0,)] * samples)) for samples in (1, 2))
    bad = (good.bfloat16(), good.double(), good[0], good[None], _sigma(0.7, 0.7), 0.725)
    for name in ("sigma", "other_sigma"):

        def prepare(value, tokens=one):
            sigmas = {"sigma": good, "other_sigma": good, name: value}
            prepare_stream(embedders, tokens, **sigmas, **SCALES)

        _rejects(f"^{name} must be torch.float32 .1. on cpu", prepare, *bad)
    # One sigma for two samples would broadcast.
    _rejects("^sigma must be torch.float32 .2.", lambda value: prepare(value, two), good)
    with pytest.raises(TypeError, match="other_sigma"):
        prepare_stream(embedders, one, sigma=good, **SCALES)


def test_gate_timestep_keeps_the_order_of_its_factors(monkeypatch):
    """The last bit of the FP32 timestep shows the order. The rounded sinusoid hides it."""
    seen, sinusoid, changed = [], adaln._sinusoid, 0
    monkeypatch.setattr(adaln, "_sinusoid", lambda t, dtype: seen.append(t) or sinusoid(t, dtype))
    embedders, table = _embedders("audio", "cpu"), compact_mask(_mask(4, (1.0,)))
    for sigma in one_stage_sigmas():
        prepare_stream(embedders, table, sigma=_sigma(0.5), other_sigma=sigma[None], **SCALES)
        gate = [t for t in seen if t != 500]
        expected = torch.from_numpy(sigma.numpy()[None] * 1000 * (1 / 1000))
        assert len(gate) == 1 and _same_bits(gate[0], expected)
        changed += not _same_bits(expected, sigma[None])
        seen.clear()
    assert changed == 23


@pytest.mark.parametrize("samples, values", [(1, 17), (17, 1), (3, 6), (1, 6144)])
def test_too_many_timesteps_are_rejected(monkeypatch, samples, values):
    calls, linear, embedders = [], F.linear, _embedders("audio", "cpu")
    monkeypatch.setattr(F, "linear", lambda *args: calls.append(len(args[0])) or linear(*args))

    def prepare(shape):
        sigma = torch.linspace(0.1, 1, shape[0])
        tokens = compact_mask(torch.linspace(0, 1, shape[1])[None, :, None].repeat(shape[0], 1, 1))
        return prepare_stream(embedders, tokens, sigma=sigma, other_sigma=sigma, **SCALES)

    hint = "$" if samples == 1 else ". Splitting the batch does not change the values$"
    message = f"^at most 16 samples x mask values per call, got {samples} x {values}{hint}"
    _rejects(message, prepare, (samples, values))
    assert not calls
    assert all(len(prepare(shape).block) == 16 for shape in ((1, 16), (16, 1), (4, 4)))
    assert set(calls) == {1}  # one row per call


def test_wrong_masks_embedders_and_scales_are_rejected():
    mask, values, index = _mask(4, (0.0, 1.0)), _sigma(0.0, 1.0), torch.tensor([[0, 1]])
    bad_masks = (None, mask.bfloat16(), mask.double(), mask[..., 0], mask.repeat(1, 1, 2), mask[:0])
    _rejects("denoise_mask must be torch.float32", compact_mask, *bad_masks)
    _rejects(
        r"in \[0, 1\]", compact_mask, mask * float("nan"), mask - 1e-6, mask + 1e-6, mask * 1000
    )
    _rejects("at most 16", compact_mask, torch.linspace(0, 1, 17)[None, :, None])
    MaskTable(values, index * 0)  # a table may hold a value that no token uses
    bad_values = (values.bfloat16(), values[None], values * 1.1, None)
    _rejects("values must be", lambda x: MaskTable(x, index), *bad_values)
    _rejects("must be distinct", lambda x: MaskTable(x, index), values * 0)
    table = partial(MaskTable, values)
    _rejects("index must", table, index[0], index.int(), index[:, :0], None)
    _rejects("index is out of range", table, index + 1, index - 1)
    good, wide = _embedders("audio", "cpu"), (torch.float64, torch.float16)
    _rejects("must be BF16 or FP32", lambda dtype: _embedders("audio", "cpu", dtype), *wide)
    for name in ("block", "prompt"):
        every = vars(getattr(good, name))
        for key, x in every.items():
            # An FP32 bias beside BF16 weights would leave the approved route.
            bad = (x.float(), x.int(), x[:-1], x[None], x.to("meta"), None)
            embedders = [TimestepEmbedder(**{**every, key: wrong}) for wrong in bad]
            _rejects("must be", lambda x: replace(good, **{name: x}), *embedders)
    # A block of six rows has no prompt embedder, and one of four is an audio-video embedder.
    others = {
        "block": (good.av_scale_shift, _embedder(128, 6, 0, "cpu"), None),
        "av_scale_shift": (good.block, None),
        "av_gate": (good.prompt, None),
        "prompt": (good.av_gate, _embedder(256, 2, 0, "cpu")),
    }
    for name, embedders in others.items():
        _rejects("must be", lambda x: replace(good, **{name: x}), *embedders)
    for name in SCALES:

        def prepare(scale):
            _stream("audio", "cpu", (1.0,), scales={**SCALES, name: scale})

        bad = (0, -1, float("nan"), float("inf"), None, True)
        _rejects(f"{name} must be a positive number", prepare, *bad)
    parts = [{key: x.to("meta") for key, x in vars(part).items()} for part in vars(good).values()]
    call = partial(prepare_stream, StreamEmbedders(*(TimestepEmbedder(**part) for part in parts)))
    sigmas = dict.fromkeys(("sigma", "other_sigma"), _sigma(0.7).to("meta"))
    message = "^tokens.values must be .* on meta"
    _rejects(message, lambda tokens: call(tokens, **sigmas, **SCALES), compact_mask(mask))


# --- shift, scale and gate ---------------------------------------------------------------------


@every_dtype
@every_stream
@pytest.mark.parametrize("site", SITES)
def test_values_meet_their_tier(device, stream, site, dtype):
    """Two samples with three mask values. The gradients of the table and the rows are sums."""
    source, field, selected = SITES[site]
    modulation = _stream(stream, device, (0.0, 1.0), (0.3, 1.0), dtype=dtype)
    table, rows = _table(stream, source, device, dtype), getattr(modulation, field)

    def values(table, rows):
        result = _values(site, table, replace(modulation, **{field: rows}))
        # The gate of an audio-video direction is the site ``av_gate``.
        return result if site == "av_gate" else torch.stack(result[: len(selected)], 2)

    def oracle(table, rows):
        return _exact_values(site, table, rows, modulation.index)

    exact, inputs = oracle(table, rows), {"table": table, "rows": rows}
    ratios = _grade(values, oracle, inputs, _normal(exact.shape, 5, device), summed=inputs)
    _check(f"values {device} {stream} {site} {dtype}", ratios)
    wrong = {
        "no table": (table * 0, rows),
        "next table row": (table.roll(1, 0), rows),
        "other timestep": (table, rows.roll(1, 0)),
    }
    wrong = {name: _tier_ratio(values(*x), exact, "elementwise") for name, x in wrong.items()}
    _check_wrong(f"values {device} {stream} {site} {dtype}", wrong)


def test_values_without_prompt_embedder_or_text_modulation():
    static = _stream("video", "cpu", (1.0,), (1.0,), prompt=False)
    table = _table("video", "prompt", "cpu")
    shift, scale, gate = adaln.prompt_values(table, static)
    assert _same_bits(torch.cat([shift, scale], 1), table[None]) and gate is None
    six = _stream("video", "cpu", (1.0,), cross=False)
    _rejects("the text context has no values", lambda x: _values("text_context", x, six), table)
    table = _table("video", "block", "cpu", cross=False)
    _rejects("the text query has no values", lambda x: _values("text_query", x, six), table)


@pytest.mark.parametrize("mean", [0.0, 0.5])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("tokens", [6144, 126])
@pytest.mark.parametrize("site", ["self_attention", "output", "audio_to_video"])
def test_gradient_of_the_token_index(device, site, tokens, count, mean):
    """The sum has the bits of a loop over the tokens, also without the deterministic flag."""
    stream, (source, field, selected) = "video" if tokens == 6144 else "audio", SITES[site]
    modulation, no_table = _stream(stream, device, (1.0,)), _table(stream, source, device) * 0
    width, generator = no_table.shape[1], torch.Generator().manual_seed(1)
    index = torch.randint(count, (1, tokens), generator=generator).to(device)
    order = torch.randperm(tokens, generator=generator).to(device)
    every = _normal((count, getattr(modulation, field).shape[1]), 2, device)
    rows, generator = every.reshape(count, -1, width), torch.Generator(device).manual_seed(3)
    # Not rounded to BF16: such values often have an exact FP32 sum, which hides the order.
    cotangent = torch.randn((1, tokens, width), generator=generator, device=device) + mean

    def gradient(dtype, index=index, cotangent=cotangent):
        """The gradient of the rows that give the shift."""
        leaf = every.to(dtype).requires_grad_()
        fields = {"embedding": modulation.embedding.to(dtype), field: leaf, "index": index}
        shift = _values(site, no_table.to(dtype), replace(modulation, **fields)).shift
        assert torch.equal(shift, rows[:, selected[0]][index].to(dtype))
        whole = torch.autograd.grad(shift, leaf, cotangent.to(dtype))[0]
        return whole.reshape(rows.shape)[:, selected[0]]

    def loop(dtype):
        total = torch.zeros(count, width)
        for i, row in zip(index[0].tolist(), cotangent[0].to(dtype).float().cpu()):
            total[i] += row
        return total.to(dtype).to(device)

    fp32 = gradient(FP32)
    assert _same_bits(fp32, loop(FP32)) and _same_bits(gradient(BF16), loop(BF16))
    for deterministic in (True, False) if device == "cuda" else ():
        torch.use_deterministic_algorithms(deterministic)
        assert all(_same_bits(gradient(FP32), fp32) for _ in range(5))
    permuted = gradient(FP32, index[:, order], cotangent[:, order])
    assert (permuted != fp32).double().mean() > 0.5
    rounded, kind = cotangent.bfloat16().double(), ("reduction", "gradient_accuracy")
    exact = torch.stack([rounded[index == i].sum(0) for i in range(count)])
    label = f"index {device} {site}, {tokens} tokens, {count} rows, mean {mean}"
    _check(label, {"rows": _tier_ratio(gradient(BF16), exact, *kind)})
    if tokens == 6144:  # with 126 tokens the BF16 sum of the plain index is still in the tier
        leaf = rows[:, 0].clone().requires_grad_()
        plain = torch.autograd.grad(leaf[index], leaf, cotangent.bfloat16())[0]
        _check_wrong(label, {"plain index": _tier_ratio(plain, exact, *kind)})


@every_dtype
@every_stream
@pytest.mark.parametrize("samplewise", [False, True])
def test_modulated_tensor_meets_its_tier(device, stream, samplewise, dtype):
    width, tokens = SIZES[device][stream]
    x = state_rms_norm(_normal((1, tokens, width), 1, device), eps=EPS).to(dtype)
    shape = (1, 1 if samplewise else tokens, width)
    shift, scale = (_normal(shape, seed, device, dtype) for seed in (2, 3))
    modulate = partial(apply_shift_scale, samplewise=samplewise)

    def oracle(x, shift, scale):
        return x.double() + x.double() * scale + shift

    # One value of a sample serves every token, so its gradient is a sum.
    summed = ("shift", "scale") if samplewise else ()
    inputs, cotangent = {"x": x, "shift": shift, "scale": scale}, _normal(x.shape, 4, device)
    label = f"modulated {device} {stream} samplewise={samplewise} {dtype}"
    _check(label, _grade(modulate, oracle, inputs, cotangent, summed=summed))
    # The second one gives x * scale instead of x * (1 + scale).
    wrong = {"swapped": modulate(x, scale, shift), "x * scale": modulate(x, shift, scale - 1)}
    exact = oracle(x, shift, scale)
    _check_wrong(label, {name: _tier_ratio(y, exact, "elementwise") for name, y in wrong.items()})


def _walk(right, used, modulate=apply_shift_scale):
    """Modulate one state per site with ``used``, up to the first miss of the tier. The reference
    has the exact shift and scale of ``right``, rounded once.
    """
    ratios = {}
    for i, (name, site) in enumerate(WALK):
        source, field, _ = SITES[site]
        index, sample = right[name].index, site == "text_context"
        table = _table(name, source, index.device.type)
        x = _normal((1, 30 if sample else index.shape[1], table.shape[1]), i, index.device.type)
        x = x if sample else state_rms_norm(x, eps=EPS)
        exact = _exact_values(site, table, getattr(right[name], field), index).bfloat16().double()
        shift, scale, _ = _values(site, table, used[name])
        expected = x * (1 + exact[:, :, 1]) + exact[:, :, 0]
        ratio = _tier_ratio(modulate(x, shift, scale, samplewise=sample), expected, "elementwise")
        ratios[f"{name}.{site}"] = ratio
        if not ratio <= 1:
            break
    return ratios


def test_wrong_modulation_fails_at_the_first_tensor(device):
    """The sensitivity case of the row: samplewise sigma, and swapped shift and scale."""
    right = {name: _stream(name, device, (0.0, 1.0)) for name in STREAMS}
    _check(f"walk {device}", ratios := _walk(right, right))
    assert len(ratios) == 12
    # Every token gets the sigma of its sample, as if its mask were 1.
    samplewise = {name: _stream(name, device, (1.0,)) for name in STREAMS}
    swapped = _walk(right, right, lambda x, a, b, **mode: apply_shift_scale(x, b, a, **mode))
    for wrong in (_walk(right, samplewise), swapped):
        _check_wrong(f"walk {device}", wrong)
        assert list(wrong) == ["video.self_attention"]
    # With one row per sample instead of one per token, the shape shows it.
    with pytest.raises(AdaLNInputError, match="shift must be"):
        _walk(right, right, lambda x, a, b, **m: apply_shift_scale(x, a[:, :1], b[:, :1], **m))


@every_dtype
@every_stream
@pytest.mark.parametrize("scale", [1.0, 2.0**-10], ids=["rms1", "low"])
def test_state_norm_meets_its_tier(device, stream, scale, dtype):
    width, tokens = SIZES[device][stream]
    spread = torch.linspace(0.4, 1.5, width, device=device) * scale
    x = (_normal((1, tokens, width), 1, device) * spread).bfloat16().to(dtype)

    def oracle(x):
        return x / (x.square().sum(-1, keepdim=True) / width + EPS).sqrt()

    norm, label = partial(state_rms_norm, eps=EPS), f"norm {device} {stream} {scale:.2g} {dtype}"
    _check(label, _grade(norm, oracle, {"x": x}, _normal(x.shape, 2, device), "reduction"))
    wrong = {
        "per head": norm(x.reshape(1, -1, width // 32)).reshape(x.shape),
        "layer norm": F.layer_norm(x, (width,), eps=EPS),
        "no norm": x,
    }
    if scale < 1:  # only a state of low energy shows a wrong ``eps``
        wrong |= {"eps 1e-5": norm(x, eps=1e-5), "eps 1e-8": norm(x, eps=1e-8)}
    exact = oracle(x.double())
    _check_wrong(label, {name: _tier_ratio(y, exact, "reduction") for name, y in wrong.items()})


def test_wrong_tables_sites_and_states_are_rejected():
    stream, x = _stream("audio", "cpu", (0.0, 1.0)), _normal((1, 21, 128), 1, "cpu")
    for site in ("text_query", "text_context", "audio_to_video", "output"):
        good, call = _table("audio", SITES[site][0], "cpu"), partial(_values, site, stream=stream)
        assert _same_bits(call(good.float())[0], call(good)[0])
        bad = (good[:-1], good[:, :-1], good[None], good.int(), good.to("meta"), None)
        _rejects("table must be", call, *bad)
    block, av = _table("audio", "block", "cpu"), _table("audio", "av", "cpu")
    _rejects("site must", lambda x: adaln.block_values(block, stream, x), "audio_to_video", None)
    _rejects("direction must", lambda x: adaln.av_values(av, stream, x), "self_attention", None)
    token, _, sample = adaln.av_values(av, stream, "audio_to_video")
    bad_tokens = (token.float(), token[:, :1], token[..., :1], token[:, :-1], token.to("meta"))
    bad_samples = (token, sample.expand(3, -1, -1), sample[0], sample.float(), None)
    for samplewise, good, bad in ((False, token, bad_tokens), (True, sample, bad_samples)):
        apply_shift_scale(x, good, good, samplewise=samplewise)
        _rejects("shift must", lambda y: apply_shift_scale(x, y, good, samplewise=samplewise), *bad)
        _rejects("scale must", lambda y: apply_shift_scale(x, good, y, samplewise=samplewise), *bad)
    bad = (x.int(), x[0], x[:, :0], None)
    _rejects("x must be", lambda x: apply_shift_scale(x, token, token), *bad)
    _rejects("x must be", lambda x: state_rms_norm(x, eps=EPS), *bad)
    norm = partial(state_rms_norm, x)
    _rejects("eps must be", lambda e: norm(eps=e), None, 0.0, -1e-6, 1.0, 1, float("nan"))


# --- the pinned code ---------------------------------------------------------------------------


def _sublayer(log, x, context=None):
    """Record what an attention or feed-forward layer receives, and return a fixed output."""
    log += [x] if context is None else [x, context]
    return _normal(x.shape, len(log), x.device.type)


def _native_block(streams, inputs, cross=True):
    """The modulated tensors in the order of ``WALK``, and the two final states."""
    log, x = [], {name: state for name, (state, _) in inputs.items()}

    def modulate(name, site, state):
        text = site == "text_context"
        state = state if text else state_rms_norm(state, eps=EPS)
        if not cross and site.startswith("text"):
            return state, 1
        table = _table(name, SITES[site][0], state.device.type, cross=cross)
        shift, scale, gate = _values(site, table, streams[name])
        return apply_shift_scale(state, shift, scale, samplewise=text), gate

    def step(name, site, *context):
        query, gate = modulate(name, site, x[name])
        x[name] = x[name] + _sublayer(log, query, *context) * gate

    for name, (_, context) in inputs.items():
        step(name, "self_attention")
        step(name, "text_query", modulate(name, "text_context", context)[0])
    contexts = [modulate(source, direction, x[source])[0] for direction, _, source in DIRECTIONS]
    for (direction, receiver, _), context in zip(DIRECTIONS, contexts):
        step(receiver, direction, context)
    for name in STREAMS:
        step(name, "feed_forward")
    return [*log, *x.values()]


def _pinned_embedder(embedder):
    from ltx_core.model.transformer.adaln import AdaLayerNormSingle

    width = len(embedder.weight_1)
    with torch.device("meta"):
        module = AdaLayerNormSingle(width, len(embedder.weight_3) // width)
    layers = ("emb.timestep_embedder.linear_1", "emb.timestep_embedder.linear_2", "linear")
    keys = [f"{layer}.{kind}" for layer in layers for kind in ("weight", "bias")]
    module.load_state_dict(dict(zip(keys, vars(embedder).values())), assign=True)
    return module


def _pinned_block(monkeypatch, device, samples, frozen=None, scales=SCALES, **flags):
    """Run the pinned ``prepare`` and block with ``_sublayer`` as its layers. Return the states
    and contexts, the results as from ``_native_block``, and what the block got.
    """
    from ltx_core.model.transformer import transformer, transformer_args
    from ltx_core.types import DenoiseMask, LatentState
    from ltx_pipelines.utils.helpers import modality_from_latent_state

    # RoPE is row 09's, and the layers here do not use it.
    simple, cross = transformer_args.TransformerArgsPreprocessor, flags.get("cross", True)
    monkeypatch.setattr(simple, "_prepare_positional_embeddings", lambda *args, **kwargs: None)
    unused = "inner_dim num_attention_heads audio_cross_attention_dim max_pos cross_pe_max_pos "
    unused += "use_middle_indices_grid double_precision_rope positional_embedding_theta rope_type"
    inputs, modalities, prepare, log = {}, {}, {}, []
    for i, name in enumerate(STREAMS):
        embedders, (width, tokens) = _embedders(name, device, **flags), SIZES[device][name]
        shapes = ((len(samples), tokens, width), (len(samples), 30, width))
        inputs[name] = state, context = [_normal(x, 50 + i, device) for x in shapes]
        mask = DenoiseMask(_mask(tokens, *samples) * (name != frozen)).compact(torch.device(device))
        positions = torch.zeros(len(samples), 1, tokens, 2, device=device)
        latent = LatentState(state, mask, positions, state, frozen=name == frozen)
        sigma = _sigma(*(SIGMAS[name] / (i + 1) for i in range(len(samples))), device=device)
        modalities[name] = modality_from_latent_state(latent, context, sigma)
        prepare[name] = transformer_args.MultiModalTransformerArgsPreprocessor(
            patchify_proj=torch.nn.Identity(),
            adaln=_pinned_embedder(embedders.block),
            cross_scale_shift_adaln=_pinned_embedder(embedders.av_scale_shift),
            cross_gate_adaln=_pinned_embedder(embedders.av_gate),
            prompt_adaln=embedders.prompt and _pinned_embedder(embedders.prompt),
            timestep_scale_multiplier=scales["timestep_scale"],
            av_ca_timestep_scale_multiplier=scales["av_gate_scale"],
            **dict.fromkeys(unused.split()),
        ).prepare
    widths = [SIZES[device][name][0] for name in STREAMS]
    config = transformer.TransformerConfig
    configs = [config(width, 32, 8, width, cross_attention_adaln=cross) for width in widths]
    with torch.device("meta"):
        block = transformer.BasicAVTransformerBlock(*configs, norm_eps=EPS)
    for child in dict(block.named_children()):
        delattr(block, child)
        setattr(block, child, lambda x, context=None, **_: _sublayer(log, x, context))
    for name, prefix in zip(STREAMS, ("", "audio_")):
        keys = {"block": f"{prefix}scale_shift_table", "av": f"scale_shift_table_a2v_ca_{name}"}
        keys |= {"prompt": f"{prefix}prompt_scale_shift_table"} if cross else {}
        for source, key in keys.items():
            table = _table(name, source, device, cross=cross)
            setattr(block, key, torch.nn.Parameter(table, requires_grad=False))
    ones = torch.ones(1, 1, 1, device=device, dtype=BF16)
    arguments = {s: prepare[s](modalities[s], modalities[OTHER[s]]) for s in STREAMS}
    results = block(*(replace(x, cross_attn_perturbation_mask=ones) for x in arguments.values()))
    return inputs, [*log, *(x.x for x in results)], arguments


CASES = {
    "plain": ([(1.0,)], {}),
    "partial value": ([(ORDER_MASK,)], {}),
    "frozen audio": ([(1.0,)], {"frozen": "audio", "scales": {**SCALES, "av_gate_scale": 1000}}),
    "no prompt embedder": ([(1.0,)], {"prompt": False}),
    "no cross_attention_adaln": ([(1.0,)], {"cross": False}),
    "two values": ([(0.0, 1.0)], {}),
    "three values": ([(0.0, 0.3, 1.0)], {}),
    "two samples": ([(1.0,), (1.0,)], {}),
}


@pytest.mark.parametrize("case", CASES)
def test_live_reference_matches_bits(ltx_ref, monkeypatch, device, case):  # noqa: F811
    """The real pinned path up to the final states, which show the gates. On CUDA the bits can
    differ if the pinned table has several rows; the card decides. Then both tables are graded.
    """
    samples, options = CASES[case]
    inputs, expected, arguments = _pinned_block(monkeypatch, device, samples, **options)
    frozen, flags = options.get("frozen"), {k: x for k, x in options.items() if k != "frozen"}
    sigmas = {name: SIGMAS[name] * (name != frozen) for name in STREAMS}
    masks = {name: [(0.0,)] if name == frozen else samples for name in STREAMS}
    streams = {s: _stream(s, device, *masks[s], sigmas=sigmas, **flags) for s in STREAMS}
    actual = _native_block(streams, inputs, flags.get("cross", True))
    same = [_same_bits(x, y) for x, y in zip(actual, expected, strict=True)]
    one_row = len(samples) * len(samples[0]) == 1
    print(f"{case}: {same.count(False)} of {len(same)} tensors differ from the pinned ones")
    assert all(same) or (device == "cuda" and not one_row)
    for name, stream in streams.items():
        pinned = arguments[name].timestep_embedding
        if device == "cpu" or one_row:
            assert _same_bits(stream.embedding[stream.index], pinned.per_token_embedding())
            continue
        sigma = _sigma(*(SIGMAS[name] / (i + 1) for i in range(len(samples))), device=device)
        timesteps = _timesteps("block", _sigma(*samples[0], device=device), sigma, None)
        parameters = vars(_embedders(name, device).block).values()
        exact = _exact_embedding(adaln._sinusoid(timesteps, BF16), parameters)[0]
        tables = {"native": stream.block, "pinned": pinned.modulation.flatten(0, 1)}
        ratios = {key: _tier_ratio(x, exact, "reduction") for key, x in tables.items()}
        changed = int((tables["native"] != tables["pinned"]).sum())
        _check(f"{case} {name}: {changed} of {exact.numel()} table values differ", ratios)


@every_stream
@pytest.mark.parametrize("tokens", [1, 48])
def test_live_reference_matches_gradients(ltx_ref, device, stream, tokens):  # noqa: F811
    """With one token every gradient has the pinned values. With more, the index adds in FP32. A
    zero can have the other sign, because the pinned sum starts from zero.
    """
    from ltx_core.model.transformer.transformer import BasicAVTransformerBlock
    from ltx_core.model.transformer.transformer_args import AdaLNTimestepEmbedding

    width, sigma = SIZES[device][stream][0], _sigma(0.725, device=device)
    embedders, mask = _embedders(stream, device), _mask(tokens, (1.0,), device=device)
    module = _pinned_embedder(embedders.block)

    def native(x, block_table, *parameters):
        new = replace(embedders, block=TimestepEmbedder(*parameters))
        rows = prepare_stream(new, compact_mask(mask), sigma=sigma, other_sigma=sigma, **SCALES)
        shift, scale, gate = _values("self_attention", block_table, rows)
        return apply_shift_scale(state_rms_norm(x, eps=EPS), shift, scale) * gate

    def pinned(x, block_table, *parameters):
        state = dict(zip(module.state_dict(), parameters))
        rows = torch.func.functional_call(module, state, (sigma * 1000,), {"hidden_dtype": BF16})
        rows = AdaLNTimestepEmbedding(*(x[None] for x in rows), compact_mask(mask).index.int())
        block = BasicAVTransformerBlock
        shift, scale, gate = block.get_ada_values(None, block_table, 1, rows, slice(0, 3))
        return (F.rms_norm(x, (width,), None, EPS) * (1 + scale) + shift) * gate

    results, inputs = [], (_normal((1, tokens, width), 1, device), _table(stream, "block", device))
    for function in (native, pinned):
        leaves = [x.detach().requires_grad_() for x in (*inputs, *vars(embedders.block).values())]
        value = function(*leaves)
        gradients = torch.autograd.grad(value, leaves, _normal(value.shape, 2, device))
        results.append([value.detach(), *gradients[: None if tokens == 1 else 2]])
    assert all(map(torch.equal, *results))


@pytest.mark.parametrize("av_gate_scale", [1, 1000])
def test_swapped_streams_fail(ltx_ref, monkeypatch, device, av_gate_scale):  # noqa: F811
    """Each wrong wiring of the two sigmas changes the tensors that it should, and only those."""
    names = [*WALK, ("video", "state"), ("audio", "state")]
    scales = {**SCALES, "av_gate_scale": av_gate_scale}
    inputs, expected, _ = _pinned_block(monkeypatch, device, [(1.0,)], scales=scales)

    def prepare(own=lambda s: s, other=OTHER.get, scales=scales):
        """``own`` and ``other`` name the stream whose sigma a stream uses for each purpose."""
        sigmas = {s: {s: SIGMAS[own(s)], OTHER[s]: SIGMAS[other(s)]} for s in STREAMS}
        return {s: _stream(s, device, (1.0,), scales=scales, sigmas=sigmas[s]) for s in STREAMS}

    right, swapped = prepare(), prepare(own=OTHER.get)
    from_other = {s: replace(right[s], av_scale_shift=swapped[s].av_scale_shift) for s in STREAMS}
    wrong = {
        "right": (right, []),
        "both sigmas swapped": (prepare(OTHER.get, lambda s: s), names),
        "gate from its own sigma": (prepare(other=lambda s: s), names[10:]),
        "scale and shift from the other sigma": (from_other, names[6:10]),
    }
    if av_gate_scale == 1:  # at 1,000 the factor is 1, which hides both
        no_factor, inverted = ({**scales, "av_gate_scale": x} for x in (1000, 1000**2))
        wrong["gate without the factor"] = (prepare(scales=no_factor), names[10:])
        wrong["inverted factor"] = (prepare(scales=inverted), names[10:])
    for label, (streams, changed) in wrong.items():
        pairs = zip(names, _native_block(streams, inputs), expected, strict=True)
        misses = {name: (x, y) for name, x, y in pairs if not _same_bits(x, y)}
        assert list(misses) == changed, label
        for x, y in list(misses.values())[:1]:
            ratio = _tier_ratio(x, y.double(), "elementwise")
            _check_wrong(f"{label} {device} {av_gate_scale}", {".".join(changed[0]): ratio})


# --- the approved GPU --------------------------------------------------------------------------


@on_cuda
@every_stream
def test_token_values_do_not_depend_on_the_batch(device, stream):
    """Rule 5 of the RFC: a token has the same bits in training and in rollout."""
    embedders, tokens, differing = _embedders(stream, device), SIZES[device][stream][1], {}
    x = _normal((3, tokens, SIZES[device][stream][0]), 1, device)
    alone = _stream(stream, device, (1.0,))
    batch = _stream(stream, device, (1.0, 0.0, 0.3), (1.0,), (0.3, 1.0))
    for field in ("block", "embedding", "av_scale_shift", "av_gate", "prompt"):
        row = 0 if field in ("av_gate", "prompt") else batch.index[0, 0]
        assert _same_bits(getattr(batch, field)[row], getattr(alone, field)[0]), field
    for site in SITES:
        table = _table(stream, SITES[site][0], device)
        one, many = (_values(site, table, source)[0] for source in (alone, batch))
        assert _same_bits(one[0, 0], many[0, 0]), site
    assert _same_bits(state_rms_norm(x[:1, :1], eps=EPS), state_rms_norm(x, eps=EPS)[:1, :1])

    # The reference embeds all rows in one call: its table of two values, and one row per token.
    # Whether that changes the bits depends on the card, so this is only printed.
    for field in ("block", "av_scale_shift", "av_gate", "prompt"):
        for count in (2, tokens):
            changed = 0
            for sigma in (1.0, 0.9937, 0.909375, 0.725, 0.421875, 0.1):
                timestep, embedder = _sigma(sigma * 1000, device=device), getattr(embedders, field)
                dense, _ = adaln._embed_rows(timestep.expand(count), embedder)
                changed += int((dense[0] != adaln._embed(timestep, embedder)[0][0]).sum())
            differing[f"{field}, {count} rows"] = changed
    print(f"{stream}: values that differ from one-row calls", differing)

    # The gradient of one group of tokens does not depend on the other groups.
    table, sigma, gradients = _table(stream, "block", device), _sigma(0.725, device=device), []
    cotangent = _normal((1, tokens, table.shape[1]), 3, device)
    for values in ((1.0,), (0.0, 0.5, 1.0)):
        leaves = [x.detach().requires_grad_() for x in vars(embedders.block).values()]
        new = replace(embedders, block=TimestepEmbedder(*leaves))
        mask = compact_mask(_mask(len(values) * tokens, values, device=device))
        rows = prepare_stream(new, mask, sigma=sigma, other_sigma=sigma, **SCALES)
        shift = _values("self_attention", table, rows).shift[:, -tokens:]
        gradients.append(torch.autograd.grad(shift, leaves, cotangent))
    assert all(map(torch.equal, *gradients))


@on_cuda
@every_dtype
def test_cuda_run_records_its_kernels_and_repeats(device, dtype):
    """``run_probe`` compares two runs with gradients and one per inference mode."""
    embedders, (width, tokens) = _embedders("video", device, dtype), SIZES[device]["video"]
    mask, sigma = _mask(tokens, (0.0, 1.0), device=device), _sigma(0.725, device=device)

    def call(x, table, *parameters):
        new = replace(embedders, block=TimestepEmbedder(*parameters))
        rows = prepare_stream(new, compact_mask(mask), sigma=sigma, other_sigma=sigma, **SCALES)
        shift, scale, _ = _values("self_attention", table, rows)
        return apply_shift_scale(state_rms_norm(x, eps=EPS), shift, scale)

    x, cotangent = (_normal((1, tokens, width), seed, device, dtype) for seed in (1, 2))
    inputs = (x, _table("video", "block", device, dtype), *vars(embedders.block).values())
    with record_routes() as recorder:
        run_probe("adaln", call, inputs, ("BTD", "SD", *("OI", "O") * 3), cotangent, "BTD")
    runtime = recorder.runtime(**profile.DECLARED)
    print({key: x for key, x in runtime.items() if key.startswith(("route", "dtype"))})
    operators = ("linear_bias", "linear_bias.backward")
    if dtype == BF16:
        check_strict_run(profile.manifest(runtime), operators)
    else:
        profile.rejected(runtime, "dtype.linear_bias", "float32", operators)
