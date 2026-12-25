# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 input projections and velocity heads (RFC #1208 row 43).

An FP64 oracle grades each operation on the tensors that it received, for its value and its
gradients, in the WS1 tier that ``io_projections.py`` names. The random inputs are drawn on the CPU,
so every GPU gets the same ones. Set ``LTX2_REF`` to also compare bits with the pinned code, as for
row 05's tests. The GPU tests need row 07's approved card and run at the shapes of the first
milestone; the CPU tests use smaller ones. ``-s`` shows the ratios.
"""

from __future__ import annotations

import math
from functools import partial

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.ltx import io_projections as projections
from rl_engine.models.ltx.adaln import (
    AdaLNInputError,
    ShiftScaleGate,
    StreamEmbedders,
    StreamModulation,
    TimestepEmbedder,
    compact_mask,
    output_values,
    prepare_stream,
)
from rl_engine.models.ltx.io_projections import (
    first_frame_mask,
    output_layer_norm,
    project_latent,
    project_video,
    velocity_head,
)
from rl_engine.models.ltx.layout import (
    LayoutError,
    audio_positions,
    pack_audio,
    pack_video,
    video_positions,
)
from rl_engine.models.ltx.strict_probe import run_probe
from rl_engine.models.ltx.strict_profile import check_strict_run, record_routes
from tests.models.ltx import test_strict_cuda_profile as profile
from tests.models.ltx import test_timestep_adaln as adaln_tests
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits, _tier_ratio
from tests.models.ltx.test_timestep_adaln import (
    BF16,
    EPS,
    FP32,
    OTHER,
    SIZES,
    STREAMS,
    _check,
    _check_wrong,
    _grade,
    _rejects,
    every_dtype,
    every_stream,
    on_cuda,
)

device, ltx_ref = adaln_tests.device, adaln_tests.ltx_ref  # fixtures

CHANNELS = 128
# Latent frames, rows and columns of a video, by the number of samples.
GRIDS = {"cpu": {1: (3, 4, 4), 2: (3, 4, 4)}, "cuda": {1: (16, 16, 24), 2: (7, 8, 12)}}
every_batch = pytest.mark.parametrize("samples", [1, 2])
EMBEDDING = "keyframes_abs_pos_embedding"
PARAMETERS = "patchify_proj.weight patchify_proj.bias scale_shift_table proj_out.weight".split()
PARAMETERS.append("proj_out.bias")


def _normal(shape, seed, device, dtype=BF16, std=1.0):
    """Normal BF16 values, also for an FP32 run."""
    values = torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * std
    return values.bfloat16().to(device, dtype)


def _tokens(stream, device, samples):
    return math.prod(GRIDS[device][samples]) if stream == "video" else SIZES[device][stream][1]


def _marks(device, samples, dtype=FP32):
    """The first latent frame of the first sample, and the second one of the second sample."""
    frames, rows, columns = GRIDS[device][samples]
    mask = torch.zeros(samples, frames * rows * columns, 1, device=device, dtype=dtype)
    for sample in range(samples):
        mask[sample, sample * rows * columns : (sample + 1) * rows * columns] = 1
    return mask


def _parameters(stream, device, dtype=BF16):
    """Weights that keep the output of each linear near an RMS of 1. The released embedding starts
    from zeros, which would hide that it is left out, so this one is random.
    """
    new, width = partial(_normal, device=device, dtype=dtype), SIZES[device][stream][0]
    return {
        "weight": new((width, CHANNELS), 11, std=CHANNELS**-0.5),
        "bias": new((width,), 12, std=0.1),
        "embedding": new((1, width), 13),
        "table": new((2, width), 14),
        "out_weight": new((CHANNELS, width), 15, std=width**-0.5),
        "out_bias": new((CHANNELS,), 16, std=0.1),
    }


def _modulation(stream, device, samples, dtype=BF16):
    """Two rows per sample, each for one half of its tokens. The head must read nothing else."""
    tokens = _tokens(stream, device, samples)
    embedding = _normal((2 * samples, SIZES[device][stream][0]), 21, device, dtype)
    halves = torch.arange(tokens, device=device) * 2 // tokens
    index = halves + 2 * torch.arange(samples, device=device)[:, None]
    return StreamModulation(None, embedding, None, None, None, index)


def _state(stream, device, samples, dtype=BF16):
    """A state whose tokens have a mean of 0.5. With a mean near 0, RMSNorm acts like LayerNorm."""
    width, tokens = SIZES[device][stream][0], _tokens(stream, device, samples)
    spread = torch.linspace(0.4, 1.5, width, device=device)
    normal = _normal((samples, tokens, width), 22, device, FP32)
    return (normal * spread + 0.5).bfloat16().to(dtype)


def _exact_linear(x, weight, bias):
    return x @ weight.mT + bias


def _exact_norm(x, eps=EPS):
    centered = x - x.sum(-1, keepdim=True) / x.shape[-1]
    return centered / (centered.square().sum(-1, keepdim=True) / x.shape[-1] + eps).sqrt()


def _exact_values(table, embedding, index):
    return table[:, None, None] + embedding[index]


def _exact_modulation(x, shift, scale):
    return x * (1 + scale) + shift


def _exact_head(state, table, embedding, weight, bias, index):
    values = _exact_values(table, embedding, index)
    return _exact_linear(_exact_modulation(_exact_norm(state), *values), weight, bias)


def _check_whole(label, ratios, dtype):
    """Several operations in a row have no tier in BF16, so their ratios are only printed then."""
    if dtype == FP32:
        _check(f"{label}, whole", ratios)
    else:
        print(f"{label}, whole", {name: f"{ratio:.3g}" for name, ratio in ratios.items()})


# --- the first latent frame ---------------------------------------------------------------------


@pytest.mark.parametrize("samples, grid", [(1, (16, 16, 24)), (2, (7, 8, 12)), (1, (1, 3, 5))])
def test_first_frame_mask(device, samples, grid):
    frames, rows, columns = grid
    expected = torch.zeros(samples, math.prod(grid), 1, device=device)
    for sample in range(samples):
        token = 0
        for frame in range(frames):
            for _ in range(rows * columns):
                expected[sample, token], token = float(frame == 0), token + 1
    mask = first_frame_mask((samples, CHANNELS, *grid), device=device)
    assert mask.dtype == FP32 and mask.device.type == device and torch.equal(mask, expected)
    assert torch.equal(first_frame_mask((samples, 1, *grid), device=device), expected)
    exchanged = first_frame_mask((samples, CHANNELS, *grid[::-1]), device=device)
    assert not torch.equal(exchanged, expected)


@pytest.mark.parametrize("default", [BF16, torch.float64])
def test_first_frame_mask_is_fp32_under_another_default_dtype(default):
    before = torch.get_default_dtype()
    torch.set_default_dtype(default)
    try:
        mask = first_frame_mask((1, CHANNELS, 3, 4, 5), device="cpu")
    finally:
        torch.set_default_dtype(before)
    assert mask.dtype == FP32


def test_first_frame_mask_rejects_other_shapes():
    with pytest.raises(LayoutError, match="device must be given"):
        first_frame_mask((1, 128, 3, 4, 4), device=None)
    for shape in ((1, 3, 128, 4, 4), (1, 48, 128), (1, 128, 0, 4, 4), (1, 8, 126, 16)):
        with pytest.raises(LayoutError):
            first_frame_mask(shape, device="cpu")


# --- each operation in its tier -----------------------------------------------------------------


@every_batch
@every_dtype
@every_stream
def test_projections_meet_their_tier(device, stream, dtype, samples):
    width, tokens = SIZES[device][stream][0], _tokens(stream, device, samples)
    given = _parameters(stream, device, dtype)
    latent = _normal((samples, CHANNELS, tokens), 1, device, dtype).transpose(1, 2)
    inputs = {"x": latent, "weight": given["weight"], "bias": given["bias"]}
    cotangent = _normal((samples, tokens, width), 2, device)

    def project(x, weight, bias):
        assert not x.is_contiguous()  # as from ``pack_video``
        return project_latent(x, weight, bias)

    ratios = _grade(project, _exact_linear, inputs, cotangent, "reduction")
    _check(f"projection {device} {stream} {dtype}, {samples}", ratios)


@every_batch
@every_dtype
def test_keyframes_embedding_meets_its_tier(device, monkeypatch, dtype, samples):
    """``project_video`` gets a projection that returns ``state``, which leaves its addition."""
    width, tokens = SIZES[device]["video"][0], _tokens("video", device, samples)
    given, mask = _parameters("video", device, dtype), _marks(device, samples)
    latent = _normal((samples, tokens, CHANNELS), 1, device, dtype)
    inputs = {
        "state": _normal((samples, tokens, width), 3, device, dtype),
        "embedding": given["embedding"],
    }
    cotangent, marked = _normal((samples, tokens, width), 2, device), mask[..., 0] == 1

    def add(state, embedding, mask=mask):
        monkeypatch.setattr(projections, "project_latent", lambda *_: state)
        return project_video(latent, mask, given["weight"], given["bias"], embedding)

    def oracle(state, embedding):
        return torch.where(marked[..., None], state + embedding, state)

    label = f"embedding {device} {dtype}, {samples}"
    _check(label, _grade(add, oracle, inputs, cotangent, summed=("embedding",)))
    exact = oracle(*(x.double() for x in inputs.values()))
    masks = {
        "left out": torch.zeros_like(mask),
        "one token late": mask.roll(1, 1),
        "all tokens": torch.ones_like(mask),
    }
    if samples > 1:
        masks["first sample's mask"] = mask[:1].expand_as(mask)
    wrong = {k: _tier_ratio(add(**inputs, mask=x), exact, "elementwise") for k, x in masks.items()}
    right, every = (cotangent.double()[x].sum(0)[None] for x in (marked, marked | True))
    gradient = _tier_ratio(every.to(dtype), right, "reduction", "gradient_accuracy")
    wrong["gradient of all tokens"] = gradient
    _check_wrong(label, wrong)


def test_which_mask_values_mark_a_token(device):
    """As in the pinned code, every value above 0 marks fully, and NaN does not mark."""
    given, tokens = _parameters("video", device), 8
    state = {k: given[k] for k in ("weight", "bias")}
    latent = _normal((1, tokens, CHANNELS), 1, device)
    values = torch.tensor([1.0, 0.5, 1e-30, 0.0, -0.0, -1.0, math.nan, 2.0], device=device)
    projected = project_latent(latent, **state)
    for mask in (values, values.bfloat16()):
        actual = project_video(latent, mask[None, :, None], *state.values(), given["embedding"])
        marked = torch.tensor([1, 1, 1, 0, 0, 0, 0, 1], device=device, dtype=torch.bool)
        assert torch.equal(actual[:, marked], projected[:, marked] + given["embedding"])
        assert torch.equal(actual[:, ~marked], projected[:, ~marked])
        assert not (actual[:, marked] == projected[:, marked]).all(-1).any()


@every_dtype
@every_stream
@pytest.mark.parametrize("scale", [1.0, 2.0**-10], ids=["rms1", "low"])
def test_output_norm_meets_its_tier(device, stream, scale, dtype):
    x, width = _state(stream, device, 1, dtype) * scale, SIZES[device][stream][0]
    cotangent, label = _normal(x.shape, 2, device), f"norm {device} {stream} {scale:.2g} {dtype}"
    norm = partial(output_layer_norm, eps=EPS)
    _check(label, _grade(norm, _exact_norm, {"x": x}, cotangent, "reduction"))
    variants = {
        "rms norm": lambda x: F.rms_norm(x, (width,), None, EPS),
        "per head": lambda x: norm(x.reshape(1, -1, width // 32)).reshape(x.shape),
        "only centered": lambda x: x - x.mean(-1, keepdim=True),
    }
    if scale < 1:  # only a state of low energy shows a wrong ``eps``
        variants |= {f"eps {eps}": partial(output_layer_norm, eps=eps) for eps in (1e-5, 1e-8)}
    if dtype == FP32 and width <= 2048:  # else the factor is too close to 1 for the tier
        variants["unbiased variance"] = lambda x: norm(x) * ((width - 1) / width) ** 0.5
    exact = _exact_norm(x.double())
    if scale == 1:
        variants.pop("only centered")  # its RMS is already near 1
        leaf, wide = (y.detach().requires_grad_() for y in (x, x.double()))
        gradients = [
            torch.autograd.grad(y, z, cotangent.to(y.dtype))[0]
            for y, z in ((variants["rms norm"](leaf), leaf), (_exact_norm(wide), wide))
        ]
        ratio = _tier_ratio(*gradients, "reduction", "gradient_accuracy")
        _check_wrong(label, {"rms norm, gradient": ratio})
    wrong = {name: _tier_ratio(call(x), exact, "reduction") for name, call in variants.items()}
    _check_wrong(label, wrong)


# --- the velocity head --------------------------------------------------------------------------


# What each step of the head receives: the output ``i`` of a step, or input ``i`` of the head.
WIRES = {
    "output_values": [("inputs", 1), ("inputs", 2)],
    "output_layer_norm": [("inputs", 0)],
    "apply_shift_scale": [("output_layer_norm", 0), ("output_values", 0), ("output_values", 1)],
    "linear": [("apply_shift_scale", 0), ("inputs", 3), ("inputs", 4)],
}


def _steps(monkeypatch, function, inputs, cotangent):
    """Run the head. Return what each of its steps received and returned, with the gradients, and
    check that nothing else happens before, between or after them.
    """
    leaves = {name: x.detach().requires_grad_() for name, x in inputs.items()}
    steps = {"inputs": ([], list(leaves.values()))}

    def spy(patch, holder, name):
        call = getattr(holder, name)

        def run(*args, **kwargs):
            result = call(*args, **kwargs)
            assert name not in steps
            received = [x.embedding if isinstance(x, StreamModulation) else x for x in args]
            steps[name] = received, [*result[:2]] if isinstance(result, tuple) else [result]
            return result

        patch.setattr(holder, name, run)

    with monkeypatch.context() as patch:
        for name in WIRES:
            spy(patch, F if name == "linear" else projections, name)
        value = function(**leaves)
    for name, (x, y) in steps.items():
        gradients = torch.autograd.grad(value, [*x, *y], cotangent, retain_graph=True)
        steps[name] = x, y, gradients[: len(x)], gradients[len(x) :]
    assert _same_bits(value, steps["linear"][1][0])
    for name, sources in WIRES.items():
        received, _, gradients, _ = steps[name]
        for x, gradient, (source, i) in zip(received, gradients, sources, strict=True):
            _, returned, _, cotangents = steps[source]
            assert _same_bits(x, returned[i]) and _same_bits(gradient, cotangents[i]), (name, i)
    return steps


@every_batch
@every_dtype
@every_stream
def test_velocity_head_meets_its_tier(device, monkeypatch, stream, dtype, samples):
    """Each step is graded on what it received, and in FP32 also the whole head. The wrong heads
    must fail in both dtypes.
    """
    given = _parameters(stream, device, dtype)
    modulation = _modulation(stream, device, samples, dtype)
    state, index = _state(stream, device, samples, dtype), modulation.index
    cotangent = _normal((*state.shape[:2], CHANNELS), 23, device, dtype)
    inputs = {"state": state, "table": given["table"], "embedding": modulation.embedding}
    inputs |= {"weight": given["out_weight"], "bias": given["out_bias"]}

    def head(state, table, embedding, weight, bias, index=index):
        rows = StreamModulation(None, embedding, None, None, None, index)
        return velocity_head(state, table, rows, weight, bias, eps=EPS)

    label = f"head {device} {stream} {dtype}, {samples}"
    values, element, total = partial(_exact_values, index=index), "elementwise", "reduction"
    oracles = {
        "output_values": (values, "shift scale table embedding", element, total),
        "output_layer_norm": (_exact_norm, "value x", total, total),
        "apply_shift_scale": (_exact_modulation, "value x shift scale", element, element),
        "linear": (_exact_linear, "value x weight bias", total, total),
    }
    steps = _steps(monkeypatch, head, inputs, cotangent)
    for name, (oracle, names, value_kind, gradient_kind) in oracles.items():
        received, returned, gradients, cotangents = steps[name]
        wide = [x.detach().double().requires_grad_() for x in received]
        exact = oracle(*wide)
        exact = [*exact] if name == "output_values" else [exact]
        exact_gradients = torch.autograd.grad(exact, wide, [x.double() for x in cotangents])
        kinds = [(value_kind, "forward_accuracy")] * len(returned)
        kinds += [(gradient_kind, "gradient_accuracy")] * len(received)
        actual = [x.detach() for x in (*returned, *gradients)]
        references, ratios = [x.detach() for x in (*exact, *exact_gradients)], {}
        for part, x, y, kind in zip(names.split(), actual, references, kinds, strict=True):
            assert x.dtype == dtype
            ratios[part] = _tier_ratio(x, y, *kind)
            for factor in (0, 0.5, 1.1):
                assert _tier_ratio((y * factor).to(dtype), y, *kind) > 1, (name, part, factor)
        _check(f"{label}: {name}", ratios)
    del steps

    oracle = partial(_exact_head, index=index)
    _check_whole(label, _grade(head, oracle, inputs, cotangent, "reduction"), dtype)
    exact = oracle(*(x.double() for x in inputs.values()))

    def swapped(*args):
        shift, scale, _ = output_values(*args)
        return ShiftScaleGate(scale, shift)

    width = SIZES[device][stream][0]
    variants = {
        "rms norm": ("output_layer_norm", lambda x, *, eps: F.rms_norm(x, (width,), None, eps)),
        "no norm": ("output_layer_norm", lambda x, *, eps: x),
        "shift and scale swapped": ("output_values", swapped),
        "x * scale": ("apply_shift_scale", lambda x, shift, scale: x * scale + shift),
    }
    wrong = {}
    for name, (attribute, call) in variants.items():
        with monkeypatch.context() as patch:
            patch.setattr(projections, attribute, call)
            wrong[name] = _tier_ratio(head(**inputs), exact, "reduction")
    if samples > 1:
        first = head(**inputs, index=index[:1].expand_as(index))
        wrong["first sample's modulation"] = _tier_ratio(first, exact, "reduction")
    _check_wrong(label, wrong)


@every_batch
@every_dtype
def test_left_out_embedding_fails_at_the_velocity(device, dtype, samples):
    """From the latent to the velocity, without blocks."""
    modulation, mask = _modulation("video", device, samples, dtype), _marks(device, samples)
    tokens, given = _tokens("video", device, samples), _parameters("video", device, dtype)
    latent = _normal((samples, CHANNELS, tokens), 1, device, dtype).transpose(1, 2)
    inputs = {"latent": latent, **given}

    def path(latent, weight, bias, embedding, table, out_weight, out_bias, mask=mask):
        state = project_video(latent, mask, weight, bias, embedding)
        return velocity_head(state, table, modulation, out_weight, out_bias, eps=EPS)

    def oracle(latent, weight, bias, embedding, table, out_weight, out_bias):
        state = _exact_linear(latent, weight, bias)
        state = torch.where(mask == 1, state + embedding, state)
        rows = modulation.embedding.double()
        return _exact_head(state, table, rows, out_weight, out_bias, modulation.index)

    cotangent = _normal((samples, tokens, CHANNELS), 2, device)
    label = f"path {device} {dtype}, {samples}"
    _check_whole(label, _grade(path, oracle, inputs, cotangent, "reduction"), dtype)
    exact = oracle(**{name: x.double() for name, x in inputs.items()})
    masks = {"left out": torch.zeros_like(mask), "denoise mask": torch.ones_like(mask)}
    if samples > 1:
        masks["first sample's mask"] = mask[:1].expand_as(mask)
    wrong = {k: _tier_ratio(path(**inputs, mask=x), exact, "reduction") for k, x in masks.items()}
    _check_wrong(label, wrong)


# --- memory layout ------------------------------------------------------------------------------


def _backward(function, inputs, cotangent):
    leaves = [x.detach().requires_grad_() for x in inputs]
    value = function(*leaves)
    return [value.detach(), *torch.autograd.grad(value, leaves, cotangent)]


@every_stream
def test_a_transposed_input_has_the_same_bits(device, stream):
    """``pack_video`` returns a transposed view. How many values the pinned call would change on it,
    or a call with fewer tokens, depends on the machine, so those counts are only printed.
    """
    given, modulation = _parameters(stream, device), _modulation(stream, device, 1)
    width, tokens = SIZES[device][stream]
    latent = _normal((1, CHANNELS, tokens), 1, device).transpose(1, 2)
    turned = _state(stream, device, 1).mT.contiguous().mT
    assert not latent.is_contiguous() and not turned.is_contiguous()
    projection, output = [given["weight"], given["bias"]], [given["out_weight"], given["out_bias"]]

    def head(state, table, weight, bias):
        return velocity_head(state, table, modulation, weight, bias, eps=EPS)

    calls = {
        "projection": (project_latent, latent, projection, width),
        "head": (head, turned, [given["table"], *output], CHANNELS),
    }
    results = {}
    for name, (function, x, parameters, columns) in calls.items():
        cotangent = _normal((1, tokens, columns), 2, device)
        results[name], dense = (
            _backward(function, [y, *parameters], cotangent) for y in (x, x.contiguous())
        )
        assert all(map(_same_bits, results[name], dense)), name

    def changed(actual, expected):
        return f"{int((actual != expected).sum())} of {expected.numel()}"

    few, state = SIZES[device]["audio"][1] // (1 if stream == "video" else 2), turned.contiguous()
    normed, projected = output_layer_norm(state, eps=EPS), results["projection"][0]
    print(f"{device} {stream}, values that differ:")
    pinned = changed(F.linear(latent, *projection), projected)
    print("  pinned projection, transposed latent:", pinned)
    for count in (1, few):
        alone = project_latent(latent[:, :count], *projection)
        print(f"  projection of {count} tokens:", changed(alone, projected[:, :count]))
        alone = output_layer_norm(state[:, :count], eps=EPS)
        print(f"  norm of {count} tokens:", changed(alone, normed[:, :count]))
        alone = F.linear(normed[:, :count], *output)
        full = F.linear(normed, *output)[:, :count]
        print(f"  output projection of {count} tokens:", changed(alone, full))


# --- input checks -------------------------------------------------------------------------------


def test_wrong_projection_inputs_are_rejected():
    given = {**_parameters("video", "cpu"), "mask": _marks("cpu", 2)}
    given["latent"] = _normal((2, 48, CHANNELS), 1, "cpu")

    def call(name, function=project_video):
        names = ("latent", "mask", "weight", "bias", "embedding")
        names = names if function is project_video else ("latent", "weight", "bias")
        return lambda x: function(*({**given, name: x}[key] for key in names))

    x, mask = given["latent"], given["mask"]
    bad = (x.float(), x.mT, x[0], x[..., :-1], x[:, :0], x.int(), x.to("meta"), None)
    for function in (project_latent, project_video):
        _rejects("latent must be", call("latent", function), *bad)
        weight, bias = given["weight"], given["bias"]
        swapped = call("weight", function)
        _rejects("must be", swapped, weight.T, weight[None], weight.int(), weight.double(), None)
        _rejects("bias must be", call("bias", function), bias[:-1], bias[None], bias.float(), None)
        _rejects("latent must be", swapped, given["out_weight"])  # ``proj_out.weight``
    for dtype in (torch.float16, torch.float64):  # all three alike
        with pytest.raises(AdaLNInputError, match="weight must be BF16 or FP32"):
            project_latent(x.to(dtype), given["weight"].to(dtype), given["bias"].to(dtype))
    bad = (None, mask[..., 0], mask[:1], mask[:, :-1], mask.int(), mask.bool(), mask.to("meta"))
    _rejects("keyframes_mask must be", call("mask"), *bad, mask.expand(-1, -1, 128))
    marker = given["embedding"]
    bad = (None, marker[0], marker.float(), marker[:, :-1], marker.expand(2, -1), marker.to("meta"))
    _rejects("embedding must be", call("embedding"), *bad)


def test_wrong_head_inputs_are_rejected():
    stream, given = _modulation("video", "cpu", 2), _parameters("video", "cpu")
    good = [_state("video", "cpu", 2), given["table"], stream, given["out_weight"]]
    good.append(given["out_bias"])

    def call(position):
        return lambda x: velocity_head(*good[:position], x, *good[position + 1 :], eps=EPS)

    # The pipeline loads this table in BF16, but the checkpoint stores it in FP32.
    assert _same_bits(call(1)(given["table"].float()), velocity_head(*good, eps=EPS))
    x, table, _, weight, bias = good
    audio = _parameters("audio", "cpu")
    bad = (x.float(), x[:1], x[:, :-1], x[0], x[..., :128], x.int(), x.to("meta"), None)
    _rejects("state must be", call(0), *bad)
    _rejects("table must be", call(1), audio["table"], table[:1], table[None], table.int(), None)
    _rejects("stream must be a StreamModulation", call(2), output_values(table, stream), None)
    other = (_modulation(*x) for x in (("audio", "cpu", 2), ("video", "cpu", 1)))
    _rejects("state must be", call(2), *other)
    bad = (weight.T, audio["out_weight"], weight.float(), weight[None], weight.to("meta"), None)
    _rejects("weight must be", call(3), *bad)
    _rejects("bias must be", call(4), bias[:-1], bias[None], bias.float(), audio["bias"][:1], None)
    bad = (None, 0.0, -1e-6, 1.0, 1, math.nan)
    _rejects("eps must be", lambda eps: velocity_head(*good, eps=eps), *bad)
    _rejects("eps must be", lambda eps: output_layer_norm(x, eps=eps), *bad)
    _rejects("x must be", lambda x: output_layer_norm(x, eps=EPS), x[0], x.int(), x[:, :0], None)
    for incomplete in (lambda: velocity_head(*good), lambda: output_layer_norm(x)):
        with pytest.raises(TypeError, match="eps"):
            incomplete()


# --- the pinned code ----------------------------------------------------------------------------


def _pinned_model(device, dtype, table_dtype):
    """The pinned model without blocks. Only the layers that reach the velocities get values."""
    from ltx_core.model.transformer.model import LTXModel

    (video, _), (audio, _) = (SIZES[device][stream] for stream in STREAMS)
    with torch.device("meta"):
        model = LTXModel(
            num_layers=0,
            attention_head_dim=video // 32,
            cross_attention_dim=video,
            audio_attention_head_dim=audio // 32,
            audio_cross_attention_dim=audio,
            norm_eps=EPS,
            av_ca_timestep_scale_multiplier=1000,
            double_precision_rope=True,
            cross_attention_adaln=True,
            use_keyframes_abs_pos_embedding=True,
        )
    state = {}
    for i, (name, parameter) in enumerate(model.state_dict().items()):
        unused = "av_ca" in name or "prompt" in name or ".linear." in name
        std = {"weight": parameter.shape[-1] ** -0.5, "bias": 0.1}.get(name.split(".")[-1], 1.0)
        kind = table_dtype if name.endswith("scale_shift_table") else dtype
        zeros = partial(torch.zeros, parameter.shape, device=device, dtype=kind)
        state[name] = zeros() if unused else _normal(parameter.shape, 100 + i, device, kind, std)
    model.load_state_dict(state, assign=True)
    return model.requires_grad_(False), state


def _native_modulation(state, stream, mask, sigma, other_sigma):
    prefix = "" if stream == "video" else "audio_"
    direction = {"video": "a2v", "audio": "v2a"}[stream]

    def embedder(name):
        layers = ("emb.timestep_embedder.linear_1", "emb.timestep_embedder.linear_2", "linear")
        keys = (f"{name}.{layer}.{kind}" for layer in layers for kind in ("weight", "bias"))
        return TimestepEmbedder(*(state[key] for key in keys))

    names = [f"{prefix}adaln_single", f"av_ca_{stream}_scale_shift_adaln_single"]
    names += [f"av_ca_{direction}_gate_adaln_single", f"{prefix}prompt_adaln_single"]
    embedders, scales = StreamEmbedders(*map(embedder, names)), adaln_tests.SCALES
    sigmas = {"sigma": sigma, "other_sigma": other_sigma}
    return prepare_stream(embedders, compact_mask(mask), **sigmas, **scales)


CASES = {
    "bf16": {},
    "fp32": {"dtype": FP32},
    "tables in fp32": {"table_dtype": FP32},
    "two samples": {"samples": 2},
    "other mask values": {"marks": (0.5, -1.0, math.nan, 1e-30)},
}


@pytest.mark.parametrize("case", CASES)
def test_live_reference_matches_bits(ltx_ref, device, case):
    """Both velocities and all 11 gradients of the pinned model without blocks. It gets the
    contiguous latent of the pinned pipeline, and this module the transposed view of ``pack_video``.

    With two samples the native timestep rows can have other bits than the pinned ones, on some
    GPUs. That is row 10's subject, so the head gets the pinned rows then.
    """
    from ltx_core.model.transformer.modality import Modality, TokenTimesteps

    options = {"dtype": BF16, "table_dtype": BF16, "samples": 1, "marks": None, **CASES[case]}
    dtype, samples = options["dtype"], options["samples"]
    table_dtype = dtype if dtype == FP32 else options["table_dtype"]
    model, state = _pinned_model(device, dtype, table_dtype)
    video = (samples, CHANNELS, *GRIDS[device][samples])
    audio = (samples, 8, _tokens("audio", device, samples), 16)
    packed = pack_audio(_normal(audio, 2, device, dtype)).mT.contiguous().mT
    latents = {"video": pack_video(_normal(video, 1, device, dtype)), "audio": packed}
    positions = video_positions(video, 24.0, device=device), audio_positions(audio, device=device)
    positions, marks = dict(zip(STREAMS, positions)), _marks(device, samples)
    if options["marks"]:
        marks[0, 3:7, 0] = torch.tensor(options["marks"], device=device)
    sigmas = {"video": [0.725, 0.3][:samples], "audio": [0.421875, 0.9][:samples]}
    sigmas = {stream: torch.tensor(sigma, device=device) for stream, sigma in sigmas.items()}
    modalities, denoise = {}, {}
    for stream, latent in latents.items():
        mask = torch.ones(*latent.shape[:2], 1, device=device)
        if samples > 1:
            mask[0, ::2], mask[1, ::3] = 0.25, 0.25
        denoise[stream], table = mask, compact_mask(mask)
        values = table.values * sigmas[stream][:, None]
        context = torch.zeros(samples, 1, SIZES[device][stream][0], device=device, dtype=dtype)
        modalities[stream] = Modality(
            latent=latent.contiguous(),
            sigma=sigmas[stream],
            timesteps=TokenTimesteps(values, table.index.int()),
            positions=positions[stream],
            context=context,
            keyframes_mask=marks if stream == "video" else None,
        )
        assert not latent.is_contiguous()
    names = {s: [("audio_" if s == "audio" else "") + name for name in PARAMETERS] for s in STREAMS}
    names["video"].append(EMBEDDING)
    pinned = dict(model.named_parameters())
    for name in names["video"] + names["audio"]:
        pinned[name].requires_grad_(True)
    rows, hooks = {}, {"video": model.adaln_single, "audio": model.audio_adaln_single}
    for stream, module in hooks.items():
        keep = partial(lambda stream, *args: rows.update({stream: args[2][1].detach()}), stream)
        module.register_forward_hook(keep)
    expected = dict(zip(STREAMS, model(modalities["video"], modalities["audio"], None)))

    for stream, latent in latents.items():
        sigma, other = sigmas[stream], sigmas[OTHER[stream]]
        modulation = _native_modulation(state, stream, denoise[stream], sigma, other)
        if samples > 1:
            index = modulation.index
            modulation = StreamModulation(None, rows[stream], None, None, None, index)
        else:
            assert _same_bits(modulation.embedding, rows[stream])
        leaves = [state[name].detach().requires_grad_() for name in names[stream]]
        weight, bias, table, out_weight, out_bias, *embedding = leaves
        if stream == "video":
            x = project_video(latent, marks, weight, bias, *embedding)
        else:
            x = project_latent(latent, weight, bias)
        actual = velocity_head(x, table, modulation, out_weight, out_bias, eps=EPS)
        assert _same_bits(actual, expected[stream]), stream
        cotangent = _normal(actual.shape, 3, device, dtype)
        theirs = [pinned[name] for name in names[stream]]
        ours = torch.autograd.grad(actual, leaves, cotangent)
        theirs = torch.autograd.grad(expected[stream], theirs, cotangent, retain_graph=True)
        for name, x, y in zip(names[stream], ours, theirs, strict=True):
            assert _same_bits(x, y) and bool(x.any()), name


@pytest.mark.parametrize("samples, grid", [(1, (16, 16, 24)), (2, (7, 8, 12))])
def test_live_reference_marks_the_same_tokens(ltx_ref, device, samples, grid):
    from ltx_core.components.patchifiers import VideoLatentPatchifier
    from ltx_core.tools import VideoLatentTools
    from ltx_core.types import VideoLatentShape

    shape = (samples, CHANNELS, *grid)
    tools = VideoLatentTools(VideoLatentPatchifier(patch_size=1), VideoLatentShape(*shape), 24.0)
    pinned = tools.create_initial_state(torch.device(device), BF16).keyframes_mask
    mask = first_frame_mask(shape, device=device)
    assert mask.dtype == pinned.dtype and mask.device == pinned.device
    assert torch.equal(mask, pinned)


# --- the approved GPU ---------------------------------------------------------------------------


@on_cuda
@every_stream
def test_cuda_run_records_its_kernels_and_repeats(device, monkeypatch, stream):
    """``run_probe`` compares two runs with gradients and one per inference mode."""
    given, modulation = _parameters(stream, device), _modulation(stream, device, 1)
    mask, tokens = _marks(device, 1), SIZES[device][stream][1]
    latent = _normal((1, CHANNELS, tokens), 1, device).transpose(1, 2)
    cotangent = _normal((1, tokens, CHANNELS), 2, device)
    operators = ("linear_bias", "linear_bias.backward", "layer_norm", "layer_norm.backward")
    if stream == "audio":
        del given["embedding"]

    def call(latent, weight, bias, *rest):
        if stream == "video":
            x, rest = project_video(latent, mask, weight, bias, rest[0]), rest[1:]
        else:
            x = projections.project_latent(latent, weight, bias)
        table, out_weight, out_bias = rest
        return velocity_head(x, table, modulation, out_weight, out_bias, eps=EPS)

    def runtime():
        layouts = ["BTC", *("O" if x.ndim == 1 else "OI" for x in given.values())]
        with record_routes() as recorder:
            run_probe("io", call, (latent, *given.values()), layouts, cotangent, "BTC")
        return recorder.runtime(**profile.DECLARED)

    observed = runtime()
    routes = {key.partition(".")[2] for key in observed if key.startswith("route.")}
    print({key: x for key, x in observed.items() if key.startswith(("route", "dtype"))})
    assert routes == set(operators)
    check_strict_run(profile.manifest(observed), operators)

    with monkeypatch.context() as patch:  # without the contiguous copy
        patch.setattr(projections, "project_latent", F.linear)
        assert "route.linear" in runtime()
    with monkeypatch.context() as patch:
        rms_norm = partial(F.rms_norm, normalized_shape=(SIZES[device][stream][0],))
        patch.setattr(projections, "output_layer_norm", rms_norm)
        profile.rejected(runtime(), "route.layer_norm", "is missing", operators)
