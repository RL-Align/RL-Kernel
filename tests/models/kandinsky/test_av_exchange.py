# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Kandinsky 6.0 Lite audio-video exchange (RFC #1209 row 17).

The references, calls and grading of the attention are those of rows 14 and 18; this file adds the
exchange around them. In BF16 the roundings of a whole direction add up, so its ratios are printed
and its bits compared with the pinned operators. One test needs Diffusers at the pinned commit.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.kandinsky import av_exchange
from rl_engine.models.kandinsky.attention import (
    AttentionInputError,
    KandinskyAttention,
    record_attention_kernels,
)
from rl_engine.models.kandinsky.av_exchange import AVStream, exchange_audio_video
from rl_engine.models.kandinsky.av_rope import KandinskyAVRoPE
from rl_engine.models.kandinsky.strict_cuda_profile import (
    QUALIFIED_CUDA_PROFILES,
    collect_cuda_runtime,
    validate_strict_cuda_runtime,
)
from rl_engine.models.kandinsky.time_modulation import (
    CrossModulationParams,
    KandinskyFusedBlockModulation,
    ModulationParams,
    TimeModulationError,
    apply_gate_sum,
    modulated_norm,
)
from tests.models.kandinsky.test_stream_mlp import (
    BF16,
    FP32,
    _judge,
    _judge_wrong,
    _NoAttention,
    _normal,
    _oracle_norm,
    _oracle_residual,
    _ratio,
    _run,
    _same_bits,
    every_device,
    every_dtype,
    needs_cuda,
)
from tests.models.kandinsky.test_video_self_attention import (
    HEAD,
    NORMS,
    REDUCED,
    RELEASED,
    SAMPLES,
    SMALL,
    Call,
    _attention,
    _axis_angles,
    _judge_operations,
    _pinned_module,
    _positions,
    _reference,
    _repeated,
    _video_angles,
    _video_table,
)

pytestmark = pytest.mark.usefixtures("strict_when_cuda")

# Widths of video and audio, video grid without the image tail, and audio tokens.
SIZES = {"cpu": ((256, 128), SMALL, 21), "cuda": ((1792, 896), REDUCED, 51)}
LONG = (19, 30, 54)  # 32,400 tokens with the tail
DIRECTIONS = ("video from audio", "audio from video")
GPU_CASES = ("independent", "unit-norms", "shift", "one-vector", "long")
TIME = 32


def _pinned_norm(x, shift, scale, norm_dtype=FP32, dtype=FP32):
    """The operators of the pinned block at ef7ba9b2. Other dtypes give wrong variants."""
    normed = F.layer_norm(x.to(norm_dtype), (x.shape[-1],), eps=1e-5).to(dtype)
    return (normed * (scale[:, None].to(dtype) + 1.0) + shift[:, None].to(dtype)).to(x.dtype)


def _pinned_residual(x, out, gate, dtype=FP32):
    return (x.to(dtype) + gate[:, None].to(dtype) * out.to(dtype)).to(x.dtype)


@dataclass(frozen=True)
class Exchange:
    """One exchange. Video comes first in each pair, so module 0 updates the video."""

    modules: tuple[KandinskyAttention, KandinskyAttention]
    states: tuple[Tensor, Tensor]
    contexts: tuple[Tensor, Tensor]
    ropes: tuple[Tensor, Tensor]
    modulation: CrossModulationParams
    angles: tuple[Tensor, Tensor]
    cotangents: tuple[Tensor, Tensor]
    # The states before the text attention, and its values: the sources of the contexts.
    before: tuple[Tensor, Tensor]
    text: tuple[ModulationParams, ModulationParams]

    def run(self):
        tensors = zip(self.states, self.contexts, self.ropes, strict=True)
        video, audio = (AVStream(state=x, context=y, rope=z) for x, y, z in tensors)
        return exchange_audio_video(
            *self.modules, video=video, audio=audio, modulation=self.modulation
        )

    def outputs(self, **changes):
        with torch.no_grad():
            return replace(self, **changes).run()

    def leaves(self, i):
        """What direction ``i`` reads. Its gate comes from the other modulation."""
        own, other = self.modulation[i], self.modulation[1 - i]
        tensors = [self.states[i], self.contexts[1 - i], own.shift, own.scale, other.gate]
        return [*tensors, *self.modules[i].parameters()]

    def differentiable(self):
        def copies(values):
            return tuple(x.detach().requires_grad_() for x in values)

        values = CrossModulationParams(*(ModulationParams(*copies(x)) for x in self.modulation))
        states, contexts = copies(self.states), copies(self.contexts)
        return replace(self, states=states, contexts=contexts, modulation=values)

    def results(self):
        """For each direction the output and the gradients of its leaves, from one run."""
        one = self.differentiable()
        outputs, leaves = one.run(), [one.leaves(0), one.leaves(1)]
        grads = iter(torch.autograd.grad(outputs, [*leaves[0], *leaves[1]], self.cotangents))
        return [[y.detach(), *(next(grads) for _ in x)] for y, x in zip(outputs, leaves)]

    def call(self, i, hidden, cotangent):
        """The call of attention ``i``, with the table of the own stream for Q."""
        order = slice(None, None, -1 if i else 1)
        inputs = hidden, self.contexts[1 - i]
        return Call(self.modules[i], inputs, self.ropes[order], self.angles[order], cotangent)

    def expected(self, run, norm, attention, residual):
        """The results of each direction from other functions, each run with ``run``."""
        results = []
        for i in (0, 1):
            attend = getattr(self.call(i, self.states[i], self.cotangents[i]), attention)

            def direction(state, context, shift, scale, gate, *weights, attend=attend):
                hidden = norm(state, shift, scale)
                return residual(state, attend(hidden, context, *weights), gate)

            results.append(run(direction, self.leaves(i), self.cotangents[i]))
        return results

    def reference(self):
        return self.expected(_reference, _oracle_norm, "oracle", _oracle_residual)

    def pinned_results(self):
        return self.expected(_run, _pinned_norm, "pinned", _pinned_residual)


def _exchange(device, dtype, shift=0.3, samples=SAMPLES, **sizes):
    """States of RMS 2, because the norm hardly changes one of 1. ``shift`` is the RMS of each."""
    widths, grid, length = (sizes.get(*x) for x in zip(("widths", "grid", "length"), SIZES[device]))
    positions, times = _positions(grid, device), torch.arange(length, device=device)
    ropes = _video_table(positions), KandinskyAVRoPE().audio_table(times)

    def tokens(seed, rms=1.0):
        shapes = [(samples, len(rope), width) for rope, width in zip(ropes, widths)]
        return tuple(_normal(x, seed + i, device, dtype, rms) for i, x in enumerate(shapes))

    def values(seed, width, gate_width):
        sizes = (width, shift), (width, 0.3), (gate_width, 1.0)
        return ModulationParams(
            *(_normal((samples, n), seed + i, device, dtype, x) for i, (n, x) in enumerate(sizes))
        )

    modules = tuple(_attention(x, device, dtype, y) for x, y in (widths, widths[::-1]))
    for weight in modules[1].parameters():  # else both modules have the same norm weights
        weight.data = weight.data.flip(0)
    before, updates = tokens(1, 2.0), tokens(3)
    text = tuple(values(seed, width, width) for seed, width in zip((10, 13), widths))
    return Exchange(
        modules=modules,
        states=tuple(map(apply_gate_sum, before, updates, (x.gate for x in text))),
        contexts=tuple(map(modulated_norm, before, text)),
        ropes=ropes,
        modulation=CrossModulationParams(values(16, *widths), values(19, *widths[::-1])),
        angles=(_video_angles(positions), _axis_angles(times, HEAD, 0.144)),
        cotangents=tokens(5),
        before=before,
        text=text,
    )


def _modulation(video, audio, device, dtype):
    """Row 12's values of a block, with random weights and the settings of the Lite config."""
    sizes = video, TIME, audio, TIME
    with torch.device("meta"):
        module = KandinskyFusedBlockModulation(*sizes, cross_gates=True, fix_modulation=True)
    weights = {
        name: _normal(x.shape, seed, device, dtype, x.shape[-1] ** -0.5)
        for seed, (name, x) in enumerate(module.state_dict().items(), 40)
    }
    module.load_state_dict(weights, assign=True)
    return module.requires_grad_()


def _record(modules):
    """For each attention, a list that holds the inputs and the output of its last call."""
    seen = [[] for _ in modules]
    for module, last in zip(modules, seen, strict=True):

        def hook(_, args, kwargs, y, last=last):
            last[:] = [*args, *kwargs.values(), y]

        module.register_forward_hook(hook, with_kwargs=True)
    return seen


def _check_bits(exchange):
    for actual, expected in zip(exchange.results(), exchange.pinned_results(), strict=True):
        assert all(map(_same_bits, actual, expected)) and len(actual) == 16


def _judge_outputs(label, wrong, expected, held=True):
    """Every wrong pair of outputs must miss the tier in both directions."""
    for i, direction in enumerate(DIRECTIONS):
        pairs = {k: (x[i], expected[i][0], x[i].dtype) for k, x in wrong.items()}
        ratios = {k: _ratio(*x, "attention") for k, x in pairs.items()}
        _judge_wrong(f"{label} {direction}", ratios, held)


# --- the exchange -------------------------------------------------------------------------------


def _wrong_contexts(exchange):
    """Contexts other than the state before the text attention with the values of that attention."""
    before, after, text = exchange.before, exchange.states, exchange.text
    none = [ModulationParams(x.shift * 0, x.scale * 0, x.gate) for x in text]

    def normed(states, values):
        return tuple(map(modulated_norm, states, values))

    return {
        "after the text attention": normed(after, text),
        "after the exchange": normed(exchange.outputs(), text),
        "Q input of the other direction": normed(after, exchange.modulation),
        "values of the exchange": normed(before, exchange.modulation),
        "norm without shift and scale": normed(before, none),
        "raw state before": before,
        "raw state after": tuple(x.clone() for x in after),
    }


def _wrong_values(exchange):
    """The outputs with other values, tables or norm weights."""
    va, av = exchange.modulation
    video_gate, audio_gate = (x.gate for x in exchange.text)
    values = {
        "shift and scale swapped": [x._replace(shift=x.scale, scale=x.shift) for x in (va, av)],
        "no shift and scale": [x._replace(shift=x.shift * 0, scale=x.scale * 0) for x in (va, av)],
        "gates of the text attention": [va._replace(gate=audio_gate), av._replace(gate=video_gate)],
        "values of the first sample": [ModulationParams(*(y[[0, 0]] for y in x)) for x in (va, av)],
    }
    wrong = {k: exchange.outputs(modulation=CrossModulationParams(*x)) for k, x in values.items()}

    device, (video, audio) = exchange.ropes[0].device, exchange.ropes
    times, grid = torch.arange(len(audio), device=device), SIZES[device.type][1]
    ropes = {
        "video not rotated": (torch.eye(2, device=device).expand_as(video), audio),
        "audio not rotated": (video, torch.eye(2, device=device).expand_as(audio)),
        "audio one token late": (video, KandinskyAVRoPE().audio_table(times + 1)),
        "audio scale 1": (video, KandinskyAVRoPE(audio_freqs_scaling=1.0).audio_table(times)),
        "tail at the next frame": (_video_table(_positions(grid, device, tail=grid[0])), audio),
    }
    wrong |= {name: exchange.outputs(ropes=pair) for name, pair in ropes.items()}
    modules = copy.deepcopy(exchange.modules)
    for module in modules:
        query, key = (module.get_submodule(name) for name in NORMS)
        query.weight, key.weight = key.weight, query.weight
    return {**wrong, "norm weights swapped": exchange.outputs(modules=modules)}


@every_dtype
@every_device
def test_exchange_meets_the_fp32_tier(device, dtype):
    exchange, label = _exchange(device, dtype), f"exchange, {device} {dtype}"
    expected = exchange.reference()
    for direction, *pair in zip(DIRECTIONS, exchange.results(), expected, strict=True):
        _judge(f"{label} {direction}", *pair, "attention", held=dtype == FP32)
    _check_bits(exchange)
    wrong = {k: exchange.outputs(contexts=x) for k, x in _wrong_contexts(exchange).items()}
    _judge_outputs(f"{label}, contexts", wrong, expected)
    _judge_outputs(label, _wrong_values(exchange), expected, held=dtype == FP32)


@every_dtype
@every_device
def test_each_direction_reads_its_own_inputs(device, dtype):
    """Hooks see what each attention received. Neither direction reads the state or a result of the
    other, so their order changes nothing."""
    exchange = _exchange(device, dtype)
    wrong, seen = _wrong_contexts(exchange), _record(exchange.modules)
    outputs = exchange.outputs()
    received = [[*x] for x in seen]
    for i, direction in enumerate(DIRECTIONS):
        hidden, context, query_rope, key_rope, update = received[i]
        j, (state, _, shift, scale, gate) = 1 - i, exchange.leaves(i)[:5]
        assert _same_bits(hidden, _pinned_norm(state, shift, scale))
        assert _same_bits(outputs[i], _pinned_residual(state, update, gate))
        assert query_rope is exchange.ropes[i] and key_rope is exchange.ropes[j]

        expected = _oracle_norm(*(x.float() for x in (exchange.before[j], *exchange.text[j][:2])))
        label = f"K/V input, {device} {dtype} {direction}"
        _judge(label, [context], [expected], "reduction")
        ratios = {k: _ratio(x[j], expected, dtype, "reduction") for k, x in wrong.items()}
        _judge_wrong(label, ratios)

        states = [x if k == i else x.flip(1) for k, x in enumerate(exchange.states)]
        changed = exchange.outputs(states=tuple(states))
        assert _same_bits(changed[i], outputs[i]) and not _same_bits(changed[j], outputs[j])


@every_device
def test_norm_and_residual_run_in_fp32(device):
    """The BF16 tiers hide a step that rounds too early, so the bits must show it."""
    exchange = _exchange(device, BF16)
    expected = [x[0] for x in exchange.pinned_results()]
    assert all(map(_same_bits, exchange.outputs(), expected))

    def norm(x, params, **dtypes):
        return _pinned_norm(x, params.shift, params.scale, **dtypes)

    for step, wrong in (
        ("modulated_norm", partial(norm, norm_dtype=BF16)),
        ("modulated_norm", partial(norm, dtype=BF16)),
        ("apply_gate_sum", partial(_pinned_residual, dtype=BF16)),
    ):
        with mock.patch.object(av_exchange, step, wrong):
            changed = exchange.outputs()
        assert not any(map(_same_bits, changed, expected)), (step, wrong)


@every_dtype
@every_device
def test_modulation_and_gates_come_from_the_right_module(device, dtype):
    """The values of row 12 against slices of the two projections: shift, scale, and the gate of the
    other stream. Each stream has its own time embedding, and each module reads that of its Q."""
    exchange, (video, audio) = _exchange(device, dtype), SIZES[device][0]
    times = [_normal((SAMPLES, TIME), seed, device, dtype) for seed in (30, 31)]
    modulation, values = _modulation(video, audio, device, dtype), {}
    for modulation.fix_modulation in (True, False):
        values[modulation.fix_modulation] = modulation.cross_modulation(*times)
    slices = []
    for name, t, own in zip(("va", "av"), times, (video, audio), strict=True):
        layer = modulation.get_submodule(f"{name}_modulation.out_layer")
        out = F.linear(F.silu(t), layer.weight, layer.bias)
        slices.append(ModulationParams(out[:, :own], out[:, own : 2 * own], out[:, 2 * own :]))
    right = replace(exchange, modulation=CrossModulationParams(*slices))
    expected = [x[0] for x in right.pinned_results()]
    assert all(map(_same_bits, exchange.outputs(modulation=values[True]), expected))
    wrong = {"fix_modulation off": exchange.outputs(modulation=values[False])}
    _judge_outputs(f"modulation, {device} {dtype}", wrong, right.reference())


@every_dtype
@every_device
def test_gate_of_the_wrong_module_fails(device, dtype):
    """For equal widths, where only the values can show it. The Lite widths give a wrong shape."""
    exchange = _exchange(device, dtype, widths=SIZES[device][0][:1] * 2)
    va, av = exchange.modulation
    bad = CrossModulationParams(va._replace(gate=av.gate), av._replace(gate=va.gate))
    _check_bits(exchange)
    wrong = {"gates not crossed": exchange.outputs(modulation=bad)}
    _judge_outputs(f"equal widths, {device} {dtype}", wrong, exchange.reference())


# --- each step ----------------------------------------------------------------------------------


@every_dtype
@pytest.mark.parametrize(
    "device, case",
    [("cpu", "independent"), ("cpu", "shift")]
    + [pytest.param("cuda", x, marks=needs_cuda) for x in GPU_CASES],
)
def test_each_step_meets_its_tier(device, dtype, case):
    """Each step of one run, on the tensors and the cotangent that it received. BF16 is held for
    independent tokens; with norm weights of 1 the gradients of the approved kernels too. With an
    AdaLN shift of released size, at 32,400 tokens, and for tokens that share a vector while their
    gradients cancel, only the attention is held, as in row 14. FP32 is printed in the last two."""
    size = {"grid": LONG, "length": 218, "samples": 1} if case == "long" else {}
    unshifted = case in ("independent", "unit-norms")
    exchange = _exchange(device, dtype, shift=0.0 if unshifted else 0.3, **size)
    if case == "unit-norms":
        for name in NORMS:
            for module in exchange.modules:
                module.get_submodule(name).weight.data.fill_(1.0)
    if case == "one-vector":
        shared = [_normal((SAMPLES, 1, x.shape[2]), 50, device, FP32) for x in exchange.states]
        for field in ("states", "contexts"):
            pairs = zip(getattr(exchange, field), shared, strict=True)
            pair = tuple((0.05 * x.float() + y).to(dtype) for x, y in pairs)
            exchange = replace(exchange, **{field: pair})
        cotangents = (x.float() - x.float().mean(1, keepdim=True) for x in exchange.cotangents)
        exchange = replace(exchange, cotangents=tuple(x.to(dtype) for x in cotangents))
    held = unshifted or (dtype == FP32 and case == "shift")

    one, seen = exchange.differentiable(), _record(exchange.modules)
    outputs = one.run()
    received = [(x[0], x[-1]) for x in seen]
    for i, direction in enumerate(DIRECTIONS):
        (hidden, update), (state, _, shift, scale, gate) = received[i], one.leaves(i)[:5]
        cotangent, label = one.cotangents[i], f"{case}, {device} {dtype} {direction}"
        of_hidden, of_update, of_state, *of_values, of_gate = torch.autograd.grad(
            outputs[i], [hidden, update, state, shift, scale, gate], cotangent
        )
        value, through_norm, *rest = _reference(_oracle_norm, [state, shift, scale], of_hidden)
        out, past_norm, *others = _reference(_oracle_residual, [state, update, gate], cotangent)
        actual, expected = [hidden, of_state, *of_values], [value, through_norm + past_norm, *rest]
        _judge(f"{label}, norm and modulation", actual, expected, held=held)
        _judge(f"{label}, modulated state", [hidden], [value], "elementwise", held)
        actual, expected = [outputs[i], of_update, of_gate], [out, *others]
        _judge(f"{label}, residual", actual, expected, "elementwise", held)
        call = one.call(i, hidden.detach(), of_update)
        assert _same_bits(call.results()[0], update.detach())
        # The FP64 references of the long case take several GiB.
        del actual, expected, value, through_norm, rest, out, past_norm, others
        _judge_operations(label, call, held, gradients=case == "unit-norms")
    _check_bits(exchange)


# --- the pinned block ---------------------------------------------------------------------------


@every_dtype
@every_device
@pytest.mark.parametrize("samples", [1, 2])
def test_matches_pinned_block_bits(device, dtype, samples):
    """The real paired block with the settings of the Lite config. Its self-attentions and
    feed-forwards return zeros, and its text attentions return supplied updates."""
    exchange = _exchange(device, dtype, samples=samples)
    (video, audio), (video_rope, audio_rope) = SIZES[device][0], exchange.ropes
    flags = dict.fromkeys(("ca_rope", "cross_gates", "fix_modulation"), True)
    reference = _pinned_module()  # its first import must not run in the ``meta`` context
    with torch.device("meta"):
        block = reference.Kandinsky6FusedTransformerDecoderBlock(
            *(video, TIME, 8, HEAD, audio, TIME, 8, HEAD), **flags
        )
    parts = block.video_dec_block, block.audio_dec_block
    for part in parts:
        part.self_attention = part.feed_forward = _NoAttention()
        part.cross_attention = torch.nn.Module()
    modulation = _modulation(video, audio, device, dtype)
    weights = dict(modulation.named_parameters())
    for name, module in zip(("va", "av"), exchange.modules, strict=True):
        weights |= {f"{name}_cross_attention.{k}": x for k, x in module.named_parameters()}
    block.load_state_dict(weights, assign=True)  # both sides share the parameters

    pinned_seen = _record((block.va_cross_attention, block.av_cross_attention))
    native_seen = _record(exchange.modules)

    def joined(outputs):
        return torch.cat([x.flatten() for x in outputs])

    def pinned(vis, aud, *rest):
        *updates, t_v, t_a = rest
        for part, update in zip(parts, updates, strict=True):
            part.cross_attention.forward = lambda *_, update=update, **__: update
        return joined(block(vis, aud, None, None, (t_v, t_a), video_rope, audio_rope))

    def native(vis, aud, *rest):
        *updates, t_v, t_a = rest
        states, values = (vis, aud), (modulation.video_modulation, modulation.audio_modulation)
        text = [f(t).cross_attention for f, t in zip(values, (t_v, t_a), strict=True)]
        changed = replace(
            exchange,
            states=tuple(map(apply_gate_sum, states, updates, (x.gate for x in text))),
            contexts=tuple(map(modulated_norm, states, text)),
            modulation=modulation.cross_modulation(t_v, t_a),
        )
        return joined(changed.run())

    updates = [_normal(x.shape, 80 + i, device, dtype) for i, x in enumerate(exchange.states)]
    times = [_normal((samples, TIME), seed, device, dtype) for seed in (82, 83)]
    for layout in (lambda x: x, lambda x: x.mT.contiguous().mT):
        inputs, results = [*map(layout, (*exchange.before, *updates)), *times], []
        for run, seen in ((pinned, pinned_seen), (native, native_seen)):
            result = _run(run, inputs, joined(exchange.cotangents), weights.values())
            results.append([*result, *seen[0], *seen[1]])
        same = list(map(_same_bits, *results))
        # The outputs, 6 inputs, 28 weights, and for each attention its 4 inputs and its output.
        assert len(same) == 1 + 6 + 28 + 10 and all(same), same


# --- kernels ------------------------------------------------------------------------------------


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=needs_cuda)])
def test_cuda_run_records_flash(device):
    """At the released size. The record of a GPU with a profile is validated."""
    profiles = {profile.qualified_sku: profile for profile in QUALIFIED_CUDA_PROFILES.profiles}
    if profile := profiles.get(torch.cuda.get_device_name(0)):
        runtime = collect_cuda_runtime(profile=profile)
        validate_strict_cuda_runtime(runtime, profile)
        print("\n", runtime.to_dict(), end="")
    exchange = _exchange(device, BF16, samples=1, grid=RELEASED, length=218)
    assert [x.shape[1] for x in exchange.states] == [51_840, 218]
    names, _ = _repeated(SimpleNamespace(results=lambda: sum(exchange.results(), [])))
    assert names == [["flash"] * 2 + ["flash_backward"] * 2] * 2
    outputs = exchange.outputs()
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION), record_attention_kernels() as recorded:
        others = exchange.outputs()
    assert recorded == ["mem_efficient"] * 2 and not any(map(_same_bits, outputs, others))


# --- wrong inputs -------------------------------------------------------------------------------


def test_inputs_are_checked():
    """Each wrong input of either direction is rejected before the first attention runs."""
    exchange, ran = _exchange("cpu", BF16), []
    for module in exchange.modules:
        module.register_forward_pre_hook(lambda *_: ran.append(1))  # deepcopy keeps it

    def rejected(match, **changes):
        with pytest.raises((AttentionInputError, TimeModulationError), match=match):
            replace(exchange, **changes).run()
        assert not ran

    def each(match, change, *fields):
        """Change these fields of one stream, then of the other."""
        pairs = [getattr(exchange, field) for field in fields]
        for i, name in enumerate(("video", "audio")):
            for changed in zip(*(change(pair[i]) for pair in pairs), strict=True):
                sides = [(pair[0], x) if i else (x, pair[1]) for x, pair in zip(changed, pairs)]
                rejected(match.format(name), **dict(zip(fields, sides)))

    def others(x):
        """Other dimensions, sizes, dtypes and devices, and no tensor. Some would broadcast."""
        sizes = [x[0], x[None], x[:1], x[:-1], x[:, :1], x[..., :1], x[:, :0], torch.cat([x, x], 1)]
        casts = [x.to(dtype) for dtype in (BF16, FP32, torch.half, torch.int) if dtype != x.dtype]
        return [*(y for y in sizes if y.shape != x.shape), *casts, x.to("meta"), None]

    each(r"{}\.(state|context)", others, "states")
    each(r"{}\.context", others, "contexts")
    each("same batch size", lambda x: [x[:1], x.float(), x.to("meta")], "states", "contexts")
    (x, y), (of_x, of_y), (video, audio) = exchange.states, exchange.contexts, exchange.ropes
    rejected(r"video\.context is video\.state", contexts=(x, of_y))
    rejected(r"audio\.context is audio\.state", contexts=(of_x, y))
    each("rope", others, "ropes")
    # Row 14 accepts two missing tables, and then rotates nothing.
    for ropes in ((audio, video), (video, video), (audio, audio), (None, None)):
        rejected("rope", ropes=ropes)

    va, av = exchange.modulation
    for i, field in ((i, x) for i in (0, 1) for x in ModulationParams._fields):
        good = getattr(exchange.modulation[i], field)
        for bad in (good[:1], good[:, :1], good[0], good.float(), good.to("meta"), None):
            values = [va, av]
            values[i] = values[i]._replace(**{field: bad})
            rejected(field, modulation=CrossModulationParams(*values))
    plain = (va.scale, va.shift, va.gate)  # the order of the pinned helper
    for values in ((va, av), CrossModulationParams(plain, av), CrossModulationParams(va, None)):
        rejected("CrossModulationParams", modulation=values)
    not_crossed = va._replace(gate=av.gate), av._replace(gate=va.gate)
    for values in ((av, va), not_crossed):
        rejected("gate", modulation=CrossModulationParams(*values))

    rejected("state", modules=exchange.modules[::-1])
    for i, module in enumerate(exchange.modules):
        for name, weight in module.state_dict().items():
            for bad in (weight.to("meta"), weight.float()):  # not loaded, or not cast
                modules = [*exchange.modules]
                modules[i] = copy.deepcopy(module)
                modules[i].load_state_dict({**module.state_dict(), name: bad}, assign=True)
                rejected(name, modules=modules)

    good = {"video": AVStream(state=x, context=of_x, rope=video), "modulation": exchange.modulation}
    good["audio"] = AVStream(state=y, context=of_y, rope=audio)
    for name in ("video", "audio"):
        for bad in (None, (x, of_x, video)):
            with pytest.raises(AttentionInputError, match=f"{name} must be an AVStream"):
                exchange_audio_video(*exchange.modules, **{**good, name: bad})
    with pytest.raises(TypeError):
        AVStream(x, of_x, video)
    exchange_audio_video(*exchange.modules, **good)
    assert ran == [1, 1]
