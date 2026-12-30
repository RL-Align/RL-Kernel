# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Kandinsky 6.0 Lite text attention of both streams (RFC #1209 row 16).

The references, calls and grading of the attention are those of rows 14 and 18; this file adds the
sublayer around it, with its two outputs, the padding mask and the full prompt. In BF16 the outputs
are held to their tiers, and with norm weights of 1 the gradients of the attention too. All other
BF16 gradients of the sublayer are printed and compared with the bits of the pinned operators. One
test needs Diffusers at the pinned commit. ``-s`` shows the ratios (see ``test_stream_mlp``).
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import pytest
import torch

from rl_engine.models.kandinsky.attention import (
    AttentionInputError,
    record_attention_kernels,
    text_attention_residual,
)
from rl_engine.models.kandinsky.av_rope import KandinskyAVRoPE
from rl_engine.models.kandinsky.strict_cuda_profile import LITE_STRICT_CUDA_PROFILE
from rl_engine.models.kandinsky.time_modulation import (
    KandinskyFusedBlockModulation,
    ModulationParams,
    TimeModulationError,
    modulated_norm,
)
from tests.models.kandinsky.test_stream_mlp import (
    BF16,
    FP32,
    _changed,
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
    every_stream,
    needs_cuda,
)
from tests.models.kandinsky.test_video_self_attention import (
    HEAD,
    LINEARS,
    NORMS,
    Call,
    _attention,
    _judge_operations,
    _operations,
    _output,
    _pinned_module,
    _repeated,
)

pytestmark = pytest.mark.usefixtures("strict_when_cuda")

KEYS = 1024
PROMPTS = (300, 30)  # a longer positive and a short negative prompt
STREAMS = ("video", "audio")
# Width and number of tokens. The GPU runs have the widths of the Lite config. Smaller calls hide
# more: with 21 tokens of width 128, one padded key almost met the BF16 tier in some of 300 seeds.
SIZES = {
    "cpu": {"video": (256, 80), "audio": (192, 51)},
    "cuda": {"video": (1792, 768), "audio": (896, 51)},
}
RELEASED_TOKENS = {"video": 51_840, "audio": 218}
PARTS = slice(1, 6), slice(6, None)  # of the results: gradients of the inputs, of the weights
MASKED = ["mem_efficient", "mem_efficient_backward"]


def _keys_before(lengths, device):
    return torch.arange(KEYS, device=device) < torch.tensor(lengths, device=device)[:, None]


def _prompt_mask(lengths, device):
    """True for the text tokens of each prompt. None if no prompt is padded, as in the pipeline."""
    mask = _keys_before(lengths, device)
    return None if mask.all() else mask


class TextCall(Call):
    """The sublayer. ``inputs`` are the state, its shift, scale and gate, and the text. The new
    state and the query input are joined along the samples, and so are their cotangents."""

    def run(self, *inputs):
        x, *values, text = inputs or self.inputs
        attention = self.module
        if self.ropes:  # a wrong variant
            attention = partial(attention, query_rope=self.ropes[0], key_rope=self.ropes[1])
        params = ModulationParams(*values)
        return torch.cat(text_attention_residual(x, params, attention, text, mask=self.mask))

    def oracle(self, x, shift, scale, gate, *text_and_weights):
        hidden = _oracle_norm(x, shift, scale)
        out = super().oracle(hidden, shift, scale, gate, *text_and_weights)
        return torch.cat([_oracle_residual(x, out, gate), hidden])

    def pinned(self, x, shift, scale, gate, *text_and_weights):
        """The operators of the pinned block at ef7ba9b2, with one rounding in each step."""
        normed = torch.nn.functional.layer_norm(x.float(), x.shape[-1:], eps=1e-5)
        hidden = (normed * (scale[:, None].float() + 1.0) + shift[:, None].float()).to(x.dtype)
        out = super().pinned(hidden, shift, scale, gate, *text_and_weights)
        state = (x.float() + gate[:, None].float() * out.float()).to(x.dtype)
        return torch.cat([state, hidden])


def _text_call(stream, device, dtype, lengths=PROMPTS, tokens=None):
    """Each sample has its own values, text and length. The state has an RMS of 2, because the norm
    hardly changes one of 1. The padded text rows are not zero, as in the pinned model."""
    (width, default), samples = SIZES[device][stream], len(lengths)
    tokens = tokens or default
    shapes = [(samples, tokens, width), *[(samples, width)] * 3, (samples, KEYS, width)]
    draws = zip(shapes, (1, 6, 7, 8, 2), (2.0, 0.3, 0.3, 1.0, 1.0), strict=True)
    inputs = tuple(_normal(shape, seed, device, dtype, rms) for shape, seed, rms in draws)
    cotangent = _normal((2 * samples, tokens, width), 9, device, dtype)
    module, mask = _attention(width, device, dtype), _prompt_mask(lengths, device)
    return TextCall(module, inputs, None, None, cotangent, mask)


def _judge_prompts(label, actual, expected, held, lengths=PROMPTS):
    """The output and gradients of each sample, without its padded keys. Their gradient is exactly
    zero, so they would lower the RMS of the reference, and with it the allowed error."""
    for i, length in enumerate(lengths):
        rows = {KEYS: slice(length)}  # of the text and of K and V, else all
        own = ([x[i, rows.get(x.shape[1], ...)] for x in y] for y in (actual, expected))
        _judge(f"{label}, prompt of {length}", *own, "attention", held)


def _judge_sublayer(label, call, actual, lengths=PROMPTS):
    """Both outputs in their tiers, every gradient too in FP32, and the bits of everything."""
    expected, dtype = call.reference(), call.cotangent.dtype
    (state, hidden), (of_state, of_hidden) = (x[0].chunk(2) for x in (actual, expected))
    _judge(f"{label}, state", [state], [of_state], "attention")
    _judge(f"{label}, query input", [hidden], [of_hidden], "reduction")
    inputs, weights = (([state, *actual[i]], [of_state, *expected[i]]) for i in PARTS)
    _judge_prompts(f"{label}, input gradients", *inputs, dtype == FP32, lengths)
    _judge(f"{label}, weight gradients", *weights, "attention", held=dtype == FP32)
    assert all(map(_same_bits, actual, call.pinned_results()))
    return expected


# --- the sublayer -------------------------------------------------------------------------------


@every_dtype
@every_stream
@every_device
def test_sublayer_meets_its_tier(device, stream, dtype):
    """With a positive and a negative prompt in one batch. Wrong masks, texts and RoPE fail."""
    call, label = _text_call(stream, device, dtype), f"{device} {stream} {dtype}"
    actual, (x, shift, scale, gate, text) = call.results(), call.inputs
    expected = _judge_sublayer(label, call, actual)
    of_state, of_hidden = expected[0].chunk(2)
    (longer, shorter), mask = PROMPTS, call.mask
    tokens = (torch.arange(count, device=device) for count in (x.shape[1], KEYS))
    other_text = {"inputs": (*call.inputs[:-1], text.flip(0))}
    changes = {
        "no mask": {"mask": None},
        "mask inverted": {"mask": ~mask},
        "one padded key": {"mask": _keys_before((longer + 1, shorter + 1), device)},
        "one key too few": {"mask": _keys_before((longer - 1, shorter - 1), device)},
        "mask of the first prompt": {"mask": mask[[0, 0]]},
        "text of the other prompt": other_text,
        "other prompt with its mask": {**other_text, "mask": mask.flip(0)},
        "with RoPE": {"ropes": tuple(map(KandinskyAVRoPE().audio_table, tokens))},
    }
    states = {name: _output(call, **change).chunk(2)[0] for name, change in changes.items()}
    ratios = {name: _ratio(y, of_state, dtype, "attention") for name, y in states.items()}
    _judge_wrong(f"{label}, state", ratios)
    after = modulated_norm(actual[0].chunk(2)[0], ModulationParams(shift, scale, gate))
    ratios = {"from the new state": _ratio(after, of_hidden, dtype, "reduction")}
    _judge_wrong(f"{label}, query input", ratios)


@every_dtype
@every_stream
@every_device
def test_padding_has_no_effect(device, stream, dtype):
    """Other values in the padded rows change no bit of any result, and those rows get no gradient.
    One other valid row changes the state of its own sample only."""
    call = _text_call(stream, device, dtype)
    *inputs, text = call.inputs
    noise = _normal(text.shape, 77, device, dtype, 3.0)
    padded = torch.where(call.mask[..., None], text, noise)
    actual = call.results()
    assert all(map(_same_bits, actual, replace(call, inputs=(*inputs, padded)).results()))
    of_text = actual[len(call.inputs)]
    assert not of_text[~call.mask].any() and of_text[call.mask].any(-1).all()
    before = actual[0].chunk(2)[0]
    for i, length in enumerate(PROMPTS):
        changed = text.clone()
        changed[i, length - 1] = noise[i, length - 1]
        state = _output(call, inputs=(*inputs, changed)).chunk(2)[0]
        assert [_same_bits(*pair) for pair in zip(state, before)] == [i != 0, i != 1]


@every_dtype
@every_stream
@every_device
@pytest.mark.parametrize("norms", ["drawn", "unit"])
@pytest.mark.parametrize("lengths", [PROMPTS, (KEYS,)], ids=["padded", "full"])
def test_each_operation_meets_its_tier(device, stream, dtype, norms, lengths):
    """Each operation of the attention, on the tensors that it received in the sublayer. In BF16,
    dQ, dK and dV of the approved kernel are held for each prompt with norm weights of 1: flash for
    the full prompt, memory-efficient for the padded ones. With drawn norm weights they can miss the
    tier and are printed. The helper of row 14 prints them for all rows."""
    call = _text_call(stream, device, dtype, lengths)
    if norms == "unit":
        for name in NORMS:
            call.module.get_submodule(name).weight.data.fill_(1.0)
    label = f"{norms} norm weights, {device} {stream} {dtype}"
    _judge_operations(label, call)
    results = _operations(call)["attention"][:2]
    _judge_prompts(f"{label}, attention", *results, norms == "unit" or dtype == FP32, lengths)


# --- the full prompt ----------------------------------------------------------------------------


@every_dtype
@every_stream
@every_device
def test_full_prompt_alone_and_in_a_batch(device, stream, dtype):
    """A prompt of 1,024 tokens needs no mask, but gets one beside a shorter prompt, and then
    another kernel. Printed: the share of the values of each result that changes against the prompt
    alone, and the largest change divided by the allowed error of the *attention* tier. The GPU
    model decides that, so only the kernels, the tiers and the bits of the pinned operators are
    asserted, for each call."""
    batch = _text_call(stream, device, dtype, (KEYS, PROMPTS[0]))
    cotangent = batch.cotangent.unflatten(0, (2, 2)).clone()
    cotangent[:, 1] = 0  # the weight gradients then come from the full prompt only
    batch = replace(batch, cotangent=cotangent.flatten(0, 1))
    inputs = tuple(x[:1] for x in batch.inputs)
    alone = replace(batch, inputs=inputs, cotangent=cotangent[:, :1].flatten(0, 1), mask=None)
    calls = {
        "alone": alone,
        "alone with a mask": replace(alone, mask=_keys_before((KEYS,), device)),
        "beside a full prompt": replace(batch, mask=None),
        "beside a shorter prompt": batch,
    }
    updates, first = [], None
    batch.module.register_forward_hook(lambda _, args, y: updates.append(y.detach()))
    names = ("query input", "update", "state", "dx", "dtext", *(f"d{n}" for n in batch.weights))
    for name, call in calls.items():
        with record_attention_kernels() as kernels:
            actual = call.results()
        update, label = updates[-1], f"full prompt {name}, {device} {stream} {dtype}"
        _judge_sublayer(label, call, actual, (KEYS,))
        state, hidden = actual[0].chunk(2)
        of_x, *_, of_text = actual[1:6]
        own = [*(x[:1] for x in (hidden, update, state, of_x, of_text)), *actual[6:]]
        first = first or own
        changes = {
            key: f"{_changed(x, y):.2%} by {_ratio(x, y, dtype, 'attention'):.3g}"
            for key, x, y in zip(names, own, first, strict=True)
            if not _same_bits(x, y)
        }
        print(f"\n{label}, {kernels}, changed: {changes or 'nothing'}", end="")
        if device == "cuda":  # flash takes no FP32
            flash = call.mask is None and dtype == BF16
            assert kernels == (["flash", "flash_backward"] if flash else MASKED)


# --- the pinned code ----------------------------------------------------------------------------


@every_dtype
@every_device
@pytest.mark.parametrize("lengths", [PROMPTS, (KEYS, 30), (KEYS,), (300,)], ids=str)
def test_matches_pinned_block_bits(device, dtype, lengths):
    """The real paired block with the settings of the Lite config, both streams in one call. All its
    layers other than the two text attentions return zeros, so its outputs are the states after
    them. Hooks take the K/V input of the exchange and the result of each part of the attention."""
    reference, time = _pinned_module(), 32  # its first import must not run in the ``meta`` context
    calls = [_text_call(stream, device, dtype, lengths) for stream in STREAMS]
    video, audio = (call.module.width for call in calls)
    flags = {"cross_gates": True, "fix_modulation": True}
    with torch.device("meta"):
        block = reference.Kandinsky6FusedTransformerDecoderBlock(
            *(video, time, 8, HEAD, audio, time, 8, HEAD), ca_rope=True, **flags
        )
        modulation = KandinskyFusedBlockModulation(video, time, audio, time, **flags)
    parts = block.video_dec_block, block.audio_dec_block
    for part in parts:
        part.self_attention = part.feed_forward = _NoAttention()
    exchange = block.av_cross_attention, block.va_cross_attention = _NoAttention(), _NoAttention()
    weights = {
        f"{stream}_dec_block.cross_attention.{name}": x
        for stream, call in zip(STREAMS, calls, strict=True)
        for name, x in call.weights.items()
    }
    for seed, (name, x) in enumerate(block.state_dict().items(), 300):
        noise = _normal(x.shape, seed, device, dtype, x.shape[-1] ** -0.5)
        weights.setdefault(name, torch.nn.Parameter(noise))
    block.load_state_dict(weights, assign=True)  # both sides share the parameters
    modulation.load_state_dict({n: weights[n] for n in modulation.state_dict()}, assign=True)
    used = {name: x for name, x in weights.items() if "_dec_block." in name}

    seen = {}

    def keep(_, args, y, key):  # by name, because the order of the norms differs
        seen[key] = y

    for i in (0, 1):
        exchange[i].register_forward_pre_hook(
            lambda _, args, kwargs, i=i: seen.update({i: kwargs["encoder_hidden_states"]}),
            with_kwargs=True,
        )
        for module in (parts[i].cross_attention, calls[i].module):
            for name in (*LINEARS, *NORMS):
                module.get_submodule(name).register_forward_hook(partial(keep, key=f"{name} {i}"))

    def joined(*tensors):
        return torch.cat([x.flatten() for x in tensors])

    def pinned(vis, aud, text_v, text_a, *times):
        states = block(vis, aud, text_v, text_a, times, None, None, calls[0].mask)
        return joined(*states, seen.pop(0), seen.pop(1))

    def native(vis, aud, text_v, text_a, t_v, t_a):
        params = modulation.video_modulation(t_v), modulation.audio_modulation(t_a)
        video, audio = (
            text_attention_residual(x, p.cross_attention, call.module, text, mask=call.mask)
            for x, p, call, text in zip((vis, aud), params, calls, (text_v, text_a), strict=True)
        )
        return joined(video.state, audio.state, video.query_input, audio.query_input)

    states, texts = ([call.inputs[i] for call in calls] for i in (0, -1))
    times = [_normal((len(lengths), time), seed, device, dtype) for seed in (51, 52)]
    cotangent = _normal((2 * sum(x.numel() for x in states),), 53, device, dtype)
    names = ["outputs", "video", "audio", "video text", "audio text", "t_v", "t_a", *used]
    for layout in (lambda x: x, lambda x: x.mT.contiguous().mT):
        inputs, results = [*map(layout, (*states, *texts)), *times], []
        for run in (pinned, native):
            seen.clear()
            values = _run(run, inputs, cotangent, used.values())
            results.append({**dict(zip(names, values, strict=True)), **seen})
        assert results[0].keys() == results[1].keys() and len(results[0]) == 7 + 24 + 12
        assert [k for k, x in results[0].items() if not _same_bits(x, results[1][k])] == []


# --- kernels ------------------------------------------------------------------------------------


@every_stream
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=needs_cuda)])
def test_cuda_run_records_its_kernel(device, stream):
    """At the released number of tokens, two runs with equal bits for each prompt."""
    full = _text_call(stream, device, BF16, (KEYS,), RELEASED_TOKENS[stream])
    cases = {
        "full": (full, ["flash", "flash_backward"]),
        "padded": (replace(full, mask=_prompt_mask((30,), device)), MASKED),
    }
    for name, (call, expected) in cases.items():
        assert (_repeated(call)[0], name) == ([expected] * 2, name)
        assert expected[0] in LITE_STRICT_CUDA_PROFILE.attention_kernels


# --- wrong inputs -------------------------------------------------------------------------------


def test_inputs_are_checked():
    """Each wrong input is rejected before the attention runs. Rows 14 and 18 test other values."""
    call, received = _text_call("video", "cpu", BF16), []
    call.module.to_query.register_forward_pre_hook(lambda _, args: received.append(args[0]))
    (x, *values, text), mask = call.inputs, call.mask
    params = ModulationParams(*values)

    def rejected(match, x=x, params=params, text=text, mask=mask):
        with pytest.raises((AttentionInputError, TimeModulationError), match=match):
            text_attention_residual(x, params, call.module, text, mask=mask)
        assert not received

    audio_text = _text_call("audio", "cpu", BF16).inputs[-1]
    for changes in ({"text": None}, {"text": None, "mask": None}, {"text": "x"}):
        rejected("^text must be a tensor", **changes)  # else the state would attend to itself
    for bad in (audio_text, text[0], text[:1], text[:, :0], text.float(), text.to("meta")):
        rejected("context", text=bad)
    rejected("mask", text=text[:, :-1])
    for bad in (mask[:1], mask[:, :-1], mask[:, None, None], mask.float(), mask.to("meta"), "x"):
        rejected("mask", mask=bad)
    for bad in (None, x[0], x[:, :0], x.int()):
        rejected("^x must be", x=bad)
    rejected("hidden|shift", x=x.float())
    for name, value in params._asdict().items():
        for bad in (value[:1], value[:, :192], value[:, None], value.float(), None):
            rejected(f"^{name} must be", params=params._replace(**{name: bad}))
    with pytest.raises(TypeError, match="mask"):  # a padded prompt must not go unnoticed
        text_attention_residual(x, params, call.module, text)
    assert not received
    out = text_attention_residual(x, params, call.module, text, mask=mask)
    assert out.query_input is received[0] and out.state.shape == out.query_input.shape == x.shape
