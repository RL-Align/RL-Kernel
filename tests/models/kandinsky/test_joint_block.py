# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Kandinsky 6.0 Lite paired block (RFC #1209 row 19).

``_compose`` writes down the order of the pinned block once. With the pinned operators it gives the
expected bits, and with the formulas of rows 14, 17 and 18 the values for the *attention* tier. The
whole block is held to it in FP32. In BF16 the roundings of all sublayers add up, so its ratios are
only printed. One test needs Diffusers at the pinned commit. ``-s`` shows the ratios.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from functools import partial
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.models.kandinsky import joint_block
from rl_engine.models.kandinsky.av_rope import KandinskyAVRoPE
from rl_engine.models.kandinsky.checkpoint import load_lite_manifest
from rl_engine.models.kandinsky.comparators import FixtureTensorPair, compare_fixture
from rl_engine.models.kandinsky.lora_target_map import add_lora, target_names
from tests.models.kandinsky import test_av_exchange as row17
from tests.models.kandinsky import test_stream_mlp as row18
from tests.models.kandinsky import test_text_attention as row16
from tests.models.kandinsky import test_video_self_attention as row14
from tests.models.kandinsky.test_stream_mlp import BF16, FP32, _normal, _ratio, _same_bits
from tests.models.kandinsky.test_text_attention import KEYS, PROMPTS
from tests.models.kandinsky.test_video_self_attention import HEAD

pytestmark = pytest.mark.usefixtures("strict_when_cuda")
every_device, every_dtype, every_stream = row18.every_device, row18.every_dtype, row18.every_stream

CONFIG = ("model_dim", "time_dim", "ff_dim", "model_dim_a", "time_dim_a", "ff_dim_a")
# Values of CONFIG, video grid without the image tail, and audio tokens. With equal widths and 20
# tokens in both streams, no shape check sees a tensor of the other stream.
SIZES = {
    "cpu": ((256, 32, 512, 128, 32, 256), row14.SMALL, 21),
    "cuda": ((1792, 32, 7168, 896, 32, 3584), row14.REDUCED, 51),
    "equal": ((128, 32, 256, 128, 32, 256), (1, 2, 5), 20),
    "released": ((1792, 32, 7168, 896, 32, 3584), row14.RELEASED, 218),
}
STREAMS = ("video", "audio")
INPUTS = ("video", "audio", "video text", "audio text", "t_v", "t_a")
PARTS = ("visual_modulation", "self_attention", "cross_attention", "feed_forward")
HOOKED = [f"{stream}_dec_block.{part}" for stream in STREAMS for part in PARTS]
HOOKED += ["va_modulation", "av_modulation", "va_cross_attention", "av_cross_attention"]
# The output of a stream does not depend on these inputs and weights.
UNUSED = {
    "video": ("audio text", "audio_dec_block.cross", "audio_dec_block.feed", "av_cross"),
    "audio": ("video text", "video_dec_block.cross", "video_dec_block.feed", "va_cross"),
}


def _compose(steps, call, inputs, weights):
    """``Kandinsky6FusedTransformerDecoderBlock.forward`` at ef7ba9b2, with the settings of the Lite
    config, from the given steps. Also returns what each part receives and returns, in order."""
    norm, residual, attention, feed_forward = steps
    video, audio, video_text, audio_text, t_v, t_a = inputs
    seen, streams, outputs, v, a = {}, [], [], video.shape[-1], audio.shape[-1]

    def modulation(name, t, sizes):
        weight, bias = (weights[f"{name}.out_layer.{x}"] for x in ("weight", "bias"))
        seen[f"{name}.out"] = F.linear(F.silu(t), weight, bias)
        return seen[f"{name}.out"].split(sizes, -1)

    def attend(name, query, context=None, tables=(), mask=None):
        seen[f"{name}.in"] = query
        if context is not None:
            seen[f"{name}.context"] = context
        ropes, angles = (tuple(x[i] for i in tables) or None for x in (call.ropes, call.angles))
        tensors = query, query if context is None else context
        one = row14.Call(call.block.get_submodule(name), tensors, ropes, angles, query, mask)
        own = (weights[f"{name}.{x}"] for x in one.weights)
        seen[f"{name}.out"] = getattr(one, attention)(*tensors, *own)
        return seen[f"{name}.out"]

    for i, x, text, t in ((0, video, video_text, t_v), (1, audio, audio_text, t_a)):
        block = f"{STREAMS[i]}_dec_block"
        values = modulation(f"{block}.visual_modulation", t, [x.shape[-1]] * 9)
        update = attend(f"{block}.self_attention", norm(x, *values[:2]), tables=(i, i))
        x = residual(x, update, values[2])
        query = norm(x, *values[3:5])
        update = attend(f"{block}.cross_attention", query, text, mask=call.mask)
        streams.append((residual(x, update, values[5]), query, values[6:]))
    (video, of_video, last_v), (audio, of_audio, last_a) = streams
    *values_v, gate_a = modulation("va_modulation", t_v, [v, v, a])
    *values_a, gate_v = modulation("av_modulation", t_a, [a, a, v])
    from_audio = attend("va_cross_attention", norm(video, *values_v), of_audio, (0, 1))
    from_video = attend("av_cross_attention", norm(audio, *values_a), of_video, (1, 0))
    states = residual(video, from_audio, gate_v), residual(audio, from_video, gate_a)
    for stream, x, (shift, scale, gate) in zip(STREAMS, states, (last_v, last_a), strict=True):
        name = f"{stream}_dec_block.feed_forward"
        hidden = seen[f"{name}.in"] = norm(x, shift, scale)
        own = weights[f"{name}.net.0.proj.weight"], weights[f"{name}.net.2.weight"]
        out = seen[f"{name}.out"] = feed_forward(hidden, *own)
        outputs.append(residual(x, out, gate))
    return outputs, seen


PINNED = (
    *(row17._pinned_norm, row17._pinned_residual, "pinned"),
    lambda hidden, first, second: F.linear(F.gelu(F.linear(hidden, first)), second),
)
FORMULAS = row18._oracle_norm, row18._oracle_residual, "oracle", row18._oracle_feed_forward


def _run_block(block, call, inputs):
    """Our block or the pinned one, with what each part receives and returns. The two name the other
    arguments of an attention differently, so a wrong table or mask shows in its ``out``. A wrong
    state or shift of the exchange shows in ``in``, and a wrong gate in the input of the
    feed-forward."""
    seen, hooks = {}, []

    def keep(_, args, kwargs, out, name):
        received = [*args, *(x for key, x in kwargs.items() if key == "encoder_hidden_states")]
        if not name.endswith("modulation"):  # it receives a time embedding, an input of the block
            seen.update({f"{name}.{k}": x for k, x in zip(("in", "context"), received)})
        seen[f"{name}.out"] = out

    for name in HOOKED:
        hook, part = partial(keep, name=name), block.get_submodule(name)
        hooks.append(part.register_forward_hook(hook, with_kwargs=True))
    outputs = block(*call.arguments(inputs))
    for hook in hooks:
        hook.remove()
    return outputs, seen


@dataclass(frozen=True)
class BlockCall:
    """One call of the block. Video comes first in each pair. The mask is None for full prompts."""

    block: torch.nn.Module
    inputs: tuple[Tensor, ...]
    ropes: tuple[Tensor, Tensor]
    angles: tuple[Tensor, Tensor]
    mask: Tensor | None
    cotangents: tuple[Tensor, Tensor]

    def arguments(self, inputs):
        return *inputs[:4], tuple(inputs[4:]), *self.ropes, self.mask

    def results(self, steps=None, block=None, only=None):
        """The values of all recorded tensors and outputs, and the gradients of the inputs, weights
        and recorded tensors, empty for none. They come from ``block``, or from ``_compose`` with
        ``steps``. The formulas run in FP32 for BF16 and in FP64 for FP32."""
        block, dtype = block or self.block, self.inputs[0].dtype
        if steps is FORMULAS:
            dtype = FP32 if dtype == BF16 else torch.float64
        inputs = [x.detach().to(dtype).requires_grad_() for x in self.inputs]
        weights, run = dict(block.named_parameters()), partial(_run_block, block)
        if steps:
            weights = {k: x.detach().to(dtype).requires_grad_() for k, x in weights.items()}
            run = partial(_compose, steps, weights=weights)
        outputs, seen = run(call=self, inputs=inputs)
        leaves = dict(zip(INPUTS, inputs)) | weights | {f"hook {k}": x for k, x in seen.items()}
        leaves = {name: x for name, x in leaves.items() if x.requires_grad}
        pairs = [(y, x.to(dtype)) for y, x in zip(outputs, self.cotangents)]
        starts, cotangents = zip(*(pairs if only is None else [pairs[STREAMS.index(only)]]))
        grads = torch.autograd.grad(starts, [*leaves.values()], cotangents, allow_unused=True)
        grads = (torch.empty(0) if x is None else x for x in grads)
        values = {k: x.detach() for k, x in (*seen.items(), *zip(STREAMS, outputs))}
        return values, dict(zip(leaves, grads))

    def check_bits(self, only=None, **reference):
        """The results, which must have the bits of the reference."""
        results, expected = self.results(only=only), self.results(only=only, **reference)
        assert [_differing(*pair) for pair in zip(results, expected)] == [[], []]
        return results


def _differing(actual, expected):
    """The names of the tensors with other bits."""
    assert actual.keys() == expected.keys()
    return [name for name, x in expected.items() if not _same_bits(actual[name], x)]


def _block_call(size, device, dtype, lengths=PROMPTS):
    """Each weight, sample and stream has its own values. The norm hardly changes an RMS of 1."""
    config, grid, length = SIZES[size]
    with torch.device("meta"):
        block = joint_block.KandinskyFusedBlock(**dict(zip(CONFIG, config)))
    weights = {}
    for seed, (name, x) in enumerate(sorted(block.state_dict().items()), 100):
        norm = name.endswith("norm.weight")
        rms = 0.3 if norm else 0.1 if x.ndim == 1 else x.shape[1] ** -0.5
        weights[name] = (_normal(x.shape, seed, "cpu", FP32, rms) + norm).to(device, dtype)
    block.load_state_dict(weights, assign=True)
    positions, times = row14._positions(grid, device), torch.arange(length, device=device)
    ropes = row14._video_table(positions), KandinskyAVRoPE().audio_table(times)
    counts = zip((len(ropes[0]), length, KEYS, KEYS), config[::3] * 2)
    shapes = [*((len(lengths), *x) for x in counts), *[(len(lengths), config[1])] * 2]
    inputs = [_normal(x, i, device, dtype, 1 + (i < 2)) for i, x in enumerate(shapes)]
    cotangents = [_normal(x.shape, 10 + i, device, dtype) for i, x in enumerate(inputs[:2])]
    angles = row14._video_angles(positions), row14._axis_angles(times, HEAD, 0.144)
    mask = row16._prompt_mask(lengths, device)
    return BlockCall(block.requires_grad_(), tuple(inputs), ropes, angles, mask, tuple(cotangents))


def _add_lora(block):
    """The adapters of row 25 with a nonzero B. Returns the names of their factors."""
    prefix = "visual_transformer_blocks.7."
    targets = [x.removeprefix(prefix) for x in target_names() if x.startswith(prefix)]
    add_lora(block, targets, rank=4, alpha=4)
    names = [f"{x}.lora_{y}.weight" for x in targets for y in "ab"]
    for seed, weight in enumerate(map(block.get_parameter, names), 200):
        weight.data = _normal(weight.shape, seed, weight.device, FP32, 0.1)
    return names


def _changed_streams(change):
    """The exchange gets other streams: ``change`` receives the index of the stream, the result of
    its text attention, and the state and the modulation that this attention received."""
    right, index = joint_block.text_attention_residual, itertools.count()

    def attend(x, params, *args, **kwargs):
        return change(next(index), right(x, params, *args, **kwargs), x, params)

    return mock.patch.object(joint_block, "text_attention_residual", attend)


@every_dtype
@every_device
@pytest.mark.parametrize("case", [PROMPTS, (300,), (KEYS, KEYS), "all True", "LoRA"], ids=str)
def test_matches_the_pinned_block(device, dtype, case):
    """The real paired block with the settings of the Lite config, and nothing in it replaced. An
    all-True mask must reach the text attention: on CUDA it selects another kernel in BF16."""
    reference = row14._pinned_module()  # its first import must not run in the ``meta`` context
    lengths = {"all True": (KEYS, KEYS), "LoRA": PROMPTS}.get(case, case)
    call = _block_call(device, device, dtype, lengths)
    if case == "all True":
        call = replace(call, mask=row16._keys_before(lengths, device))
    sizes = *SIZES[device][0][:3], HEAD, *SIZES[device][0][3:], HEAD
    flags = dict.fromkeys(("ca_rope", "cross_gates", "fix_modulation"), True)
    with torch.device("meta"):
        block = reference.Kandinsky6FusedTransformerDecoderBlock(*sizes, **flags)
    block.load_state_dict(dict(call.block.named_parameters()), assign=True)  # shared by both
    if case == "LoRA":
        assert _add_lora(call.block) == _add_lora(block)
    for layout in (lambda x: x, lambda x: x.mT.contiguous().mT):
        inputs = (*map(layout, call.inputs[:4]), *call.inputs[4:])
        values, grads = replace(call, inputs=inputs).check_bits(block=block)
        # Of the 12 parts 8 inputs, 4 contexts and 12 outputs, and both outputs of the block. The
        # gradients of the first 24, of the 6 inputs of the block and of its weights.
        assert len(values) == 26 and len(grads) == 24 + 6 + (48 if case == "LoRA" else 72)


@every_dtype
@every_stream
@every_device
def test_each_output_and_its_gradients(device, stream, dtype):
    """One output gets a gradient, so each direction of the exchange is graded alone. It must reach
    the inputs and weights that need it, and none of ``UNUSED``."""
    call, label = _block_call(device, device, dtype), f"{device} {stream} {dtype}"
    values, grads = call.check_bits(only=stream, steps=PINNED)
    names = [name for name in grads if not name.startswith("hook")]
    used = [name for name in names if not name.startswith(UNUSED[stream])]
    assert [name for name in names if grads[name].any()] == used

    expected, held = call.results(FORMULAS, only=stream), dtype == FP32
    for name, x in expected[0].items():
        row18._judge(f"{label} {name}", [values[name]], [x], "attention", held)
    count = sum(name in INPUTS for name in used)
    inputs, weights = (
        [[x[stream], *map(y.get, own)] for x, y in ((values, grads), expected)]
        for own in (used[:count], used[count:])
    )
    row16._judge_prompts(f"{label}, inputs", *inputs, held)  # padded text rows have no gradient
    row18._judge(f"{label}, weights", *weights, "attention", held)

    # A detached state, or context from the other stream, changes no value but cuts the only path.
    own = STREAMS.index(stream)
    for field, side in (("state", own), ("query_input", 1 - own)):

        def detached(i, out, *_):
            return out._replace(**{field: getattr(out, field).detach()}) if i == side else out

        with _changed_streams(detached):
            wrong, of_wrong = call.results(only=stream)
        assert _differing(wrong, values) == [] and not of_wrong[STREAMS[side]].any()

    # With the adapters, 16 of the 48 factors get no gradient, and no other weight has one.
    factors = _add_lora(call.block)
    adapted, grads = call.results(only=stream)
    trained = [name for name in factors if not name.startswith(UNUSED[stream])]
    weights = [name for name, _ in call.block.named_parameters() if name in grads]
    assert sorted(x for x in weights if grads[x].any()) == sorted(trained)
    assert not _same_bits(adapted[stream], values[stream]) and len(trained) == 48 - 16


@every_dtype
@every_device
@pytest.mark.parametrize("sizes", ["different", "equal"])
def test_wrong_assembly_fails_at_its_first_tensor(device, dtype, sizes):
    """Each wrong assembly must differ first at the named tensor of each stream, so all tensors
    before it have the right bits, and must miss the tier there."""
    call = _block_call("equal" if sizes == "equal" else device, device, dtype)
    (values, _), label = call.check_bits(steps=PINNED), f"{device} {dtype}"
    expected, _ = call.results(FORMULAS)
    for name in ("va_cross_attention.context", "av_cross_attention.context"):
        row18._judge(f"{label} {name}", [values[name]], [expected[name]])

    def fails(name, first, change=lambda i, out, *_: out, **changes):
        with _changed_streams(change):
            actual, _ = replace(call, **changes).results()
        pairs = [(k, STREAMS[k[0] == "a"], k, actual[k].cpu(), x.cpu()) for k, x in values.items()]
        report = compare_fixture([FixtureTensorPair(*pair) for pair in pairs])
        firsts = [report.first_mismatch_by_stream[stream].name for stream in STREAMS]
        streams = STREAMS if "dec_block" in first else ("va", "av")
        assert (name, firsts) == (name, [first.format(x) for x in streams])
        ratios = {x: _ratio(actual[x], expected[x], dtype, "attention") for x in firsts}
        row18._judge_wrong(f"{label} {name}", ratios)

    def late(i, out, x, params):
        return out._replace(query_input=row17._pinned_norm(out.state, *params[:2]))

    of_text, of_other = "{}_dec_block.cross_attention.", "{}_cross_attention."
    if sizes == "equal":
        exchanged = tuple(call.inputs[i] for i in (0, 1, 3, 2, 4, 5))
        fails("tables exchanged", "{}_dec_block.self_attention.out", ropes=call.ropes[::-1])
        fails("texts exchanged", of_text + "context", inputs=exchanged)
        return
    fails("K/V after the text attention", of_other + "context", late)
    fails("state before the residual", of_other + "in", lambda i, out, x, _: out._replace(state=x))
    fails("no mask", of_text + "out", mask=None)


def test_inputs_are_checked():
    """Each wrong input is rejected by the block or by one of its parts, and none changes a tensor
    of the caller. Not checked: None for a padded prompt, and time embeddings exchanged."""
    call = _block_call("cpu", "cpu", BF16)
    before, good = [x.clone() for x in call.inputs], call.arguments(call.inputs)

    def rejected(match, *changes):
        arguments = [*good]
        for i, x in changes:
            arguments[i] = x
        with pytest.raises(ValueError, match=match):
            call.block(*arguments)

    names = {0: "video", 1: "audio", 2: "text", 3: "text", 5: "table", 6: "table"}
    for i, x in ((i, good[i]) for i in names):
        for bad in ("x", x[0], x[:1], x[:, :0], x.half(), x.double(), x.int(), x.to("meta")):
            rejected(None, (i, bad))
        rejected(names[i], (i, None))
    for i in (0, 2, 5):  # the tensors of the other stream
        rejected(None, (i, good[i + 1]), (i + 1, good[i]))
    (t_v, t_a), mask = good[4], good[7]
    pairs = (t_v,), (t_v, None), (None, t_a), (t_v[:1], t_a), (t_v, t_a[:1]), (t_v, t_a[:, :-1])
    for bad in (None, t_v, *pairs):
        rejected("embedding|modulation|shift", (4, bad))
    for bad in (mask[:1], mask[:, :-1], mask.int(), mask.float(), mask[:, None, None], "x"):
        rejected("mask", (7, bad))
    with pytest.raises(TypeError, match="mask"):  # the caller cannot forget it
        call.block(*good[:-1])
    assert all(map(_same_bits, call.inputs, before))


def test_names_match_the_manifest():
    """All 32 blocks have these names and shapes. The norms and the modulation are FP32 in the file,
    so the block runs only after the cast."""
    component, prefix = load_lite_manifest().component("transformer"), "visual_transformer_blocks."
    tensors = [x for file in component.files.values() for x in (file.tensors or {}).items()]
    with torch.device("meta"):
        block = joint_block.KandinskyFusedBlock(**{x: component.config_expect[x] for x in CONFIG})
    expected = {}
    for name, x in block.state_dict().items():
        kind = "F32" if "norm." in name or "modulation." in name else "BF16", tuple(x.shape)
        expected |= {f"{prefix}{i}.{name}": kind for i in range(32)}
    assert {k: x for k, x in tensors if k.startswith(prefix)} == expected
    call = _block_call("cpu", "cpu", BF16)
    before, _ = call.results()
    for name, module in call.block.named_modules():
        if name.endswith(("norm", "modulation")):
            module.float()
    with pytest.raises(ValueError, match="must be torch.bfloat16"):
        call.block(*call.arguments(call.inputs))
    call.block.cast_to_pinned_precision()
    assert _differing(call.results()[0], before) == []


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=row18.needs_cuda)])
def test_cuda_run_records_its_kernels(device):
    """At the released size, two runs with equal bits for a padded and for a full prompt."""
    full = _block_call("released", device, BF16, (KEYS,))  # 51,840 video and 218 audio tokens
    padded = replace(full, mask=row16._keys_before((300,), device))
    kernels = ["flash", "mem_efficient", "flash", "mem_efficient", "flash", "flash"]
    for call, expected in ((padded, kernels), (full, ["flash"] * 6)):
        run = mock.Mock(results=lambda: [x for y in call.results() for x in y.values()])
        (first, second), _ = row14._repeated(run)
        assert first == second and first[:6] == expected
        assert sorted(first[6:]) == sorted(f"{name}_backward" for name in expected)
