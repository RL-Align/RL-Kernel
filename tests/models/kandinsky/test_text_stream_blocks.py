# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Kandinsky 6.0 Lite text path of both streams (RFC #1209 row 44).

References from the formulas grade the state of each stream after its first text block, its final
state and every gradient. In BF16 the roundings of a whole path add up, so its ratios are only
printed and its bits are compared with the pinned operators. The rotations are graded on the FP32
angles of row 13's table, and ``test_text_table`` grades these angles. One test needs Diffusers at
the pinned commit. ``-s`` shows the ratios (see ``test_stream_mlp``).

Each sample has its own text, length and time embedding. The token states are random, because the
Qwen encoder is not here.
"""

from __future__ import annotations

from functools import partial
from itertools import product
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.kandinsky.attention import AttentionInputError, record_attention_kernels
from rl_engine.models.kandinsky.av_rope import KandinskyRoPE1D, RoPEError
from rl_engine.models.kandinsky.checkpoint import load_lite_manifest
from rl_engine.models.kandinsky.lora_target_map import LORA_TARGETS
from rl_engine.models.kandinsky.schedule import (
    KANDINSKY_LITE_EULER_CONFIG,
    StaticShiftEulerSchedule,
)
from rl_engine.models.kandinsky.strict_cuda_profile import LITE_STRICT_CUDA_PROFILE
from rl_engine.models.kandinsky.text_streams import KandinskyTextStreams
from rl_engine.models.kandinsky.time_modulation import (
    KandinskyTimeModulation,
    KandinskyTimeModulationOutput,
)
from tests.models.kandinsky.test_stream_mlp import (
    BF16,
    FP32,
    _changed,
    _judge,
    _judge_wrong,
    _normal,
    _oracle_norm,
    _oracle_residual,
    _oracle_sublayer,
    _pinned_operators,
    _ratio,
    _run,
    _same_bits,
    every_device,
    every_dtype,
    every_stream,
)
from tests.models.kandinsky.test_video_self_attention import (
    HEAD,
    Call,
    _axis_angles,
    _check_pinned_bits,
    _judge_operations,
    _operations,
    _oracle_linear,
    _pinned_module,
    _reference,
)

pytestmark = pytest.mark.usefixtures("strict_when_cuda")

STREAMS = ("video", "audio")
CONFIG = load_lite_manifest().component("transformer").config_expect
NAMES = ("model_dim", "time_dim", "ff_dim", "model_dim_a", "time_dim_a", "ff_dim_a")
SMALL = {"in_text_dim": 192, **dict(zip(NAMES, (256, 64, 512, 128, 64, 256)))}
RELEASED = {"in_text_dim": 3584, **{name: CONFIG[name] for name in NAMES}}
SIZES = {"cpu": SMALL, "cuda": RELEASED}
TOKENS = {"cpu": 48, "cuda": 1024}
# The valid tokens of the positive and of the negative prompts, which run in calls of their own.
LENGTHS = {"cpu": ((40, 9), (5, 31)), "cuda": ((700, 60), (25, 1000))}


# --- fixtures -----------------------------------------------------------------------------------


def _random(build, device, dtype):
    """``build()`` with random weights and biases of about released size. The norm weights go from
    0.4 to 1.3: with 1 the LayerNorm would hardly change the text, and a skipped one not show."""
    with torch.device("meta"):
        module, weights = build(), {}
    for seed, (name, x) in enumerate(sorted(module.state_dict().items()), 100):
        weight = _normal(x.shape, seed, "cpu", FP32, x.shape[1] ** -0.5 if x.ndim == 2 else 0.05)
        if name.endswith("norm.weight"):
            uniform = torch.rand(x.shape, generator=torch.Generator().manual_seed(seed))
            weight = 0.4 + 0.9 * uniform
        weights[name] = weight.to(device, dtype)
    module.load_state_dict(weights, assign=True)
    return module.requires_grad_()


def _streams(device, dtype):
    return _random(partial(KandinskyTextStreams, **SIZES[device]), device, dtype)


def _time_modulation(device, dtype):
    sizes = [SIZES[device][x] for x in ("model_dim", "time_dim", "model_dim_a", "time_dim_a")]
    return _random(partial(KandinskyTimeModulation, *sizes), device, dtype)


def _prompt(device, dtype, lengths, seed=1, tokens=None):
    """The token states, the time embeddings of both streams and the mask of one call."""
    samples, tokens = len(lengths), tokens or TOKENS[device]
    widths = (SIZES[device][name] for name in ("time_dim", "time_dim_a"))
    text = _normal((samples, tokens, SIZES[device]["in_text_dim"]), seed, device, dtype)
    times = [_normal((samples, w), seed + i, device, dtype) for i, w in enumerate(widths, 1)]
    mask = torch.arange(tokens, device=device) < torch.tensor(lengths, device=device)[:, None]
    return text, KandinskyTimeModulationOutput(*times), mask


def _part(module, stream, name):
    return module.get_submodule(f"{stream}_text_{name}")


def _blocks(module, stream):
    return _part(module, stream, "transformer_blocks")


def _weights(module, stream):
    return {name: x for name, x in module.named_parameters() if name.startswith(f"{stream}_")}


def _states(module, stream, text, times, mask):
    """``[2, B, L, width]``: the state of a stream after its first block and the final one."""
    first, block = [], _blocks(module, stream)[0]
    hook = block.register_forward_hook(lambda _, args, y: first.append(y))
    try:
        final = getattr(module(text, times, mask=mask), stream)
    finally:
        hook.remove()
    return torch.stack([*first, final])


# --- references ---------------------------------------------------------------------------------


def _attention_call(block, hidden, cotangent, mask):
    """The attention of a text block for the references of row 14, with a table of our own."""
    rope, positions = KandinskyRoPE1D(HEAD), torch.arange(hidden.shape[1], device=hidden.device)
    table, angles = rope(positions), rope.angles_for(positions).double()
    return Call(block.attn, (hidden,), (table, table), (angles, angles), cotangent, mask)


def _oracle_layer_norm(x, weight, bias):
    zero = x.new_zeros(1, x.shape[-1])
    return _oracle_norm(x, zero, zero) * weight + bias


def _oracle_modulation(t, weight, bias):
    return _oracle_linear(t * torch.sigmoid(t), weight, bias)


def _oracle_block(call, t, x, modulation, attention, mlp):
    values = _oracle_modulation(t, *modulation).chunk(6, -1)
    out = call.oracle(_oracle_norm(x, *values[:2]), *attention)
    return _oracle_sublayer(_oracle_residual(x, out, values[2]), *values[3:], *mlp)


def _pinned_block(call, t, x, modulation, attention, mlp):
    """``Kandinsky6TransformerEncoderBlock`` at ef7ba9b2: its operators, order and dtypes."""
    values = F.linear(F.silu(t), *modulation).chunk(6, -1)
    shift, scale, gate = (value[:, None].float() for value in values[:3])
    hidden = F.layer_norm(x.float(), x.shape[-1:], eps=1e-5) * (scale + 1.0) + shift
    x = (x.float() + gate * call.pinned(hidden.to(x.dtype), *attention).float()).to(x.dtype)
    return _pinned_operators(x, *values[3:], *mlp)


def _path(module, stream, mask, pinned=False):
    """``_states`` as a function of the text, the time embedding and the weights of the stream, from
    the formulas or with the pinned operators."""
    names, blocks = [*_weights(module, stream)], _blocks(module, stream)

    def run(text, t, *weights):
        def of(name):
            named = zip(names, weights, strict=True)
            return [x for key, x in named if key.startswith(f"{stream}_text_{name}.")]

        norm, states = of("embeddings.norm"), []
        x = (F.linear if pinned else _oracle_linear)(text, *of("embeddings.in_layer"))
        x = F.layer_norm(x, x.shape[-1:], *norm) if pinned else _oracle_layer_norm(x, *norm)
        for i, block in enumerate(blocks):
            parts = ("text_modulation", "attn", "feed_forward")
            own = [of(f"transformer_blocks.{i}.{part}") for part in parts]
            call = _attention_call(block, x, x, mask)
            x = (_pinned_block if pinned else _oracle_block)(call, t, x, *own)
            states.append(x)
        return torch.stack(states)

    return run


# --- each operation and the table ---------------------------------------------------------------


@every_dtype
@every_stream
@every_device
def test_projection_and_modulation_meet_the_tier(device, stream, dtype):
    """The projection, its LayerNorm and the modulation, each on what it received. The other
    operations are in ``test_full_prompt_alone_and_in_a_batch``."""
    module, (text, times, _) = _streams(device, dtype), _prompt(device, dtype, LENGTHS[device][0])
    embeddings, block = _part(module, stream, "embeddings"), _blocks(module, stream)[0]
    for name, part, oracle, x in (
        ("projection", embeddings.in_layer, _oracle_linear, text),
        ("LayerNorm", embeddings.norm, _oracle_layer_norm, embeddings.in_layer(text)),
        ("modulation", block.text_modulation, _oracle_modulation, getattr(times, stream)),
    ):
        weights, cotangent = [*part.parameters()], _normal(part(x).shape, 9, device, dtype)
        actual = _run(part, [x], cotangent, weights)
        expected = _reference(oracle, [x, *weights], cotangent)
        _judge(f"{name}, {device} {stream} {dtype}", actual, expected)


@every_device
def test_text_table(device):
    """What each block receives for 1,024 tokens: the angles against FP64, then the cosines and
    sines of these angles. The ratios of the states cannot show a shift of all positions, because
    self-attention depends on position differences only."""
    module, tables = _streams(device, FP32), []
    for block in [x for s in STREAMS for x in _blocks(module, s)]:
        block.register_forward_pre_hook(lambda _, args: tables.append(args[2]))
    text, times, _ = _prompt(device, FP32, (1024,), tokens=1024)
    module(text, times, mask=None)
    table, positions = tables[0], torch.arange(1024, device=device)
    assert len(tables) == 4 and all(_same_bits(x, table) for x in tables)

    def turned(angles):
        cos, sin = angles.cos(), angles.sin()
        return torch.stack([cos, -sin, sin, cos], -1).view(-1, 1, HEAD // 2, 2, 2)

    angles, exact = KandinskyRoPE1D(HEAD).angles_for(positions), _axis_angles(positions, HEAD)
    exact, expected = exact.to(device), turned(angles.double())
    _judge(f"angles, {device}", [angles], [exact], "elementwise")
    _judge(f"cos and sin, {device}", [table], [expected], "elementwise")


# --- the path -----------------------------------------------------------------------------------


def _judge_path(label, module, stream, text, times, mask):
    """One call: two runs with equal bits, their kernels, the tier and the pinned bits. Returns the
    states and their reference. The path is no single operation, so its tier is an extra check:
    printed in BF16, held in FP32. Without padding the true Q and K gradients are small, and the
    FP32 kernel can miss it for them. There they are printed, and the math kernel is held."""
    weights, inputs = _weights(module, stream), [text, getattr(times, stream)]

    def native(text, t):
        return _states(module, stream, text, times._replace(**{stream: t}), mask)

    cotangent, runs = _normal(native(*inputs).shape, 9, text.device, text.dtype), []
    for _ in range(2):
        with record_attention_kernels() as kernels:
            runs.append(_run(native, inputs, cotangent, weights.values()))
        if text.is_cuda:
            kernel = "flash" if mask is None and text.dtype == BF16 else "mem_efficient"
            assert kernels == [kernel] * 4 + [f"{kernel}_backward"] * 2
            assert kernel in LITE_STRICT_CUDA_PROFILE.attention_kernels
    everything = [*inputs, *weights.values()]
    expected = _reference(_path(module, stream, mask), everything, cotangent)
    assert len(expected) == 1 + 34 and all(x.any() for x in expected)
    held, full = text.dtype == FP32, mask is None or bool(mask.all())
    _judge(label, runs[0], expected, "attention", held and not full)
    if held and full:
        _judge(f"{label}, states", runs[0][:1], expected[:1], "attention")
        with sdpa_kernel(SDPBackend.MATH):
            math = _run(native, inputs, cotangent, weights.values())
        _judge(f"{label}, math kernel", math, expected, "attention")
    pinned = _run(_path(module, stream, mask, pinned=True), everything, cotangent)
    for run in runs:
        same = dict(zip(["states", "text", "time", *weights], map(_same_bits, run, pinned)))
        assert all(same.values()), same
    return runs[0][0], expected[0]


@every_dtype
@every_stream
@every_device
@pytest.mark.parametrize("prompt", ["positive", "negative"])
def test_text_states_meet_the_tier(device, stream, dtype, prompt):
    """The wrong variants must show at the state after the first block, at the valid tokens."""
    module, label = _streams(device, dtype), f"{prompt} prompts, {device} {stream} {dtype}"
    prompts = [_prompt(device, dtype, x, seed) for x, seed in zip(LENGTHS[device], (1, 11))]
    own, other = prompts if prompt == "positive" else prompts[::-1]
    text, times, mask = own
    _, expected = _judge_path(label, module, stream, *own)

    calls = {
        "no mask": (text, times, None),
        "mask of the first sample": (text, times, mask[[0, 0]]),
        "time embedding of the other stream": (text, type(times)(*reversed(times)), mask),
        "the other prompt": other,
    }
    with torch.no_grad():
        wrong = {name: _states(module, stream, *call) for name, call in calls.items()}
        with mock.patch.object(_part(module, stream, "embeddings"), "norm", torch.nn.Identity()):
            wrong["no LayerNorm"] = _states(module, stream, *own)
    reference = expected[0][mask]
    ratios = {k: _ratio(y[0][mask], reference, dtype, "attention") for k, y in wrong.items()}
    _judge_wrong(label, ratios)


@every_dtype
@every_stream
@every_device
def test_states_follow_the_timestep(device, stream, dtype):
    """Two steps of the 50-step schedule, the closest pair. No call changes a later one, and a
    caller that keeps the states of an earlier step, or a part of the path, is wrong."""
    module, conditioning = _streams(device, dtype), _time_modulation(device, dtype)
    text, _, mask = _prompt(device, dtype, LENGTHS[device][0])
    steps = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50, device=device).timesteps
    assert steps[0] == 1000 and steps.diff().abs().argmin() == 0
    pooled, weights = _normal((2, 768), 8, device, dtype), [*_weights(module, stream).values()]
    with torch.no_grad():
        times = [conditioning(step.expand(2), pooled) for step in steps[:2]]
        old_t, t = (getattr(both, stream) for both in times)
        old, new, again = (_states(module, stream, text, times[i], mask) for i in (0, 1, 0))
        for states, own in ((old, old_t), (new, t), (again, old_t)):
            pinned = _path(module, stream, mask, pinned=True)(text, own, *weights)
            assert _same_bits(states, pinned)
    expected = _reference(_path(module, stream, mask), [text, t, *weights], new)[0][1]
    ratios = {"kept states": _ratio(old[1], expected, dtype, "attention")}
    _judge_wrong(f"timesteps, {device} {stream} {dtype}", ratios)


@every_dtype
@every_stream
@every_device
def test_full_prompt_alone_and_in_a_batch(device, stream, dtype):
    """A prompt without padding: (A) alone without a mask, (B) alone with a mask that is all True,
    (C) next to another full one without a mask, (D) next to a short one with a mask. In BF16 a mask
    takes another kernel, and two samples give other matrix sizes. So the bits of the prompt can
    change, which is printed. In each case, the operations of row 14 are graded with the table and
    the mask; as there, the Q, K and V gradients of the BF16 attention are only printed. Those of C
    and D are then graded for each prompt, and held with norm weights of 1."""
    module, tokens, alone, calls = _streams(device, dtype), TOKENS[device], None, {}
    text, times, mask = _prompt(device, dtype, (tokens, tokens // 8))
    for name, samples, mask in (("A", 1, None), ("B", 1, mask[:1]), ("C", 2, None), ("D", 2, mask)):
        label = f"full prompt {name}, {device} {stream} {dtype}"
        inputs = text[:samples], type(times)(*(x[:samples] for x in times))
        states, _ = _judge_path(label, module, stream, *inputs, mask)
        hidden, cotangent = (_normal(states[1].shape, seed, device, dtype) for seed in (5, 6))
        call = _attention_call(_blocks(module, stream)[0], hidden, cotangent, mask)
        _judge_operations(label, call)
        _check_pinned_bits(call)
        calls[name] = call

        with torch.no_grad():
            projected = _part(module, stream, "embeddings")(inputs[0])
        results = {"projection": projected[0], "final state": states[1, 0]}
        alone = alone or results
        for part, x in results.items():
            ratio = _ratio(x, alone[part], dtype, "attention")
            changed = _changed(x, alone[part])
            print(f"\n{label}, {part}: {changed:.1%} differ from A, {ratio:.3g}", end="")

    # Each prompt with its valid keys only: the zeros of the padded ones would lower the RMS.
    for held, (name, short) in product((False, True), (("C", tokens), ("D", tokens // 8))):
        call = calls[name]
        for norm in (call.module.query_norm, call.module.key_norm) if held else ():
            norm.weight.data.fill_(1.0)
        results = _operations(call)["attention"][:2]
        for i, length in enumerate((tokens, short)):
            own = ([*(x[i] for x in y[:2]), *(x[i, :length] for x in y[2:])] for y in results)
            label = f"full prompt {name}, {device} {stream} {dtype}, {length} keys"
            _judge(f"{label}, norms of 1: {held}", *own, "attention", held)


# --- the pinned code ----------------------------------------------------------------------------


@every_dtype
@every_device
@pytest.mark.parametrize("samples", [1, 2])
def test_matches_the_pinned_transformer(device, dtype, samples):
    """The real transformer with one paired block. Hooks take the text states that this block
    receives. The gradients are those of the text, of the pooled embedding, and of all weights that
    the time embeddings and the text states use."""
    config = {name: x for name, x in CONFIG.items() if name != "is_multimodal"}
    config |= {**SIZES[device], "num_visual_blocks": 1}
    model = _pinned_module().Kandinsky6Transformer3DModel(**config)
    native, conditioning = modules = _streams(device, dtype), _time_modulation(device, dtype)
    given = {name: x for module in modules for name, x in module.state_dict().items()}
    assert len(given) == 64 + 16
    assert not model.load_state_dict(given, strict=False).unexpected_keys
    for name, x in model.named_parameters():  # the dtypes of ``from_pretrained``
        keep = {*name.split(".")} & {*model._keep_in_fp32_modules}
        x.data = x.data.to(device, FP32 if keep else dtype)
    for name, x in [*model.named_buffers()]:  # the tables stay FP32
        owner, _, name = name.rpartition(".")
        setattr(model.get_submodule(owner), name, x.to(device))
    shared = {name: x for name, x in model.named_parameters() if name in given}
    for module in modules:
        module.load_state_dict({name: shared[name] for name in module.state_dict()}, assign=True)

    received, tokens = [], TOKENS[device]
    paired = model.visual_transformer_blocks[0]
    paired.register_forward_pre_hook(lambda _, args: received.append(args))
    text, _, padding = _prompt(device, dtype, (tokens // 2, tokens // 8)[:samples])
    pooled, latent = (_normal((samples, *x), 43, device, dtype) for x in ((768,), (1, 2, 2, 33)))

    def pinned(text, pooled):
        model(latent, text, pooled, time, encoder_attention_mask=mask)
        return torch.cat([x.flatten() for x in received.pop()[2:4]])

    def ours(text, pooled):
        states = native(text, conditioning(time, pooled), mask=mask)
        return torch.cat([x.flatten() for x in states])

    size = samples * tokens * (config["model_dim"] + config["model_dim_a"])
    cotangent = _normal((size,), 44, device, dtype)
    for mask, step, transposed in product((None, padding), (1000.0, 995.93), (False, True)):
        time = torch.tensor([step, 20.0], device=device)[:samples]
        inputs = [text.mT.contiguous().mT if transposed else text, pooled]
        results = [_run(run, inputs, cotangent, shared.values()) for run in (ours, pinned)]
        same = dict(zip(["states", "text", "pooled", *shared], map(_same_bits, *results)))
        assert all(same.values()), (step, transposed, same)


# --- names and wrong inputs ---------------------------------------------------------------------


def test_names_match_the_manifest():
    """All text tensors of the checkpoint. None of them is a target of the LoRA."""
    files = load_lite_manifest().component("transformer").files.values()
    tensors = {name: x[1] for file in files for name, x in (file.tensors or {}).items()}
    pinned = {name: x for name, x in tensors.items() if name[5:].startswith("_text_")}
    with torch.device("meta"):
        module = KandinskyTextStreams(**RELEASED, num_text_blocks=CONFIG["num_text_blocks"])
    assert len(pinned) == 64 and sum(CONFIG["axes_dims"]) == sum(CONFIG["axes_dims_a"]) == HEAD
    assert {name: tuple(x.shape) for name, x in module.state_dict().items()} == pinned
    assert not any(LORA_TARGETS.fullmatch(name) for name, _ in module.named_modules())


def test_inputs_are_checked():
    """Each wrong input is rejected before anything runs."""
    module, ran = _streams("cpu", BF16), []
    text, times, mask = _prompt("cpu", BF16, (40, 9))

    def rejected(match, text=text, times=times, mask=mask, module=module):
        for part in [*module.modules()][1:]:
            part.register_forward_pre_hook(lambda part, args: ran.append(part))
        with pytest.raises(AttentionInputError, match=match):
            module(text, times, mask=mask)
        assert not ran

    wrong = [text[0], text[None], text[..., :-1], text[:, :0], text.int(), "x", None]
    for x in (*wrong, text.float()):
        rejected("^text must be|time_embeddings.video must be torch.float32", text=x)
    rejected("^time_embeddings must be", times=tuple(times))
    for stream, t in times._asdict().items():
        # One time embedding for two samples would broadcast.
        for x in (t[:1], t[0], t[:, :1], t[:, None], t.float(), t.to("meta"), None):
            rejected(f"^time_embeddings.{stream} must be", times=times._replace(**{stream: x}))
    wrong = [mask[:1], mask[:, :1], mask[0], mask[:, None, None], mask.int(), mask.to(BF16)]
    for x in (*wrong, mask.to("meta"), "x"):
        rejected("^mask must be", mask=x)
    for kept in ([False, True], [True, False]):
        rejected("^mask must keep", mask=mask & torch.tensor(kept)[:, None])
    with pytest.raises(TypeError, match="mask"):  # a forgotten mask is not "no mask"
        module(text, times)
    for name, weight in module.state_dict().items():
        # A tensor that was not loaded, or not cast: the file has FP32 weights for the projection,
        # the norms and the modulation, and the pinned loader makes them BF16.
        for bad in (weight.to("meta"), weight.float()):
            broken = _streams("cpu", BF16)
            broken.load_state_dict({**broken.state_dict(), name: bad}, assign=True)
            rejected(f"^{name} must be", module=broken)
    with pytest.raises(RoPEError, match="2048"):
        module(*_prompt("cpu", BF16, (1, 2), tokens=2049)[:2], mask=None)
    assert {*ran} == {module.text_rope}
    assert module(text, times, mask=mask).video.shape == (2, 48, 256)
    with pytest.raises(ValueError, match="must be a positive integer"):
        KandinskyTextStreams(**SMALL, num_text_blocks=0)
