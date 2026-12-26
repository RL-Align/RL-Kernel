# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Kandinsky 6.0 Lite audio self-attention (RFC #1209 row 15).

The audio stream has no code of its own, as in the pinned Diffusers: it is row 14's attention at
width 896 with row 13's 1-D table. So these tests qualify the two together, at the 88 and 218 tokens
of a 49-frame and a 121-frame clip, with row 14's references and rules for BF16.

Self-attention depends on position differences only, so its output cannot show that all positions
are shifted, and in BF16 hardly a small error of the frequency scale. The rotated Q and K before the
cast show both. Only the first three tests, the module and sublayer in FP32, and the pinned call
grade the scale; the other tests use the same table on both sides. Audio of different lengths in one
batch is not supported: the pinned block has no mask.
"""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.kandinsky.attention import (
    AttentionInputError,
    KandinskyAttention,
    self_attention_residual,
)
from rl_engine.models.kandinsky.av_rope import KandinskyAVRoPE, apply_rotary
from rl_engine.models.kandinsky.checkpoint import load_lite_manifest
from rl_engine.models.kandinsky.strict_cuda_profile import (
    LITE_STRICT_CUDA_PROFILE,
    QUALIFIED_CUDA_PROFILES,
    collect_cuda_runtime,
    validate_strict_cuda_runtime,
)
from rl_engine.models.kandinsky.time_modulation import KandinskyFusedBlockModulation
from tests.models.kandinsky.test_stream_mlp import (
    BF16,
    FP32,
    _judge,
    _judge_wrong,
    _normal,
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
    SAMPLES,
    Call,
    _attention,
    _axis_angles,
    _check_pinned_bits,
    _judge_call,
    _judge_operations,
    _judge_sublayer,
    _oracle_rotation,
    _output,
    _pinned_module,
    _positions,
    _reference,
    _repeated,
    _wrong_norm_axes,
    _wrong_steps,
)

pytestmark = pytest.mark.usefixtures("strict_when_cuda")

CONFIG = load_lite_manifest().component("transformer").config_expect
WIDTH, SCALE = 896, 0.144  # written out for the references; the first test compares the config
LENGTHS = (88, 218)
every_length = pytest.mark.parametrize("length", LENGTHS)
# Video latent rate over audio latent rate, latent frames over audio tokens, 0.144 in BF16.
WRONG_SCALES = (1 / SCALE, 6 / (44100 / 1024), 31 / 218, 0.1435546875, 0.1441)
# Video grids with as many tokens as the audio. The last frame is the "tail" of ``_positions``.
EQUAL_GRIDS = {88: (1, 4, 11), 218: (1, 1, 109)}


def _table(positions, scale=None):
    """The audio table of the default transformer tables, or with another frequency scale."""
    rope = KandinskyAVRoPE() if scale is None else KandinskyAVRoPE(audio_freqs_scaling=scale)
    return rope.audio_table(positions)


def _call(device, dtype, length, samples=SAMPLES):
    times = torch.arange(length, device=device)
    table, angles = _table(times), _axis_angles(times, HEAD, SCALE)
    hidden, cotangent = (_normal((samples, length, WIDTH), seed, device, dtype) for seed in (1, 9))
    module = _attention(WIDTH, device, dtype)
    return Call(module, (hidden,), (table, table), (angles, angles), cotangent)


def _wrong_tables(table):
    """Tables that the attention accepts, and that show at its output, in BF16 too."""
    positions = _positions(EQUAL_GRIDS[len(table)], table.device, tail=1)
    return {
        "not rotated": torch.eye(2, device=table.device).expand_as(table),
        "sine sign": table.mT,
        "time reversed": table.flip(0),
        "scale 1": _table(torch.arange(len(table), device=table.device), 1.0),
        "video table": KandinskyAVRoPE().video_table(positions),
    }


def _rotations(call):
    """Q and K of one run before and after the rotation, ``[B, T, heads, 64]``."""
    before, after, sdpa = [], [], F.scaled_dot_product_attention

    def attend(query, key, *args, **kwargs):
        after.extend(x.transpose(1, 2) for x in (query, key))
        return sdpa(query, key, *args, **kwargs)

    with mock.patch.object(F, "scaled_dot_product_attention", attend):
        _output(call, dict.fromkeys(NORMS, lambda _, args, y: before.append(y)))
    assert len(before) == len(after) == 2
    return dict(zip("QK", zip(before, after)))


# --- the frequency scale and the positions ------------------------------------------------------


@every_length
@every_device
def test_scale_at_the_rotated_qk(device, length):
    """The BF16 module's own Q and K, widened and rotated in FP32. In BF16 a scale of 0.1441 can
    meet the tier, so FP32 is graded, and rounding it once must give the bits of the module."""
    assert (WIDTH, SCALE) == (CONFIG["model_dim_a"], CONFIG["audio_freqs_scaling"])
    assert HEAD == sum(CONFIG["axes_dims_a"])
    call, times = _call(device, BF16, length), torch.arange(length, device=device)
    table = call.ropes[0]
    tables = _wrong_tables(table)
    tables |= {f"scale {scale:.6g}": _table(times, scale) for scale in WRONG_SCALES}
    tables |= {f"scale {x:+.0e}": _table(times, SCALE * (1 + x)) for x in (1e-6, -1e-6)}
    tables["one token late"] = _table(times + 1)
    tables["one token early"] = _table((times - 1).clamp(min=0))
    for name, (received, rotated) in _rotations(call).items():
        x, cotangent = received.float(), _normal(received.shape, 12, device, FP32)
        expected = _reference(lambda x: _oracle_rotation(x, call.angles[0]), [x], cotangent)

        def rotate(table):
            return _run(lambda x: apply_rotary(x, table), [x], cotangent)

        label, actual = f"rotated {name}, {device} {length}", rotate(table)
        _judge(label, actual, expected, "elementwise")
        for i, judgment in enumerate(("forward_accuracy", "gradient_accuracy")):
            wrong = {
                key: _ratio(rotate(bad)[i], expected[i], FP32, "elementwise", judgment)
                for key, bad in tables.items()
            }
            _judge_wrong(f"{label}, {judgment}", wrong)

        assert rotated.dtype == BF16 and _same_bits(actual[0].to(BF16), rotated)
        pairs = x.unflatten(-1, (-1, 1, 2))
        for terms in ((table * pairs).to(BF16).float(), table.to(BF16).float() * pairs):
            assert not _same_bits(terms.sum(-1).flatten(-2).to(BF16), rotated)


@every_device
def test_released_table_matches_fp64(device):
    """The angles, and the cosines and sines of these angles. It finds a shift of all positions; a
    scale error below about 1.2e-5 needs the test above."""
    times = torch.arange(218, device=device)
    rope, exact = KandinskyAVRoPE(), _axis_angles(times, HEAD, SCALE).to(device)
    angles, table = rope.audio_rope.angles_for(times), rope.audio_table(times)
    assert (angles.dtype, table.dtype, *table.shape) == (FP32, FP32, 218, 1, HEAD // 2, 2, 2)
    cos, sin = angles.double().cos(), angles.double().sin()
    turned = torch.stack([cos, -sin, sin, cos], -1).view(table.shape)
    _judge(f"angles, {device}", [angles], [exact], "elementwise")
    _judge(f"cos and sin, {device}", [table], [turned], "elementwise")
    assert _same_bits(_table(times[:88]), table[:88])

    scales = [KandinskyAVRoPE(audio_freqs_scaling=scale).audio_rope for scale in WRONG_SCALES]
    wrong = {f"scale {x.freqs_scaling:.6g}": x.angles_for(times) for x in scales}
    wrong["one token late"] = rope.audio_rope.angles_for(times + 1)
    wrong["one token early"] = rope.audio_rope.angles_for((times - 1).clamp(min=0))
    wrong["BF16"] = angles.to(BF16)
    ratios = {name: _ratio(x, exact, FP32, "elementwise") for name, x in wrong.items()}
    tables = {"sine sign": table.mT, "BF16 table": table.to(BF16)}
    ratios |= {name: _ratio(x, turned, FP32, "elementwise") for name, x in tables.items()}
    _judge_wrong(f"table, {device}", ratios)


@every_length
@every_device
def test_output_cannot_see_a_common_shift(device, length):
    """Records why the tests above are needed: with all positions shifted, the output and every
    gradient of the module meet the tier. With only Q or K shifted, the output misses it."""
    call = _call(device, FP32, length)
    expected, wrong = call.reference(), {}
    for shift in (1, 1000):
        table = _table(torch.arange(length, device=device) + shift)
        results = replace(call, ropes=(table, table)).results()
        _judge(f"all {shift} late, {device} {length}", results, expected, "attention")
        for side, ropes in (("Q", (table, call.ropes[1])), ("K", (call.ropes[0], table))):
            output = _output(call, ropes=ropes)
            wrong[f"{side} {shift} late"] = _ratio(output, expected[0], FP32, "attention")
    _judge_wrong(f"one side late, {device} {length}", wrong)


# --- the module, its operations and the sublayer ------------------------------------------------


@every_dtype
@every_length
@every_device
def test_module_and_sublayer_meet_the_fp32_tier(device, length, dtype):
    """The output and every gradient. In BF16 they are printed, and the bits are compared."""
    call = _call(device, dtype, length)
    tables = _wrong_tables(call.ropes[0]).items()
    wrong = {name: _output(call, ropes=(bad, bad)) for name, bad in tables}
    wrong |= {**_wrong_steps(call), **_wrong_norm_axes(call)}
    _judge_call(f"module, {device} {length} {dtype}", call, wrong)
    _check_pinned_bits(call)
    _judge_sublayer(f"sublayer, {device} {length} {dtype}", call)


@every_dtype
@every_length
@every_device
@pytest.mark.parametrize("case", ["independent", "unit-norms", "shift", "one-vector"])
def test_each_operation_meets_its_tier(device, length, dtype, case):
    """The cases of row 14's test, and what ``_judge_operations`` holds in each. ``one-vector`` is
    synthetic: some true gradients are near zero, so FP32 can miss too. The rotation is graded on
    the angles of its own table, as rule 1 of section 3 of the RFC does: at 218 tokens their FP32
    error alone can miss the gradient's tier. So any scale passes here."""
    call, shared = _call(device, dtype, length), _normal((SAMPLES, 1, WIDTH), 4, device, FP32)
    angles = KandinskyAVRoPE().audio_rope.angles_for(torch.arange(length)).double()
    call = replace(call, angles=(angles, angles))
    noise = _normal(call.inputs[0].shape, 1, device, FP32)
    if case == "unit-norms":
        for name in NORMS:
            call.module.get_submodule(name).weight.data.fill_(1.0)
    elif case == "shift":
        call = replace(call, inputs=((noise + 0.3 * shared).to(dtype),))
    elif case == "one-vector":
        cotangent = call.cotangent.float()
        cotangent = (cotangent - cotangent.mean(1, keepdim=True)).to(dtype)
        call = replace(call, inputs=((0.05 * noise + shared).to(dtype),), cotangent=cotangent)
    held = case != "one-vector" and (case != "shift" or dtype == FP32)
    label = f"{case}, {device} {length} {dtype}"
    _judge_operations(label, call, held, gradients=case == "unit-norms")
    _check_pinned_bits(call)


# --- next to a video stream ---------------------------------------------------------------------


@every_dtype
@every_length
@every_device
def test_streams_of_unequal_length(device, length, dtype):
    """The audio does not depend on the video, and the video table is rejected by its length. If
    both have as many tokens it is accepted, and only values show it: row 19 must compare them."""
    call, times = _call(device, dtype, length), torch.arange(length, device=device)
    alone = _output(call)
    for grid, tokens in (((2, 4, 6), 72), ((3, 4, 8), 128), (EQUAL_GRIDS[length], length)):
        pair = KandinskyAVRoPE().tables(_positions(grid, device, tail=grid[0]), times)
        video, audio = pair.video, pair.audio
        assert len(video) == tokens and _same_bits(audio, call.ropes[0])
        assert _same_bits(_output(call, ropes=(audio, audio)), alone)
        for ropes in ((video, video), (video, audio), (audio, video)) if tokens != length else ():
            with pytest.raises(AttentionInputError, match="rope"):
                _output(call, ropes=ropes)
    ratio = _ratio(_output(call, ropes=(video, video)), call.reference()[0], dtype, "attention")
    _judge_wrong(f"streams, {device} {length} {dtype}", {"video table": ratio})
    for rows in (1, length - 1, length + 1):  # one row would broadcast
        table = _table(torch.arange(rows, device=device))
        with pytest.raises(AttentionInputError, match="query_rope"):
            _output(call, ropes=(table, table))


@every_dtype
@every_device
@pytest.mark.parametrize("samples", [1, 2])
def test_matches_the_call_of_the_pinned_transformer(device, dtype, samples):
    """A transformer with the Lite config, but one block of each kind and a narrow video stream.
    Hooks take what its audio self-attention receives, the table included, its output, and the
    state after the residual. The gradients start at that state."""
    small = {"model_dim": 128, "ff_dim": 128, "ff_dim_a": 128, "in_text_dim": 8, "in_text_dim2": 8}
    small |= {"num_text_blocks": 1, "num_visual_blocks": 1, "time_dim": 32}
    config = {name: x for name, x in CONFIG.items() if name != "is_multimodal"}
    torch.manual_seed(0)
    model = _pinned_module().Kandinsky6Transformer3DModel(**{**config, **small})
    for name, child in model.named_children():  # the dtypes of ``from_pretrained``
        child.to(device, FP32 if "rope" in name else dtype)
    for head in (model.out_layer, model.audio_out_layer):
        head.modulation.to(FP32)
    block, native = model.visual_transformer_blocks[0], KandinskyAttention(WIDTH, HEAD)
    pinned = block.audio_dec_block.self_attention
    pinned.load_state_dict(_attention(WIDTH, device, dtype).state_dict())
    modulation = KandinskyFusedBlockModulation(128, 32, WIDTH, CONFIG["time_dim_a"], True, True)
    own = {name: x for name, x in block.named_parameters() if "modulation" in name}
    for module, weights in ((native, dict(pinned.named_parameters())), (modulation, own)):
        module.load_state_dict(weights, assign=True)  # both sides share the parameters
    leaves = [*pinned.parameters(), *block.audio_dec_block.visual_modulation.parameters()]

    seen, outputs = {}, []
    block.register_forward_pre_hook(lambda _, args: seen.update(x=args[1], t=args[4][1]))
    pinned.register_forward_pre_hook(
        lambda _, args, kwargs: seen.update(kwargs, hidden=args), with_kwargs=True
    )
    for module in (pinned, native):
        module.register_forward_hook(lambda _, args, y: outputs.append(y))
    block.audio_dec_block.cross_attention_norm.register_forward_pre_hook(
        lambda _, args: seen.update(state=args[0])
    )
    for length in (1, 2, *LENGTHS):
        for grid in ((3, 4, 6), (2, 8, 8)):
            outputs.clear()
            latent = _normal((samples, grid[0], 2 * grid[1], 2 * grid[2], 33), 41, device, dtype)
            audio = _normal((samples, length, CONFIG["in_audio_dim"]), 42, device, dtype)
            text, pooled = (_normal((samples, *x), 43, device, dtype) for x in ((5, 8), (8,)))
            time = torch.tensor([500.0, 20.0], device=device)[:samples]
            model(latent, text, pooled, time, audio_hidden_states=audio)
            assert {*seen} == {"x", "t", "hidden", "rotary_emb", "state"}  # no mask
            assert len(seen["hidden"]) == 1 and seen["t"].dtype == dtype

            times = torch.arange(length, device=device)
            video = tuple(torch.arange(size, device=device) for size in grid)
            table = KandinskyAVRoPE().tables(video, times).audio
            assert _same_bits(seen["rotary_emb"], table)
            assert _same_bits(seen["rotary_emb"], _table(times, 0.1441)) == (length == 1)

            def run(x, t):
                params = modulation.audio_modulation(t).self_attention
                return self_attention_residual(x, params, native, table).float()

            inputs, state = [seen["x"], seen["t"]], seen["state"]
            cotangent = _normal(state.shape, 44, device, FP32)
            grads = torch.autograd.grad(state, [*inputs, *leaves], cotangent)
            actual = _run(run, inputs, cotangent, leaves)
            same = list(map(_same_bits, [outputs[1], *actual], [outputs[0], state, *grads]))
            assert len(same) == 16 and all(same), (length, grid, same)
            assert all(x.any() for x in grads) or length == 1


# --- kernels ------------------------------------------------------------------------------------


@every_length
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=needs_cuda)])
def test_cuda_run_records_its_kernel(device, length):
    """Two runs with equal bits. The record of a GPU with a profile is validated."""
    profiles = {profile.qualified_sku: profile for profile in QUALIFIED_CUDA_PROFILES.profiles}
    profile = profiles.get(torch.cuda.get_device_name(0))
    if profile:
        validate_strict_cuda_runtime(collect_cuda_runtime(profile=profile), profile)
    names, _ = _repeated(_call(device, BF16, length))
    print(f"\n{length} tokens: {names}", end="")
    assert names == [["flash", "flash_backward"]] * 2
    assert "flash" in (profile or LITE_STRICT_CUDA_PROFILE).attention_kernels
