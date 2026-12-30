# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the interleaved mRoPE of a prefix and its suffix (RFC #1539 row 10)."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.rope import interleaved_mrope as ops

BF16 = torch.bfloat16
_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
_DEVICES = ["cpu", pytest.param("cuda", marks=_needs_cuda)]
# torch 2.13.0 can give inaccurate CPU cosines when its first call runs on several threads.
torch.zeros(1).cos()
_TABLE = {"theta": 5_000_000.0, "sections": (24, 20, 20)}
# Three images of 8 x 8 tokens between two boundary tokens each, 72 text and 16 query tokens.
_IMAGES = ((1, 8, 8), (67, 8, 8), (133, 8, 8))


def _random(shape, seed, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(device)


def _valid(cameras=(1, 1, 1), text=72, text_length=72, left=True):
    camera = torch.tensor(cameras, dtype=torch.bool).repeat_interleave(66)
    words = torch.arange(text_length) < text
    words = words.flip(0) if left else words
    return torch.cat([camera, words, torch.ones(16, dtype=torch.bool)])


def _reference_rotation(x, positions, frequency_dtype=BF16):
    """``x`` ``[B, H, S, 128]`` rotated by the pattern T H W ... of 60 channels, then T."""
    # The default frequencies of Transformers 4.57.3, formed in FP32.
    frequencies = 1.0 / (5e6 ** (torch.arange(0, 128, 2, dtype=torch.int64).float() / 128))
    frequencies = frequencies.to(frequency_dtype).float().to(x.device)
    axes = [("THW"[c % 3] if c < 60 else "T") for c in range(64)]
    angles = torch.stack([positions["THW".index(a)] for a in axes], -1).float() * frequencies
    angles = angles.double()  # the angles are rounded to FP32, everything after them is FP64
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]
    first, second = x.chunk(2, -1)
    return torch.cat([first * cos - second * sin, second * cos + first * sin], -1)


@pytest.mark.parametrize("heads", [32, 8])
@pytest.mark.parametrize("device", _DEVICES)
def test_rotation_accuracy(monkeypatch, device, heads):
    positions = torch.randint(0, 170, (3, 2, 51), generator=torch.Generator().manual_seed(0))
    positions = positions.to(device)
    x, cotangent = _random((2, heads, 51, 128), 1, device), _random((2, heads, 51, 128), 2, device)
    tiers = [
        resolve_tolerance(
            load_contract(), judgment=judgment, op_class="elementwise", dtype=torch.float32
        )
        for judgment in ("forward_accuracy", "gradient_accuracy")
    ]

    def reference(frequency_dtype):
        leaf = x.double().requires_grad_()
        output = _reference_rotation(leaf, positions, frequency_dtype)
        return output, torch.autograd.grad(output, leaf, cotangent.double())[0]

    def run(**kwargs):
        leaf = x.clone().requires_grad_()
        output = ops.rotate_interleaved_mrope(
            leaf, *ops.interleaved_mrope_table(positions, **_TABLE, **kwargs)
        )
        assert output.dtype == torch.float32 and output.shape == x.shape
        return output, torch.autograd.grad(output, leaf, cotangent)[0]

    def within(actual, expected):
        """Return the verdict of the forward and of the gradient."""
        return [
            bool(((a.double() - e).abs() <= tier.atol + tier.rtol * e.abs()).all())
            for a, e, tier in zip(actual, expected, tiers)
        ]

    expected, actual = reference(BF16), run()
    assert within(actual, expected) == [True, True]
    for factor in (0.0, 0.5, 1.1, math.nan):
        assert within([t * factor for t in actual], expected) == [False, False]
    fp32 = run(frequency_dtype=torch.float32)
    assert within(fp32, reference(torch.float32)) == [True, True]
    assert within(fp32, expected) == [False, False], "FP32 frequencies"

    angles, table, rotate = ops._angles, ops._table, ops._rotate_fp32
    wrong = {
        "chunked table": ("_axes", lambda sections: [0] * 24 + [1] * 20 + [2] * 20),
        "BF16 angles": ("_angles", lambda *a: angles(*a).to(BF16).float()),
        "BF16 cosine and sine": ("_table", lambda *a: [t.to(BF16).float() for t in table(*a)]),
        "sine sign": ("_rotate_fp32", lambda x, cos, sin: rotate(x, cos, -sin)),
    }
    for name, (function, replacement) in wrong.items():
        with monkeypatch.context() as patch:
            patch.setattr(ops, function, replacement)
            assert within(run(), expected) == [False, False], name


def _reference_positions(valid, images):
    """One token at a time; a token that is not valid keeps position 1."""
    batch, total = valid.shape
    starts = {start: (height, width) for start, height, width in images}
    positions = torch.ones(3, batch, total, dtype=torch.int64)
    following = []
    for b in range(batch):
        position = token = 0
        while token < total:
            if token in starts and valid[b, token]:
                height, width = starts[token]
                for row in range(height):
                    for column in range(width):
                        positions[:, b, token] = torch.tensor(
                            [position, position + row, position + column]
                        )
                        token += 1
                position += max(height, width)
            else:
                if valid[b, token]:
                    positions[:, b, token] = position
                    position += 1
                token += 1
        following.append(position)
    return positions, torch.tensor(following)


@pytest.mark.parametrize("device", _DEVICES)
def test_positions(device):
    random_text = _valid()
    random_text[198:270] = torch.rand(72, generator=torch.Generator().manual_seed(3)) < 0.5
    cameras_missing = [_valid(c, 50) for c in ((0, 1, 1), (1, 0, 1), (1, 1, 0))]
    prefix = torch.stack(
        [
            _valid(),
            _valid((1, 0, 1), 60),
            _valid((0, 0, 0), 5),
            _valid((0, 1, 1), 40, left=False),
            _valid((1, 1, 0), 0),
            random_text,
            *cameras_missing,
        ]
    )
    wide = torch.ones(3, 45, dtype=torch.bool)  # images that are not square, one of one row
    wide[1, 2:26] = False
    wide[2, 30:42], wide[2, :2] = False, False
    cases = [(prefix, _IMAGES), (wide, ((30, 6, 2), (2, 4, 6), (42, 1, 3)))]
    for valid, images in cases:
        positions, following = ops.mrope_prefix_positions(valid.to(device), images)
        expected = _reference_positions(valid, images)
        assert positions.dtype == following.dtype == torch.int64
        assert torch.equal(positions.cpu(), expected[0])
        assert torch.equal(following.cpu(), expected[1])
        for tokens in (1, 51):
            suffix = ops.mrope_next_positions(following, tokens)
            assert suffix.dtype == torch.int64 and suffix.device == following.device
            counted = expected[1][:, None] + torch.arange(tokens)
            assert torch.equal(suffix.cpu(), counted.expand(3, -1, -1))
    # Neither 286, which counts padding, nor the number of valid tokens.
    once = (zip((1, 67, 133), (8, 8, 8), (8, 8, 8)), (image for image in _IMAGES))
    for images in (_IMAGES, *once):
        following = ops.mrope_prefix_positions(prefix.to(device), images)[1]
        assert following[:3].tolist() == [118, 96, 21]


def _run(valid, x, cotangent):
    """Positions, table, rotation and input gradient of a prefix and 51 more tokens."""
    prefix, following = ops.mrope_prefix_positions(valid, _IMAGES)
    positions = torch.cat([prefix, ops.mrope_next_positions(following, 51)], -1)
    return _rotate(positions, x, cotangent)


def _rotate(positions, x, cotangent):
    cos, sin = ops.interleaved_mrope_table(positions, **_TABLE)
    leaf = x.detach().requires_grad_()
    output = ops.rotate_interleaved_mrope(leaf, cos, sin)
    return positions, cos, sin, output.detach(), torch.autograd.grad(output, leaf, cotangent)[0]


def _batch(device, batch=16):
    generator = torch.Generator().manual_seed(4)
    cameras = torch.rand(batch, 3, generator=generator) < 0.6
    lengths = torch.randint(0, 73, (batch,), generator=generator)
    valid = torch.stack([_valid(c.tolist(), int(n)) for c, n in zip(cameras, lengths)])
    x, cotangent = (_random((batch, 4, 337, 128), seed, device) for seed in (5, 6))
    return valid.to(device), x, cotangent


def _pick(results, index, tokens=slice(None)):
    """Select samples and tokens of the outputs of ``_run``."""
    positions, cos, sin, output, gradient = results
    return (
        positions[:, index, tokens],
        cos[index, tokens],
        sin[index, tokens],
        output[index, :, tokens],
        gradient[index, :, tokens],
    )


def _equal(actual, expected):
    return all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))


@pytest.mark.parametrize(
    "shape", ["batch", "suffix", "text length", "layout", "default dtype", "autocast"]
)
@pytest.mark.parametrize("device", _DEVICES)
def test_bits(device, shape):
    valid, x, cotangent = _batch(device)
    full = _run(valid, x, cotangent)
    if shape == "batch":
        for size in range(1, 17):
            part = slice(16 - size, 16)
            assert _equal(_run(valid[part], x[part], cotangent[part]), _pick(full, part)), size
        changed = full[0].clone()
        changed[1, 7, 300] += 1
        differs = _rotate(changed, x, cotangent)[3] != full[3]
        assert differs.any((1, 3)).nonzero().tolist() == [[7, 300]]
    elif shape == "suffix":
        tokens = slice(286, None)
        suffix = _rotate(full[0][..., tokens], x[:, :, tokens], cotangent[:, :, tokens])
        assert _equal(suffix, _pick(full, slice(None), tokens))
    elif shape == "text length":
        # 72 text tokens with the first 12 padded, against 60 text tokens without padding.
        keep = torch.cat([torch.arange(198), torch.arange(210, 286)]).to(device)
        long = _valid((1, 0, 1), 60).to(device)[None]
        positions, following = ops.mrope_prefix_positions(long, _IMAGES)
        short_positions, short_following = ops.mrope_prefix_positions(long[:, keep], _IMAGES)
        assert torch.equal(following, short_following)
        valid_tokens = long[0, keep]
        assert torch.equal(
            positions[..., keep][..., valid_tokens], short_positions[..., valid_tokens]
        )
    elif shape == "layout":
        # The norms give [B, S, H, D]; the caller passes a transposed view.
        views = [t.transpose(1, 2).contiguous().transpose(1, 2) for t in (x, cotangent)]
        assert not views[0].is_contiguous()
        assert _equal(_run(valid, *views), full)
    elif shape == "default dtype":
        previous = torch.get_default_dtype()
        torch.set_default_dtype(BF16)
        try:
            assert _equal(_run(valid, x, cotangent), full)
        finally:
            torch.set_default_dtype(previous)
    else:
        with torch.autocast(device, dtype=BF16):
            assert _equal(_run(valid, x, cotangent), full)


@pytest.mark.parametrize("name", ["positions", "next positions", "table", "rotation"])
@pytest.mark.parametrize("device", _DEVICES)
def test_compiled(device, name):
    valid, x, cotangent = _batch(device, 2)
    positions, cos, sin = _run(valid, x, cotangent)[:3]
    function, argument = {
        "positions": (lambda v: ops.mrope_prefix_positions(v, _IMAGES), valid),
        "next positions": (lambda n: ops.mrope_next_positions(n, 51), positions[0, :, 0]),
        "table": (lambda p: ops.interleaved_mrope_table(p, **_TABLE), positions),
        "rotation": (lambda x: ops.rotate_interleaved_mrope(x, cos, sin), x),
    }[name]

    def followed(argument):
        output = function(argument)
        outputs = output if isinstance(output, tuple) else (output,)
        return [t.float() * 1.7 for t in outputs]

    def stacked(output):
        return list(output) if isinstance(output, (tuple, list)) else [output]

    nested = {"nested_graph_breaks": True}
    if not hasattr(torch._dynamo.config, *nested):
        nested = {}
    with torch._dynamo.config.patch(nested):
        for tested in (followed, function):
            try:
                compiled = torch.compile(tested)(argument)
            except torch._dynamo.exc.BackendCompilerFailed:
                pytest.skip("torch.compile cannot build code here")
            assert _equal(stacked(compiled), stacked(tested(argument)))


_VALID = torch.ones(2, 12, dtype=torch.bool)
_PARTLY = _VALID.clone()
_PARTLY[1, 3] = False
_EMPTY_SAMPLE = _VALID.clone()
_EMPTY_SAMPLE[1] = False
_POSITIONS = torch.zeros(3, 2, 5, dtype=torch.int64)
_X, _COS = torch.zeros(2, 4, 5, 8), torch.zeros(2, 5, 8)
_PREFIX, _NEXT = "mrope_prefix_positions", "mrope_next_positions"
_MAKE, _TURN = "interleaved_mrope_table", "rotate_interleaved_mrope"


def _table_case(error, message, positions=_POSITIONS, **kwargs):
    return (_MAKE, (positions,), {**_TABLE, **kwargs}, error, message)


@pytest.mark.parametrize(
    "function, arguments, kwargs, error, message",
    [
        (_PREFIX, (_VALID.long(), ()), {}, TypeError, "valid must be bool"),
        (_PREFIX, (_VALID[0], ()), {}, ValueError, "valid must have shape"),
        (_PREFIX, (_VALID[None], ()), {}, ValueError, "valid must have shape"),
        (_PREFIX, (_VALID[:0], ()), {}, ValueError, "valid must have shape"),
        (_PREFIX, (_VALID[:, :0], ()), {}, ValueError, "valid must have shape"),
        (_PREFIX, (_VALID, ((1, 2),)), {}, ValueError, "images must hold"),
        (_PREFIX, (_VALID, ((1.0, 2, 2),)), {}, ValueError, "images must hold"),
        (_PREFIX, (_VALID, ((-1, 2, 2),)), {}, ValueError, "images must hold"),
        (_PREFIX, (_VALID, ((1, 0, 2),)), {}, ValueError, "images must hold"),
        (_PREFIX, (_VALID, ((1, 2, 0),)), {}, ValueError, "images must hold"),
        (_PREFIX, (_VALID, ((9, 2, 2),)), {}, ValueError, "inside the prefix"),
        (_PREFIX, (_VALID, ((4, 2, 2), (1, 2, 2))), {}, ValueError, "overlap"),
        (_PREFIX, (_PARTLY, ((2, 2, 2), (6, 2, 2))), {}, ValueError, "valid as a whole"),
        (_PREFIX, (_EMPTY_SAMPLE, ()), {}, ValueError, "needs a valid token"),
        (_NEXT, (torch.zeros(2), 5), {}, TypeError, "next_position must be int64"),
        (_NEXT, (_POSITIONS[0], 5), {}, ValueError, "next_position must have"),
        (_NEXT, (_POSITIONS[0, 0], 0), {}, ValueError, "tokens"),
        (_NEXT, (_POSITIONS[0, 0], -1), {}, ValueError, "tokens"),
        (_NEXT, (_POSITIONS[0, 0], 5.0), {}, ValueError, "tokens"),
        (_NEXT, (_POSITIONS[0, 0], True), {}, ValueError, "tokens"),
        _table_case(TypeError, "positions must be int", _POSITIONS.float()),
        _table_case(TypeError, "positions must be int", _POSITIONS.bool()),
        _table_case(ValueError, "positions must have shape", _POSITIONS[0]),
        _table_case(ValueError, "positions must have shape", _POSITIONS[:2]),
        _table_case(ValueError, "positions must have shape", _POSITIONS[..., :0]),
        _table_case(ValueError, "theta", theta=0.0),
        _table_case(ValueError, "theta", theta=-1.0),
        _table_case(ValueError, "theta", theta=math.nan),
        _table_case(ValueError, "theta", theta=math.inf),
        _table_case(ValueError, "theta", theta=1e39),
        _table_case(ValueError, "theta", theta=True),
        _table_case(ValueError, "theta", theta=None),
        _table_case(ValueError, "sections", sections=(24, 40)),
        _table_case(ValueError, "sections", sections=(64, -1, 1)),
        _table_case(ValueError, "sections", sections=(24.0, 20, 20)),
        _table_case(ValueError, "sections", sections=(0, 0, 0)),
        _table_case(ValueError, "sections", sections=(0, 32, 32)),
        _table_case(ValueError, "sections", sections=(24, 4, 36)),
        _table_case(ValueError, "sections", sections=(24, 36, 4)),
        _table_case(ValueError, "sections", sections=None),
        _table_case(TypeError, "frequency_dtype", frequency_dtype=torch.float64),
        _table_case(TypeError, "frequency_dtype", frequency_dtype=None),
        (_TURN, (_X.to(BF16), _COS, _COS), {}, TypeError, "x must be float32"),
        (_TURN, (_X, _COS.to(BF16), _COS), {}, TypeError, "cos must be float32"),
        (_TURN, (_X, _COS, _COS.double()), {}, TypeError, "sin must be float32"),
        (_TURN, (_X[0], _COS, _COS), {}, ValueError, "x must have 4 dimensions"),
        (_TURN, (_X, _COS[0], _COS), {}, ValueError, "cos must have 3 dimensions"),
        (_TURN, (_X, _COS[:1], _COS), {}, ValueError, "cos and sin must have shape"),
        (_TURN, (_X, _COS, _COS[:, :1]), {}, ValueError, "cos and sin must have shape"),
        (_TURN, (_X, _COS[..., :4], _COS[..., :4]), {}, ValueError, "cos and sin must have shape"),
        (_TURN, (_X[..., :7], _COS[..., :7], _COS[..., :7]), {}, ValueError, "even"),
        (_TURN, (_X, _COS.to("meta"), _COS), {}, ValueError, "one device"),
        (_TURN, (_X, _COS, _COS.to("meta")), {}, ValueError, "one device"),
    ],
)
def test_rejected_inputs(function, arguments, kwargs, error, message):
    with pytest.raises(error, match=f"{function}: .*{message}"):
        getattr(ops, function)(*arguments, **kwargs)
