# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the BF16 rotary table of a 2D grid and its rotation (RFC #1539 row 07)."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.embedding import patch_position_embed
from rl_engine.ops.rope import grid_rotary as ops
from rl_engine.reference.gemm.wan_token_linear import wan_token_linear_reference_fp32

BF16 = torch.bfloat16
_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
_DEVICES = ["cpu", pytest.param("cuda", marks=_needs_cuda)]


def _round(x):
    """Round FP64 the way PyTorch forms a BF16 result: through FP32."""
    return x.to(torch.float32).to(BF16).double()


def _frequencies(dim, theta):
    return torch.tensor([theta ** (-k / dim) for k in range(0, dim, 2)], dtype=torch.float64)


def _random(shape, seed, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(device, BF16)


def test_inverse_frequencies():
    pinned = [
        1.0,
        0.5625,
        0.31640625,
        0.177734375,
        0.10009765625,
        0.05615234375,
        0.03173828125,
        0.017822265625,
        0.010009765625,
        0.005615234375,
        0.0031585693359375,
        0.00177764892578125,
        0.00099945068359375,
        0.000560760498046875,
        0.000316619873046875,
        0.0001773834228515625,
    ]
    assert ops.bf16_inverse_frequencies(32).tolist() == pinned
    for dim, theta in ((32, 10000.0), (128, 5e6), (2, 0.5), (32, 2**64)):
        actual = ops.bf16_inverse_frequencies(dim, theta)
        assert actual.dtype == BF16
        assert torch.equal(actual.double(), _round(_frequencies(dim, theta)))


def _reference_table(height, width, merge=2):
    """Cosine and sine from FP64, rounded at the four points, one patch at a time."""
    frequencies = _round(_frequencies(32, 10000.0))
    rows = []
    for top in range(0, height, merge):
        for left in range(0, width, merge):
            for row in range(top, top + merge):
                for column in range(left, left + merge):
                    rows.append(torch.cat([row * frequencies, column * frequencies] * 2))
    angles = _round(torch.stack(rows))
    return _round(angles.cos()).to(BF16), _round(angles.sin()).to(BF16)


@pytest.mark.parametrize("device", _DEVICES)
def test_table(monkeypatch, device):
    grids = [(16, 16, 2), (8, 12, 2), (6, 9, 3)]
    largest = (1, 256, 1)
    references = {grid: _reference_table(*grid) for grid in (*grids, largest)}
    frequencies = ops.bf16_inverse_frequencies(32).to(device)

    def equal(grid):
        table = ops.grid_rotary_table(frequencies, grid[:2], grid[2])
        assert all(t.dtype == BF16 and t.device == frequencies.device for t in table)
        return all(torch.equal(t.cpu(), r) for t, r in zip(table, references[grid]))

    assert all(map(equal, references))

    table, merge_order = ops._table, ops.merge_order
    fp32 = _frequencies(32, 10000.0).float().to(device)
    wrong = {
        "FP32 frequency table": ("_table", lambda _, *a: [t.to(BF16) for t in table(fp32, *a)]),
        "FP32 angles": ("_table", lambda f, *a: [t.to(BF16) for t in table(f.float(), *a)]),
        "plain row order": ("merge_order", lambda values, merge: values.flatten(0, 1)),
        "h and w swapped": (
            "merge_order",
            lambda values, merge: merge_order(values.flip(-1), merge),
        ),
    }
    for name, (function, replacement) in wrong.items():
        with monkeypatch.context() as patch:
            patch.setattr(ops, function, replacement)
            assert not any(map(equal, grids)), name


@pytest.mark.parametrize("device", _DEVICES)
def test_rotation(monkeypatch, device):
    x = _random((2, 96, 4, 64), 0, device)
    cos, sin = (t.to(device) for t in _reference_table(8, 12))
    first, second = x.double().chunk(2, -1)
    c, s = (t.double()[:, None, :32] for t in (cos, sin))
    reference = torch.cat([first * c - second * s, second * c + first * s], -1)
    tier = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="elementwise", dtype=torch.float32
    )

    def within_tier(actual):
        limit = tier.atol + tier.rtol * reference.abs()
        return bool(((actual.double() - reference).abs() <= limit).all())

    fp32 = ops._rotate_fp32(x, cos, sin)
    output = ops.rotate_split_half(x, cos, sin)
    assert within_tier(fp32)
    assert output.dtype == BF16 and output.is_contiguous() and torch.equal(output, fp32.to(BF16))
    for factor in (0.0, 0.5, 1.1, math.nan):
        assert not within_tier(fp32 * factor)

    def bf16_products(x, cos, sin):
        first, second = x.chunk(2, -1)
        return (x * cos[:, None] + torch.cat([-second, first], -1) * sin[:, None]).float()

    def adjacent_pairs(x, cos, sin):
        swapped = torch.stack([-x[..., 1::2], x[..., ::2]], -1).flatten(-2)
        return x.float() * cos[:, None].float() + swapped.float() * sin[:, None].float()

    rotate = ops._rotate_fp32
    for wrong in (bf16_products, adjacent_pairs, lambda x, c, s: rotate(x, c, -s)):
        monkeypatch.setattr(ops, "_rotate_fp32", wrong)
        assert not within_tier(ops._rotate_fp32(x, cos, sin))
        assert not torch.equal(ops.rotate_split_half(x, cos, sin), fp32.to(BF16))


@pytest.mark.parametrize("name", ["frequencies", "positions", "sum", "table", "rotation"])
@pytest.mark.parametrize("device", _DEVICES)
def test_compiled(monkeypatch, device, name):
    """``torch.compile`` drops a BF16 rounding that is followed by an FP32 operation."""
    if device == "cpu":  # the kernel needs CUDA
        monkeypatch.setattr(
            patch_position_embed,
            "patch_embed",
            torch.compiler.disable(
                lambda p, w, b: wan_token_linear_reference_fp32(p, w.flatten(1), b).to(BF16)
            ),
        )
    patches = _random((2, 100, 96), 1, device)[:, :96]  # a view that is not contiguous
    weight, bias = _random((64, 3, 2, 4, 4), 2), _random((64,), 3)
    positions, x = _random((48 * 48, 64), 4), _random((2, 96, 4, 64), 5)
    grid = (8, 12)
    function, *arguments = {
        "frequencies": (ops.bf16_inverse_frequencies, 32),
        "positions": (patch_position_embed.grid_position_embed, positions, grid),
        "sum": (patch_position_embed.patch_position_embed, patches, weight, bias, positions, grid),
        "table": (ops.grid_rotary_table, ops.bf16_inverse_frequencies(32), grid),
        "rotation": (ops.rotate_split_half, x, *_reference_table(*grid)),
    }[name]
    arguments = [a.to(device) if isinstance(a, torch.Tensor) else a for a in arguments]

    def followed(*arguments):
        output = function(*arguments)
        outputs = output if isinstance(output, tuple) else (output,)
        return [t.float() * 1.7 for t in outputs]

    def stacked(output):
        return torch.stack(tuple(output)) if isinstance(output, (tuple, list)) else output

    # By default the breaks inside the operator hide a missing guard on its last sum.
    nested = {"nested_graph_breaks": True}
    if not hasattr(torch._dynamo.config, *nested):
        nested = {}
    with torch._dynamo.config.patch(nested):
        for tested in (followed, function):
            try:
                compiled = torch.compile(tested)(*arguments)
            except torch._dynamo.exc.BackendCompilerFailed:
                pytest.skip("torch.compile cannot build code here")
            assert torch.equal(stacked(compiled), stacked(tested(*arguments)))


def _zeros(*shape, **kwargs):
    return torch.zeros(shape, **{"dtype": BF16, **kwargs})


_X, _COS = _zeros(2, 8, 4, 16), _zeros(8, 16)


@pytest.mark.parametrize(
    "function, arguments, error, message",
    [
        ("bf16_inverse_frequencies", (31,), ValueError, "dim"),
        ("bf16_inverse_frequencies", (0,), ValueError, "dim"),
        ("bf16_inverse_frequencies", (32.0,), ValueError, "dim"),
        ("bf16_inverse_frequencies", (32, 1e-40), ValueError, "theta"),
        ("bf16_inverse_frequencies", (32, math.inf), ValueError, "theta"),
        ("bf16_inverse_frequencies", (32, math.nan), ValueError, "theta"),
        ("bf16_inverse_frequencies", (32, 1e39), ValueError, "theta"),
        ("bf16_inverse_frequencies", (32, True), ValueError, "theta"),
        ("bf16_inverse_frequencies", (32, None), ValueError, "theta"),
        ("grid_rotary_table", (torch.zeros(4), (2, 4)), TypeError, "inv_freq must be bfloat16"),
        ("grid_rotary_table", (_zeros(1, 4), (2, 4)), ValueError, "inv_freq must have 1"),
        ("grid_rotary_table", (_zeros(4, requires_grad=True), (2, 4)), ValueError, "forward only"),
        ("grid_rotary_table", (_zeros(4), (3, 4)), ValueError, "grid must be"),
        ("grid_rotary_table", (_zeros(4), (0, 4)), ValueError, "grid must be"),
        ("rotate_split_half", (_X.float(), _COS, _COS), TypeError, "x must be bfloat16"),
        ("rotate_split_half", (_X, _COS.float(), _COS), TypeError, "cos must be bfloat16"),
        ("rotate_split_half", (_X, _COS, _COS.float()), TypeError, "sin must be bfloat16"),
        ("rotate_split_half", (_X[0], _COS, _COS), ValueError, "x must have 4 dimensions"),
        ("rotate_split_half", (_X, _COS[:1], _COS), ValueError, "cos and sin must have shape"),
        ("rotate_split_half", (_X, _COS, _COS[:, :1]), ValueError, "cos and sin must have shape"),
        ("rotate_split_half", (_X[..., :15], _COS[:, :15], _COS[:, :15]), ValueError, "even"),
        ("rotate_split_half", (_X, _COS, _COS.to("meta")), ValueError, "one device"),
        (
            "rotate_split_half",
            (_zeros(2, 8, 4, 16, requires_grad=True), _COS, _COS),
            ValueError,
            "forward only",
        ),
    ],
)
def test_rejects(function, arguments, error, message):
    with pytest.raises(error, match=f"{function}: .*{message}"):
        getattr(ops, function)(*arguments)
