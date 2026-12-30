# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the patch layer and the interpolated position table (RFC #1539 row 07)."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.embedding import patch_position_embed as ops
from rl_engine.ops.rope import grid_rotary

BF16 = torch.bfloat16
_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
_DEVICES = ["cpu", pytest.param("cuda", marks=_needs_cuda)]


def _random(shape, scale, seed=0, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=generator) * scale).to(device, BF16)


def _patch_layer(images):
    """Patches, weight and bias of the released size; the output has an RMS near 1."""
    patches = _random((images, 256, 1536), 0.5, device="cuda")
    weight = _random((1024, 3, 2, 16, 16), 2 / 1536**0.5, 1, "cuda")
    return patches, weight, _random((1024,), 0.3, 2, "cuda")


def _within_fp32_reduction_tier(actual, reference):
    tier = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="reduction", dtype=torch.float32
    )
    limit = tier.atol + tier.rtol * reference.abs()
    return bool(((actual.double() - reference).abs() <= limit).all())


@_needs_cuda
def test_patch_embed(monkeypatch):
    patches, weight, bias = _patch_layer(2)
    reference = patches.double() @ weight.flatten(1).double().T + bias.double()
    assert 0.8 < reference.square().mean().sqrt() < 1.25

    def fp32_output():
        return ops.token_linear(patches, weight.flatten(1), bias, out_dtype=torch.float32)

    fp32 = fp32_output()
    assert _within_fp32_reduction_tier(fp32, reference)
    for factor in (0.0, 0.5, 1.1, math.nan):
        assert not _within_fp32_reduction_tier(fp32 * factor, reference)
    for layout in (torch.contiguous_format, torch.channels_last_3d):
        output = ops.patch_embed(patches, weight.contiguous(memory_format=layout), bias)
        assert output.dtype == BF16 and torch.equal(output, fp32.to(BF16))

    linear, options = ops.token_linear, []
    monkeypatch.setattr(
        ops, "token_linear", lambda *args, **kw: options.append(kw) or linear(*args, **kw)
    )
    ops.patch_embed(patches, weight, bias)
    assert options == [{"fixed_tile": True}]

    wrong_linears = {
        "bias dropped": lambda x, w, b, **kw: linear(x, w, None, **kw),
        "bias after the cast": lambda x, w, b, out_dtype=BF16, **kw: (linear(x, w, **kw) + b).to(
            out_dtype
        ),
    }
    for name, wrong in wrong_linears.items():
        monkeypatch.setattr(ops, "token_linear", wrong)
        assert not _within_fp32_reduction_tier(fp32_output(), reference), name
        assert not torch.equal(ops.patch_embed(patches, weight, bias), fp32.to(BF16)), name


def _round(x):
    """Round FP64 the way PyTorch forms a BF16 result: through FP32."""
    return x.to(torch.float32).to(BF16).double()


def _reference_positions(table, height, width, merge):
    """Bilinear interpolation with exact fractions, one patch at a time, in merge order."""
    side = math.isqrt(len(table))
    table = table.cpu().double()

    def neighbours(index, count):
        place = Fraction(index * (side - 1), max(count - 1, 1))
        low = int(place)
        return (low, 1 - (place - low)), (min(low + 1, side - 1), place - low)

    rows = []
    for top in range(0, height, merge):
        for left in range(0, width, merge):
            for row in range(top, top + merge):
                for column in range(left, left + merge):
                    total = torch.zeros(table.shape[1], dtype=torch.float64)
                    for y, weight_y in neighbours(row, height):
                        for x, weight_x in neighbours(column, width):
                            weight = _round(torch.tensor(float(weight_y * weight_x)).double())
                            total = _round(total + _round(table[y * side + x] * weight))
                    rows.append(total)
    return torch.stack(rows).to(BF16)


@pytest.mark.parametrize("device", _DEVICES)
def test_position_embed(monkeypatch, device):
    table = _random((48 * 48, 64), 0.2, device=device)
    grids = [(16, 16, 2), (8, 12, 2), (6, 9, 3)]
    upsampled = (1, 95, 1)
    references = {grid: _reference_positions(table, *grid) for grid in (*grids, upsampled)}

    def equal(grid):
        positions = ops.grid_position_embed(table, grid[:2], grid[2])
        assert positions.dtype == BF16 and positions.device == table.device
        return torch.equal(positions.cpu(), references[grid])

    assert all(map(equal, references))

    interpolate = ops._interpolate
    with monkeypatch.context() as patch:
        patch.setattr(ops, "_interpolate", lambda t, *a: interpolate(t.float(), *a).to(BF16))
        assert not any(map(equal, grids)), "weights kept in FP32"
    monkeypatch.setattr(ops, "merge_order", lambda values, merge: values.flatten(0, 1))
    assert not any(map(equal, grids)), "plain row order"


@_needs_cuda
def test_image_count(monkeypatch):
    patches, weight, bias = _patch_layer(48)
    table = _random((48 * 48, 1024), 0.2, 3, "cuda")
    cos, sin = grid_rotary.grid_rotary_table(
        grid_rotary.bf16_inverse_frequencies(32).cuda(), (16, 16)
    )

    def run(images):
        embedded = ops.patch_embed(images, weight, bias)
        summed = ops.patch_position_embed(images, weight, bias, table, (16, 16))
        rotated = grid_rotary.rotate_split_half(embedded.unflatten(-1, (16, 64)), cos, sin)
        return embedded, summed, rotated

    slices = [slice(i, i + 1) for i in (0, 20, 47)] + [slice(i, i + 3) for i in range(0, 48, 3)]
    parts = [(part, run(patches[part].clone())) for part in slices]

    def same_as_batch(output):
        batch = run(patches)[output]
        return all(torch.equal(batch[part], outputs[output]) for part, outputs in parts)

    assert all(map(same_as_batch, range(3)))
    embedded, summed, _ = run(patches)
    assert torch.equal(summed, embedded + ops.grid_position_embed(table, (16, 16)))
    in_fours = ops.patch_position_embed(patches, weight, bias, table, (16, 16), 4)
    assert torch.equal(in_fours, embedded + ops.grid_position_embed(table, (16, 16), 4))

    def continued(values, images):
        return torch.stack([values.roll(i, 0) for i in range(images)])

    add, rotate = ops._add, grid_rotary._rotate_fp32
    monkeypatch.setattr(ops, "_add", lambda e, p: add(e, continued(p, len(e))))
    monkeypatch.setattr(
        grid_rotary,
        "_rotate_fp32",
        lambda x, c, s: rotate(x, continued(c, len(x)), continued(s, len(x))),
    )
    assert not same_as_batch(1) and not same_as_batch(2), "positions that continue"


_ARGUMENTS = {
    "patches": torch.zeros(2, 8, 24, dtype=BF16),
    "weight": torch.zeros(4, 3, 2, 2, 2, dtype=BF16),
    "bias": torch.zeros(4, dtype=BF16),
    "table": torch.zeros(9, 4, dtype=BF16),
    "grid": (2, 4),
    "merge_size": 2,
}


def _zeros(*shape, **kwargs):
    return torch.zeros(shape, **{"dtype": BF16, **kwargs})


@pytest.mark.parametrize(
    "change, error, message",
    [
        ({}, ValueError, "must be on CUDA, got cpu"),
        ({"patches": _zeros(2, 8, 24, dtype=torch.float32)}, TypeError, "patches must be bfloat16"),
        ({"weight": _zeros(4, 3, 2, 2, 2, dtype=torch.float32)}, TypeError, "weight must be"),
        ({"bias": _zeros(4, dtype=torch.float32)}, TypeError, "bias must be bfloat16"),
        ({"bias": None}, TypeError, "bias must be bfloat16"),
        ({"table": _zeros(9, 4, dtype=torch.float32)}, TypeError, "table must be bfloat16"),
        ({"patches": _zeros(8, 24)}, ValueError, "patches must have 3 dimensions"),
        ({"patches": _zeros(0, 8, 24)}, ValueError, "patches must have 3 dimensions"),
        ({"weight": _zeros(4, 24)}, ValueError, "weight must have 5 dimensions"),
        ({"bias": _zeros(4, 1)}, ValueError, "bias must have 1 dimensions"),
        ({"bias": _zeros(3)}, ValueError, "a bias of 4, got 24 and 3"),
        ({"patches": _zeros(2, 8, 23)}, ValueError, "patches of 24 values"),
        ({"table": _zeros(8, 4)}, ValueError, "square"),
        ({"table": _zeros(9, 1)}, ValueError, "width"),
        ({"table": _zeros(9, 4, device="meta")}, ValueError, "one device"),
        ({"weight": _zeros(4, 3, 2, 2, 2, device="meta")}, ValueError, "one device"),
        ({"patches": _zeros(2, 4, 24)}, ValueError, "8 patches"),
        ({"grid": (1, 8)}, ValueError, "grid must be"),
        ({"grid": (2, 258)}, ValueError, "grid must be"),
        ({"grid": (0, 4)}, ValueError, "grid must be"),
        ({"grid": (1, 257), "merge_size": 1}, ValueError, "grid must be"),
        ({"grid": None}, ValueError, "grid must be"),
        ({"grid": (2, 2, 2)}, ValueError, "grid must be"),
        ({"grid": (2.0, 4)}, ValueError, "grid must be"),
        ({"grid": (True, 8), "merge_size": 1}, ValueError, "grid must be"),
        ({"merge_size": 0}, ValueError, "merge_size"),
        ({"merge_size": True}, ValueError, "merge_size"),
        ({"patches": _zeros(2, 8, 24, requires_grad=True)}, ValueError, "forward only"),
        ({"weight": _zeros(4, 3, 2, 2, 2, requires_grad=True)}, ValueError, "forward only"),
        ({"bias": _zeros(4, requires_grad=True)}, ValueError, "forward only"),
        ({"table": _zeros(9, 4, requires_grad=True)}, ValueError, "forward only"),
    ],
)
def test_rejects(change, error, message):
    operator = "(patch_position_embed|patch_embed|grid_position_embed)"
    with pytest.raises(error, match=f"^{operator}: .*{message}"):
        ops.patch_position_embed(**{**_ARGUMENTS, **change})


def test_parameters_under_no_grad():
    table = _zeros(9, 4, requires_grad=True)
    with torch.no_grad():
        assert ops.grid_position_embed(table, (2, 4)).shape == (8, 4)
