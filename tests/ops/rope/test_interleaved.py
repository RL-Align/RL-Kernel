# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch
from torch import Tensor

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.rope.interleaved import interleaved_rope
from rl_engine.validation.common.batch_invariance import (
    RowwiseCase,
    bits_equal,
    differing_after_chunk_reorder_pad,
    differing_after_restride,
    differing_between_runs,
    differing_in_batch,
    differing_with_special_values,
)

WIDTH, THETA = 64, 6e6
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]


def _make_rows(rows: int, heads: int, channels: int, seed: int, device: str) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(rows, heads, channels, generator=generator)
    return values.to(device, torch.bfloat16)


def _make_positions(rows: int, device: str) -> Tensor:
    """Up to the longest context of the model, 262,144 tokens."""
    return (torch.arange(rows, device=device) * 7919 + 3) % 262144


def _eager_rotate(rows: Tensor, positions: Tensor) -> Tensor:
    """``_rotate`` of the released model before its rounding."""
    exponents = torch.arange(0, WIDTH, 2, device=rows.device, dtype=torch.float32)
    phase = positions[:, None, None].float() * THETA ** (-exponents / WIDTH)
    first, second = rows.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = phase.cos(), phase.sin()
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


def _rotate(rows: Tensor, positions: Tensor, halves: bool = True) -> Tensor:
    return interleaved_rope(rows, positions, width=WIDTH, theta=THETA, halves=halves)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("heads, channels", [(16, 192), (1, 64)])  # query, key
def test_released_form(heads: int, channels: int, device: str) -> None:
    """The bits of the released model, forward and backward. The other channels are copied."""
    rows = _make_rows(512, heads, channels, 1, device).requires_grad_()
    grad = _make_rows(512, heads, channels, 2, device)
    positions = _make_positions(512, device)
    rotated = _rotate(rows, positions)
    kept = channels - WIDTH
    eager = torch.cat(
        (rows[..., :kept], _eager_rotate(rows[..., kept:], positions).to(torch.bfloat16)), dim=-1
    )
    assert bits_equal(rotated, eager)
    assert bits_equal(*(torch.autograd.grad(output, rows, grad)[0] for output in (rotated, eager)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_accuracy(dtype: str, device: str) -> None:
    """Both output orders against FP64 with the FP32 angles, also before the rounding."""
    rows = _make_rows(512, 16, WIDTH, 1, device).to(getattr(torch, dtype)).requires_grad_()
    grad = _make_rows(512, 16, WIDTH, 2, device).to(rows.dtype)
    positions = _make_positions(512, device)
    exponents = torch.arange(0, WIDTH, 2, device=device, dtype=torch.float32)
    phase = (positions[:, None, None].float() * THETA ** (-exponents / WIDTH)).double()
    wide = rows.detach().double().requires_grad_()
    turned = torch.view_as_complex(wide.unflatten(-1, (-1, 2))) * torch.polar(
        torch.ones_like(phase), phase
    )
    pairs = torch.view_as_real(turned).flatten(-2)
    for halves in (True, False):
        reference = torch.cat((turned.real, turned.imag), dim=-1) if halves else pairs
        rotated = _rotate(rows, positions, halves)
        gradients = (
            torch.autograd.grad(rotated, rows, grad)[0],
            torch.autograd.grad(reference, wide, grad.double(), retain_graph=True)[0],
        )
        for judgment, actual, expected in (
            ("forward_accuracy", rotated, reference),
            ("gradient_accuracy", *gradients),
        ):
            limit = resolve_tolerance(
                load_contract(), judgment=judgment, op_class="elementwise", dtype=dtype
            )
            torch.testing.assert_close(actual.double(), expected, atol=limit.atol, rtol=limit.rtol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("heads, channels", [(16, 192), (1, 64)])
def test_rows(heads: int, channels: int, device: str) -> None:
    """A token at a position has the same bits in decode, a verify tile, prefill and training."""

    def run(inputs: list[Tensor]) -> list[Tensor]:
        rows, grad, positions = inputs
        rows = rows.detach().requires_grad_()
        rotated = _rotate(rows, positions)
        return [rotated.detach(), *torch.autograd.grad(rotated, rows, grad)]

    case = RowwiseCase(
        name="interleaved_rope",
        output_names=("output", "gradient"),
        run=run,
        make_rows=lambda m, seed: [
            _make_rows(m, heads, channels, seed, device),
            _make_rows(m, heads, channels, seed + 1, device),
            _make_positions(m, device),
        ],
    )
    for m in (1, 8, 17, 256, 2048):
        assert differing_in_batch(case, m) == []
    for check in (
        differing_after_chunk_reorder_pad,
        differing_after_restride,
        differing_between_runs,
        differing_with_special_values,
    ):
        assert check(case, 256) == []


@pytest.mark.parametrize("device", DEVICES)
def test_angles(device: str) -> None:
    """The usual ``1 / theta ** x`` and a table in BF16 give other bits."""
    rows, positions = _make_rows(512, 16, WIDTH, 1, device), _make_positions(512, device)
    rotated = _rotate(rows, positions)
    exponents = torch.arange(0, WIDTH, 2, device=device, dtype=torch.float32) / WIDTH
    first, second = rows.float().unflatten(-1, (-1, 2)).unbind(-1)
    for frequencies, table in (
        (1 / THETA**exponents, torch.float32),
        (THETA**-exponents, torch.bfloat16),
    ):
        angles = positions[:, None, None].float() * frequencies
        cos, sin = angles.cos().to(table).float(), angles.sin().to(table).float()
        other = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
        assert not torch.equal(rotated, other.to(torch.bfloat16))
