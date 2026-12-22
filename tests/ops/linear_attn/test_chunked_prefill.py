# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Task 24 against the independent packed sequence entry point from task 20."""

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn.chunked_prefill import chunked_gdn_prefill
from rl_engine.reference.linear_attn import gated_delta_rule_sequence

CONTRACT = GDNContract(1, 2, 8, 6, scale=8**-0.5)


def _inputs(dtype=torch.float32, storage=torch.float32):
    rng = torch.Generator().manual_seed(642)

    def rand(*shape, kind=dtype):
        return (0.2 * torch.randn(shape, generator=rng)).to(kind).requires_grad_()

    return [
        rand(8, 28),
        rand(8, 2),
        rand(8, 2),
        rand(2, kind=torch.float32),
        rand(2, kind=torch.float32),
        rand(4, 2, 6, 8, kind=storage),
    ]


def _same(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


@pytest.mark.parametrize("size", [1, 3, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16])
def test_valid_prefixes_and_unused_slots(size, dtype, storage):
    inputs = _inputs(dtype, storage)
    slots = torch.tensor([2, 1, 0], dtype=torch.int32)
    expected, bank = gated_delta_rule_sequence(
        *inputs, slots, torch.tensor([0, 5, 5, 8]), contract=CONTRACT
    )
    padded = []
    valid = torch.tensor([0, 1, 2, 3, 4, 8, 9, 10])
    for value in inputs[:3]:
        rows = value.new_full((12, value.size(1)), torch.nan)
        padded.append(rows.index_copy(0, valid, value))
    original = inputs[-1].detach().clone()
    actual = chunked_gdn_prefill(
        *padded,
        *inputs[3:],
        slots,
        torch.tensor([0, 6, 8, 12]),
        contract=CONTRACT,
        chunk_size=size,
        valid_lengths=(5, 0, 3),
    )
    _same(actual.output[valid], expected)
    assert torch.count_nonzero(actual.output[[5, 6, 7, 11]]) == 0
    _same(actual.state, bank)
    _same(inputs[-1], original)
    assert actual.state.data_ptr() != inputs[-1].data_ptr()


@pytest.mark.parametrize("recompute", [False, True])
def test_two_calls_carry_the_state_and_gradients(recompute):
    inputs = _inputs()
    slots = torch.tensor([0])
    expected, bank = gated_delta_rule_sequence(
        *inputs, slots, torch.tensor([0, 8]), contract=CONTRACT
    )
    gradients = torch.autograd.grad(expected.sum() + bank.sum(), inputs)
    current = inputs[-1]
    pieces = []
    for start, end in [(0, 3), (3, 8)]:
        rows = [tensor[start:end] for tensor in inputs[:3]]
        result = chunked_gdn_prefill(
            *rows,
            *inputs[3:5],
            current,
            slots,
            torch.tensor([0, end - start]),
            contract=CONTRACT,
            chunk_size=2,
            checkpoint_chunks=recompute,
        )
        pieces.append(result.output)
        current = result.state
    actual = torch.cat(pieces)
    _same(actual, expected)
    _same(current, bank)
    observed = torch.autograd.grad(actual.sum() + current.sum(), inputs)
    for got, want in zip(observed, gradients, strict=True):
        _same(got, want)


@pytest.mark.parametrize("count", [0, 8])
def test_no_valid_rows(count):
    inputs = _inputs()
    rows = [tensor[:count] for tensor in inputs[:3]]
    result = chunked_gdn_prefill(
        *rows,
        *inputs[3:],
        torch.tensor([0]),
        torch.tensor([0, count]),
        valid_lengths=(0,),
        contract=CONTRACT,
    )
    assert result.output.shape == (count, 2, 6)
    assert not result.output.count_nonzero()
    _same(result.state, inputs[-1])
    assert result.state.data_ptr() != inputs[-1].data_ptr()
    (result.output.sum() + result.state.sum()).backward()
    _same(inputs[-1].grad, torch.ones_like(inputs[-1]))
    assert not inputs[0].grad.count_nonzero()


@pytest.mark.parametrize(
    "options",
    [
        {"chunk_size": 0},
        {"chunk_size": True},
        {"valid_lengths": (9,)},
        {"valid_lengths": ()},
        {"valid_lengths": (-1,)},
        {"valid_lengths": (True,)},
    ],
)
def test_invalid_layout(options):
    with pytest.raises(ValueError, match="chunk_size|valid_lengths"):
        chunked_gdn_prefill(
            *_inputs(), torch.tensor([0]), torch.tensor([0, 8]), contract=CONTRACT, **options
        )
