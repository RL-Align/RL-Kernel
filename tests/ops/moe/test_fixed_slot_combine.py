# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Test slot restoration and FP32 rounding independently of physical row order."""

from __future__ import annotations

import pytest
import torch

from rl_engine.reference.moe.fixed_slot_combine import PyTorchFixedSlotCombineOp
from rl_engine.runtime.registry import kernel_registry


@pytest.fixture(params=("pytorch_cpu", "pytorch_gpu", "triton_gpu"))
def implementation(request):
    """Run every numerical case on real backends without substituting a fallback."""
    if request.param == "pytorch_cpu":
        op = kernel_registry.get_op("fixed_slot_combine", "cpu")
        assert isinstance(op, PyTorchFixedSlotCombineOp)
        return op, "cpu"
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm GPU")
    if request.param == "pytorch_gpu":
        return PyTorchFixedSlotCombineOp(), "cuda"
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.moe.fixed_slot_combine import TritonFixedSlotCombineOp

    return TritonFixedSlotCombineOp(), "cuda"


def _expected(logical_slots: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """Reduce the original [tokens, 8, hidden] tensor without using any row map."""
    level = logical_slots.float() * gates.unsqueeze(-1)
    while level.size(1) > 1:
        level = level[:, 0::2] + level[:, 1::2]
    return level[:, 0].to(logical_slots.dtype)


def _assert_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Compare stored bytes, including the sign of zero."""
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.is_contiguous()
    assert torch.equal(actual.cpu().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("tokens,hidden", [(0, 7), (1, 1), (5, 257), (3, 2048)])
def test_arrival_order_and_strides(implementation, dtype, tokens, hidden):
    """The inverse row map must restore slots even across token boundaries."""
    op, device = implementation
    generator = torch.Generator().manual_seed(642)
    logical = torch.randn(tokens, 8, hidden, generator=generator).to(dtype)
    gates = torch.randn(tokens, 8, generator=generator).softmax(dim=1)
    expected = _expected(logical, gates)
    rows = logical.flatten(0, 1)
    identity = torch.arange(tokens * 8)
    shuffled = torch.randperm(tokens * 8, generator=generator)
    for arrival in (identity, identity.flip(0), shuffled):
        outputs = rows[arrival].to(device)
        slot_to_row = arrival.argsort().view(tokens, 8).to(device)
        actual = op(outputs, gates.to(device), slot_to_row.int())
        assert actual.device == outputs.device
        _assert_bits(actual, expected)

        # Non-unit hidden stride and non-contiguous gates and int64 row indices.
        strided_outputs = outputs.T.contiguous().T
        strided_gates = gates.to(device).T.contiguous().T
        strided_rows = slot_to_row.repeat_interleave(2, dim=1)[:, ::2]
        _assert_bits(op(strided_outputs, strided_gates, strided_rows), expected)


def test_batch_and_single_token_agree(implementation):
    """Changing batch composition must preserve each token's reduction tree."""
    op, device = implementation
    generator = torch.Generator().manual_seed(34)
    outputs = torch.randn(24, 17, generator=generator).to(device)
    gates = torch.rand(3, 8, generator=generator).to(device)
    rows = torch.randperm(24, generator=generator).view(3, 8).to(device)
    batch = op(outputs, gates, rows)
    local_rows = torch.arange(8, device=device).view(1, 8)
    for token in range(3):
        single = op(outputs[rows[token]], gates[token : token + 1], local_rows)
        _assert_bits(single, batch[token : token + 1].cpu())


def test_fixed_tree_and_signed_zero(implementation):
    """A left fold gives 0.125 in column zero and a +0 seed loses column one's sign."""
    op, device = implementation
    outputs = torch.full((8, 2), -0.0, device=device)
    outputs[:, 0] = torch.tensor([2**26, 1, -(2**26), 1, 0, 0, 0, 0], device=device)
    gates = torch.full((1, 8), 0.125, device=device)
    rows = torch.arange(8, device=device).view(1, 8)
    _assert_bits(op(outputs, gates, rows), torch.tensor([[0.0, -0.0]]))


def test_shuffled_tree_on_last_hidden_column(implementation):
    """The last column isolates the second and third levels of the slot tree."""
    op, device = implementation
    logical = torch.full((8, 257), -0.0, device=device)
    # The pair sums before the common 1/8 scale are 2**26, 1, -2**26 and 9.
    # Pairing those sums gives 1.0 after scaling. A left fold gives 1.125,
    # and pairing in the physical return order below gives 1.25.
    logical[:, -1] = torch.tensor([2**26, 0, 1, 0, -(2**26), 0, 9, 0], device=device)
    arrival = torch.tensor([0, 4, 2, 6, 1, 3, 5, 7], device=device)
    outputs = logical[arrival]
    gates = torch.full((1, 8), 0.125, device=device)
    slot_to_row = arrival.argsort().view(1, 8)

    expected = torch.full((1, 257), -0.0)
    expected[0, -1] = 1.0
    _assert_bits(op(outputs, gates, slot_to_row), expected)


def test_fp32_product_rounds_before_addition(implementation):
    """(1+d)*(1-d) rounds to 1 in FP32. Fusing with -1 would retain -d*d."""
    op, device = implementation
    delta = 2.0**-13
    outputs = torch.zeros(16, 1, device=device)
    gates = torch.zeros(2, 8, device=device)
    # Exercise both choices of which product a compiler could fuse.
    outputs[0], outputs[1] = 1 + delta, -1
    outputs[8], outputs[9] = -1, 1 + delta
    gates[0, 0], gates[0, 1] = 1 - delta, 1
    gates[1, 0], gates[1, 1] = 1, 1 - delta
    rows = torch.arange(16, device=device).view(2, 8)
    _assert_bits(op(outputs, gates, rows), torch.zeros(2, 1))


def test_bf16_cast_only_after_final_sum(implementation):
    """Both gates round to 0.5 in BF16. Their FP32 difference survives the final cast."""
    op, device = implementation
    outputs = torch.zeros(8, 1, dtype=torch.bfloat16, device=device)
    outputs[0], outputs[4] = 1, -1
    gates = torch.zeros(1, 8, device=device)
    gates[0, 0], gates[0, 4] = 0.5 + 2.0**-11, 0.5 - 2.0**-11
    rows = torch.arange(8, device=device).view(1, 8)
    _assert_bits(op(outputs, gates, rows), torch.tensor([[2.0**-10]], dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "name,bad_value,error",
    [
        ("expert_outputs", torch.empty(7, 4), ValueError),
        ("expert_outputs", torch.empty(8, 0), ValueError),
        ("expert_outputs", torch.empty(8, 4, dtype=torch.float64), TypeError),
        ("gate_weights", torch.empty(1, 7), ValueError),
        ("gate_weights", torch.empty(1, 8, dtype=torch.bfloat16), TypeError),
        ("gate_weights", torch.empty(1, 8, device="meta"), ValueError),
        ("slot_to_row", torch.arange(8), ValueError),
        ("slot_to_row", torch.empty(1, 8), TypeError),
    ],
)
def test_invalid_metadata(name, bad_value, error):
    inputs = {
        "expert_outputs": torch.ones(8, 4),
        "gate_weights": torch.ones(1, 8),
        "slot_to_row": torch.arange(8).view(1, 8),
    }
    inputs[name] = bad_value
    with pytest.raises(error, match=name):
        PyTorchFixedSlotCombineOp()(**inputs)


@pytest.mark.parametrize("bad_row", [-1, 8, 1])
def test_missing_or_repeated_rows(bad_row):
    """Keep invalid indices on CPU to avoid triggering a GPU device assertion."""
    rows = torch.arange(8).view(1, 8)
    rows[0, 0] = bad_row
    with pytest.raises(RuntimeError, match="out of bounds|permutation"):
        PyTorchFixedSlotCombineOp()(torch.ones(8, 1), torch.ones(1, 8), rows)


@pytest.mark.parametrize("expert_grad", [True, False])
def test_forward_only(expert_grad):
    op = PyTorchFixedSlotCombineOp()
    outputs = torch.ones(8, 1, requires_grad=expert_grad)
    gates = torch.ones(1, 8, requires_grad=not expert_grad)
    rows = torch.arange(8).view(1, 8)
    with pytest.raises(RuntimeError, match="forward-only"):
        op(outputs, gates, rows)
    with torch.no_grad():
        _assert_bits(op(outputs, gates, rows), torch.tensor([[8.0]]))
