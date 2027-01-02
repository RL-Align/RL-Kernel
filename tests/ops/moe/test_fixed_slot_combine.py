# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Test slot restoration and FP32 rounding independently of physical row order."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.moe.fixed_slot_combine import (
    FixedSlotCombineOp,
    prepare_rows,
    validate_inputs,
    validate_row_bounds,
)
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
    level = logical_slots.to(torch.float32) * gates.unsqueeze(-1)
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
        actual = op(outputs, gates.to(device), slot_to_row.to(torch.int32))
        assert actual.device == outputs.device
        _assert_bits(actual, expected)

        # Non-unit hidden stride and non-contiguous gates and int64 row indices.
        strided_outputs = outputs.T.contiguous().T
        strided_gates = gates.to(device).T.contiguous().T
        strided_rows = slot_to_row.repeat_interleave(2, dim=1)[:, ::2]
        _assert_bits(op(strided_outputs, strided_gates, strided_rows), expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_hidden_slices_preserve_slot_tree(implementation, dtype):
    """Splitting across a tile boundary must preserve the sum in every column."""
    op, device = implementation
    generator = torch.Generator().manual_seed(642)
    logical = torch.randn(2, 8, 2048, generator=generator).to(dtype)
    gates = torch.rand(2, 8, generator=generator)
    expected_fp32 = _expected(logical.to(torch.float32), gates)
    arrival = torch.randperm(16, generator=generator)
    outputs = logical.flatten(0, 1)[arrival].to(device)
    rows = arrival.argsort().view(2, 8).to(device)
    gates = gates.to(device)

    # Change both the program width and the column where the last tile starts.
    slices = outputs.split([63, 194, 1791], dim=1)
    parts = [op(part, gates, rows) for part in slices]
    _assert_bits(torch.cat(parts, dim=1), expected_fp32.to(dtype))
    _assert_bits(op(outputs, gates, rows), expected_fp32.to(dtype))
    _assert_bits(op.forward_fp32(outputs, gates, rows), expected_fp32)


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


def test_combine_and_forward_fp32(implementation):
    """The prepared call matches forward, while forward_fp32 keeps the low bits."""
    op, device = implementation
    outputs = torch.zeros(8, 1, dtype=torch.bfloat16, device=device)
    outputs[1] = 1
    gates = torch.zeros(1, 8, device=device)
    gates[0, 0], gates[0, 1] = 0.5 + 2.0**-11, 0.5 - 2.0**-11
    slot_to_row = torch.tensor([[1, 0, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=device)

    validate_inputs(outputs, gates, slot_to_row)
    op.validate_device(outputs.device)
    rows = prepare_rows(slot_to_row)
    validate_row_bounds(rows, outputs.size(0))
    expected = torch.tensor([[0.5]], dtype=torch.bfloat16)
    _assert_bits(op(outputs, gates, slot_to_row), expected)
    _assert_bits(op.combine(outputs, gates, rows), expected)
    _assert_bits(op.forward_fp32(outputs, gates, slot_to_row), torch.tensor([[0.5 + 2.0**-11]]))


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
        ("slot_to_row", torch.empty(1, 8, dtype=torch.int64, device="meta"), ValueError),
    ],
)
def test_invalid_metadata(name, bad_value, error):
    inputs = {
        "expert_outputs": torch.ones(8, 4),
        "gate_weights": torch.ones(1, 8),
        "slot_to_row": torch.arange(8).view(1, 8),
    }
    inputs[name] = bad_value
    op = PyTorchFixedSlotCombineOp()
    with pytest.raises(error, match=name):
        op(**inputs)
    with pytest.raises(error, match=name):
        op.forward_fp32(**inputs)


def test_backend_must_implement_supported_device_types():
    """Implementing combine alone must leave the backend abstract."""

    class MissingDeviceTypes(FixedSlotCombineOp):
        family = "test"

        def combine(self, expert_outputs, gate_weights, slot_to_row):
            raise AssertionError("An incomplete backend cannot run")

    with pytest.raises(TypeError, match="supported_device_types"):
        MissingDeviceTypes()


def test_backend_device_restriction_applies_to_both_forward_paths():
    """Exercise the shared device check on CPU without importing Triton."""

    class CudaOnlyCombine(PyTorchFixedSlotCombineOp):
        def supported_device_types(self) -> tuple[str, ...]:
            return ("cuda",)

    assert PyTorchFixedSlotCombineOp().supported_device_types() is None
    op = CudaOnlyCombine()
    op.validate_device(torch.device("cuda:1"))
    outputs = torch.ones(8, 1)
    gates = torch.ones(1, 8)
    rows = torch.arange(8).view(1, 8)
    with pytest.raises(ValueError, match="device type.*cuda.*cpu"):
        op(outputs, gates, rows)
    with pytest.raises(ValueError, match="device type.*cuda.*cpu"):
        op.forward_fp32(outputs, gates, rows)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("invalid_row", [-1, 16])
def test_forward_rejects_out_of_bounds_rows_on_cpu(dtype, invalid_row):
    """Exercise both entry points on CPU because a failed CUDA assert poisons the context."""
    outputs = torch.ones(16, 1)
    gates = torch.ones(2, 8)
    slot_to_row = torch.arange(16, dtype=dtype).view(8, 2).T
    slot_to_row[1, 7] = invalid_row
    # Metadata is valid. Only the prepared row map should fail the bounds check.
    validate_inputs(outputs, gates, slot_to_row)
    op = PyTorchFixedSlotCombineOp()
    for run in (op, op.forward_fp32):
        with pytest.raises(RuntimeError, match=r"slot_to_row.*\[0, 16\)"):
            run(outputs, gates, slot_to_row)


def test_prepared_rows_support_an_upper_bound_beyond_int32():
    """Check the largest int32 index without allocating the full expert matrix."""
    num_rows = 2**31
    slot_to_row = torch.tensor([[0, num_rows - 1]], dtype=torch.int32)
    rows = prepare_rows(slot_to_row)
    validate_row_bounds(rows, num_rows)


def test_validation_leaves_row_uniqueness_to_dispatcher():
    """A duplicate in-range row is a routing error that the dispatcher must catch."""
    slot_to_row = torch.arange(16, dtype=torch.int32).view(8, 2).T
    slot_to_row[0, 0] = slot_to_row[1, 0]
    validate_inputs(torch.empty(16, 1), torch.empty(2, 8), slot_to_row)
    rows = prepare_rows(slot_to_row)
    validate_row_bounds(rows, num_rows=16)
    assert slot_to_row.dtype == torch.int32
    assert not slot_to_row.is_contiguous()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_prepare_rows_preserves_slot_order(dtype):
    slot_to_row = torch.arange(16, dtype=dtype).view(8, 2).T
    rows = prepare_rows(slot_to_row)
    assert rows.dtype == torch.int64
    assert rows.is_contiguous()
    assert torch.equal(rows, slot_to_row)


def test_forward_only_entry_points(implementation):
    """Every public path accepts grad-enabled inputs without recording a backward graph."""
    op, device = implementation
    outputs = torch.ones(8, 1, dtype=torch.bfloat16, device=device, requires_grad=True)
    gates = torch.full((1, 8), 0.125, device=device, requires_grad=True)
    rows = torch.arange(8, device=device).view(1, 8)
    with torch.enable_grad():
        for run, dtype in (
            (op, torch.bfloat16),
            (op.forward_fp32, torch.float32),
            (op.combine, torch.bfloat16),
        ):
            actual = run(outputs, gates, rows)
            assert not actual.requires_grad
            assert actual.grad_fn is None
            assert torch.is_grad_enabled()
            _assert_bits(actual, torch.ones(1, 1, dtype=dtype))
    assert outputs.requires_grad and gates.requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or ROCm GPU")
def test_triton_load_stays_inside_expert_view():
    """Sentinels on both sides catch unmasked loads without leaving allocated storage."""
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.moe.fixed_slot_combine import TritonFixedSlotCombineOp

    storage = torch.zeros(10, 257, device="cuda")
    storage[0].fill_(1.0)
    storage[-1].fill_(2.0)
    outputs = storage[1:9]
    gates = torch.full((1, 8), 0.125, device="cuda")
    rows = torch.tensor([[-1, 1, 2, 3, 4, 5, 6, 8]], device="cuda")
    # Bypass the forward bounds assertion to isolate the kernel's masked load.
    actual = TritonFixedSlotCombineOp().combine(outputs, gates, rows)
    _assert_bits(actual, torch.zeros(1, 257))
