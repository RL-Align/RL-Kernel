# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU semantic checks; these do not certify CUDA train/rollout bitwise parity."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import (
    PLECheckpointTable,
    PLEWeights,
    dilated_conv,
    lookup_rows,
    ple_forward,
)


def checkpoint_table(table, span=5, physical_rows=8):
    """Poison both global-vocab padding and per-shard physical padding."""
    shards = []
    for start in range(0, len(table), span):
        shard = table.new_full((physical_rows, table.shape[1]), float("nan"))
        rows = table[start : start + span]
        shard[: len(rows)] = rows.detach()
        shards.append(shard.requires_grad_())
    return PLECheckpointTable(tuple(shards), span, len(table))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_shard_boundary_lookup_is_byte_equal(dtype, id_dtype):
    table = torch.arange(38).reshape(19, 2).to(dtype)
    table[0, 0] = -0.0
    table[7, 1] = float("nan")
    sharded = checkpoint_table(table)
    # Cross all shard boundaries, reverse head order and repeat rows.
    ids = torch.tensor([[18, 0, 5, 4], [9, 10, 14, 15], [5, 5, 7, 0]], dtype=id_dtype)
    actual = lookup_rows(sharded, ids, device=torch.device("cpu"))
    expected = table[ids.long()].flatten(1)
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )
    assert not actual.requires_grad


def test_sharded_lookup_strides_empty_tokens_and_unused_shards():
    table = torch.arange(38).reshape(19, 2).float()
    sharded = checkpoint_table(table)
    # Preserve non-contiguous storage and non-contiguous indices.
    sharded = replace(sharded, shards=tuple(s.T.contiguous().T for s in sharded.shards))
    ids = torch.tensor([[0, 999, 4, 999], [3, 999, 0, 999]])[:, ::2]
    assert torch.equal(lookup_rows(sharded, ids, device=torch.device("cpu")), table[ids].flatten(1))
    empty = lookup_rows(sharded, ids[:0], device=torch.device("cpu"))
    assert empty.shape == (0, 4) and empty.dtype == table.dtype


def test_cropped_checkpoint_and_padded_runtime_shards_have_identical_lookup():
    table = torch.arange(38).reshape(19, 2).bfloat16()
    cropped = checkpoint_table(table, span=5, physical_rows=5)
    padded = checkpoint_table(table, span=5, physical_rows=8)
    ids = torch.tensor([[0, 4, 5, 9], [10, 14, 15, 18]])
    expected = table[ids].flatten(1)
    for layout in (cropped, padded):
        actual = lookup_rows(layout, ids, device=torch.device("cpu"))
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("bad_id", [-1, 19, 20, 31])
def test_sharded_lookup_rejects_global_and_physical_padding(bad_id):
    sharded = checkpoint_table(torch.ones(19, 2))
    with pytest.raises(ValueError, match="valid table rows"):
        lookup_rows(sharded, torch.tensor([[bad_id]]), device=torch.device("cpu"))


@pytest.mark.parametrize(
    "shards,span,logical",
    [
        ((), 5, 5),
        ((torch.zeros(8, 2),), 0, 5),
        ((torch.zeros(8, 2),), True, 1),
        ((torch.zeros(8, 2),), 5, 0),
        ((torch.zeros(8, 2),), 5, 6),
        ((torch.zeros(4, 2),), 5, 4),
        ((torch.zeros(8, 0),), 5, 5),
        ((torch.zeros(8, 2), torch.zeros(8, 3)), 5, 9),
        ((torch.zeros(8, 2), torch.zeros(8, 2, dtype=torch.bfloat16)), 5, 9),
    ],
)
def test_invalid_checkpoint_layout_rejected(shards, span, logical):
    with pytest.raises(ValueError):
        PLECheckpointTable(shards, span, logical)


def test_checkpoint_shards_preserve_full_ple_outputs_states_and_gradients():
    x, ids, w = fixture()
    x.requires_grad_()
    names = ("key", "value", "norm_key", "norm_query", "norm_conv", "conv")
    params = tuple(getattr(w, name).requires_grad_() for name in names)
    table = checkpoint_table(w.table)
    expected, es = ple_forward(x, ids, w, (3, 4))
    actual, state = ple_forward(x, ids, replace(w, table=table), (3, 4))
    assert torch.equal(expected, actual)
    assert torch.equal(es, state)
    expected_grad = torch.autograd.grad(expected.square().sum(), (x, *params), retain_graph=True)
    actual_grad = torch.autograd.grad(actual.square().sum(), (x, *params))
    for a, e in zip(actual_grad, expected_grad, strict=True):
        assert torch.equal(a, e)
    assert all(shard.grad is None for shard in table.shards)


def fixture(dtype=torch.float32, tokens=7):
    generator = torch.Generator().manual_seed(92311)

    def rand(*shape):
        return (torch.randn(shape, generator=generator) * 0.3).to(dtype)

    weights = PLEWeights(
        table=rand(19, 2),
        key=rand(12, 4),
        value=rand(3, 4),
        norm_key=rand(4, 3),
        norm_query=rand(4, 3),
        norm_conv=rand(4, 3),
        conv=rand(4, 3, 4),
    )
    ids = torch.randint(0, 19, (tokens, 2), generator=generator)
    return rand(tokens, 4, 3), ids, weights


def test_lookup_preserves_head_order_repetitions_and_bits_and_freezes_table():
    table = torch.tensor([[0.0, -0.0], [1.5, -2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    table.requires_grad_()
    ids = torch.tensor([[2, 0], [1, 1]], dtype=torch.int32)
    result = lookup_rows(table, ids, device=torch.device("cpu"))
    expected = torch.stack((torch.cat((table[2], table[0])), torch.cat((table[1], table[1]))))
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
    assert not result.requires_grad


@pytest.mark.parametrize("bad", [torch.tensor([[-1]]), torch.tensor([[19]]), torch.tensor([[1.0]])])
def test_lookup_rejects_invalid_ids(bad):
    with pytest.raises(ValueError):
        lookup_rows(torch.zeros(19, 2), bad, device=torch.device("cpu"))


def test_hand_worked_dilated_taps_and_history():
    x = torch.arange(1.0, 12.0).reshape(11, 1, 1)
    weight = torch.tensor([[[1.0, 10.0, 100.0, 1000.0]]])
    out, state = dilated_conv(x, weight, (11,))
    # t=9: samples at t=0,3,6,9; t=10: samples at t=1,4,7,10.
    expected = F.silu(torch.tensor([1 + 40 + 700 + 10000, 2 + 50 + 800 + 11000.0]))
    torch.testing.assert_close(out[-2:, 0, 0], expected, rtol=0, atol=0)
    torch.testing.assert_close(state[0], x[-9:], rtol=0, atol=0)


def test_bf16_conv_combines_overlapping_tap_gradients_before_rounding():
    x = torch.zeros(3, 1, 1, dtype=torch.bfloat16, requires_grad=True)
    weight = x.new_tensor([[[-256, 1, 256]]])
    out, _ = dilated_conv(x, weight, (3,), dilation=1)
    # SiLU'(0) = 1/2. With upstream 2, dx[0] is 256 + 1 - 256.
    # Rounding 257 to BF16 before cancellation loses the entire gradient.
    (dx,) = torch.autograd.grad(out, x, torch.full_like(out, 2))
    assert torch.equal(dx.flatten(), x.new_tensor([1, 257, 256]))


def test_convolution_against_independent_grouped_conv_and_gradients():
    torch.manual_seed(11)
    x = torch.randn(12, 2, 3, dtype=torch.float64, requires_grad=True)
    w = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    history = torch.randn(1, 9, 2, 3, dtype=torch.float64, requires_grad=True)
    saved = history.detach().clone()
    actual, _ = dilated_conv(x, w, (12,), state=history)
    combined = torch.cat((history[0], x)).flatten(1).T.unsqueeze(0)
    expected = F.silu(F.conv1d(combined, w.reshape(6, 1, 4), groups=6, dilation=3))
    expected = expected[0].T.reshape_as(x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    da = torch.autograd.grad(actual.square().sum(), (x, w, history), retain_graph=True)
    de = torch.autograd.grad(expected.square().sum(), (x, w, history))
    for a, e in zip(da, de, strict=True):
        torch.testing.assert_close(a, e, rtol=1e-11, atol=1e-11)
    assert torch.equal(history.detach(), saved)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_sequences_equal_independent_calls(dtype):
    x, ids, w = fixture(dtype)
    packed, bank = ple_forward(x, ids, w, (3, 4))
    first, s0 = ple_forward(x[:3], ids[:3], w, (3,))
    second, s1 = ple_forward(x[3:], ids[3:], w, (4,))
    torch.testing.assert_close(packed, torch.cat((first, second)))
    torch.testing.assert_close(bank, torch.cat((s0, s1)))
    # Changing another request must not change the second request's output/history.
    modified = x.clone()
    modified[:3] += 20
    changed, changed_bank = ple_forward(modified, ids, w, (3, 4))
    assert torch.equal(changed[3:], packed[3:])
    assert torch.equal(changed_bank[1], bank[1])


@pytest.mark.parametrize("split", [1, 3, 9, 12])
def test_convolution_chunk_continuation_is_exact(split):
    x, _, w = fixture(tokens=13)
    whole, final = dilated_conv(x, w.conv, (13,))
    first, history = dilated_conv(x[:split], w.conv, (split,))
    before = history.clone()
    second, resumed = dilated_conv(x[split:], w.conv, (13 - split,), state=history)
    assert torch.equal(whole, torch.cat((first, second)))
    assert torch.equal(final, resumed)
    assert torch.equal(before, history)


def test_full_reference_chunk_continuation():
    x, ids, w = fixture(tokens=13)
    whole, final = ple_forward(x, ids, w, (13,))
    first, state = ple_forward(x[:5], ids[:5], w, (5,))
    second, resumed = ple_forward(x[5:], ids[5:], w, (8,), state=state)
    # Eager GEMM is not promised bitwise invariant to token count.
    torch.testing.assert_close(whole, torch.cat((first, second)))
    torch.testing.assert_close(final, resumed)


def test_zero_key_half_gate_shared_value_and_two_residual_additions():
    x, ids, w = fixture(torch.bfloat16)
    w = replace(w, key=torch.zeros_like(w.key), conv=torch.zeros_like(w.conv))
    actual, _ = ple_forward(x, ids, w, (7,))
    value = F.linear(w.table[ids].flatten(1), w.value)
    expected = x + (value[:, None] * 0.5)
    assert torch.equal(actual, expected)


def test_mask_zeros_new_history_but_does_not_erase_existing_history():
    x = torch.ones(1, 1, 1)
    w = PLEWeights(
        torch.ones(1, 1),
        torch.zeros(1, 1),
        torch.ones(1, 1),
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        torch.ones(1, 1, 4),
    )
    history = torch.ones(1, 9, 1, 1)
    out, state = ple_forward(
        x, torch.zeros(1, 1, dtype=torch.long), w, (1,), state=history, mask=torch.tensor([False])
    )
    torch.testing.assert_close(out, x + F.silu(torch.tensor(3.0)))
    assert state[0, -1].item() == 0


def test_backward_reaches_trainable_weights_not_frozen_table():
    x, ids, w = fixture(torch.float64, tokens=3)
    x.requires_grad_()
    for name in w.__dataclass_fields__:
        getattr(w, name).requires_grad_()
    out, state = ple_forward(x, ids, w, (3,))
    (out.square().sum() + state.square().sum()).backward()
    assert w.table.grad is None
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name in w.__dataclass_fields__:
        if name != "table":
            grad = getattr(w, name).grad
            assert grad is not None and torch.isfinite(grad).all(), name


def test_full_reference_finite_difference_gradients():
    x, ids, w = fixture(torch.float64, tokens=2)
    names = ("key", "value", "norm_key", "norm_query", "norm_conv", "conv")
    args = (x.requires_grad_(), *(getattr(w, n).requires_grad_() for n in names))

    def run(hidden, *params):
        weights = replace(w, **dict(zip(names, params, strict=True)))
        return ple_forward(hidden, ids, weights, (2,))

    assert torch.autograd.gradcheck(run, args, fast_mode=True)


def test_empty_request_preserves_history():
    x, ids, w = fixture(tokens=0)
    state = torch.randn(1, 9, 4, 3)
    out, new = ple_forward(x, ids, w, (0,), state=state)
    assert out.shape == x.shape
    assert torch.equal(state, new)
    assert state.data_ptr() != new.data_ptr()


@pytest.mark.parametrize("lengths", [(2,), (-1, 8), ()])
def test_invalid_packing_rejected(lengths):
    x, ids, w = fixture()
    with pytest.raises(ValueError):
        ple_forward(x, ids, w, lengths)


def test_invalid_state_rejected():
    x, ids, w = fixture()
    with pytest.raises(ValueError, match="state"):
        ple_forward(x, ids, w, (7,), state=torch.zeros(1, 3, 4, 3))
