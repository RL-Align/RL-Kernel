# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Task 21: packed causal conv1d with boundary state on CUDA."""

import pytest
import torch

from rl_engine.ops.linear_attn import (
    GDNProjectionGeometry,
    causal_conv1d_sequence,
    reorder_qkv_channels,
)
from rl_engine.reference.linear_attn import CausalConv1dUpdateOp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _case(
    lengths,
    channels=40,
    width=4,
    blocks=6,
    dtype=torch.bfloat16,
    w_dtype=torch.bfloat16,
    bias=False,
    seed=0,
):
    g = torch.Generator().manual_seed(seed)
    tokens = sum(lengths)
    x = torch.randn(tokens, channels, generator=g).to(dtype)
    weight = (torch.randn(channels, width, generator=g) * 0.5).to(w_dtype)
    state = torch.randn(blocks, channels, width - 1, generator=g).to(dtype)
    b = (torch.randn(channels, generator=g) * 0.1).to(w_dtype) if bias else None
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    slots = torch.randperm(blocks, generator=g)[: len(lengths)]
    return [t.to(DEV) if t is not None else None for t in (x, weight, state, b)] + [
        slots.to(DEV),
        cu,
    ]


def _run(x, weight, state, bias, slots, cu, activation="silu"):
    return causal_conv1d_sequence(x, weight, state, slots, cu, bias=bias, activation=activation)


def _reference_loop(x, weight, state, bias, slots, cu, activation):
    """The #469 single-token CPU update, applied token by token (slot+1: skip rule)."""
    op = CausalConv1dUpdateOp()
    bank = torch.cat([state[:1] * 0, state]).cpu()
    outs = []
    for seq, (lo, hi) in enumerate(zip(cu.tolist(), cu.tolist()[1:])):
        for t in range(lo, hi):
            y, bank = op.forward_fp32(
                x[t : t + 1].cpu(),
                bank,
                weight.cpu(),
                (slots[seq : seq + 1] + 1).cpu(),
                bias=None if bias is None else bias.cpu(),
                activation=activation,
            )
            outs.append(y)
    return torch.cat(outs), bank[1:]


@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
def test_preactivation_matches_cpu_update_reference_bitwise(w_dtype, bias):
    args = _case([5, 1, 9, 3], w_dtype=w_dtype, bias=bias)
    y, new_state = _run(*args, activation=None)
    y_ref, state_ref = _reference_loop(*args, activation=None)
    # BF16 output of a bitwise-equal FP32 accumulator.
    assert torch.equal(_bits(y.cpu()), _bits(y_ref.to(y.dtype)))
    assert torch.equal(_bits(new_state.cpu()), _bits(state_ref))


def test_silu_matches_reference_to_output_rounding():
    args = _case([7, 4], channels=200, w_dtype=torch.float32, bias=True)
    y, new_state = _run(*args)
    y_ref, state_ref = _reference_loop(*args, activation="silu")
    torch.testing.assert_close(y.float().cpu(), y_ref, rtol=2**-7, atol=1e-6)
    assert torch.equal(_bits(new_state.cpu()), _bits(state_ref))


def test_fp64_oracle_accuracy():
    args = _case([33], channels=64, w_dtype=torch.float32, dtype=torch.float32)
    x, w, state, _, slots, _ = args
    y, _ = _run(*args)
    window = torch.cat([state[slots[0]].T, x]).double()  # [W-1+T, C]
    acc = sum(window[j : j + 33] * w[:, j].double() for j in range(4))
    oracle = acc * torch.sigmoid(acc)
    torch.testing.assert_close(y.double(), oracle, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("splits", [[1] * 12, [3, 9], [5, 1, 6], [11, 1]])
def test_chunked_and_decode_calls_reproduce_one_prefill(splits):
    args = _case([12], channels=300, bias=True)
    x, w, state, b, slots, _ = args
    y_full, s_full = _run(*args)
    outs, bank, start = [], state, 0
    for n in splits:
        y, bank = _run(x[start : start + n], w, bank, b, slots, torch.tensor([0, n]))
        outs.append(y)
        start += n
    assert torch.equal(_bits(torch.cat(outs)), _bits(y_full))
    assert torch.equal(_bits(bank), _bits(s_full))


def test_batch_composition_and_slot_choice_do_not_change_bits():
    x, w, state, b, _, _ = _case([70], channels=130, bias=True)
    alone, s_alone = _run(x, w, state, b, torch.tensor([2], device=DEV), torch.tensor([0, 70]))
    other = torch.randn(9, 130, device=DEV).to(x.dtype)
    packed = torch.cat([other, x])
    bank = state.clone()
    bank[4] = state[2]
    y, s = _run(packed, w, bank, b, torch.tensor([0, 4], device=DEV), torch.tensor([0, 9, 79]))
    assert torch.equal(_bits(y[9:]), _bits(alone))
    assert torch.equal(_bits(s[4]), _bits(s_alone[2]))


def test_short_sequence_shifts_boundary_state_and_keeps_unused_slots():
    x, w, state, b, slots, cu = _case([0, 2, 1], blocks=5)
    before = state.clone()
    _, new_state = _run(x, w, state, b, slots, cu)
    assert torch.equal(state, before)
    assert torch.equal(new_state[slots[0]], state[slots[0]])  # empty sequence: unchanged
    assert torch.equal(new_state[slots[1]], torch.cat([state[slots[1]][:, 2:], x[0:2].T], 1))
    assert torch.equal(new_state[slots[2]], torch.cat([state[slots[2]][:, 1:], x[2:3].T], 1))
    unused = sorted(set(range(5)) - set(slots.tolist()))
    assert torch.equal(new_state[unused], state[unused])


def test_channel_permutation_commutes_with_depthwise_conv():
    geom = GDNProjectionGeometry(2, 4, 8, 4)
    x, w, state, b, slots, cu = _case([6, 3], channels=geom.qkv_dim, bias=True)
    y, s = _run(x, w, state, b, slots, cu)

    def gm(t, dim):
        return reorder_qkv_channels(t, geom, src="flat", dst="group_major", dim=dim)

    y2, s2 = _run(gm(x, 1), gm(w, 0), gm(state, 1), gm(b, 0), slots, cu)
    assert torch.equal(_bits(y2), _bits(gm(y, 1)))
    assert torch.equal(_bits(s2), _bits(gm(s, 1)))


def _float64_conv(x, w, state, b, slots, cu, activation):
    outs, finals = [], state.clone()
    for seq, (lo, hi) in enumerate(zip(cu.tolist(), cu.tolist()[1:])):
        window = torch.cat([state[slots[seq]].T, x[lo:hi]])
        acc = sum(window[j : j + hi - lo] * w[:, j] for j in range(w.shape[1]))
        if b is not None:
            acc = acc + b
        outs.append(acc * torch.sigmoid(acc) if activation else acc)
        finals = finals.index_put((slots[seq : seq + 1],), window[hi - lo :].T[None])
    return torch.cat(outs), finals


@pytest.mark.parametrize("use_state_grad", [False, True])
def test_backward_matches_float64_autograd(use_state_grad):
    x, w, state, b, slots, cu = _case(
        [7, 0, 70], channels=150, dtype=torch.float32, w_dtype=torch.float32, bias=True
    )
    leaves = [t.detach().clone().requires_grad_(True) for t in (x, w, state, b)]
    y, s = _run(*leaves, slots, cu)
    gy = torch.randn_like(y)
    gs = torch.randn_like(s)
    loss = (y * gy).sum() + ((s * gs).sum() if use_state_grad else 0)
    grads = torch.autograd.grad(loss, leaves)

    ref = [t.detach().double().requires_grad_(True) for t in (x, w, state, b)]
    y64, s64 = _float64_conv(*ref, slots, cu, "silu")
    loss64 = (y64 * gy.double()).sum() + ((s64 * gs.double()).sum() if use_state_grad else 0)
    ref_grads = torch.autograd.grad(loss64, ref)
    for got, want in zip(grads, ref_grads):
        torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)

    again = torch.autograd.grad(
        sum(
            (o * g).sum()
            for o, g in zip(_run(*leaves, slots, cu), (gy, gs if use_state_grad else 0 * gs))
        ),
        leaves,
    )
    for first, second in zip(grads, again):
        assert torch.equal(first, second)  # run-to-run deterministic


@pytest.mark.parametrize("silu", [False, True])
def test_backward_accepts_the_expanded_gradient_of_a_sum(silu):
    x, w, state, b, slots, cu = _case(
        [7, 70], channels=150, dtype=torch.float32, w_dtype=torch.float32, bias=True
    )
    leaves = [t.detach().clone().requires_grad_(True) for t in (x, w, state, b)]
    activation = "silu" if silu else None
    y, _ = _run(*leaves, slots, cu, activation=activation)
    from_sum = torch.autograd.grad(y.sum(), leaves, retain_graph=True)  # zero-stride grad_y
    dense = torch.autograd.grad(y, leaves, torch.ones_like(y))
    for got, want in zip(from_sum, dense):
        assert torch.equal(got, want)


def test_strided_slot_indices_equal_dense_indices():
    x, w, state, b, _, cu = _case([3, 5], blocks=4, bias=True)
    strided = torch.tensor([0, 2, 1, 2], device=DEV)[::2]  # logical [0, 1], stride 2
    dense = torch.tensor([0, 1], device=DEV)
    results = []
    for slots in (strided, dense):
        leaves = [t.detach().clone().requires_grad_(True) for t in (x, w, state, b)]
        y, bank = _run(*leaves, slots, cu)
        results.append((y, bank, *torch.autograd.grad((y * y).sum() + bank.sum(), leaves)))
    for got, want in zip(*results):
        assert torch.equal(_bits(got), _bits(want))


def _strided_slots(slots):
    """The slots as a column of a scheduler-style ``[B, 2]`` table (stride 2)."""
    table = torch.zeros(slots.shape[0], 2, dtype=slots.dtype, device=slots.device)
    table[:, 0] = slots
    table[:, 1] = 7  # never read: a kernel that ignores the stride would pick these up
    view = table[:, 0]
    assert not view.is_contiguous()
    return view


def test_noncontiguous_slot_indices_name_the_same_slots():
    x, w, state, b, slots, cu = _case([7, 0, 33, 5], channels=130, blocks=8, bias=True)
    y, s = _run(x, w, state, b, slots, cu)
    y2, s2 = _run(x, w, state, b, _strided_slots(slots), cu)
    assert torch.equal(_bits(y), _bits(y2))
    assert torch.equal(_bits(s), _bits(s2))


def test_noncontiguous_slot_indices_and_output_gradient_keep_backward_bits():
    x, w, state, b, slots, cu = _case(
        [7, 0, 33, 5], channels=130, blocks=8, dtype=torch.float32, w_dtype=torch.float32, bias=True
    )

    def grads(slot_view, gy, gs):
        leaves = [t.detach().clone().requires_grad_(True) for t in (x, w, state, b)]
        y, s = _run(*leaves, slot_view, cu)
        return torch.autograd.grad((y, s), leaves, grad_outputs=(gy, gs))

    gy = torch.randn(x.shape, device=DEV)
    gs = torch.randn(state.shape, device=DEV)
    want = grads(slots, gy, gs)
    # a transposed copy has the right values but unit stride along tokens
    gy_t = gy.t().contiguous().t()
    assert not gy_t.is_contiguous()
    gs_t = gs.transpose(1, 2).contiguous().transpose(1, 2)
    assert not gs_t.is_contiguous()
    for slot_view, g_y, g_s in (
        (_strided_slots(slots), gy, gs),
        (slots, gy_t, gs_t),
        (_strided_slots(slots), gy_t, gs_t),
    ):
        got = grads(slot_view, g_y, g_s)
        for a, c in zip(want, got):
            assert torch.equal(_bits(a), _bits(c))


def test_rejects_bad_inputs():
    x, w, state, b, slots, cu = _case([2, 2])
    with pytest.raises(ValueError):
        _run(x, w, state, b, torch.tensor([1, 1], device=DEV), cu)
    with pytest.raises(ValueError):
        _run(x, w, state, b, torch.tensor([-1, 1], device=DEV), cu)
    with pytest.raises(ValueError):
        _run(x, w, state, b, slots, cu.to(DEV))
    with pytest.raises(ValueError):
        _run(x, w, state[:, :, :2], b, slots, cu)
    with pytest.raises(ValueError):
        _run(x.cpu(), w, state, b, slots, cu)
