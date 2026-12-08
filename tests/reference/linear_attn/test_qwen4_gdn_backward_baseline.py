# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-18 starting oracle: autograd through the existing recurrent reference.

These tests do not implement or certify a CUDA backward profile. In particular,
BF16 state casts use PyTorch's autograd convention, pending contract agreement.
"""

import math

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.reference.linear_attn.sequence import gated_delta_rule_sequence


def test_scalar_vjp_includes_output_and_final_state_cotangents():
    contract = GDNContract(1, 1, 1, 1, 1.0, use_qk_l2norm=False)
    qkv = torch.tensor([[0.7, 0.5, 2.0]], requires_grad=True)
    a = torch.zeros(1, 1, requires_grad=True)
    b = torch.zeros(1, 1, requires_grad=True)
    alog = torch.zeros(1, requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    state = torch.full((1, 1, 1, 1), 0.25, requires_grad=True)
    out, final = gated_delta_rule_sequence(
        qkv,
        a,
        b,
        alog,
        bias,
        state,
        torch.tensor([0]),
        torch.tensor([0, 1]),
        contract=contract,
    )
    # decay=beta=1/2; decayed state=1/8; final=39/64.
    torch.testing.assert_close(final.flatten(), torch.tensor([39 / 64]))
    grads = torch.autograd.grad(out.sum() + 0.3 * final.sum(), (qkv, a, b, alog, bias, state))
    # Combined final-state adjoint is q + 0.3 = 1. These are hand-derived.
    expected = (
        [39 / 64, 15 / 16, 1 / 4],
        [-7 / 128],
        [31 / 128],
        [-7 * math.log(2) / 64],
        [-7 / 128],
        [7 / 16],
    )
    for actual, wanted in zip(grads, expected, strict=True):
        torch.testing.assert_close(actual.flatten(), torch.tensor(wanted), rtol=1e-6, atol=1e-7)


def case(state_dtype=torch.float32):
    gen = torch.Generator().manual_seed(92318)

    def leaf(*shape):
        return (torch.randn(shape, generator=gen) * 0.2).requires_grad_()

    contract = GDNContract(1, 2, 2, 2, 2**-0.5)
    args = (
        leaf(5, 8),
        leaf(5, 2),
        leaf(5, 2),
        leaf(2),
        leaf(2),
        leaf(3, 2, 2, 2).detach().to(state_dtype).requires_grad_(),
    )
    return contract, args


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_chunked_backward_preserves_state_graph(state_dtype):
    contract, args = case(state_dtype)
    qkv, a, b, alog, bias, state = args
    slots = torch.tensor([0])
    whole, final = gated_delta_rule_sequence(*args, slots, torch.tensor([0, 5]), contract=contract)
    first, middle = gated_delta_rule_sequence(
        qkv[:2],
        a[:2],
        b[:2],
        alog,
        bias,
        state,
        slots,
        torch.tensor([0, 2]),
        contract=contract,
    )
    second, resumed = gated_delta_rule_sequence(
        qkv[2:],
        a[2:],
        b[2:],
        alog,
        bias,
        middle,
        slots,
        torch.tensor([0, 3]),
        contract=contract,
    )
    torch.testing.assert_close(whole, torch.cat((first, second)), rtol=0, atol=0)
    torch.testing.assert_close(final, resumed, rtol=0, atol=0)
    gw = torch.autograd.grad(whole.square().sum() + final.float().square().sum(), args)
    gc = torch.autograd.grad(
        first.square().sum() + second.square().sum() + resumed.float().square().sum(), args
    )
    # Shared parameter accumulation can be ordered differently across graph branches.
    for left, right in zip(gw, gc, strict=True):
        torch.testing.assert_close(left, right)


def test_packed_loss_cannot_backpropagate_into_another_request():
    contract, args = case()
    out, final = gated_delta_rule_sequence(
        *args, torch.tensor([0, 2]), torch.tensor([0, 2, 5]), contract=contract
    )
    gradients = torch.autograd.grad(out[2:].square().sum() + final[2].square().sum(), args)
    for grad in gradients[:3]:
        assert torch.count_nonzero(grad[:2]) == 0
    assert torch.count_nonzero(gradients[-1][:2]) == 0
    assert torch.count_nonzero(gradients[-1][2]) > 0


def test_empty_and_unused_slots_pass_final_state_gradient_through():
    contract, args = case()
    state = args[-1]
    _, final = gated_delta_rule_sequence(
        *args, torch.tensor([0, 2]), torch.tensor([0, 0, 5]), contract=contract
    )
    cotangent = torch.arange(state.numel(), dtype=torch.float32).reshape_as(state) / 10
    gradient = torch.autograd.grad((final * cotangent).sum(), state)[0]
    # Slot zero is assigned to an empty request; slot one is entirely unassigned.
    torch.testing.assert_close(gradient[:2], cotangent[:2], rtol=0, atol=0)
