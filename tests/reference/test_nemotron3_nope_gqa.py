# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Uniform logits expose NoPE head ownership, suffix alignment and the KV adjoint."""

import pytest
import torch

from rl_engine.contracts.operators.nope_gqa import NoPEGQAAttentionContract
from rl_engine.reference.attention.nope_gqa import reference_nope_gqa


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_uniform_causal_suffix(tp):
    spec = NoPEGQAAttentionContract(tp, tp - 1)
    q = torch.zeros(1, spec.q_heads, 2, 128, dtype=torch.float64)
    k = torch.zeros(1, spec.kv_heads, 5, 128, dtype=torch.float64)
    v = k.clone()
    for h in range(spec.kv_heads):
        v[0, h, :, 0] = 10 * (spec.first_kv_head + h) + torch.arange(5)
    v.requires_grad_()
    out, lse = reference_nope_gqa(q, k, v, contract=spec)
    # The two suffix queries average the first four and all five keys.
    repeat = spec.q_heads // spec.kv_heads
    for h in range(spec.q_heads):
        start = 10 * (spec.first_kv_head + h // repeat)
        torch.testing.assert_close(out[0, h, :, 0], q.new_tensor([start + 1.5, start + 2]))
    torch.testing.assert_close(lse, q.new_tensor([4, 5]).log().expand_as(lse))

    (dv,) = torch.autograd.grad(out.sum(), v)
    expected = q.new_tensor([1 / 4 + 1 / 5] * 4 + [1 / 5]) * repeat
    torch.testing.assert_close(dv, expected[:, None].expand_as(v))
