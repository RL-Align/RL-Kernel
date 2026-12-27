# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rl_engine.models.longcat_video_avatar.adapter_phase_switch import adapter_linear
from rl_engine.models.longcat_video_avatar.distill_adapter_loader import DistillFactors


def test_zero_weight_skips_the_adapter():
    x = torch.ones(1, 2)
    active = DistillFactors(torch.ones(128, 2), (torch.ones(2, 128),))
    disabled = Mock()
    base = nn.Linear(2, 2)
    expected = base(x) + active.delta(x)
    assert torch.equal(adapter_linear(x, base, active, disabled, step=3), expected)
    assert torch.equal(adapter_linear(x, base, disabled, active, step=4), expected)
    assert torch.equal(adapter_linear(x, base, disabled, active, step=0, mix_alpha=0), expected)
    disabled.delta.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.random.fork_rng()
def test_phase_switch_and_shared_input():
    torch.manual_seed(17)
    base = nn.Linear(32, 32, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def factors():
        down = torch.randn(256, 32) / 32**0.5
        up = torch.randn(2, 16, 128) / 128**0.5
        return DistillFactors(down.bfloat16(), up.bfloat16().unbind()).to(x.device)

    dmd, opsd = factors(), factors()
    weights = (*base.parameters(), dmd.down, *dmd.up, opsd.down, *opsd.up)
    before = [w.detach().clone() for w in weights]

    def branch(f):
        k, v = F.linear(x, f.down).split(128, dim=-1)
        return torch.cat((F.linear(k, f.up[0]), F.linear(v, f.up[1])), dim=-1)

    plain = F.linear(x, base.weight, base.bias)
    first, last = branch(dmd), branch(opsd)
    early = plain + first * 0.5
    late = plain + last * 0.5
    assert not torch.equal(early, late)
    for step, expected in ((0, early), (3, early), (4, late), (7, late), (3, early)):
        y = adapter_linear(x, base, dmd, opsd, step=step)
        assert y.dtype == x.dtype and torch.equal(y, expected)

    mixed = plain + (first * 0.3 * 0.5 + last * 0.7 * 0.5)
    y = adapter_linear(x, base, dmd, opsd, step=3, mix_alpha=0.3)
    assert y.dtype == x.dtype and torch.equal(y, mixed)
    dy = torch.randn_like(y)
    assert torch.equal(torch.autograd.grad(y, x, dy)[0], torch.autograd.grad(mixed, x, dy)[0])
    assert torch.equal(adapter_linear(x, base, dmd, opsd, step=3, mix_steps=3, mix_alpha=0.3), late)
    assert all(torch.equal(w, ref) for w, ref in zip(weights, before, strict=True))
