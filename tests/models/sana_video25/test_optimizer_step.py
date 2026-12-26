# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Clipping and AdamW on a small adapter with fixed gradients (RFC #1177 row 25)."""

import math

import pytest
import torch
from torch import nn

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.sana_video25.evidence import tensor_digest
from rl_engine.models.sana_video25.lora_target_map import add_lora
from rl_engine.models.sana_video25.optimizer_step import clip_gradients, make_adamw

NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
FACTORS = {
    "0.lora_a.weight": (4, 64),
    "0.lora_b.weight": (32, 4),
    "1.lora_a.weight": (4, 32),
    "1.lora_b.weight": (8, 4),
}
LR, WEIGHT_DECAY = 1e-3, 1e-2  # with smaller ones a missing weight decay can pass


def make_model():
    model = nn.Sequential(nn.Linear(64, 32), nn.Linear(32, 8)).bfloat16()
    add_lora(model, ["0", "1"], rank=4, alpha=4.0)
    rng = torch.Generator().manual_seed(0)
    for p in model.parameters():
        p.data.normal_(0, 0.02, generator=rng)
    return model


def fixed_gradients(step):
    """One gradient per factor, each on another scale. The norm of all is about 3, then 0.5."""
    rng = torch.Generator().manual_seed(step)
    grads = [torch.randn(s, generator=rng) / 10**idx for idx, s in enumerate(FACTORS.values())]
    norm = torch.cat([grad.flatten() for grad in grads]).norm()
    return [grad * (3.0, 0.5)[step] / norm for grad in grads]


def update(model, optimizer, clip, step):
    """Returns the norm and, for each factor, its gradient, the step count, the clipped gradient,
    both moments and the change."""
    factors = [model.get_parameter(name) for name in FACTORS]
    for factor, grad in zip(factors, fixed_gradients(step), strict=True):
        factor.grad = grad.cuda()
    old = [(factor.grad.clone(), factor.detach().clone()) for factor in factors]
    norm = clip(model.parameters(), 1.0)
    optimizer.step()
    rows = []
    for factor, (grad, start) in zip(factors, old, strict=True):
        state = optimizer.state[factor]
        moments = state["exp_avg"], state["exp_avg_sq"]
        rows.append((grad, state["step"], factor.grad, *moments, factor.detach() - start))
    return norm, rows


def test_adamw_options():
    """Only the factors are trained, with the implementation that upstream gets on CUDA."""
    model = make_model()
    optimizer = make_adamw(model, LR, WEIGHT_DECAY)
    names = {id(p): name for name, p in model.named_parameters()}
    assert [names[id(p)] for p in optimizer.param_groups[0]["params"]] == list(FACTORS)
    assert optimizer.defaults["foreach"] is True


@NEEDS_CUDA
def test_upstream_parity():
    """Upstream's two calls on the same gradients, one step above the limit of 1 and one below."""
    tier = resolve_tolerance(
        load_contract(), judgment="gradient_accuracy", op_class="elementwise", dtype=torch.float32
    )

    def is_close(actual, expected, slack=0.0):
        limit = tier.atol + tier.rtol * expected.abs() + slack
        return actual.dtype == torch.float32 and bool(((actual - expected).abs() <= limit).all())

    ours, theirs = make_model().cuda(), make_model().cuda()
    native = make_adamw(ours, LR, WEIGHT_DECAY)
    trainable = [p for p in theirs.parameters() if p.requires_grad]
    upstream = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    for step in (0, 1):
        norm, rows = update(ours, native, clip_gradients, step)
        values = torch.cat([row[0].flatten() for row in rows]).tolist()
        assert norm == math.sqrt(math.fsum(x * x for x in values))
        _, ref_rows = update(theirs, upstream, nn.utils.clip_grad_norm_, step)
        for factor, row, ref_row in zip(trainable, rows, ref_rows, strict=True):
            assert [*map(tensor_digest, row[:2])] == [*map(tensor_digest, ref_row[:2])]
            for actual, expected in zip(row[2:5], ref_row[2:5], strict=True):
                rms = expected.square().mean().sqrt()
                assert is_close(actual / rms, expected / rms)
            size = factor.detach().abs()
            ulp = torch.nextafter(size, torch.full_like(size, math.inf)) - size
            assert is_close(row[5] / LR, ref_row[5] / LR, slack=2 * ulp / LR)


@NEEDS_CUDA
def test_repeat():
    """Two runs from the same state give the same bytes in both steps."""

    def run():
        model = make_model().cuda()
        optimizer = make_adamw(model, LR, WEIGHT_DECAY)
        for step in (0, 1):
            _, rows = update(model, optimizer, clip_gradients, step)
            yield [tensor_digest(tensor) for row in rows for tensor in row]
        yield [tensor_digest(p) for p in model.parameters()]

    assert list(run()) == list(run())
