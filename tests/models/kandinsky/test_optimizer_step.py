# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""AdamW on a small adapter with two samples, against PyTorch in FP64 (RFC #1209 row 28)."""

import copy
import math

import numpy as np
import pytest
import torch
from torch import nn

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky.lora_target_map import add_lora
from rl_engine.models.kandinsky.optimizer_step import make_adamw, update_adapter

pytestmark = pytest.mark.unit

FACTORS = {
    "0.lora_a.weight": (4, 64),
    "0.lora_b.weight": (32, 4),
    "1.lora_a.weight": (4, 32),
    "1.lora_b.weight": (8, 4),
}
SAMPLE_WEIGHTS = np.array([0.25, 0.75])  # floats that a strict ``torch.load`` rejects
LR, WEIGHT_DECAY = 1e-3, 1e-2  # with smaller ones a missing weight decay can pass
TIER = resolve_tolerance(
    load_contract(), judgment="gradient_accuracy", op_class="elementwise", dtype=torch.float32
)


@pytest.fixture
def model():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 32), nn.Linear(32, 8))
    add_lora(model, ["0", "1"], rank=4, alpha=4)
    for name in FACTORS:
        nn.init.normal_(model.get_parameter(name), std=0.02)
    return model


def sample_gradients(step):
    """Two samples, each factor on its own scale. The weighted sum has a norm near 3, then 0.5."""
    rng = torch.Generator().manual_seed(step)
    scale = (0.24, 0.0375)[step]
    return [
        {
            name: scale / 10**idx * torch.randn(shape, generator=rng)
            for idx, (name, shape) in enumerate(FACTORS.items())
        }
        for _ in SAMPLE_WEIGHTS
    ]


def is_close(actual, expected, scale, slack=0):
    limit = TIER.atol + TIER.rtol * (expected / scale).abs() + slack
    error = ((actual - expected) / scale).abs()
    return actual.dtype == torch.float32 and bool((error <= limit).all())


@torch.no_grad()
def check_updates(model, max_norm):
    """Step, quantity and factor of everything outside the limits of RFC §3, in two steps."""
    factors = [model.get_parameter(name) for name in FACTORS]
    twins = [factor.double() for factor in factors]
    optimizer = make_adamw(model, SAMPLE_WEIGHTS, LR, WEIGHT_DECAY, max_norm)
    reference = torch.optim.AdamW(twins, lr=LR, weight_decay=WEIGHT_DECAY)
    failed = []
    for step in (0, 1):
        first, second = sample_gradients(step)
        for name, twin in zip(FACTORS, twins):
            twin.grad = (0.25 * first[name] + 0.75 * second[name]).double()
        starts = [(p.clone(), q.clone()) for p, q in zip(factors, twins)]
        norm = update_adapter(optimizer, [first, second])
        ref_norm = nn.utils.clip_grad_norm_(twins, 1.0)
        reference.step()
        assert is_close(norm, ref_norm, 1) and (ref_norm > 1) == (step == 0)
        for name, factor, twin, (start, ref_start) in zip(FACTORS, factors, twins, starts):
            pairs = {"grad": (factor.grad, twin.grad)}
            for key in ("exp_avg", "exp_avg_sq"):
                pairs[key] = optimizer.state[factor][key], reference.state[twin][key]
            checks = {k: is_close(x, y, y.square().mean().sqrt()) for k, (x, y) in pairs.items()}
            ulp = torch.nextafter(factor.abs(), torch.tensor(math.inf)) - factor.abs()
            checks["change"] = is_close(factor - start, twin - ref_start, LR, 2 * ulp / LR)
            failed += [(step, key, name) for key, passed in checks.items() if not passed]
    return failed


def test_update(model):
    assert check_updates(model, 1.0) == []


def test_skipped_clipping(model):
    """In the step that clips, the gradient of each factor fails after the clipping."""
    failed = check_updates(model, math.inf)
    assert [x for x in failed if x[1] == "grad"] == [(0, "grad", name) for name in FACTORS]


def test_saved_state(model, tmp_path):
    """The file has the settings of RFC §6. A run that continues from it gives the same weights."""
    optimizer = make_adamw(model, SAMPLE_WEIGHTS)
    update_adapter(optimizer, sample_gradients(0))
    torch.save(optimizer.state_dict(), tmp_path / "optimizer.pt")
    state = torch.load(tmp_path / "optimizer.pt", weights_only=True)
    settings = {
        "param_names": [*FACTORS],
        "sample_weights": [0.25, 0.75],
        "max_norm": 1.0,
        "lr": 1e-4,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 1e-2,
        "foreach": True,
    }
    assert settings.items() <= state["param_groups"][0].items()
    copied = copy.deepcopy(model)
    resumed = make_adamw(copied, [1.0], lr=1.0, weight_decay=0.0, max_norm=0.25)
    assert resumed.param_groups[0]["weight_decay"] == 0
    resumed.load_state_dict(state)
    for run in (optimizer, resumed):
        update_adapter(run, sample_gradients(1))
    for name in FACTORS:
        assert torch.equal(model.get_parameter(name), copied.get_parameter(name))


def test_rejected(model):
    optimizer = make_adamw(model, SAMPLE_WEIGHTS)
    gradients = sample_gradients(0)
    with pytest.raises(ValueError, match="shorter"):
        update_adapter(optimizer, gradients[:1])
    gradients[1]["1.lora_b.weight"][0, 0] = math.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        update_adapter(optimizer, gradients)
    assert not optimizer.state
