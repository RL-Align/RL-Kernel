# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
# Adapted from Kandinsky row 28 by abinzzz (2edbdbf4).

import copy

import pytest
import torch
from torch import nn

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.longcat_video_avatar.lora_target_map import TrainingLoRA
from rl_engine.models.longcat_video_avatar.optimizer_step import make_adamw, update_adapter

TIER = resolve_tolerance(
    load_contract(), judgment="gradient_accuracy", op_class="elementwise", dtype=torch.float32
)


@pytest.fixture
def adapters():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        layers = {
            "dit.blocks.0.audio_cross_attn.kv_linear": TrainingLoRA(torch.empty(12, 3)),
            "dit.blocks.0.attn.proj": TrainingLoRA(torch.empty(6, 6)),
        }
        for layer in layers.values():
            nn.init.normal_(layer.b, std=0.02)
        return layers


def check_close(actual, expected, scale, slack=0):
    error = ((actual - expected) / scale).abs()
    limit = TIER.atol + TIER.rtol * (expected / scale).abs() + slack
    assert actual.dtype == torch.float32 and (error <= limit).all()


def check_factor(p, twin, starts, opt, ref, lr):
    check_close(p.grad, twin.grad, twin.grad.square().mean().sqrt())
    for moment in ("exp_avg", "exp_avg_sq"):
        expected = ref.state[twin][moment]
        check_close(opt.state[p][moment], expected, expected.square().mean().sqrt())
    start, ref_start = starts
    ulp = torch.nextafter(p.abs(), torch.tensor(torch.inf)) - p.abs()
    check_close(p - start, twin - ref_start, lr, 2 * ulp / lr)


@pytest.mark.parametrize("lr", [1e-4, 1e-3])
@torch.no_grad()
def test_adamw_against_fp64(adapters, lr):
    factors = {f"{k}.{n}": p for k, layer in adapters.items() for n, p in layer.named_parameters()}
    twins = {k: p.double() for k, p in factors.items()}
    opt = make_adamw(adapters, 4, lr=lr)
    ref = torch.optim.AdamW(twins.values(), lr=lr, weight_decay=1e-2, foreach=False)
    rng = torch.Generator().manual_seed(42)
    for scale in (0.2, 0.01):
        samples = [
            {k: torch.randn(p.shape, generator=rng) * scale for k, p in factors.items()}
            for _ in range(4)
        ]
        for key, twin in twins.items():
            twin.grad = torch.stack([sample[key] for sample in samples]).mean(0).double()
        before = {k: (p.clone(), twins[k].clone()) for k, p in factors.items()}
        ref_norm = nn.utils.clip_grad_norm_(twins.values(), 1.0)
        assert (ref_norm > 1) == (scale == 0.2)
        ref.step()
        check_close(update_adapter(opt, samples), ref_norm, 1)
        for key, p in factors.items():
            check_factor(p, twins[key], before[key], opt, ref, lr)


def test_resume_and_reject_bad_gradients(adapters, tmp_path):
    opt = make_adamw(adapters, 2)
    (group,) = opt.param_groups
    grads = {
        k: torch.ones_like(p) for k, p in zip(group["param_names"], group["params"], strict=True)
    }
    update_adapter(opt, [grads, grads])
    path = tmp_path / "optimizer.pt"
    torch.save(opt.state_dict(), path)
    state = torch.load(path, weights_only=True)
    saved = state["param_groups"][0]
    assert saved["sample_weights"] == [0.5, 0.5] and saved["max_norm"] == 1.0
    assert saved["lr"] == 1e-4 and saved["weight_decay"] == 1e-2
    resumed = make_adamw(copy.deepcopy(dict(reversed(adapters.items()))), 1)
    resumed.load_state_dict(state)
    last = next(reversed(grads))
    previous = [p.grad.clone() for p in group["params"]]
    with pytest.raises(ValueError, match="per sample"):
        update_adapter(resumed, [grads])
    with pytest.raises(ValueError, match="matching"):
        update_adapter(opt, [grads, grads | {last: grads[last][:1]}])
    with pytest.raises(RuntimeError, match="non-finite"):
        update_adapter(opt, [grads, grads | {last: grads[last] * torch.nan}])
    torch.testing.assert_close([p.grad for p in group["params"]], previous, rtol=0, atol=0)
    opposite = {k: -g for k, g in grads.items()}
    for run in (opt, resumed):
        update_adapter(run, [grads, opposite])
    for p, q in zip(group["params"], resumed.param_groups[0]["params"], strict=True):
        assert torch.equal(p, q)
