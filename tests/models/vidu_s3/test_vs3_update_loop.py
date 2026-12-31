# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 44: effective LoRA update and rollout sync loop (CPU plumbing)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.lora import AdapterError, LoRASpec, RolloutAdapter, init_adapter
from rl_engine.models.vidu_s3.update_loop import UpdateError, UpdateLoop
from tests.models.vidu_s3.test_vs3_replay_provider import DENSE, fake_lora


def make(lr=0.02, variant="avatar-mini", seed=3):
    cfg = S.tiny_config(variant)
    fx, inputs = S.random_fixture(cfg, seed=1), S.random_inputs(cfg, chunks=3, seed=2)
    ad = init_adapter(cfg, range(2), LoRASpec(4, 8.0, kinds=DENSE), seed=seed)  # B = 0
    return UpdateLoop(
        fx,
        inputs,
        component=variant,
        adapter=ad,
        optimizer=lambda ps: torch.optim.Adam(ps, lr=lr),
        window=(2, 3),
        linear_fn=fake_lora,
    )


def loss_fn(out):
    return S.probe_loss(out.velocities())


def test_every_update_is_effective_in_sync_and_keeps_parity():
    loop = make()
    ptrs = loop.rollout_adapter.pointers()
    losses = []
    for k in range(1, 5):
        rep = loop.step(loss_fn)
        losses.append(rep.loss)
        assert rep.parity_before and rep.effective and rep.version == k
        assert rep.sync.pointers_unchanged and loop.rollout_adapter.pointers() == ptrs
        assert loop.verify_parity()  # post-sync: replay equals a fresh rollout from the buffers
    assert losses[-1] < losses[0]


def test_stale_engine_is_refused():
    loop = make()
    loop.adapter.version += 1  # an update that was never synced
    with pytest.raises(UpdateError, match="rollout buffers hold version"):
        loop.step(loss_fn)
    with pytest.raises(UpdateError):
        loop.verify_parity()


def test_a_zero_step_is_reported_not_effective():
    loop = make(lr=0.0)
    rep = loop.step(loss_fn)
    assert rep.elements_changed == 0 and not rep.digest_changed and not rep.effective


def test_same_init_same_trajectory_bitwise():
    a, b = make(), make()
    la = [a.step(loss_fn).loss for _ in range(3)]
    lb = [b.step(loss_fn).loss for _ in range(3)]
    assert la == lb and a.rollout_adapter.digest() == b.rollout_adapter.digest()


def test_sync_refuses_a_spec_change():
    loop = make()
    other = init_adapter(
        S.tiny_config("avatar-mini"), range(2), LoRASpec(8, 8.0, kinds=DENSE), seed=0
    )
    with pytest.raises(AdapterError):
        loop.rollout_adapter.sync(other)
    assert isinstance(loop.rollout_adapter, RolloutAdapter)


def test_pro_loop_runs_and_stays_in_parity():
    loop = make(variant="avatar-pro")
    for _ in range(2):
        assert loop.step(loss_fn).effective and loop.verify_parity()


def test_a_nonfinite_gradient_is_refused_before_anything_changes():
    loop, clean = make(), make()
    before = [p.detach().clone() for p in loop.adapter.parameters()]
    digest = loop.rollout_adapter.digest()

    def sqrt_at_zero(out):  # the loss is 0, its gradient is NaN
        return (out.velocities()[0].float() * 0).sum().sqrt()

    with pytest.raises(UpdateError, match="not finite"):
        loop.step(sqrt_at_zero)
    assert loop.adapter.version == 0 and loop.rollout_adapter.digest() == digest
    assert all(torch.equal(p, b) for p, b in zip(loop.adapter.parameters(), before))
    assert all(p.grad is None for p in loop.adapter.parameters())
    # the refused step leaves no trace in the optimizer either
    assert loop.step(loss_fn).loss == clean.step(loss_fn).loss
    assert loop.rollout_adapter.digest() == clean.rollout_adapter.digest()
