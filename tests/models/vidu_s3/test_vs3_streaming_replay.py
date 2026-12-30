# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Streaming rollout vs windowed replay parity (RFC #1015 row 14)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.joint_attention import BatchPlacement, JointAttention
from rl_engine.reference.vidu_s3.block import Kernels

from .conftest import fa4_available

VARIANTS = ["avatar-pro", "avatar-mini"]


def _session(variant, *, device="cpu", chunks=7, layers=2):
    cfg = S.tiny_config(variant, layers)
    fx = S.random_fixture(cfg, seed=layers, device=device)
    inputs = S.random_inputs(
        cfg,
        chunks=chunks,
        seed=5,
        prompt_changes=[c for c in (4,) if c <= chunks],
        reference_changes=[c for c in (6,) if c <= chunks],
        device=device,
    )
    return cfg, fx, inputs


def _replay_kernels(cfg, backend="golden", placement=None):
    return Kernels(
        joint_attention=JointAttention.for_numerics(
            cfg.numerics, backend=backend, self_replay=True, placement=placement
        )
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_replay_windows_match_rollout_bitwise(variant):
    cfg, fx, inputs = _session(variant)
    ro = S.rollout(fx, inputs, keep=True)
    assert ro.evicted == [2]  # 1 + 7 * 3 = 22 frames > 19
    for window in [(1, 2), (4, 4), (5, 7)]:
        rp = S.replay(
            fx.trainable(), inputs, ro.trace, window, kernels=_replay_kernels(cfg), keep=True
        )
        report = S.parity_report(ro.ledger, rp.ledger, window)
        assert report["pass"], report
        assert report["compared_entries"] > 0 and report["noise_draws"] == window[1]


@pytest.mark.parametrize("variant", VARIANTS)
def test_replay_gradients_reach_window_weights_only_through_current_kv(variant):
    cfg, fx, inputs = _session(variant, chunks=3)
    ro = S.rollout(fx, inputs)
    tfx = fx.trainable()
    rp = S.replay(tfx, inputs, ro.trace, (2, 3), kernels=_replay_kernels(cfg))
    assert all(v.requires_grad for v in rp.velocities)
    assert len(rp.velocities) == 2 * (len(cfg.numerics.timesteps) - 1)
    S.probe_loss(rp.velocities).backward()
    grads = S.grad_digests(tfx, ["self_attention.x_qkv.weight", "self_attention.c_qkv.weight"])
    assert all(grads[f"{i}.self_attention.x_qkv.weight"] for i in range(cfg.num_layers))
    # caption KV is a frozen segment: no loss path reaches the caption projections
    # (Pro caches it; Mini's caption stream only feeds the detached caption KV)
    assert all(grads[f"{i}.self_attention.c_qkv.weight"] is None for i in range(cfg.num_layers))
    # deterministic: a second replay gives the same gradient bytes
    tfx2 = fx.trainable()
    rp2 = S.replay(tfx2, inputs, ro.trace, (2, 3), kernels=_replay_kernels(cfg))
    S.probe_loss(rp2.velocities).backward()
    assert S.grad_digests(tfx2, ["self_attention.x_qkv.weight"]) == {
        k: v for k, v in grads.items() if k.endswith("x_qkv.weight")
    }


def test_gate_locates_first_drift():
    cfg, fx, inputs = _session("avatar-pro", chunks=4)
    ro = S.rollout(fx, inputs, keep=True)
    # a perturbed committed latent of prefix chunk 2 drifts at that chunk's recomputed KV
    trace = list(ro.trace)
    bad = trace[2].committed_latent.clone()
    bad[0, 0] += 1.0
    trace[2] = replace(trace[2], committed_latent=bad)
    rp = S.replay(fx, inputs, trace, (3, 4), grad=False, keep=True)
    drift = S.parity_report(ro.ledger, rp.ledger, (3, 4))["first_drift"]
    assert (drift["chunk"], drift["stream"], drift["layer"]) == (2, "kv", 0)
    assert drift["max_abs_diff"] > 0
    # a different seed drifts at the first window velocity and in the noise ledger
    rp = S.replay(fx, replace(inputs, seed=inputs.seed + 1), ro.trace, (3, 3), grad=False)
    report = S.parity_report(ro.ledger, rp.ledger, (3, 3))
    assert not report["pass"] and report["noise_drift"] is not None
    assert report["first_drift"]["chunk"] == 3


def test_replay_window_validation():
    cfg, fx, inputs = _session("avatar-mini", chunks=2)
    ro = S.rollout(fx, inputs)
    for bad in [(0, 1), (2, 1), (1, 3)]:
        with pytest.raises(ValueError):
            S.replay(fx, inputs, ro.trace, bad)


@pytest.mark.skipif(not fa4_available(), reason="needs CUDA and the FA4 CuTe core")
@pytest.mark.parametrize("variant", VARIANTS)
def test_strict_replay_with_batch_placement(variant):
    cfg, fx, inputs = _session(variant, device="cuda")
    strict = Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend="fa4"))
    with S.deterministic_algorithms():
        ro = S.rollout(fx, inputs, kernels=strict, keep=True)
        for placement in (None, BatchPlacement(3, 1, seed=1)):
            rp = S.replay(
                fx.trainable(),
                inputs,
                ro.trace,
                (5, 7),
                kernels=_replay_kernels(cfg, "fa4", placement),
                keep=True,
            )
            report = S.parity_report(ro.ledger, rp.ledger, (5, 7))
            assert report["pass"], report


@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini"])
@pytest.mark.parametrize("cache_references", [True, False])
def test_history_reuse_within_a_chunk_changes_no_byte(variant, cache_references, monkeypatch):
    cfg = S.tiny_config(variant)
    fx = S.random_fixture(cfg, seed=1)
    inputs = S.random_inputs(
        cfg,
        chunks=8,
        seed=2,
        prompt_changes=(4,),
        reference_changes=(6,),
        cache_references=cache_references,
    )
    built: list[int] = []
    for name in ("ready_pro_history", "ready_mini_history"):
        real = getattr(S, name)
        monkeypatch.setattr(S, name, lambda *a, _f=real, **k: built.append(1) or _f(*a, **k))

    def digests(ledger):
        return [(e.key, e.digest) for e in ledger.entries]

    def grads(replay):
        S.probe_loss(replay.velocities).backward()
        return [None if t.grad is None else t.grad for w in tfx.blocks for t in w.values()]

    reused = S.rollout(fx, inputs)
    # one build per layer and body chunk (chunk 1.. all have a history)
    assert len(built) == len(fx.blocks) * (inputs.num_chunks - 1)
    rebuilt = S.rollout(fx, inputs, cache_history=False)
    assert len(built) == len(fx.blocks) * (inputs.num_chunks - 1)
    assert digests(reused.ledger) == digests(rebuilt.ledger)

    # A golden replay without self-replay needs the history gradient, so it never reuses.
    for kernels in (_replay_kernels(cfg), S.GOLDEN):
        results = []
        for cache in (True, False):
            tfx = fx.trainable()
            rp = S.replay(tfx, inputs, reused.trace, (5, 6), kernels=kernels, cache_history=cache)
            results.append((digests(rp.ledger), grads(rp)))
        assert results[0][0] == results[1][0]
        for a, b in zip(results[0][1], results[1][1]):
            assert (a is None) == (b is None) and (a is None or torch.equal(a, b))
