# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 41: strict training replay provider (CPU plumbing; GPU arithmetic is the gate)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.lora import LoRASpec, init_adapter
from rl_engine.models.vidu_s3.profile import ProfileError
from rl_engine.models.vidu_s3.replay_provider import ProviderError, ReplayProvider, unreached

DENSE = ("qkv", "proj", "mlp_fc1", "mlp_fc2")


def fake_lora(x, w, a, b, s):
    """Pure-torch stand-in of the contract arithmetic (the GPU gate runs the real one)."""
    low = (x.float() @ a.float().t()) @ b.float().t()
    return (x.float() @ w.float().t() + s * low).to(x.dtype)


def make(variant="avatar-mini", chunks=3, adapter=True, layers=2, **kw):
    cfg = S.tiny_config(variant, layers)
    fx = S.random_fixture(cfg, seed=1)
    inputs = S.random_inputs(cfg, chunks=chunks, seed=2)
    ad = None
    if adapter:
        spec = LoRASpec(rank=4, alpha=8.0, kinds=DENSE)
        ad = init_adapter(cfg, range(layers), spec, seed=3, b_zero=False)
    kw.setdefault("linear_fn", fake_lora)
    return ReplayProvider(fx, inputs, component=variant, adapter=ad, **kw)


def test_profile_guard_refuses_everything_off_strict():
    cfg = S.tiny_config("avatar-mini")
    fx, inputs = S.random_fixture(cfg), S.random_inputs(cfg, chunks=2)
    with pytest.raises(ProviderError):
        ReplayProvider(fx, inputs, component="avatar-mini", profile="released_int8")
    with pytest.raises(ProfileError):
        ReplayProvider(fx, inputs, component="avatar-mini", attention=("sage_sm90",))
    with pytest.raises(ProfileError):
        ReplayProvider(fx, inputs, component="avatar-mini", profile="released_w4a8")
    with pytest.raises(ProviderError):
        ReplayProvider(fx, inputs, component="avatar-pro")  # fixture is Mini


def test_adapter_replay_trains_only_the_adapter():
    p = make()
    ro = p.rollout()
    out = p.forward(ro.trace, (2, 3))
    assert out.on_policy and len(out.records) == 2 * (len(p.fx.cfg.numerics.timesteps) - 1)
    assert all(r.velocity.requires_grad for r in out.records)
    assert all(r.t > r.next_t for r in out.records)
    grads = p.backward(S.probe_loss(out.velocities()))
    assert len(grads) == 2 * len(p.adapter.tensors)
    assert all(bool(torch.isfinite(g.float()).all()) for g in grads.values() if g is not None)
    last = p.fx.cfg.num_layers - 1  # its audio outputs never feed the video velocity
    dead = {
        f"vidu_blocks.{last}.{n}.{ab}"
        for n in (
            "a_mlp.linear_fc1.weight",
            "a_mlp.linear_fc2.weight",
            "self_attention.a_proj.weight",
        )
        for ab in "AB"
    }
    assert set(unreached(grads)) == dead
    assert any(bool((g != 0).any()) for k, g in grads.items() if k.endswith(".B") and g is not None)
    assert all(w.grad is None for blk in p.fx.blocks for w in blk.values())  # base frozen


def test_pro_unreached_targets_are_conditioning_streams_only():
    cfg = S.tiny_config("avatar-pro")
    fx, inputs = S.random_fixture(cfg, seed=1), S.random_inputs(cfg, chunks=3, seed=2)
    ad = init_adapter(cfg, [0, 1], LoRASpec(4, 8.0, kinds=DENSE), seed=3, b_zero=False)
    p = ReplayProvider(fx, inputs, component="avatar-pro", adapter=ad, linear_fn=fake_lora)
    out = p.forward(p.rollout().trace, (2, 3))
    miss = unreached(p.backward(S.probe_loss(out.velocities())))
    assert miss and not any(".x_" in k or "x_mlp" in k for k in miss)
    # the caption stream is a cached condition built before the window: the window cannot train it
    assert any("0.self_attention.c_qkv" in k for k in miss)


def test_replay_equals_rollout_on_the_window_under_the_same_adapter():
    p = make()
    ro = p.rollout()
    out = p.forward(ro.trace, (2, 3))
    assert S.parity_report(ro.ledger, out.ledger, (2, 3))["pass"]


def test_zero_b_adapter_gives_zero_a_gradient_but_trains_b():
    cfg = S.tiny_config("avatar-mini")
    fx, inputs = S.random_fixture(cfg, seed=1), S.random_inputs(cfg, chunks=2, seed=2)
    ad = init_adapter(cfg, range(2), LoRASpec(4, 8.0, kinds=DENSE), seed=3)  # B = 0
    p = ReplayProvider(fx, inputs, component="avatar-mini", adapter=ad, linear_fn=fake_lora)
    out = p.forward(p.rollout().trace, (1, 2))
    grads = p.backward(S.probe_loss(out.velocities()))
    assert all(
        not bool((g != 0).any()) for k, g in grads.items() if k.endswith(".A") and g is not None
    )
    assert any(bool((g != 0).any()) for k, g in grads.items() if k.endswith(".B") and g is not None)


def test_prefix_is_detached_grad_work_depends_on_the_window_only():
    p = make(chunks=5)
    tr = p.rollout().trace
    outs = {a: p.forward(tr, (a, a)) for a in (1, 2, 3, 4, 5)}
    # chunk 1 is the clean sink: its evaluation adds one committing forward, so compare from 2 on
    assert len({outs[a].grad_calls for a in (2, 3, 4, 5)}) == 1
    assert outs[1].grad_calls > outs[2].grad_calls
    steps = {outs[a].nograd_calls - outs[a - 1].nograd_calls for a in (2, 3, 4, 5)}
    assert len(steps) == 1 and steps.pop() > 0  # each prefix chunk costs one fixed no-grad rebuild
    nograd = p.forward(tr, (2, 3), grad=False)
    assert nograd.grad_calls == 0 and not nograd.records[0].velocity.requires_grad


def test_off_policy_is_reported_not_hidden():
    p = make()
    tr = p.rollout().trace
    p.adapter.version += 1  # an optimizer step between rollout and replay
    out = p.forward(tr, (1, 2))
    assert (out.trace_version, out.adapter_version, out.on_policy) == (0, 1, False)


def test_a_bypassed_target_is_an_error_not_a_skip():
    p = make()
    key = next(iter(p.adapter.tensors))
    p._by_key[key] = p._by_key[key].clone()  # no call site holds this tensor any more
    with pytest.raises(ProviderError, match="never ran"):
        p.rollout()


def test_expert_targets_and_unfrozen_bases_are_refused():
    cfg = S.tiny_config("avatar-pro")
    fx, inputs = S.random_fixture(cfg), S.random_inputs(cfg, chunks=2)
    full = init_adapter(cfg, [1], LoRASpec(4, 8.0), seed=0)  # default kinds include experts
    with pytest.raises(ProviderError, match="per-expert"):
        ReplayProvider(fx, inputs, component="avatar-pro", adapter=full, linear_fn=fake_lora)
    dense = init_adapter(cfg, [0], LoRASpec(4, 8.0, kinds=DENSE), seed=0)
    live = S.random_fixture(cfg).trainable()  # requires_grad base weights
    with pytest.raises(ProviderError, match="frozen"):
        ReplayProvider(live, inputs, component="avatar-pro", adapter=dense, linear_fn=fake_lora)


def test_pro_dense_adapter_runs_and_binds_every_target():
    cfg = S.tiny_config("avatar-pro")
    fx, inputs = S.random_fixture(cfg, seed=1), S.random_inputs(cfg, chunks=2, seed=2)
    ad = init_adapter(cfg, [0, 1], LoRASpec(4, 8.0, kinds=DENSE), seed=3, b_zero=False)
    p = ReplayProvider(fx, inputs, component="avatar-pro", adapter=ad, linear_fn=fake_lora)
    ro = p.rollout()
    out = p.forward(ro.trace, (1, 2))
    assert set(out.targets_hit) == set(ad.tensors)
    assert S.parity_report(ro.ledger, out.ledger, (1, 2))["pass"]


def test_backward_refuses_a_loss_without_history_or_not_scalar():
    p = make()
    out = p.forward(p.rollout().trace, (1, 1))
    with pytest.raises(ProviderError):
        p.backward(out.records[0].velocity)  # not a scalar
    with pytest.raises(ProviderError):
        p.backward(torch.tensor(1.0))  # no autograd history


def test_without_an_adapter_the_base_weights_train_like_row_14():
    p = make(adapter=False)
    out = p.forward(p.rollout().trace, (1, 2))
    grads = p.backward(S.probe_loss(out.velocities()))
    assert grads and any(g is not None and bool((g != 0).any()) for g in grads.values())


@pytest.mark.parametrize("variant", ["avatar-mini", "avatar-pro"])
def test_a_kernel_set_with_its_own_dense_hooks_still_runs_the_adapter(variant):
    """Strict sets bring ``linear`` / MLP hooks that never call ``F.linear``."""
    from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels

    base_linear, plain_calls = F.linear, []

    def dense(x, w, lora):
        plain_calls.append(lora is None)
        return base_linear(x, w) if lora is None else fake_lora(x, w, lora.a, lora.b, lora.scale)

    def mlp(act):
        def call(x, fc1, fc2, lora1=None, lora2=None):
            return dense(act(dense(x, fc1, lora1)), fc2, lora2)

        return call

    def swiglu(h):
        gate, up = h.chunk(2, -1)
        return (F.silu(gate.float()) * up.float()).to(h.dtype)

    hooks = Kernels(linear=base_linear, gelu_mlp=mlp(F.gelu), swiglu_mlp=mlp(swiglu))
    cfg = S.tiny_config(variant)
    fx = S.random_fixture(cfg, seed=1)
    inputs = S.random_inputs(cfg, chunks=3, seed=2)
    adapter = init_adapter(cfg, fx.layer_ids, LoRASpec(4, 8.0, kinds=DENSE), seed=0, b_zero=False)
    out = []
    for kernels in (GOLDEN, hooks):
        p = ReplayProvider(
            fx, inputs, component=variant, adapter=adapter, kernels=kernels, linear_fn=fake_lora
        )
        ro = p.rollout()
        win = p.forward(ro.trace, (1, 2))
        out.append((ro.latents[-1], win.targets_hit, win.grad_calls, win.nograd_calls))
    assert torch.equal(out[0][0], out[1][0]) and out[0][1:] == out[1][1:]
    assert plain_calls and not any(plain_calls)  # every MLP weight here is an adapter target


def test_the_version_belongs_to_the_trace_not_to_the_last_rollout():
    p = make()
    v0 = p.rollout().trace
    p.adapter.version += 1
    v1 = p.rollout().trace
    old, new = p.forward(v0, (1, 2)), p.forward(v1, (1, 2))
    assert (old.trace_version, old.adapter_version, old.on_policy) == (0, 1, False)
    assert (new.trace_version, new.adapter_version, new.on_policy) == (1, 1, True)
    with pytest.raises(ProviderError, match="the trace is from version 0"):
        p.forward(v0, (1, 2), trace_version=1)
    with pytest.raises(ProviderError, match="mixes adapter versions"):
        p.forward([*v0[:1], *v1[1:]], (1, 2))


@pytest.mark.parametrize("gemm", ["torch", "fast"])
def test_an_unusable_gemm_is_refused_before_any_rollout(gemm):
    with pytest.raises(ProviderError, match="gemm must be one of"):
        make(linear_fn=None, gemm=gemm)
