# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 42: RL objective contract vs the row 26 sealed noise ledger (CPU, pure checks)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.vidu_s3 import flow_step as fs
from rl_engine.models.vidu_s3.config import NUMERICS
from rl_engine.validation.models import vidu_s3_rl_objective as ro
from rl_engine.validation.models.vidu_s3_trajectory import Ledger, noise_drift

VARIANTS = ("avatar-pro", "avatar-mini", "editing-pro", "editing-mini")
TOKENS = 48
HEAD = (16, 48)


def _is_mini(variant):
    return variant.endswith("mini")


def _law(variant, scale=0.5, offset=2):
    n = len(ro.euler_pairs(variant))
    return ro.NoiseLaw("gaussian_step", tuple(scale * (k + 1) for k in range(n)), offset)


def _contract(variant, law=None):
    return ro.ObjectiveContract(variant, "sde_policy_gradient", law or _law(variant))


def _rollout(variant, seed, law, ledger, *, chunks=2, head=True):
    """Sealed chunk noise + SDE Euler steps with a toy velocity; returns per-chunk latents."""
    mini = _is_mini(variant)
    sealed = fs.SealedNoise(seed, bf16_round=NUMERICS[variant].noise_bf16_round, ledger=ledger)
    if head:
        sealed.renoise_head(torch.zeros(HEAD), 0.25)
    sde = ro.SdeStepNoise(seed, variant, law, ledger)
    toy = torch.Generator(device="cpu").manual_seed(99)
    outs = []
    for chunk in range(1, chunks + 1):
        x = sealed.chunk_noise(chunk, TOKENS)
        for k, (t, s) in enumerate(ro.euler_pairs(variant)):
            step = len(NUMERICS[variant].timesteps) - 1 - k
            eps = sde.draw(chunk, step, TOKENS)
            v = torch.randn(TOKENS, 48, generator=toy)
            v = v.to(torch.bfloat16) if mini else v
            x = ro.sde_euler_step(x, v, t, s, law.sigma[k], eps, velocity_bf16=mini)
        outs.append(x)
    return outs


def test_released_tables():
    assert NUMERICS["avatar-pro"].timesteps == (0.0, 0.75, 0.953125, 1.0)
    assert NUMERICS["editing-pro"].timesteps == (0.0, 0.75, 1.0)
    assert ro.euler_pairs("avatar-pro") == [(1.0, 0.953125), (0.953125, 0.75), (0.75, 0.0)]
    assert ro.euler_pairs("editing-pro") == [(1.0, 0.75), (0.75, 0.0)]


@pytest.mark.parametrize("variant", VARIANTS)
def test_declared_draws_match_ledger_order_and_shapes(variant):
    ledger = Ledger("stream")
    _rollout(variant, 5, _law(variant), ledger, chunks=3)
    declared = ro.declared_noise_schedule(
        _contract(variant), chunks=3, tokens=TOKENS, head_shape=HEAD
    )
    assert ro.first_ledger_mismatch(declared, ledger) is None
    n = len(ro.euler_pairs(variant))
    assert len(ledger.noise) == 1 + 3 * (1 + n)
    # chunk_noise leads each chunk, then the steps count down as the released loop does.
    names = [e.key.name for e in ledger.noise[1 : 2 + n]]
    top = len(NUMERICS[variant].timesteps) - 1
    assert names == ["chunk_noise"] + [f"sde_step_noise_s{k}" for k in range(top, 0, -1)]


@pytest.mark.parametrize("variant", ("avatar-pro", "editing-mini"))
def test_ledger_mismatches_are_reported(variant):
    ledger = Ledger("stream")
    _rollout(variant, 5, _law(variant), ledger, chunks=2)
    c = _contract(variant)
    ok = ro.declared_noise_schedule(c, chunks=2, tokens=TOKENS, head_shape=HEAD)
    # wrong chunk count, shape, missing head, deterministic contract vs an SDE ledger
    assert ro.first_ledger_mismatch(
        ro.declared_noise_schedule(c, chunks=3, tokens=TOKENS, head_shape=HEAD), ledger
    )
    assert ro.first_ledger_mismatch(
        ro.declared_noise_schedule(c, chunks=2, tokens=TOKENS + 1, head_shape=HEAD), ledger
    )
    assert ro.first_ledger_mismatch(ro.declared_noise_schedule(c, chunks=2, tokens=TOKENS), ledger)
    det = ro.ObjectiveContract(variant, "reward_weighted_regression", ro.NoiseLaw())
    undeclared = ro.declared_noise_schedule(det, chunks=2, tokens=TOKENS, head_shape=HEAD)
    msg = ro.first_ledger_mismatch(undeclared, ledger)
    assert msg and "sde_step_noise" in msg
    assert ro.first_ledger_mismatch(ok[:-1], ledger)


@pytest.mark.parametrize("variant", VARIANTS)
def test_deterministic_limit_is_the_released_step_bitwise(variant):
    mini = _is_mini(variant)
    g = torch.Generator(device="cpu").manual_seed(3)
    x = torch.randn(TOKENS, 48, generator=g)
    x[0, :4] = torch.tensor([-0.0, 0.0, -1.0, 1.0])  # -0.0 must survive the zero-sigma add
    v = torch.randn(TOKENS, 48, generator=g)
    v = v.to(torch.bfloat16) if mini else v
    eps = torch.randn(TOKENS, 48, generator=g)
    for t, s in ro.euler_pairs(variant):
        got = ro.sde_euler_step(x, v, t, s, 0.0, eps, velocity_bf16=mini)
        if mini:
            ref, _ = fs.euler_step_mini(x, v, t, s)
        else:
            ref = fs.euler_step_pro(x, v, t, s)
        assert got.dtype == ref.dtype and torch.equal(got.view(torch.int32), ref.view(torch.int32))


@pytest.mark.parametrize("variant", VARIANTS)
def test_zero_sigma_rollout_equals_released_loop_and_keeps_the_draws(variant):
    mini = _is_mini(variant)
    zero = ro.NoiseLaw("gaussian_step", (0.0,) * len(ro.euler_pairs(variant)))
    led0, led1 = Ledger("zero"), Ledger("sigma")
    out0 = _rollout(variant, 8, zero, led0)
    out1 = _rollout(variant, 8, _law(variant), led1)
    # released loop: chunk noise only, no step draws
    sealed = fs.SealedNoise(8, bf16_round=NUMERICS[variant].noise_bf16_round)
    sealed.renoise_head(torch.zeros(HEAD), 0.25)
    toy = torch.Generator(device="cpu").manual_seed(99)
    for chunk, got in enumerate(out0, start=1):
        x = sealed.chunk_noise(chunk, TOKENS)
        for t, s in ro.euler_pairs(variant):
            v = torch.randn(TOKENS, 48, generator=toy)
            if mini:
                x, _ = fs.euler_step_mini(x, v.to(torch.bfloat16), t, s)
            else:
                x = fs.euler_step_pro(x, v, t, s)
        assert torch.equal(got, x)
    # the draws do not depend on sigma, and a nonzero sigma really changes the output
    assert noise_drift(led0, led1) is None
    assert not torch.equal(out0[0], out1[0])


def test_step_noise_does_not_shift_the_sealed_chunk_noise():
    led = Ledger("with-sde")
    _rollout("avatar-pro", 21, _law("avatar-pro"), led, chunks=3)
    plain = Ledger("plain")
    sealed = fs.SealedNoise(21, bf16_round=False, ledger=plain)
    sealed.renoise_head(torch.zeros(HEAD), 0.25)
    for chunk in (1, 2, 3):
        sealed.chunk_noise(chunk, TOKENS)
    sealed_only = [e for e in led.noise if not e.key.name.startswith(ro.STEP_NOISE_PREFIX)]
    assert [(e.key, e.digest) for e in sealed_only] == [(e.key, e.digest) for e in plain.noise]


def test_step_noise_fails_closed_on_order_and_seed():
    law = _law("avatar-pro")
    sde = ro.SdeStepNoise(1, "avatar-pro", law)
    with pytest.raises(RuntimeError):
        sde.draw(1, 2, TOKENS)  # step 3 comes first
    sde.draw(1, 3, TOKENS)
    with pytest.raises(RuntimeError):
        sde.draw(1, 3, TOKENS)  # repeated
    sde.draw(1, 2, TOKENS)
    sde.draw(1, 1, TOKENS)
    with pytest.raises(RuntimeError):
        sde.draw(3, 3, TOKENS)  # skipped chunk
    # a different seed offset is a different stream, and the ledger sees it
    a, b = Ledger("a"), Ledger("b")
    ro.SdeStepNoise(1, "avatar-pro", law, a).draw(1, 3, TOKENS)
    ro.SdeStepNoise(1, "avatar-pro", _law("avatar-pro", offset=3), b).draw(1, 3, TOKENS)
    assert noise_drift(a, b) is not None


def test_contract_rejects_undeclared_or_inconsistent_noise_law():
    c = ro.ObjectiveContract
    none = ro.NoiseLaw()
    ro.validate_contract(c("avatar-pro", "reward_weighted_regression", none))
    ro.validate_contract(_contract("editing-pro"))
    bad = [
        c("avatar-pro", "sde_policy_gradient", none),  # undeclared noise law
        c("avatar-pro", "reward_weighted_regression", _law("avatar-pro")),  # unused law
        c("avatar-pro", "dmd", none),  # unknown objective
        c("avatar-9", "reward_weighted_regression", none),  # unknown variant
        c("avatar-pro", "sde_policy_gradient", _law("editing-pro")),  # 2 sigmas, 3 steps
        c("avatar-pro", "sde_policy_gradient", ro.NoiseLaw("gaussian_step", (0.1, -0.1, 0.1))),
        c("avatar-pro", "sde_policy_gradient", ro.NoiseLaw("gaussian_step", (0.1, 0.0, 0.1))),
        c("avatar-pro", "sde_policy_gradient", ro.NoiseLaw("gaussian_step", (0.1,) * 3, 1)),
        c(
            "avatar-pro",
            "sde_policy_gradient",
            ro.NoiseLaw("gaussian_step", (0.1, float("nan"), 1)),
        ),
        c("avatar-pro", "sde_policy_gradient", ro.NoiseLaw("langevin", (0.1,) * 3)),
        c("avatar-pro", "reward_weighted_regression", ro.NoiseLaw("none", (0.1,))),
    ]
    for contract in bad:
        with pytest.raises(ro.ContractError):
            ro.validate_contract(contract)


def test_logprob_metric_needs_a_declared_law():
    with pytest.raises(ro.ContractError, match="undefined"):
        ro.require_logprob_defined(
            ro.ObjectiveContract("avatar-mini", "reward_weighted_regression", ro.NoiseLaw())
        )
    ro.require_logprob_defined(_contract("avatar-mini"))
