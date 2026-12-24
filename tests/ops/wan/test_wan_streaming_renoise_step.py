# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Streaming Wan re-noising step & log-prob (RFC #1354 row 08, Probe A07)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.wan.renoise_step import wan_renoise_logprob, wan_renoise_step
from rl_engine.reference.wan.renoise_step import (
    SELF_FORCING_NOMINAL_STEPS,
    RecordedSigmaPair,
    float32_bits,
    renoise_logprob_reference_fp64,
    renoise_step_reference_fp64,
    self_forcing_shifted_schedule,
    tempact_compute_log_prob_reference,
)

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _assert_bytes(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _limit(op_class: str, dtype: torch.dtype, *, gradient: bool = False):
    return resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class=op_class,
        dtype=dtype,
    )


def _recipe_pairs() -> list[RecordedSigmaPair]:
    sigmas, _ = self_forcing_shifted_schedule()
    vals = [float(sigmas[1000 - nom].item()) for nom in SELF_FORCING_NOMINAL_STEPS] + [0.0]
    return [RecordedSigmaPair.from_values(vals[i], vals[i + 1]) for i in range(4)]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("step_idx", [0, 1, 2])
def test_renoise_step_logprob_vs_fp64_and_tempact(device, step_idx):
    pair = _recipe_pairs()[step_idx]
    g = torch.Generator(device=device).manual_seed(100 + step_idx)
    shape = (4, 16, 3, 6, 8)
    x = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    v = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    eps = torch.randn(shape, device=device, generator=g, dtype=torch.float32)

    x0, x_next = wan_renoise_step(x, v, pair, noise=eps)
    x0_ref, x_next_ref = renoise_step_reference_fp64(x, v, pair, noise=eps)
    lim_elem = _limit("elementwise", torch.float32)
    torch.testing.assert_close(x0, x0_ref.float(), atol=lim_elem.atol, rtol=lim_elem.rtol)
    torch.testing.assert_close(x_next, x_next_ref.float(), atol=lim_elem.atol, rtol=lim_elem.rtol)

    # Log-prob and analytic velocity gradient vs FP64 golden & TempAct formula.
    v_req = v.clone().requires_grad_(True)
    lp = wan_renoise_logprob(x, v_req, x_next, pair)
    grad_lp = torch.tensor([0.7, -1.2, 0.3, 1.5], device=device, dtype=torch.float32)
    (dv,) = torch.autograd.grad(lp, (v_req,), grad_lp)

    v_ref = v.double().requires_grad_(True)
    lp_ref = renoise_logprob_reference_fp64(x, v_ref, x_next, pair)
    (dv_ref,) = torch.autograd.grad(lp_ref, (v_ref,), grad_lp.double())

    lp_tempact = tempact_compute_log_prob_reference(x, x_next, v, pair.sigma, pair.sigma_next)

    lim_lp = _limit("logprob", torch.float32)
    lim_grad = _limit("elementwise", torch.float32, gradient=True)
    torch.testing.assert_close(lp, lp_ref.float(), atol=lim_lp.atol, rtol=lim_lp.rtol)
    torch.testing.assert_close(lp, lp_tempact, atol=lim_lp.atol, rtol=lim_lp.rtol)
    torch.testing.assert_close(dv, dv_ref.float(), atol=lim_grad.atol, rtol=lim_grad.rtol)


@pytest.mark.parametrize("device", _DEVICES)
def test_renoise_step_logprob_batch_invariance(device):
    pair = _recipe_pairs()[1]
    g = torch.Generator(device=device).manual_seed(777)
    shape = (4, 16, 3, 6, 8)
    x = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    v = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    eps = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    grad_lp = torch.tensor([1.0, -0.5, 0.25, 0.75], device=device, dtype=torch.float32)

    x0_all, x_next_all = wan_renoise_step(x, v, pair, noise=eps)
    v_all = v.clone().requires_grad_(True)
    lp_all = wan_renoise_logprob(x, v_all, x_next_all, pair)
    (dv_all,) = torch.autograd.grad(lp_all, (v_all,), grad_lp)

    # Evaluating each sample alone (B=1) must match bitwise.
    for i in range(shape[0]):
        x0_one, x_next_one = wan_renoise_step(
            x[i : i + 1], v[i : i + 1], pair, noise=eps[i : i + 1]
        )
        _assert_bytes(x0_one, x0_all[i : i + 1])
        _assert_bytes(x_next_one, x_next_all[i : i + 1])

        v_one = v[i : i + 1].clone().requires_grad_(True)
        lp_one = wan_renoise_logprob(x[i : i + 1], v_one, x_next_one, pair)
        (dv_one,) = torch.autograd.grad(lp_one, (v_one,), grad_lp[i : i + 1])
        _assert_bytes(lp_one, lp_all[i : i + 1])
        _assert_bytes(dv_one, dv_all[i : i + 1])

    # Shuffled batch order must also match bitwise after unshuffling.
    perm = torch.tensor([3, 0, 2, 1], device=device)
    inv = perm.argsort()
    v_shuf = v[perm].clone().requires_grad_(True)
    lp_shuf = wan_renoise_logprob(x[perm], v_shuf, x_next_all[perm], pair)
    (dv_shuf,) = torch.autograd.grad(lp_shuf, (v_shuf,), grad_lp[perm])
    _assert_bytes(lp_shuf[inv], lp_all)
    _assert_bytes(dv_shuf[inv], dv_all)


@pytest.mark.parametrize("device", _DEVICES)
def test_renoise_step_terminal_and_probe_a07(device):
    pairs = _recipe_pairs()
    terminal = pairs[3]
    assert terminal.is_terminal

    x = torch.randn((2, 4, 2, 4, 4), device=device)
    v = torch.randn_like(x)

    # Terminal step returns x0 with no noise consumed.
    x0, x_next = wan_renoise_step(x, v, terminal)
    _assert_bytes(x0, x_next)

    # Passing noise on the terminal step is rejected.
    with pytest.raises(ValueError, match="terminal step"):
        wan_renoise_step(x, v, terminal, noise=torch.randn_like(x))

    # Requesting log-probability on step 4 (sigma_next == 0) is rejected.
    with pytest.raises(ValueError, match="undefined on the terminal step"):
        wan_renoise_logprob(x, v, x_next, terminal)

    # Probe A07: at the recipe's 4 steps, table lookup and t / 1000 agree bit-for-bit.
    sigmas, timesteps = self_forcing_shifted_schedule()
    for nom in SELF_FORCING_NOMINAL_STEPS:
        idx = 1000 - nom
        s_tab = float(sigmas[idx].item())
        s_div = float((timesteps[idx] / 1000.0).item())
        assert float32_bits(s_tab) == float32_bits(s_div)

    # Probe A07: at nominal step 937 (before shift, index 63), table value and t / 1000
    # differ by exactly 1 FP32 ULP, and wan_renoise_logprob must reject the mismatch.
    idx_937 = 1000 - 937
    s_tab_937 = float(sigmas[idx_937].item())
    s_div_937 = float((timesteps[idx_937] / 1000.0).item())
    assert abs(float32_bits(s_div_937) - float32_bits(s_tab_937)) == 1

    recorded_937 = RecordedSigmaPair.from_values(s_tab_937, 0.5)
    # Matching exact bits succeeds.
    lp_ok = wan_renoise_logprob(x, v, x, recorded_937, sigma=s_tab_937, sigma_next=0.5)
    assert torch.isfinite(lp_ok).all()
    # 1-ULP mismatch is rejected fail-closed.
    with pytest.raises(ValueError, match="differs from the recorded transition in FP32 bits"):
        wan_renoise_logprob(x, v, x, recorded_937, sigma=s_div_937, sigma_next=0.5)


@pytest.mark.parametrize("device", _DEVICES)
def test_renoise_step_logprob_bf16_velocity(device):
    """Wan models emit BF16 velocities; step/log-prob run in FP32 and grad casts once."""
    pair = _recipe_pairs()[1]
    g = torch.Generator(device=device).manual_seed(512)
    shape = (4, 16, 3, 6, 8)
    x = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    v_bf16 = torch.randn(shape, device=device, generator=g, dtype=torch.float32).bfloat16()
    eps = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    grad_lp = torch.tensor([0.5, -1.0, 0.25, 1.25], device=device, dtype=torch.float32)

    x0, x_next = wan_renoise_step(x, v_bf16, pair, noise=eps)
    assert x0.dtype == torch.float32 and x_next.dtype == torch.float32

    v_req = v_bf16.clone().requires_grad_(True)
    lp = wan_renoise_logprob(x, v_req, x_next, pair)
    assert lp.dtype == torch.float32
    (dv_bf16,) = torch.autograd.grad(lp, (v_req,), grad_lp)
    assert dv_bf16.dtype == torch.bfloat16

    v_f32_req = v_bf16.float().requires_grad_(True)
    lp_f32 = wan_renoise_logprob(x, v_f32_req, x_next, pair)
    (dv_f32,) = torch.autograd.grad(lp_f32, (v_f32_req,), grad_lp)
    _assert_bytes(lp, lp_f32)
    _assert_bytes(dv_bf16, dv_f32.bfloat16())

    # Batch invariance with BF16 velocities.
    for i in range(shape[0]):
        v_one = v_bf16[i : i + 1].clone().requires_grad_(True)
        lp_one = wan_renoise_logprob(x[i : i + 1], v_one, x_next[i : i + 1], pair)
        (dv_one,) = torch.autograd.grad(lp_one, (v_one,), grad_lp[i : i + 1])
        _assert_bytes(lp_one, lp[i : i + 1])
        _assert_bytes(dv_one, dv_bf16[i : i + 1])


def test_renoise_validation_rejects_bad_inputs():
    pair = _recipe_pairs()[0]
    x = torch.randn((2, 4, 2, 4, 4))
    v = torch.randn_like(x)
    x_bad = x.clone()
    x_bad[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        wan_renoise_step(x_bad, v, pair, noise=torch.randn_like(x))
    with pytest.raises(ValueError, match="shape"):
        wan_renoise_step(x, v[:1], pair, noise=torch.randn_like(x))
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        RecordedSigmaPair.from_values(1.1, 0.5)
    with pytest.raises(ValueError, match="finite"):
        RecordedSigmaPair.from_values(float("nan"), 0.5)
    with pytest.raises(ValueError, match="strictly less than sigma"):
        RecordedSigmaPair.from_values(0.25, 0.75)
    with pytest.raises(ValueError, match="strictly less than sigma"):
        RecordedSigmaPair.from_values(0.5, 0.5)
    with pytest.raises(ValueError, match="must not require grad"):
        wan_renoise_logprob(x.clone().requires_grad_(True), v, x, pair)
    with pytest.raises(ValueError, match="must not require grad"):
        wan_renoise_logprob(x, v, x.clone().requires_grad_(True), pair)


@pytest.mark.parametrize("device", _DEVICES)
def test_renoise_logprob_full_chunk_scaled_grad(device):
    """Verify full Streaming Wan chunk (1, 16, 3, 60, 104) with non-trivial grad sensitivity."""
    pair = _recipe_pairs()[1]
    g = torch.Generator(device=device).manual_seed(2026)
    shape = (1, 16, 3, 60, 104)
    num_elem = 16 * 3 * 60 * 104
    x = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    v = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    eps = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    _, x_next = wan_renoise_step(x, v, pair, noise=eps)

    # Scale grad_lp by num_elem so d(log_prob)/dv has O(1) RMS and zeros cannot pass.
    grad_lp = torch.tensor([float(num_elem)], device=device, dtype=torch.float32)
    v_req = v.clone().requires_grad_(True)
    lp = wan_renoise_logprob(x, v_req, x_next, pair)
    (dv,) = torch.autograd.grad(lp, (v_req,), grad_lp)

    v_ref = v.double().requires_grad_(True)
    lp_ref = renoise_logprob_reference_fp64(x, v_ref, x_next, pair)
    (dv_ref,) = torch.autograd.grad(lp_ref, (v_ref,), grad_lp.double())

    lim_lp = _limit("logprob", torch.float32)
    lim_grad = _limit("elementwise", torch.float32, gradient=True)
    torch.testing.assert_close(lp, lp_ref.float(), atol=lim_lp.atol, rtol=lim_lp.rtol)
    torch.testing.assert_close(dv, dv_ref.float(), atol=lim_grad.atol, rtol=lim_grad.rtol)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            torch.zeros_like(dv), dv_ref.float(), atol=lim_grad.atol, rtol=lim_grad.rtol
        )
