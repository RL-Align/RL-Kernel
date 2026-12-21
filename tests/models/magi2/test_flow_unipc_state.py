# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for standalone MAGI-2 Preview Flow UniPC state machine (RFC #1114 row 08)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from rl_engine.models.magi2.flow_unipc import (
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_NUM_TRAIN_TIMESTEPS,
    DEFAULT_SHIFT,
    FlowUniPCConfig,
    FlowUniPCStateMachine,
    build_flow_unipc_schedule,
)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
    if a.dtype == torch.float32:
        bit_dtype = torch.int32
    elif a.dtype == torch.bfloat16:
        bit_dtype = torch.int16
    else:
        raise AssertionError(f"unsupported dtype {a.dtype}")
    return bool(torch.equal(a.contiguous().view(bit_dtype), b.contiguous().view(bit_dtype)))


def _make_velocity_fn(scale: float = 0.35):
    """Smooth deterministic synthetic velocity field v(x, sigma)."""

    def _fn(x: torch.Tensor, sigma: float) -> torch.Tensor:
        return scale * x - (1.0 - sigma) * torch.sin(x)

    return _fn


def test_schedule_matches_pinned_shift7_100_step_formula() -> None:
    sched = build_flow_unipc_schedule(
        num_inference_steps=DEFAULT_NUM_INFERENCE_STEPS,
        num_train_timesteps=DEFAULT_NUM_TRAIN_TIMESTEPS,
        shift=DEFAULT_SHIFT,
    )
    assert sched.num_inference_steps == 100
    assert sched.sigmas.dtype == torch.float32
    assert sched.sigmas.shape == (101,)
    assert sched.timesteps.dtype == torch.int64
    assert sched.timesteps.shape == (100,)
    assert sched.sigmas.device.type == "cpu"
    assert sched.timesteps.device.type == "cpu"

    # Verify exact pinned formula against independent numpy computation.
    alphas = np.linspace(1.0, 1.0 / 1000, 1000)[::-1].copy()
    base = torch.from_numpy(1.0 - alphas).to(torch.float32)
    sigma_max = float(base[0].item())
    sigma_min = float(base[-1].item())
    raw = np.linspace(sigma_max, sigma_min, 101)[:-1]
    shifted = 7.0 * raw / (1.0 + 6.0 * raw)
    expected_sigmas = torch.from_numpy(np.concatenate([shifted, [0.0]]).astype(np.float32))
    expected_timesteps = torch.from_numpy(shifted * 1000.0).to(torch.int64)

    assert _same_bits(sched.sigmas, expected_sigmas)
    assert torch.equal(sched.timesteps, expected_timesteps)
    # Strictly decreasing sigmas ending at exact 0.0.
    assert bool((sched.sigmas[:-1] > sched.sigmas[1:]).all())
    assert float(sched.sigmas[-1].item()) == 0.0
    # Shift=7 pushes mid-schedule sigmas strongly upward (at raw=0.5, 7*0.5/(1+3)=0.875).
    assert math.isclose(float(sched.sigmas[50].item()), 0.875, abs_tol=2e-3)


def test_first_step_warmup_uses_order1_and_skips_corrector() -> None:
    sm = FlowUniPCStateMachine(FlowUniPCConfig(num_inference_steps=10))
    gen = torch.Generator().manual_seed(11)
    x0 = torch.randn((1, 4, 2, 4, 4), generator=gen, dtype=torch.float32)
    v0 = torch.randn((1, 4, 2, 4, 4), generator=gen, dtype=torch.float32)

    res = sm.step(v0, x0, timestep=int(sm.timesteps[0].item()))
    assert res.step_index == 0
    assert res.used_corrector is False
    assert res.predictor_order == 1
    assert res.is_terminal is False
    assert sm.step_index == 1
    assert sm.lower_order_nums == 1
    assert sm.this_order == 1

    # Verify exact analytical order-1 UniP update for flow_prediction (predict_x0=True).
    sigma_s0 = float(sm.sigmas[0].item())
    sigma_t = float(sm.sigmas[1].item())
    alpha_t = 1.0 - sigma_t
    alpha_s0 = 1.0 - sigma_s0
    h = (math.log(alpha_t) - math.log(sigma_t)) - (math.log(alpha_s0) - math.log(sigma_s0))
    h_phi_1 = math.expm1(-h)
    m0 = x0 - sigma_s0 * v0
    expected = (sigma_t / sigma_s0) * x0 - (alpha_t * h_phi_1) * m0

    assert _same_bits(res.corrected_sample, x0)
    assert torch.allclose(res.converted_model_output, m0, atol=1e-6, rtol=1e-6)
    assert torch.allclose(res.prev_sample, expected, atol=1e-6, rtol=1e-6)


def test_full_history_order2_and_corrector_update() -> None:
    sm = FlowUniPCStateMachine(FlowUniPCConfig(num_inference_steps=8, solver_order=2))
    vel_fn = _make_velocity_fn()
    gen = torch.Generator().manual_seed(23)
    x = torch.randn((1, 3, 2, 4, 4), generator=gen, dtype=torch.float32)

    # Step 0: warmup (no corrector, order 1)
    r0 = sm.step(vel_fn(x, float(sm.sigmas[0].item())), x)
    assert not r0.used_corrector and r0.predictor_order == 1

    # Step 1: corrector runs with previous order=1; predictor advances to order=2
    x1 = r0.prev_sample
    r1 = sm.step(vel_fn(x1, float(sm.sigmas[1].item())), x1)
    assert r1.used_corrector is True
    assert r1.predictor_order == 2
    assert not _same_bits(r1.corrected_sample, x1)

    # Step 2: full history (both UniC and UniP run at order=2)
    x2 = r1.prev_sample
    r2 = sm.step(vel_fn(x2, float(sm.sigmas[2].item())), x2)
    assert r2.used_corrector is True
    assert r2.predictor_order == 2
    assert torch.isfinite(r2.prev_sample).all()
    assert sm.lower_order_nums == 2

    # Perturbing the older history slot m1 must change the order-2 update, confirming
    # full 2-step history is genuinely consumed.
    snap = sm.snapshot()
    sm_alt = FlowUniPCStateMachine(FlowUniPCConfig(num_inference_steps=8, solver_order=2))
    sm_alt.load_state(snap)
    assert sm_alt._model_outputs[0] is not None
    sm_alt._model_outputs[0] = sm_alt._model_outputs[0] + 0.25

    v3 = vel_fn(r2.prev_sample, float(sm.sigmas[3].item()))
    r3_base = sm.step(v3, r2.prev_sample)
    r3_alt = sm_alt.step(v3, r2.prev_sample)
    assert not _same_bits(r3_base.prev_sample, r3_alt.prev_sample)


def test_terminal_step_update_and_100_step_released_trajectory() -> None:
    sm = FlowUniPCStateMachine(FlowUniPCConfig())  # released 100-step, order=2, bh2, shift=7
    vel_fn = _make_velocity_fn()
    gen = torch.Generator().manual_seed(42)
    x = torch.randn((1, 4, 2, 4, 4), generator=gen, dtype=torch.float32)

    results = []
    for i in range(100):
        t = int(sm.timesteps[i].item())
        sigma = float(sm.sigmas[i].item())
        res = sm.step(vel_fn(x, sigma), x, timestep=t)
        results.append(res)
        x = res.prev_sample
        assert torch.isfinite(x).all(), f"non-finite output at step {i}"

    assert len(results) == 100
    assert sm.is_finished is True
    assert results[0].used_corrector is False and results[0].predictor_order == 1
    assert all(r.used_corrector and r.predictor_order == 2 for r in results[1:99])

    # Terminal step (index 99): lower_order_final drops predictor order to 1, sigma_next == 0.0,
    # and prev_sample equals exact converted x0 prediction.
    last = results[-1]
    assert last.step_index == 99
    assert last.is_terminal is True
    assert last.used_corrector is True
    assert last.predictor_order == 1
    assert last.sigma_next == 0.0
    assert _same_bits(last.prev_sample, last.converted_model_output)

    # Stepping past terminal raises RuntimeError.
    with pytest.raises(RuntimeError, match="already completed"):
        sm.step(torch.zeros_like(x), x)


def test_reset_and_snapshot_restore_are_bitwise_identical() -> None:
    cfg = FlowUniPCConfig(num_inference_steps=16, solver_order=2, shift=7.0)
    sm = FlowUniPCStateMachine(cfg)
    vel_fn = _make_velocity_fn()
    gen = torch.Generator().manual_seed(99)
    x_init = torch.randn((1, 4, 2, 4, 4), generator=gen, dtype=torch.float32)

    # Run 1 + capture mid-trajectory snapshot at step 5.
    x = x_init.clone()
    mid_snap = None
    mid_x = None
    traj_1 = []
    for i in range(cfg.num_inference_steps):
        if i == 5:
            mid_snap = sm.snapshot()
            mid_x = x.clone()
        res = sm.step(vel_fn(x, float(sm.sigmas[i].item())), x)
        traj_1.append(res.prev_sample)
        x = res.prev_sample

    # Reset and run 2: must match Run 1 bit-for-bit at every step.
    sm.reset()
    assert sm.step_index == 0
    assert sm.lower_order_nums == 0
    assert sm.this_order is None
    assert sm.is_finished is False

    x = x_init.clone()
    for i in range(cfg.num_inference_steps):
        res = sm.step(vel_fn(x, float(sm.sigmas[i].item())), x)
        assert _same_bits(res.prev_sample, traj_1[i]), f"reset drift at step {i}"
        x = res.prev_sample

    # Snapshot restore at step 5 on a fresh instance: remaining steps must be bit-identical.
    assert mid_snap is not None and mid_x is not None
    sm_replay = FlowUniPCStateMachine(cfg)
    sm_replay.load_state(mid_snap)
    x = mid_x.clone()
    for i in range(5, cfg.num_inference_steps):
        res = sm_replay.step(vel_fn(x, float(sm_replay.sigmas[i].item())), x)
        assert _same_bits(res.prev_sample, traj_1[i]), f"replay drift at step {i}"
        x = res.prev_sample


@pytest.mark.parametrize("predict_x0", [True, False])
def test_constant_velocity_linear_flow_recovers_exact_clean_sample(predict_x0: bool) -> None:
    """For exact linear flow x_t = (1 - sigma) * x0 + sigma * eps with constant v = eps - x0,
    UniPC must recover x0 accurately at sigma=0 for both predict_x0=True and False."""
    sm = FlowUniPCStateMachine(
        FlowUniPCConfig(num_inference_steps=20, shift=7.0, predict_x0=predict_x0)
    )
    gen = torch.Generator().manual_seed(7)
    x0 = torch.randn((1, 4, 2, 4, 4), generator=gen, dtype=torch.float32)
    eps = torch.randn((1, 4, 2, 4, 4), generator=gen, dtype=torch.float32)
    v_const = eps - x0
    sigma0 = float(sm.sigmas[0].item())
    x = (1.0 - sigma0) * x0 + sigma0 * eps

    for _ in range(sm.num_inference_steps):
        x = sm.step(v_const, x).prev_sample

    # predict_x0=False divides by alpha_0 = 1 - sigma_max = 1e-3, giving ~1e-3 FP32 error.
    tol = 1e-5 if predict_x0 else 5e-3
    assert torch.allclose(x, x0, atol=tol, rtol=tol)


def test_load_state_rejects_inconsistent_snapshots() -> None:
    from rl_engine.models.magi2.flow_unipc import FlowUniPCState

    sm = FlowUniPCStateMachine(FlowUniPCConfig(num_inference_steps=8, solver_order=2))
    t = torch.zeros((1, 2, 4), dtype=torch.float32)

    # step_index=1 with this_order=2 (exceeds min(solver_order, step_index)=1) -> rejected.
    with pytest.raises(ValueError, match="this_order"):
        sm.load_state(
            FlowUniPCState(
                step_index=1,
                lower_order_nums=1,
                this_order=2,
                last_sample=t,
                model_outputs=(None, t),
                timestep_list=(None, 999),
            )
        )

    # step_index=0 with non-zero lower_order_nums -> rejected.
    with pytest.raises(ValueError, match="lower_order_nums"):
        sm.load_state(
            FlowUniPCState(
                step_index=0,
                lower_order_nums=1,
                this_order=None,
                last_sample=None,
                model_outputs=(None, None),
                timestep_list=(None, None),
            )
        )

    # step_index=2 missing older history slot model_outputs[0] -> rejected.
    with pytest.raises(ValueError, match="model_outputs"):
        sm.load_state(
            FlowUniPCState(
                step_index=2,
                lower_order_nums=2,
                this_order=2,
                last_sample=t,
                model_outputs=(None, t),
                timestep_list=(None, 990),
            )
        )

    # Mismatched tensor dtype between last_sample and model_outputs -> rejected.
    with pytest.raises(ValueError, match="metadata does not match"):
        sm.load_state(
            FlowUniPCState(
                step_index=1,
                lower_order_nums=1,
                this_order=1,
                last_sample=t,
                model_outputs=(None, t.to(torch.bfloat16)),
                timestep_list=(None, 999),
            )
        )


def test_validation_rejects_bad_config_and_inputs() -> None:
    with pytest.raises(ValueError, match="solver_order"):
        FlowUniPCConfig(solver_order=3)
    with pytest.raises(ValueError, match="solver_type"):
        FlowUniPCConfig(solver_type="rk4")
    with pytest.raises(ValueError, match="shift"):
        FlowUniPCConfig(shift=0.0)
    with pytest.raises(ValueError, match="num_inference_steps"):
        FlowUniPCConfig(num_inference_steps=0)

    sm = FlowUniPCStateMachine(FlowUniPCConfig(num_inference_steps=4))
    x = torch.zeros((1, 2, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="shape"):
        sm.step(torch.zeros((1, 3, 4)), x)
    with pytest.raises(ValueError, match="non-finite"):
        sm.step(torch.full_like(x, float("nan")), x)
    with pytest.raises(ValueError, match="timestep mismatch"):
        sm.step(torch.zeros_like(x), x, timestep=-1)

    sm.step(torch.zeros_like(x), x)
    with pytest.raises(ValueError, match="dtype"):
        sm.step(torch.zeros_like(x, dtype=torch.bfloat16), x.to(torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_trajectory_matches_cpu_and_is_bitwise_deterministic() -> None:
    cfg = FlowUniPCConfig(num_inference_steps=20, solver_order=2, shift=7.0)
    vel_fn = _make_velocity_fn()
    gen = torch.Generator().manual_seed(123)
    x_cpu_init = torch.randn((1, 4, 2, 4, 4), generator=gen, dtype=torch.float32)

    sm_cpu = FlowUniPCStateMachine(cfg)
    x_cpu = x_cpu_init.clone()
    for i in range(cfg.num_inference_steps):
        x_cpu = sm_cpu.step(vel_fn(x_cpu, float(sm_cpu.sigmas[i].item())), x_cpu).prev_sample

    device = torch.device("cuda")
    sm_cuda_1 = FlowUniPCStateMachine(cfg)
    sm_cuda_2 = FlowUniPCStateMachine(cfg)
    x_c1 = x_cpu_init.to(device)
    x_c2 = x_cpu_init.to(device)
    for i in range(cfg.num_inference_steps):
        s = float(sm_cuda_1.sigmas[i].item())
        x_c1 = sm_cuda_1.step(vel_fn(x_c1, s), x_c1).prev_sample
        x_c2 = sm_cuda_2.step(vel_fn(x_c2, s), x_c2).prev_sample

    assert _same_bits(x_c1, x_c2)
    assert torch.allclose(x_c1.cpu(), x_cpu, atol=1e-5, rtol=1e-5)
