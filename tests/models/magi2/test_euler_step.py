# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.magi2.euler_step import euler_step

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("channels,shift", [(48, 7), (64, 3)])
def test_rollout_and_replay(device, channels, shift):
    # SGLang Magi2EulerScheduler builds both grids on CPU in FP32.
    t = torch.linspace(1, 0, 11, dtype=torch.float32)
    grid = shift * t / (1 + (shift - 1) * t)
    gen = torch.Generator(device=device).manual_seed(165425)
    sample = torch.randn(247, channels, device=device, generator=gen)
    static = torch.arange(len(sample), device=device) % 7 == 0
    sample[0, 0] = -0.0
    initial = sample.clone()
    tolerance = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="elementwise", dtype=torch.float32
    )
    for step in range(10):
        v = torch.randn(sample.shape, device=device, generator=gen)
        dt = (grid[step] - grid[step + 1]).to(device)
        expected = sample.clone()
        expected[~static] -= v[~static] * dt
        gold = sample.double() - v.double() * (grid[step].double() - grid[step + 1].double()).to(
            device
        )
        gold[static] = sample[static].double()
        actual = euler_step(sample, v, grid, step, static=static)
        replay = euler_step(sample, v, grid.to(device), step, static=static)
        for ref in (expected, replay):
            assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
        torch.testing.assert_close(actual.double(), gold, atol=tolerance.atol, rtol=tolerance.rtol)
        if channels == 48:

            def video(x):
                return x.T.reshape(48, 1, 13, 19)

            frames = euler_step(video(sample), video(v), grid, step, static=static.view(1, 13, 19))
            assert torch.equal(frames.view(torch.int32), video(actual).view(torch.int32))
        sample = actual
    assert torch.equal(sample[static].view(torch.int32), initial[static].view(torch.int32))


def test_two_roundings():
    # The exact product is 1 - 2**-26. FP32 multiplication rounds it to 1.
    x = torch.ones(1, 64)
    v = x * (1 + 2**-13)
    grid = torch.tensor([1 - 2**-13, 0.0])
    assert torch.equal(euler_step(x, v, grid, 0), torch.zeros_like(x))
    assert (x.double() - v.double() * grid[0]).min() > 0


def test_reject_invalid_record():
    x = torch.ones(2, 48)
    grid = torch.tensor([1.0, 0.0])
    for step in (-1, 1, True):
        with pytest.raises(ValueError, match="consecutive"):
            euler_step(x, x, grid, step)
    with pytest.raises(TypeError, match="FP32"):
        euler_step(x, x, grid.bfloat16(), 0)
    with pytest.raises(ValueError, match="velocity"):
        euler_step(x, x[:1], grid, 0)
    with pytest.raises(ValueError, match="boolean"):
        euler_step(x, x, grid, 0, static=torch.ones(48, dtype=torch.bool))
    with pytest.raises(ValueError, match="boolean"):
        euler_step(x, x, grid, 0, static=torch.ones(2, dtype=torch.int8))
