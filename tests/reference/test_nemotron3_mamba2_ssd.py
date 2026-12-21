# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Closed-form state, history and gating checks for the independent SSD reference."""

import pytest
import torch

from rl_engine.reference.ssm.mamba2_ssd import reference_mamba2_ssd


@pytest.mark.parametrize("algorithm", ["recurrence", "chunked"])
@pytest.mark.parametrize("fp32_conv_store", [False, True])
def test_zero_bc_keeps_only_the_skip(algorithm, fp32_conv_store):
    # One group of eight heads. Only x passes the four-tap convolution.
    z = torch.ones(1, 2, 512, dtype=torch.float64)
    xbc = z.new_zeros(1, 2, 768)
    xbc[0, 0, 0], xbc[0, 1, 64] = 1, 2
    weight = z.new_zeros(768, 4)
    weight[:, 3] = 1
    dt = z.new_zeros(1, 2, 8)
    gamma = z.new_full((512,), 2)
    state = z.new_ones(1, 8, 64, 128).requires_grad_()
    hist = torch.arange(3, dtype=z.dtype).expand(1, 768, 3)
    out, final, tail = reference_mamba2_ssd(
        z,
        xbc,
        dt,
        weight,
        z.new_zeros(768),
        z.new_zeros(8),
        z.new_zeros(8),
        z.new_ones(8),
        gamma,
        state,
        hist,
        algorithm=algorithm,
        fp32_conv_store=fp32_conv_store,
    )
    # At dt + bias == 0 the step is log(2), beyond the initialization range.
    # A == -1 halves the state at each step. B == C == 0 remove all updates.
    torch.testing.assert_close(final, state * 0.25)
    (ds,) = torch.autograd.grad(final.sum(), state)
    torch.testing.assert_close(ds, torch.full_like(ds, 0.25))
    torch.testing.assert_close(tail[:, :, 0], hist[:, :, -1])
    torch.testing.assert_close(tail[:, :, 1:], xbc.transpose(1, 2))

    x = xbc[:, :, :512]
    mixed = (x / (1 + (-x).exp())).bfloat16().double()
    gated = mixed / (1 + z.new_tensor(-1).exp())
    rms = (gated.square().sum(-1, keepdim=True) / 512 + 1e-5).sqrt()
    torch.testing.assert_close(out, 2 * gated / rms)


def test_chunked_fp32_uses_the_decay_between_tokens():
    # The first step is large but has no input. The following two steps
    # each decay by 1/2. Prefix subtraction in FP32 would lose this factor.
    z = torch.ones(1, 3, 512)
    xbc = torch.zeros(1, 3, 768)
    xbc[0, 1, 0] = xbc[0, 1, 512] = xbc[0, 2, 640] = 1
    w = torch.zeros(768, 4)
    w[:, 3] = 1
    dt = torch.zeros(1, 3, 8)
    dt[:, 0] = 2**20
    args = (z, xbc, dt, w, torch.zeros(768), *(torch.zeros(8) for _ in range(3)), torch.ones(512))
    y, state, _ = reference_mamba2_ssd(*args, dtype=torch.float32, algorithm="chunked")
    expected, final, _ = reference_mamba2_ssd(*args, dtype=torch.float64)
    torch.testing.assert_close(state, final.float())
    torch.testing.assert_close(y, expected.float())
