# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the LTX-2.5 trajectory ledger and its replay (RFC #1208 row 22)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.ltx.schedule import (
    ScheduleError,
    StreamState,
    apply_denoise_mask,
    euler_step,
)


def test_denoise_mask_blend_is_what_the_euler_update_uses():
    clean = torch.tensor([[[8.0], [8.0], [8.0]]], dtype=torch.bfloat16)
    mask = torch.tensor([[[1.0], [0.0], [0.5]]])
    state = StreamState(torch.zeros_like(clean), clean, mask)
    guided = torch.full_like(clean, 2.0)
    assert apply_denoise_mask(state, guided).flatten().tolist() == [2.0, 8.0, 5.0]
    # From sigma 1 to 0 the update lands on the blended prediction.
    sigmas = torch.tensor([1.0, 0.0])
    assert euler_step(state, guided, sigmas, 0).latent.flatten().tolist() == [2.0, 8.0, 5.0]
    with pytest.raises(ScheduleError, match="denoised must match"):
        apply_denoise_mask(state, guided.float())
