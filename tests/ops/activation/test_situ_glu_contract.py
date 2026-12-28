# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-safe contract tests of the strict SiTU-GLU operator (no CUDA needed)."""

from types import SimpleNamespace

import pytest
import torch

from rl_engine.ops.activation.situ_glu import (
    SITU_PROFILES,
    kimi_k31_situ_params,
    situ_glu,
    situ_glu_reference,
)

pytestmark = pytest.mark.unit


def test_profiles():
    assert SITU_PROFILES == {"cuda": "situ-glu-cuda-v1", "triton": "situ-glu-triton-v1"}


def test_kimi_params_from_object_and_mapping():
    cfg = SimpleNamespace(
        hidden_act="situ", activation_situ_beta=4.0, activation_situ_linear_beta=25.0
    )
    assert kimi_k31_situ_params(cfg) == (4.0, 25.0)
    assert kimi_k31_situ_params(
        {"hidden_act": "situ", "activation_situ_beta": 4, "activation_situ_linear_beta": None}
    ) == (4.0, None)


def test_kimi_params_reject():
    with pytest.raises(ValueError):
        kimi_k31_situ_params(SimpleNamespace(hidden_act="silu", activation_situ_beta=4.0))
    with pytest.raises(ValueError):
        kimi_k31_situ_params(SimpleNamespace(hidden_act="situ"))


@pytest.mark.parametrize(
    "x, kwargs, impl",
    [
        (torch.zeros(2, 8), {}, "nope"),  # unknown impl, no silent fallback
        (torch.zeros(2, 8, dtype=torch.float64), {}, "cuda"),  # FP64
        (torch.zeros(2, 7), {}, "cuda"),  # odd last dim
        (torch.zeros(4, 16)[:, ::2], {}, "triton"),  # non-contiguous last dim
        (torch.zeros(2, 8), {}, "cuda"),  # not a CUDA tensor
        (torch.zeros(2, 8), {"routing_weights": torch.zeros(2, dtype=torch.bfloat16)}, "cuda"),
    ],
)
def test_input_rejection(x, kwargs, impl):
    with pytest.raises(ValueError):
        situ_glu(x, beta=4.0, linear_beta=25.0, impl=impl, **kwargs)


@pytest.mark.parametrize("beta, lb", [(0.0, 25.0), (-1.0, 25.0), (float("nan"), 25.0), (4.0, 0.0)])
def test_param_rejection(beta, lb):
    with pytest.raises(ValueError):
        situ_glu(torch.zeros(2, 8), beta=beta, linear_beta=lb, impl="cuda")


def test_reference_matches_formula():
    x = torch.tensor([[1.5, -0.5, 2.0, 3.0]], dtype=torch.float64)
    w = torch.tensor([0.5])
    g, u = x[:, :2], x[:, 2:]
    expect = 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0)) * 0.5
    torch.testing.assert_close(situ_glu_reference(x, 4.0, 25.0, w), expect, rtol=0, atol=1e-15)
    no_lb = situ_glu_reference(x, 4.0, None)
    torch.testing.assert_close(no_lb, 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g) * u)
