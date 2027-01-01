# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Directional finite differences for the reduced FP32 chain's identity-STE surrogate."""

import pytest
import torch

from tests.validation.models.qwen4_chain_fixture import IDS, SEED, H, models


def _selected(logits):
    return logits.log_softmax(-1).gather(1, IDS.roll(-1)[:, None]).squeeze(1)


def test_backward_directions():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        _check_directions()
    finally:
        torch.set_num_threads(previous)


def _check_directions():
    _, model = models()
    names = (
        "layers.0.hc_attention.down.weight",
        "layers.0.attention.in_proj_qkv.weight",
        "layers.1.ple.value.weight",
        "layers.2.moe.gate_up.weight",
        "layers.3.attention.qkvg.weight",
    )
    weights = [model.get_parameter(name) for name in names]
    logits, trace = model(IDS)
    gradients = torch.autograd.grad(_selected(logits), weights, SEED)

    # Differencing the quantizer itself would probe discontinuities. Anchor the
    # surrogate at the actual quantized K/V and give it the specified unit slope.
    def tangent(side):
        x0 = trace[f"layers.3.qsa.{side}_in"].detach()
        y0 = trace[f"layers.3.qsa.{side}_out"].detach()
        return lambda x: y0 + (x - x0)

    model.layers[3].attention.quantize_k = tangent("k")
    model.layers[3].attention.quantize_v = tangent("v")

    @torch.no_grad()
    def sample(name, weight):
        result, _ = torch.func.functional_call(model, {name: weight}, (IDS,))
        return _selected(result).double()

    with torch.no_grad():
        assert torch.equal(model(IDS)[0], logits)
    for name, weight, grad in zip(names, weights, gradients, strict=True):
        # Use the steepest direction to keep the numerical signal above FP32 noise.
        direction = grad.clone()
        if name.endswith("qkvg.weight"):
            # Restrict the direction to K/V in the packed [2H, H, H, 2H] projection.
            direction[: 2 * H] = 0
            direction[4 * H :] = 0
        assert direction.norm() > 0, name
        direction /= direction.norm()
        analytic = (grad * direction).sum().item()
        # This diagnostic allows for FP32 cancellation and finite-step curvature.
        # WS1 tensor comparisons use the unchanged repository contract.
        for h in (0.002, 0.004):
            pos = sample(name, weight.detach() + h * direction)
            neg = sample(name, weight.detach() - h * direction)
            slope = (pos - neg).dot(SEED.double()).item() / (2 * h)
            assert slope == pytest.approx(analytic, rel=0.005, abs=3e-4), (name, h)
