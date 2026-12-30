# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.models.glm_loop.moe_router import expert_ids, gate_logits, route_weights


def test_tied_scores():
    """The bias moves two experts to the front, and all eight get the same weight."""
    logits, bias = torch.zeros(1, 256), torch.zeros(256)
    bias[[200, 40]] = 0.5
    experts = expert_ids(logits, bias)
    assert experts._base is None
    assert experts.tolist() == [[40, 200, 0, 1, 2, 3, 4, 5]]
    assert route_weights(logits, experts).tolist() == [[2.5 / 8] * 8]
    assert route_weights(logits - 200, experts).tolist() == [[0.0] * 8]


def reference(logits, bias):
    """Experts and weights in the precision of ``logits``."""
    scores = torch.sigmoid(logits)
    experts = torch.topk(scores + bias, 8).indices
    chosen = scores.gather(1, experts)
    return experts, 2.5 * chosen / chosen.sum(1, keepdim=True)


def test_unbiased_weights():
    generator = torch.Generator().manual_seed(24)
    logits = 4 * torch.randn(64, 256, generator=generator)
    bias = 0.1 * torch.randn(256, generator=generator)
    experts, weights = reference(logits.double(), bias)
    assert torch.equal(expert_ids(logits, bias), experts)
    torch.testing.assert_close(route_weights(logits, experts).double(), weights, rtol=5e-7, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_two_visits():
    """Both visits use one gate. Each token keeps its bits, whatever else is in the batch."""
    pytest.importorskip("triton")
    generator = torch.Generator().manual_seed(24)
    gate = (0.02 * torch.randn(256, 6144, generator=generator)).bfloat16().cuda()
    bias = 0.01 * torch.randn(256, generator=generator).cuda()
    visits = torch.randn(400, 6144, generator=generator).bfloat16().cuda()
    seed = torch.randn(400, 8, generator=generator).cuda().T.contiguous().T  # stored by column

    def run(rows):
        hidden = visits[rows].requires_grad_()
        logits = gate_logits(hidden, gate)
        experts = expert_ids(logits, bias)
        weights = route_weights(logits, experts)
        weights.backward(seed[rows])
        return logits.detach(), experts, weights.detach(), hidden.grad

    together = run(slice(None))
    first, second = together[1].split(200)
    assert not (first == second).all(1).any()
    for rows in (torch.arange(200, 400), torch.tensor([7]), torch.randperm(400)):
        for alone, batched in zip(run(rows), together, strict=True):
            assert torch.equal(alone, batched[rows])

    chosen = torch.sigmoid(together[0].gather(1, together[1]))
    total = sum(chosen.unbind(1))  # one after the other, torch.sum has another order on the GPU
    assert torch.equal(together[2], chosen / (total[:, None] + 1e-20) * 2.5)

    hidden = visits.double().requires_grad_()
    experts, weights = reference(hidden @ gate.double().t(), bias)
    weights.backward(seed)
    assert torch.equal(together[1], experts)
    torch.testing.assert_close(together[2].double(), weights.detach(), rtol=1e-6, atol=0)
    error = (together[3] - hidden.grad).abs().max()
    assert error < 2**-8 * hidden.grad.abs().max()
