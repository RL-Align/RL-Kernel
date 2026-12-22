# SPDX-License-Identifier: Apache-2.0
"""The three-gate launch equals three single-gate calls bit for bit."""

import pytest
import torch

from rl_engine.models.inkling2.message_gates import (
    GateWeights,
    blend_cross_pass_message_rmsnorm_strict,
    blend_cross_pass_messages_rmsnorm_strict,
)


def _inputs(tokens, hidden, device, dtype, shared_destination=False):
    """``dtype=None`` is the model's mix: FP32 activations, BF16 weights."""
    act, wdt = (torch.float32, torch.bfloat16) if dtype is None else (dtype, dtype)
    gen = torch.Generator().manual_seed(tokens * 7 + hidden + int(shared_destination))

    def rand(*shape, scale=1.0, to=wdt):
        return (torch.randn(*shape, generator=gen) * scale).to(device=device, dtype=to)

    destinations = [rand(tokens, hidden, to=act) for _ in range(3)]
    if shared_destination:  # local layers read one mix for attn, K and V
        destinations = [destinations[0]] * 3
    messages = [rand(tokens, hidden, to=act) for _ in range(3)]
    weights = [
        GateWeights(
            rand(64, 2 * hidden, scale=0.05),
            rand(hidden, 64, scale=0.05),
            rand(hidden, 64, scale=0.05),
        )
        for _ in range(3)
    ]
    norms = [rand(hidden).abs() + 0.5 for _ in range(3)]
    return destinations, messages, weights, norms


def _check(destinations, messages, weights, norms):
    with torch.no_grad():
        single = [
            blend_cross_pass_message_rmsnorm_strict(d, m, w, n)
            for d, m, w, n in zip(destinations, messages, weights, norms, strict=True)
        ]
        batched = blend_cross_pass_messages_rmsnorm_strict(destinations, messages, weights, norms)
    for one, three in zip(single, batched, strict=True):
        assert one.dtype == three.dtype
        assert torch.equal(one.view(torch.int16), three.view(torch.int16))
        assert three.is_contiguous()
    return batched


def test_three_gates_fallback_on_cpu():
    _check(*_inputs(5, 256, "cpu", torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens", [1, 17, 64, 200, 512, 513])  # above 512: three calls
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, None])
@pytest.mark.parametrize("shared_destination", [False, True])
def test_three_gates_match_single_calls(tokens, dtype, shared_destination):
    for hidden in (2304, 4096):  # 2304 is the checkpoint's hidden size
        _check(*_inputs(tokens, hidden, "cuda", dtype, shared_destination))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_three_gates_are_batch_independent():
    destinations, messages, weights, norms = _inputs(64, 2304, "cuda", torch.bfloat16)
    full = _check(destinations, messages, weights, norms)
    part = _check([d[3:4] for d in destinations], [m[3:4] for m in messages], weights, norms)
    for whole, one in zip(full, part, strict=True):
        assert torch.equal(whole[3:4].view(torch.int16), one.view(torch.int16))
