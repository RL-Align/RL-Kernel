# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU checks for the MoE TP layer: the empty batch and the packed expert dispatch."""

from __future__ import annotations

import pytest
import torch

from rl_engine.distributed.algorithms.moe_tp import (
    _mlp_tp,
    _routed_experts_fp32,
    moe_layer_tp,
    route_tokens,
    routed_experts_tp,
)

_HIDDEN, _INTER, _EXPERTS, _TOP_K = 8, 4, 5, 2


def _weights(count: int, *shape: int) -> list[torch.Tensor]:
    return [torch.randn(*shape) for _ in range(count)]


def test_empty_batch_returns_empty_output_with_grad() -> None:
    up, down = _weights(_EXPERTS, _HIDDEN, _INTER), _weights(_EXPERTS, _INTER, _HIDDEN)
    x = torch.empty(0, _HIDDEN, requires_grad=True)
    ids = torch.empty(0, _TOP_K, dtype=torch.long)
    routed = routed_experts_tp(x, ids, torch.empty(0, _TOP_K), up, down, torch.matmul, None)
    layer = moe_layer_tp(
        x,
        torch.randn(_EXPERTS, _HIDDEN),
        torch.zeros(_EXPERTS),
        up,
        down,
        up[0],
        down[0],
        torch.matmul,
        None,
        top_k=_TOP_K,
    )
    for out in (routed, layer):
        assert out.shape == (0, _HIDDEN) and out.dtype == x.dtype
        x.grad = None
        out.sum().backward()
        assert x.grad is not None and x.grad.shape == x.shape


def test_routed_experts_match_a_per_token_loop() -> None:
    torch.manual_seed(0)
    up, down = _weights(_EXPERTS, _HIDDEN, _INTER), _weights(_EXPERTS, _INTER, _HIDDEN)
    x = torch.randn(6, _HIDDEN)
    ids = torch.stack([torch.randperm(_EXPERTS)[:_TOP_K].sort().values for _ in range(6)])
    weights = torch.rand(6, _TOP_K)
    out = routed_experts_tp(x, ids, weights, up, down, torch.matmul, None)
    for t in range(6):
        expected = sum(
            weights[t, s] * (torch.relu(x[t] @ up[e]) ** 2 @ down[e])
            for s, e in enumerate(ids[t].tolist())
        )
        torch.testing.assert_close(out[t], expected)


def test_router_accepts_a_half_precision_bias() -> None:
    x, router = torch.randn(3, _HIDDEN), torch.randn(_EXPERTS, _HIDDEN)
    bias = torch.randn(_EXPERTS, dtype=torch.bfloat16) * 0.01
    ids, weights = route_tokens(x, router, bias, _TOP_K, 2.5)
    ref_ids, ref_weights = route_tokens(x, router, bias.float(), _TOP_K, 2.5)
    assert torch.equal(ids, ref_ids) and torch.equal(weights, ref_weights)


@pytest.mark.parametrize("bad", (-1, _EXPERTS))
def test_out_of_range_expert_ids_are_rejected(bad: int) -> None:
    up, down = _weights(_EXPERTS, _HIDDEN, _INTER), _weights(_EXPERTS, _INTER, _HIDDEN)
    ids = torch.tensor([[0, 1], [2, bad]])
    with pytest.raises(ValueError, match="ids must lie in"):
        routed_experts_tp(
            torch.randn(2, _HIDDEN), ids, torch.ones(2, 2), up, down, torch.matmul, None
        )


def test_layer_adds_the_unrounded_routed_sum() -> None:
    torch.manual_seed(1)
    up = [u.half() for u in _weights(_EXPERTS, _HIDDEN, _INTER)]
    down = [d.half() for d in _weights(_EXPERTS, _INTER, _HIDDEN)]
    shared_up, shared_down = (
        torch.randn(_HIDDEN, _INTER).half(),
        torch.randn(_INTER, _HIDDEN).half(),
    )
    x, router, bias = (
        torch.randn(4, _HIDDEN).half(),
        torch.randn(_EXPERTS, _HIDDEN),
        torch.zeros(_EXPERTS),
    )

    def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a.float() @ b.float()).to(a.dtype)

    ids, weights = route_tokens(x, router, bias, _TOP_K, 2.5)
    routed = _routed_experts_fp32(x, ids, weights, up, down, gemm, None)
    assert routed.dtype == torch.float32
    shared = _mlp_tp(x, shared_up, shared_down, gemm, None)
    expected = (routed + shared.float()).half()
    got = moe_layer_tp(x, router, bias, up, down, shared_up, shared_down, gemm, None, top_k=_TOP_K)
    assert torch.equal(got, expected)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _strict_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Stands in for the strict GEMMs, which autocast does not touch.
    with torch.autocast(device_type=a.device.type, enabled=False):
        return (a.float() @ b.float()).to(a.dtype)


def _layer_with_grads(autocast: bool) -> list[torch.Tensor]:
    torch.manual_seed(2)
    up = [u.bfloat16().requires_grad_() for u in _weights(_EXPERTS, _HIDDEN, _INTER)]
    down = [d.bfloat16().requires_grad_() for d in _weights(_EXPERTS, _INTER, _HIDDEN)]
    shared_up = torch.randn(_HIDDEN, _INTER).bfloat16().requires_grad_()
    shared_down = torch.randn(_INTER, _HIDDEN).bfloat16().requires_grad_()
    x = torch.randn(6, _HIDDEN).bfloat16().requires_grad_()
    router = torch.randn(_EXPERTS, _HIDDEN, requires_grad=True)
    bias = torch.randn(_EXPERTS) * 0.01
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        out = moe_layer_tp(
            x, router, bias, up, down, shared_up, shared_down, _strict_gemm, None, top_k=_TOP_K
        )
    out.backward(torch.randn(out.shape).bfloat16())
    grads = [x.grad, router.grad, shared_up.grad, shared_down.grad]
    grads += [p.grad for p in up + down if p.grad is not None]
    return [out.detach(), *grads]


def test_bf16_autocast_leaves_the_router_and_layer_bits_unchanged() -> None:
    x, router = torch.randn(5, _HIDDEN).bfloat16(), torch.randn(_EXPERTS, _HIDDEN)
    bias = torch.randn(_EXPERTS) * 0.01
    plain = route_tokens(x, router, bias, _TOP_K, 2.5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = route_tokens(x, router, bias, _TOP_K, 2.5)
    assert cast[1].dtype == torch.float32
    assert torch.equal(cast[0], plain[0]) and torch.equal(cast[1], plain[1])

    expected, got = _layer_with_grads(False), _layer_with_grads(True)
    assert len(got) == len(expected) > 4
    for a, b in zip(got, expected):
        assert a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))
