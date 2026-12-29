# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.mark.parametrize("experts,k", [(128, 8), (96, 8), (128, 1), (7, 7), (1024, 8)])
@pytest.mark.parametrize("rows", [1, 3, 64, 1000])
@pytest.mark.parametrize("quantize", [False, True])
def test_topk_is_the_stable_argsort_prefix(experts, k, rows, quantize):
    from rl_engine.backends.shared.triton.inkling2_ws1.router_topk import stable_topk_descending

    g = torch.Generator(device="cuda").manual_seed(experts * 7 + rows)
    x = torch.randn(rows, experts, device="cuda", generator=g)
    if quantize:  # many exact ties, including -0.0 against 0.0
        x = (x * 2).round() / 2
        x[:, 0] = -0.0
        x[:, 1] = 0.0
    got = stable_topk_descending(x, k)
    want = torch.argsort(x, dim=-1, descending=True, stable=True)[:, :k]
    assert torch.equal(got, want)


def test_a_row_does_not_depend_on_its_batch():
    from rl_engine.backends.shared.triton.inkling2_ws1.router_topk import stable_topk_descending

    x = torch.randn(64, 128, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    full = stable_topk_descending(x, 8)
    for i in (0, 17, 63):
        assert torch.equal(stable_topk_descending(x[i : i + 1], 8), full[i : i + 1])


@pytest.mark.parametrize("rows", [1, 5, 64, 777])
@pytest.mark.parametrize("quantize", [False, True])
def test_fused_route_is_bitwise_the_eager_sequence(rows, quantize):
    from rl_engine.backends.shared.triton.inkling2_ws1.router_topk import route_topk_weights
    from rl_engine.models.inkling2.strict.ops import fold_last

    g = torch.Generator(device="cuda").manual_seed(rows)
    logits = torch.randn(rows, 128, device="cuda", generator=g) * 3
    if quantize:
        logits = (logits * 2).round() / 2
    scores = torch.sigmoid(logits)
    bias = torch.randn(128, device="cuda", generator=g) * 0.1
    if quantize:
        bias = torch.zeros_like(bias)
    ids, weights = route_topk_weights(scores, bias, 8, 2.5)
    choice = scores + bias.float()
    want_ids = torch.argsort(choice, dim=-1, descending=True, stable=True)[:, :8]
    selected = scores.gather(1, want_ids)
    want_w = selected / (fold_last(selected) + 1e-20).unsqueeze(-1) * 2.5
    assert torch.equal(ids, want_ids)
    assert torch.equal(weights, want_w)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int64


def test_route_with_gradients_keeps_the_eager_path():
    from rl_engine.models.inkling2.strict.ops import route

    g = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(16, 256, device="cuda", generator=g).bfloat16()
    w = torch.randn(128, 256, device="cuda", generator=g).bfloat16().requires_grad_()
    bias = torch.randn(128, device="cuda", generator=g)
    _, weights = route(x, w, bias, top_k=8, route_scale=2.5)
    assert weights.requires_grad


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("rows", [1, 64, 777])
def test_replaying_the_own_routes_keeps_the_bits(rows, grad):
    """Routing replay (R3) leaves the fused kernel; the weights must not notice."""
    from rl_engine.models.inkling2.strict.ops import route

    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, 256, device="cuda", generator=g).bfloat16()
    w = torch.randn(128, 256, device="cuda", generator=g).bfloat16().requires_grad_(grad)
    bias = torch.randn(128, device="cuda", generator=g) * 0.1
    ids, weights = route(x, w, bias, top_k=8, route_scale=8.0)
    got_ids, got = route(x, w, bias, top_k=8, route_scale=8.0, select=lambda own: own.int().long())
    assert torch.equal(ids, got_ids) and torch.equal(weights, got)
    if grad:
        up = torch.randn_like(weights)
        assert torch.equal(
            torch.autograd.grad(weights, w, up)[0], torch.autograd.grad(got, w, up)[0]
        )


@pytest.mark.parametrize("tokens", [1, 2, 7, 64, 130, 512])
@pytest.mark.parametrize("experts,top_k", [(128, 8), (16, 4), (5, 5)])
def test_small_route_plan_equals_the_sorted_layout(tokens, experts, top_k):
    from rl_engine.models.inkling2 import moe_triton as moe

    g = torch.Generator(device="cuda").manual_seed(tokens * 31 + experts)
    ids = torch.stack(
        [torch.randperm(experts, device="cuda", generator=g)[:top_k] for _ in range(tokens)]
    )
    ids[: tokens // 2, 0] = ids[0, 0].clone()  # many routes to one expert
    plan = moe.plan_routes(ids, experts)
    flat = ids.reshape(-1).to(torch.int64)
    sorted_experts, order = torch.sort(flat, stable=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(flat.numel(), device="cuda")
    offsets = torch.searchsorted(
        sorted_experts, torch.arange(experts + 1, device="cuda", dtype=torch.int64)
    ).to(torch.int32)
    assert torch.equal(plan.source_to_routed, rank.view(tokens, top_k))
    assert torch.equal(plan.expert_offsets, offsets)
    assert torch.equal(plan.row_token, torch.div(order, top_k, rounding_mode="floor").int())
    assert plan.source_to_routed.dtype == torch.int64 and plan.row_token.dtype == torch.int32
