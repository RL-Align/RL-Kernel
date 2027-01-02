# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from importlib.util import find_spec
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.moe import grouped_router
from rl_engine.ops.moe.grouped_router import gate_logits, route_weights, select_experts
from rl_engine.validation.common.batch_invariance import (
    RowwiseCase,
    bits_equal,
    differing_after_chunk_reorder_pad,
    differing_after_restride,
    differing_between_runs,
    differing_in_batch,
)

HIDDEN, EXPERTS = 1536, 128  # LLaDA3.0-Live
GROUPS, KEPT_GROUPS, TOP_K, SCALE, EPSILON = 8, 4, 8, 2.5, 1e-20
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or find_spec("triton") is None, reason="needs a GPU and Triton"
)


def _make_values(*shape: int, seed: int, scale: float = 1.0) -> Tensor:
    return scale * torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _make_gate() -> tuple[Tensor, Tensor]:
    """The BF16 weight and the FP32 bias."""
    weight = _make_values(EXPERTS, HIDDEN, seed=1, scale=0.02).bfloat16().cuda()
    return weight, _make_values(EXPERTS, seed=2, scale=0.01).cuda()


def _experts(logits: Tensor, bias: Tensor) -> Tensor:
    return select_experts(logits, bias, groups=GROUPS, kept_groups=KEPT_GROUPS, top_k=TOP_K)


def _weights(logits: Tensor, experts: Tensor, floor: bool = True) -> Tensor:
    return route_weights(logits, experts, scale=SCALE, epsilon=EPSILON, floor=floor)


def _released_route(logits: Tensor, bias: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``LLaDA3LiveGate`` of the released model after its product, in the dtype of ``logits``.

    Experts, weights and the smallest gap that decides a group or the order of the experts.
    """
    scores = logits.sigmoid()
    grouped = (scores + bias).view(len(logits), GROUPS, -1)
    sums = grouped.topk(2).values.sum(-1)
    best = sums.topk(KEPT_GROUPS).indices
    mask = grouped.new_zeros(grouped.shape[:2], dtype=torch.bool).scatter_(1, best, True)
    ranked = grouped.masked_fill(~mask.unsqueeze(-1), -torch.inf).flatten(1)
    indices = ranked.topk(TOP_K).indices
    weights = scores.gather(1, indices)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(EPSILON) * SCALE
    group_gap = -sums.topk(KEPT_GROUPS + 1).values.diff()[:, -1]
    expert_gaps = -ranked.topk(TOP_K + 1).values.diff()
    return indices, weights, torch.minimum(group_gap, expert_gaps.amin(1))


def _assert_close(actual: Tensor, expected: Tensor, judgment: str, dtype: str) -> None:
    limit = resolve_tolerance(load_contract(), judgment=judgment, op_class="reduction", dtype=dtype)
    torch.testing.assert_close(actual.double(), expected, atol=limit.atol, rtol=limit.rtol)


def test_ties() -> None:
    """Equal scores go to the lowest group and the lowest expert. The bias moves only the choice."""
    logits, bias = torch.zeros(1, EXPERTS), torch.zeros(EXPERTS)
    assert _experts(logits, bias).tolist() == [[0, 1, 2, 3, 4, 5, 6, 7]]
    bias[[33, 34, 120, 121]] = 0.25  # groups 2 and 7 come first, then groups 0 and 1
    experts = _experts(logits, bias)
    assert experts.tolist() == [[33, 34, 120, 121, 0, 1, 2, 3]]
    assert _weights(logits, experts).tolist() == [[SCALE / TOP_K] * TOP_K]
    # Groups 3 and 4 tie for the fourth place.
    bias = torch.zeros(EXPERTS)
    bias[[0, 1, 16, 17, 32, 33]] = 0.5
    bias[[48, 64]] = 0.75
    for device in ("cpu", "cuda")[: 1 + torch.cuda.is_available()]:
        experts = _experts(logits.to(device), bias.to(device))
        assert experts.tolist() == [[48, 0, 1, 16, 17, 32, 33, 2]]


def test_groups() -> None:
    """A group with one very good expert loses to groups with two good ones."""
    logits = torch.full((1, EXPERTS), -9.0)
    logits[0, 0] = 3.0  # the best expert, alone in group 0
    for group in range(4, 8):
        logits[0, 16 * group : 16 * group + 2] = 1.0
    experts = _experts(logits, torch.zeros(EXPERTS))
    assert experts.tolist() == [[64, 65, 80, 81, 96, 97, 112, 113]]
    assert experts._base is None


def test_divisor() -> None:
    """A sum below epsilon: the floor of LLaDA3.0-Live and the addend of Ling-3.3-flash."""
    logits, experts = torch.full((1, EXPERTS), -50.0), torch.arange(TOP_K)[None]
    score = logits[0, 0].sigmoid()
    total = 8 * score
    assert 0 < total < 2 * EPSILON
    for floor, divisor in ((True, total.clamp_min(EPSILON)), (False, total + EPSILON)):
        torch.testing.assert_close(
            _weights(logits, experts, floor), (score / divisor * SCALE).expand(1, TOP_K)
        )


@needs_gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_accuracy(dtype: str) -> None:
    """Logits, experts, weights and both gradients against the released gate in FP64.

    Near-ties, a few tokens of 4,096, are left out after the logits.
    """
    weight, bias = _make_gate()
    weight = weight.to(getattr(torch, dtype)).requires_grad_()
    hidden = _make_values(4096, HIDDEN, seed=3).cuda().to(weight.dtype).requires_grad_()
    grad = _make_values(4096, TOP_K, seed=4).cuda()
    logits = gate_logits(hidden, weight)
    experts = _experts(logits, bias)
    weights = _weights(logits, experts)
    wide = [tensor.detach().double().requires_grad_() for tensor in (hidden, weight)]
    expected_logits = F.linear(wide[0], wide[1])
    expected_experts, expected_weights, margin = _released_route(expected_logits, bias.double())
    assert logits.dtype == torch.float32
    _assert_close(logits, expected_logits, "forward_accuracy", "float32")
    clear = margin > 1e-6
    assert (~clear).sum() < 20
    assert torch.equal(experts[clear], expected_experts[clear])
    assert weights.dtype == torch.float32
    _assert_close(weights[clear], expected_weights[clear], "forward_accuracy", "float32")
    grad[~clear] = 0
    gradients = torch.autograd.grad(weights, (hidden, weight), grad)
    references = torch.autograd.grad(expected_weights, wide, grad.double())
    for actual, reference in zip(gradients, references, strict=True):
        assert actual.dtype == weight.dtype
        _assert_close(actual, reference, "gradient_accuracy", dtype)


@needs_gpu
def test_long_sums() -> None:
    """Small terms between two large ones that cancel stay in the sum."""
    column = torch.tensor([4.0] * 1024 + [2.0**-13] * 2048 + [-4.0] * 1024, device="cuda")
    column = column[:, None].bfloat16()
    one = torch.ones(1, 1, dtype=torch.bfloat16, device="cuda")
    assert gate_logits(column.t(), column.t().sign().abs()).item() == 0.25
    weight = one.clone().requires_grad_()
    gate_logits(column, weight).sum().backward()
    assert weight.grad is not None and weight.grad.item() == 0.25


@needs_gpu
def test_rows() -> None:
    """A token has the same bits alone, in a verify tile, in prefill and in training."""
    weight, bias = _make_gate()

    def run(inputs: list[Tensor]) -> list[Tensor]:
        hidden, grad = inputs
        hidden = hidden.detach().requires_grad_()
        logits = gate_logits(hidden, weight)
        experts = _experts(logits, bias)
        weights = _weights(logits, experts)
        gradient = torch.autograd.grad(weights, hidden, grad)[0]
        return [logits.detach(), experts, weights.detach(), gradient]

    case = RowwiseCase(
        name="grouped_router",
        output_names=("logits", "experts", "weights", "gradient"),
        run=run,
        make_rows=lambda m, seed: [
            _make_values(m, HIDDEN, seed=seed).bfloat16().cuda(),
            _make_values(m, TOP_K, seed=seed + 1).cuda(),
        ],
    )
    for m in (1, 8, 17, 256, 4096):
        assert differing_in_batch(case, m) == []
    for check in (
        differing_after_chunk_reorder_pad,
        differing_after_restride,
        differing_between_runs,
    ):
        assert check(case, 256) == []


@needs_gpu
def test_weight_gradient() -> None:
    """Padding, a second run and the layout of the incoming gradient keep its bits."""
    weight, bias = _make_gate()
    hidden = _make_values(300, HIDDEN, seed=5).bfloat16().cuda()
    grad = _make_values(300, TOP_K, seed=6).cuda()

    def weight_gradient(hidden: Tensor, grad: Tensor) -> Tensor:
        leaf = weight.detach().requires_grad_()
        logits = gate_logits(hidden, leaf)
        return torch.autograd.grad(_weights(logits, _experts(logits, bias)), leaf, grad)[0]

    gradient = weight_gradient(hidden, grad)
    assert bits_equal(gradient, weight_gradient(hidden, grad))
    padded = F.pad(hidden, (0, 0, 0, 84)), F.pad(grad, (0, 0, 0, 84))
    assert bits_equal(gradient, weight_gradient(*padded))
    by_column = grad.t().contiguous().t()
    assert bits_equal(gradient, weight_gradient(hidden, by_column))


@needs_gpu
def test_frozen_inputs() -> None:
    """The backward multiplies only for the input that needs a gradient."""
    hidden = _make_values(8, HIDDEN, seed=5).bfloat16().cuda()
    weight, _ = _make_gate()
    for trained in (hidden, weight):
        logits = gate_logits(*(x.detach().requires_grad_(x is trained) for x in (hidden, weight)))
        name = "_triton_chunked_gemm_fp32"
        multiply = getattr(grouped_router, name)
        with mock.patch.object(grouped_router, name, wraps=multiply) as product:
            logits.sum().backward()
        product.assert_called_once()


@needs_gpu
def test_tile_products() -> None:
    """One plain product over a tile changes logits and, at near-ties, experts. Ours does not."""
    weight, _ = _make_gate()
    hidden = _make_values(8, HIDDEN, seed=7).bfloat16().cuda()
    alone = torch.cat([gate_logits(row, weight) for row in hidden.split(1)])
    tile = gate_logits(hidden, weight)
    assert bits_equal(tile, alone)
    wide = hidden.float(), weight.float()
    rows = torch.cat([F.linear(row, wide[1]) for row in wide[0].split(1)])
    plain = F.linear(*wide)
    assert not torch.equal(plain, rows)
    near_tie = 1 - rows[3].sigmoid()  # all experts of token 3 score 1, up to the rounding
    assert torch.equal(_experts(tile, near_tie), _experts(alone, near_tie))
    released = [_released_route(x, near_tie)[0][3].sort().values for x in (plain, rows)]
    assert not torch.equal(*released)
