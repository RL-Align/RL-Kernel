# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.moe.grouped_router import gate_logits, route_weights, select_experts
from rl_engine.validation.common.batch_invariance import (
    RowwiseCase,
    bits_equal,
    differing_after_chunk_reorder_pad,
    differing_after_restride,
    differing_between_runs,
    differing_in_batch,
)

WIDTH, EXPERTS = 1536, 128  # LLaDA3.0-Live
GROUPS, KEPT_GROUPS, TOP_K, SCALE, EPSILON = 8, 4, 8, 2.5, 1e-20
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _make_values(*shape: int, seed: int, scale: float = 1.0) -> Tensor:
    return scale * torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _make_gate() -> tuple[Tensor, Tensor]:
    """The BF16 weight and the FP32 bias."""
    weight = _make_values(EXPERTS, WIDTH, seed=1, scale=0.02).bfloat16().cuda()
    return weight, _make_values(EXPERTS, seed=2, scale=0.01).cuda()


def _select(logits: Tensor, bias: Tensor) -> Tensor:
    return select_experts(logits, bias, groups=GROUPS, kept_groups=KEPT_GROUPS, top_k=TOP_K)


def _weigh(logits: Tensor, experts: Tensor, floor: bool = True) -> Tensor:
    return route_weights(logits, experts, scale=SCALE, epsilon=EPSILON, floor=floor)


def _route_eager(hidden: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
    """``LLaDA3LiveGate`` of the released model in the precision of its inputs."""
    scores = F.linear(hidden, weight).sigmoid()
    grouped = (scores + bias).view(len(hidden), GROUPS, -1)
    best = grouped.topk(2).values.sum(-1).topk(KEPT_GROUPS).indices
    mask = grouped.new_zeros(grouped.shape[:2], dtype=torch.bool).scatter_(1, best, True)
    ranked = grouped.masked_fill(~mask.unsqueeze(-1), -torch.inf).flatten(1)
    indices = ranked.topk(TOP_K).indices
    weights = scores.gather(1, indices)
    return indices, weights / weights.sum(-1, keepdim=True).clamp_min(EPSILON) * SCALE


def _assert_close(actual: Tensor, expected: Tensor, judgment: str, dtype: str) -> None:
    limit = resolve_tolerance(load_contract(), judgment=judgment, op_class="reduction", dtype=dtype)
    torch.testing.assert_close(actual.double(), expected, atol=limit.atol, rtol=limit.rtol)


def test_ties() -> None:
    """Equal scores go to the lowest group and the lowest expert. The bias moves only the choice."""
    logits, bias = torch.zeros(1, EXPERTS), torch.zeros(EXPERTS)
    assert _select(logits, bias).tolist() == [[0, 1, 2, 3, 4, 5, 6, 7]]
    bias[[33, 34, 120, 121]] = 0.25  # groups 2 and 7 come first, then groups 0 and 1
    experts = _select(logits, bias)
    assert experts.tolist() == [[33, 34, 120, 121, 0, 1, 2, 3]]
    assert _weigh(logits, experts).tolist() == [[SCALE / TOP_K] * TOP_K]


def test_groups() -> None:
    """A group with one very good expert loses to groups with two good ones."""
    logits = torch.full((1, EXPERTS), -9.0)
    logits[0, 0] = 3.0  # the best expert, alone in group 0
    for group in range(4, 8):
        logits[0, 16 * group : 16 * group + 2] = 1.0
    experts = _select(logits, torch.zeros(EXPERTS))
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
            _weigh(logits, experts, floor), (score / divisor * SCALE).expand(1, TOP_K)
        )


@needs_gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_accuracy(dtype: str) -> None:
    """Experts, weights and both gradients against the released gate in FP64."""
    pytest.importorskip("triton")
    weight, bias = _make_gate()
    weight = weight.to(getattr(torch, dtype)).requires_grad_()
    hidden = _make_values(4096, WIDTH, seed=3).cuda().to(weight.dtype).requires_grad_()
    grad = _make_values(4096, TOP_K, seed=4).cuda()
    logits = gate_logits(hidden, weight)
    experts = _select(logits, bias)
    weights = _weigh(logits, experts)
    wide = [tensor.detach().double().requires_grad_() for tensor in (hidden, weight)]
    expected_experts, expected_weights = _route_eager(wide[0], wide[1], bias.double())
    assert logits.dtype == weights.dtype == torch.float32
    assert torch.equal(experts, expected_experts)
    _assert_close(logits, F.linear(wide[0], wide[1]), "forward_accuracy", "float32")
    _assert_close(weights, expected_weights, "forward_accuracy", "float32")
    gradients = torch.autograd.grad(weights, (hidden, weight), grad)
    references = torch.autograd.grad(expected_weights, wide, grad.double())
    for actual, reference in zip(gradients, references, strict=True):
        assert actual.dtype == weight.dtype
        _assert_close(actual, reference, "gradient_accuracy", dtype)


@needs_gpu
def test_rows() -> None:
    """A token has the same bits alone, in a verify tile, in prefill and in training."""
    pytest.importorskip("triton")
    weight, bias = _make_gate()

    def run(inputs: list[Tensor]) -> list[Tensor]:
        hidden, grad = inputs
        hidden = hidden.detach().requires_grad_()
        logits = gate_logits(hidden, weight)
        experts = _select(logits, bias)
        weights = _weigh(logits, experts)
        gradient = torch.autograd.grad(weights, hidden, grad)[0]
        return [logits.detach(), experts, weights.detach(), gradient]

    case = RowwiseCase(
        name="grouped_router",
        output_names=("logits", "experts", "weights", "gradient"),
        run=run,
        make_rows=lambda m, seed: [
            _make_values(m, WIDTH, seed=seed).bfloat16().cuda(),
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
    """Padding and a second run keep its bits. A frozen gate or input gets no gradient."""
    pytest.importorskip("triton")
    weight, bias = _make_gate()
    hidden = _make_values(300, WIDTH, seed=5).bfloat16().cuda()
    grad = _make_values(300, TOP_K, seed=6).cuda()

    def differentiate(hidden: Tensor, grad: Tensor) -> Tensor:
        leaf = weight.detach().requires_grad_()
        logits = gate_logits(hidden, leaf)
        return torch.autograd.grad(_weigh(logits, _select(logits, bias)), leaf, grad)[0]

    gradient = differentiate(hidden, grad)
    assert bits_equal(gradient, differentiate(hidden, grad))
    padded = F.pad(hidden, (0, 0, 0, 84)), F.pad(grad, (0, 0, 0, 84))
    assert bits_equal(gradient, differentiate(*padded))
    leaf = hidden.requires_grad_()
    gate_logits(leaf, weight).sum().backward()
    assert leaf.grad is not None and weight.grad is None


@needs_gpu
def test_tile_products() -> None:
    """The released gate as one matrix product per tile changes logits with the tile height."""
    pytest.importorskip("triton")
    weight, _ = _make_gate()
    hidden = _make_values(8, WIDTH, seed=7).bfloat16().cuda()
    alone = torch.cat([gate_logits(row, weight) for row in hidden.split(1)])
    assert bits_equal(gate_logits(hidden, weight), alone)
    wide = hidden.float(), weight.float()
    rows = torch.cat([F.linear(row, wide[1]) for row in wide[0].split(1)])
    assert not torch.equal(F.linear(*wide), rows)
