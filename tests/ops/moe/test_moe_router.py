# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA MoE router against the CPU reference (RFC #642 task 29).

1. Expert IDs and slots equal the reference exactly.
2. Weights equal the reference arithmetic run with CUDA exp (bitwise), and the
   CPU reference within the shared FP32 tolerance.
3. Gradients equal the CPU reference bitwise, given the same weights.
4. A token's IDs, weights and gradient are bitwise identical for any batch.
"""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.moe_router import MoERouterContract
from rl_engine.reference.moe import RouterResult, adjacent_tree, route, route_backward
from tests.helpers.moe_router import EXPECTED_IDS, oracle_ids, planted_row


def _cuda_op():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    try:
        from rl_engine.backends.cuda.moe.router import MoERouterCudaOp

        return MoERouterCudaOp()
    except RuntimeError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def op():
    return _cuda_op()


def _logits(num_tokens, num_experts=256, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(num_tokens, num_experts, generator=generator) * 2


def _device_exp_reference(logits, ids):
    """The contract's weight steps on the GPU with torch ops: only exp differs from the CPU."""
    exps = torch.exp(logits - logits.max(dim=1, keepdim=True).values)
    probs = exps / adjacent_tree(exps).unsqueeze(1)
    selected = probs.gather(1, ids)
    return selected / adjacent_tree(selected).unsqueeze(1)


def _tolerance():
    spec = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="reduction", dtype="float32"
    )
    return {"atol": spec.atol, "rtol": spec.rtol}


@pytest.mark.parametrize("kind", sorted(EXPECTED_IDS))
def test_tie_cases(op, kind):
    torch.manual_seed(0)
    logits = planted_row(kind)
    result = op.route(logits.cuda(), 8)
    assert result.expert_ids.cpu().tolist() == [EXPECTED_IDS[kind]]


@pytest.mark.parametrize(
    "num_experts, top_k", [(256, 8), (64, 4), (1, 1), (33, 32), (1000, 16), (1024, 32)]
)
@pytest.mark.parametrize("rounding", ["fp32", "bf16"])
def test_matches_reference(op, num_experts, top_k, rounding):
    logits = _logits(1024, num_experts, seed=num_experts + top_k)
    if rounding == "bf16":  # many exact ties, as with today's BF16 gate output
        logits = logits.bfloat16().float()
    result = op.route(logits.cuda(), top_k)
    ids = result.expert_ids.cpu()
    contract = MoERouterContract(num_experts, top_k)
    reference = route(contract, logits)
    assert torch.equal(ids, reference.expert_ids)
    assert torch.equal(ids, oracle_ids(logits, top_k))
    assert torch.equal(result.weights, _device_exp_reference(logits.cuda(), result.expert_ids))
    torch.testing.assert_close(result.weights.cpu(), reference.weights, **_tolerance())


def test_backward_is_bitwise_equal_to_reference(op):
    logits = _logits(512, seed=1).cuda().requires_grad_()
    grad = torch.randn(512, 8, generator=torch.Generator().manual_seed(2)).cuda()
    result = op.route(logits, 8)
    result.weights.backward(grad)
    contract = MoERouterContract(256, 8)
    expected = route_backward(
        contract, RouterResult(result.expert_ids.cpu(), result.weights.detach().cpu()), grad.cpu()
    )
    assert torch.equal(logits.grad.cpu(), expected)


def test_batch_size_position_and_order_invariance(op):
    base = _logits(1, seed=3).cuda()
    grad_row = torch.randn(1, 8, generator=torch.Generator().manual_seed(4)).cuda()

    def run(logits, grad):
        logits = logits.clone().requires_grad_()
        result = op.route(logits, 8)
        result.weights.backward(grad)
        return result.expert_ids, result.weights.detach(), logits.grad

    alone = run(base, grad_row)
    for num_tokens in (2, 3, 5, 64, 4097):
        batch = _logits(num_tokens, seed=num_tokens).cuda()
        grads = torch.randn(num_tokens, 8, device="cuda")
        for position in (0, num_tokens // 2, num_tokens - 1):
            batch[position], grads[position] = base[0], grad_row[0]
            out = run(batch, grads)
            for got, want in zip(out, alone):
                assert torch.equal(got[position], want[0])
    logits = _logits(999, seed=5).cuda()
    perm = torch.randperm(999, device="cuda")
    result, permuted = op.route(logits, 8), op.route(logits[perm], 8)
    assert torch.equal(permuted.expert_ids, result.expert_ids[perm])
    assert torch.equal(permuted.weights, result.weights[perm])


def test_replay_and_dense_output(op):
    logits = _logits(128, seed=6).cuda()
    selected = op.route(logits, 8)
    replayed = op.route(logits, 8, expert_ids=selected.expert_ids.clone())
    assert torch.equal(replayed.expert_ids, selected.expert_ids)
    assert torch.equal(replayed.weights, selected.weights)
    ids = torch.stack([torch.randperm(256)[:8] for _ in range(128)]).cuda()
    other = op.route(logits, 8, expert_ids=ids)
    assert torch.equal(other.weights, _device_exp_reference(logits, ids))
    dense = op(logits, 8)
    assert torch.equal(dense.gather(1, selected.expert_ids), selected.weights)
    assert int((dense != 0).sum()) == 128 * 8


def test_registry_selects_cuda_router(op):
    from rl_engine.runtime.registry import KernelRegistry

    assert type(KernelRegistry().get_op("moe_router", device="cuda")).__name__ == (
        "MoERouterCudaOp"
    )
