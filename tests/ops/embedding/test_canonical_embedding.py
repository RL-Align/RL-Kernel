# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.embedding.canonical_embedding import canonical_embedding
from rl_engine.reference.embedding.scaled_embedding import (
    NativeScaledTokenEmbeddingOp,
)


def _run_permutation(order: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    base_ids = torch.tensor([2, 2, 2, 1], dtype=torch.long)
    base_grads = torch.tensor([[1.0e20], [-1.0e20], [3.0], [7.0]], dtype=torch.float32)
    base_keys = torch.tensor([[0, 0], [0, 1], [0, 2], [0, 3]], dtype=torch.long)
    permutation = torch.tensor(order, dtype=torch.long)
    ids = base_ids.index_select(0, permutation)
    grads = base_grads.index_select(0, permutation)
    keys = base_keys.index_select(0, permutation)
    weight = torch.zeros((4, 1), dtype=torch.float32, requires_grad=True)

    with canonical_backward_session() as session:
        output = canonical_embedding(
            ids,
            weight,
            keys,
            forward_op=lambda token_ids, table: table[token_ids],
            family="cuda-sm90",
        )
        output.backward(grads)
        session.validate_complete()

    assert weight.grad is not None
    return output.detach(), weight.grad.detach()


def test_canonical_embedding_gradient_is_invariant_to_physical_permutation() -> None:
    direct_output, direct_grad = _run_permutation([0, 1, 2, 3])
    permuted_output, permuted_grad = _run_permutation([0, 2, 1, 3])

    assert torch.equal(direct_output[[0, 2, 1, 3]], permuted_output)
    assert torch.equal(direct_grad, permuted_grad)
    assert direct_grad[2, 0].item() == 3.0


def test_canonical_embedding_excludes_inactive_logical_rows() -> None:
    ids = torch.tensor([2, 2], dtype=torch.long)
    keys = torch.tensor([[0, 0], [-1, -1]], dtype=torch.long)
    weight = torch.zeros((4, 1), dtype=torch.float32, requires_grad=True)

    with canonical_backward_session() as session:
        output = canonical_embedding(
            ids,
            weight,
            keys,
            forward_op=lambda token_ids, table: table[token_ids],
            family="cuda",
        )
        output.backward(torch.tensor([[5.0], [100.0]]))
        session.validate_complete()

    assert weight.grad is not None
    assert weight.grad[2, 0].item() == 5.0


def _run_chunked_uses(chunks: list[list[int]]) -> torch.Tensor:
    base_ids = torch.tensor([2, 2, 2, 1], dtype=torch.long)
    base_grads = torch.tensor([[1.0e20], [-1.0e20], [3.0], [7.0]], dtype=torch.float32)
    base_keys = torch.tensor([[0, 0], [0, 1], [0, 2], [0, 3]], dtype=torch.long)
    weight = torch.zeros((4, 1), dtype=torch.float32, requires_grad=True)

    outputs: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    with canonical_backward_session() as session:
        for indices in chunks:
            selection = torch.tensor(indices, dtype=torch.long)
            outputs.append(
                canonical_embedding(
                    base_ids.index_select(0, selection),
                    weight,
                    base_keys.index_select(0, selection),
                    forward_op=lambda token_ids, table: table[token_ids],
                    family="cuda",
                )
            )
            gradients.append(base_grads.index_select(0, selection))
        torch.autograd.backward(outputs, gradients)
        session.validate_complete()

    assert weight.grad is not None
    return weight.grad.detach()


def test_canonical_embedding_combines_multiple_uses_in_logical_order() -> None:
    single_use = _run_chunked_uses([[0, 1, 2, 3]])
    reversed_chunks = _run_chunked_uses([[2, 3], [0, 1]])

    assert torch.equal(single_use, reversed_chunks)
    assert single_use[2, 0].item() == 3.0


def test_canonical_embedding_keeps_scaled_products_in_fp32() -> None:
    # The cancelling rows of test_scaled_token_embedding: summing g * 73.5 in fp32 gives
    # -7.90625, while rounding each product to bf16 first gives -8.1875.
    op = NativeScaledTokenEmbeddingOp()
    embed_scale = 5376**0.5
    ids = torch.tensor([2, 2, 2], dtype=torch.long)
    keys = torch.tensor([[0, 0], [0, 1], [0, 2]], dtype=torch.long)
    grads = torch.tensor([[-0.85546875], [0.94140625], [-0.193359375]], dtype=torch.bfloat16)
    weight = torch.zeros((4, 1), dtype=torch.bfloat16, requires_grad=True)

    with canonical_backward_session() as session:
        output = canonical_embedding(
            ids,
            weight,
            keys,
            forward_op=lambda token_ids, table: op(token_ids, table, embed_scale),
            family="pytorch",
            embed_scale=embed_scale,
        )
        output.backward(grads)
        session.validate_complete()

    assert weight.grad is not None
    assert weight.grad[2, 0].item() == -7.90625


def test_canonical_embedding_scales_before_reduction() -> None:
    # 73.5 + 73.5 * 2^-24 rounds up in fp32, so sum(g * s) is 2^-17 while sum(g) * s is 0.
    ids = torch.tensor([2, 2, 2], dtype=torch.long)
    keys = torch.tensor([[0, 0], [0, 1], [0, 2]], dtype=torch.long)
    grads = torch.tensor([[1.0], [2.0**-24], [-1.0]], dtype=torch.bfloat16)
    weight = torch.zeros((4, 1), dtype=torch.bfloat16, requires_grad=True)

    with canonical_backward_session() as session:
        output = canonical_embedding(
            ids,
            weight,
            keys,
            forward_op=lambda token_ids, table: table[token_ids] * 73.5,
            family="pytorch",
            embed_scale=73.5,
        )
        output.backward(grads)
        session.validate_complete()

    assert weight.grad is not None
    assert weight.grad[2, 0].item() == 2.0**-17


def test_canonical_embedding_scales_each_use_by_its_own_scale() -> None:
    weight = torch.zeros((4, 1), dtype=torch.float32, requires_grad=True)
    grads = [torch.ones(1, 1), torch.ones(1, 1)]

    outputs = []
    with canonical_backward_session() as session:
        for sample, scale in enumerate((2.0, 3.0)):
            outputs.append(
                canonical_embedding(
                    torch.tensor([2], dtype=torch.long),
                    weight,
                    torch.tensor([[sample, 0]], dtype=torch.long),
                    forward_op=lambda token_ids, table, scale=scale: table[token_ids] * scale,
                    family="pytorch",
                    embed_scale=scale,
                )
            )
        torch.autograd.backward(outputs, grads)
        session.validate_complete()

    assert weight.grad is not None
    assert weight.grad[2, 0].item() == 5.0
    # In fp32 the scaling must not write into the incoming gradients.
    assert all(torch.equal(grad, torch.ones(1, 1)) for grad in grads)


def test_canonical_embedding_triton_matches_the_fused_scale_reducer() -> None:
    # The canonical path scales the rows in fp32 and reduces with scale 1.0; the op's own
    # backward passes the scale to the reducer. Both must give the same bits.
    if not torch.cuda.is_available():
        pytest.skip("A CUDA or ROCm GPU is required")
    from rl_engine.backends.shared.triton.embedding.scaled_embedding import (
        TritonScaledTokenEmbeddingOp,
    )

    op = TritonScaledTokenEmbeddingOp()
    vocab, hidden, tokens = 97, 5376, 64
    embed_scale = hidden**0.5
    generator = torch.Generator(device="cuda").manual_seed(415)
    ids = torch.randint(0, 8, (tokens,), device="cuda", generator=generator)  # many repeats
    table = torch.randn((vocab, hidden), device="cuda", generator=generator).bfloat16()
    grads = torch.randn((tokens, hidden), device="cuda", generator=generator).bfloat16()
    keys = torch.stack([torch.zeros_like(ids), torch.arange(tokens, device="cuda")], dim=1)

    fused = table.clone().requires_grad_(True)
    op(ids, fused, embed_scale).backward(grads)

    prescaled = table.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        output = canonical_embedding(
            ids,
            prescaled,
            keys,
            forward_op=lambda token_ids, weight: op(token_ids, weight, embed_scale),
            family="triton",
            embed_scale=embed_scale,
        )
        output.backward(grads)
        session.validate_complete()

    assert torch.equal(prescaled.grad.view(torch.int16), fused.grad.view(torch.int16))


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), float("-inf")])
def test_canonical_embedding_rejects_a_non_finite_scale(scale: float) -> None:
    weight = torch.zeros((2, 1), dtype=torch.float32, requires_grad=True)

    with canonical_backward_session():
        with pytest.raises(ValueError, match="scale must be finite"):
            canonical_embedding(
                torch.tensor([1], dtype=torch.long),
                weight,
                torch.tensor([[0, 0]], dtype=torch.long),
                forward_op=lambda token_ids, table: table[token_ids] * scale,
                family="pytorch",
                embed_scale=scale,
            )


def test_canonical_embedding_rejects_unknown_backward_family() -> None:
    ids = torch.tensor([1], dtype=torch.long)
    keys = torch.tensor([[0, 0]], dtype=torch.long)
    weight = torch.zeros((2, 1), dtype=torch.float32, requires_grad=True)

    with canonical_backward_session():
        with pytest.raises(RuntimeError, match="unsupported canonical embedding backend"):
            canonical_embedding(
                ids,
                weight,
                keys,
                forward_op=lambda token_ids, table: table[token_ids],
                family="unknown",
            )


def test_canonical_embedding_rejects_misaligned_logical_keys() -> None:
    ids = torch.tensor([0, 1], dtype=torch.long)
    weight = torch.zeros((2, 1), dtype=torch.float32, requires_grad=True)

    with canonical_backward_session():
        with pytest.raises(ValueError, match="logical keys"):
            canonical_embedding(
                ids,
                weight,
                torch.tensor([0, 1], dtype=torch.long),
                forward_op=lambda token_ids, table: table[token_ids],
                family="pytorch",
            )
