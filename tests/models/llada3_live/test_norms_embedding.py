# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RMSNorm and embedding of ``test-kimi-k31`` at the widths of LLaDA3.0-Live."""

import pytest
import torch
from torch import Tensor

from rl_engine.backends.extension import _C
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.embedding_norm import EmbeddingContract, RMSNormContract
from rl_engine.ops.embedding.contract_embedding import contract_embedding
from rl_engine.ops.norm.contract_rmsnorm import contract_rms_norm
from rl_engine.validation.common.batch_invariance import (
    RowwiseCase,
    bits_equal,
    differing_after_chunk_reorder_pad,
    differing_after_restride,
    differing_between_runs,
    differing_in_batch,
    differing_with_special_values,
)

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]

EPS = 1e-6
WIDTHS = (1536, 256, 512)  # decoder, query and latent norms
VOCABULARY, HIDDEN = 157248, 1536
TABLE = EmbeddingContract(vocab_size=VOCABULARY, hidden=HIDDEN, padding_idx=None)


def _make_values(rows: int, width: int, seed: int) -> Tensor:
    generator = torch.Generator("cuda").manual_seed(seed)
    values = torch.randn(rows, width, generator=generator, device="cuda", dtype=torch.float32)
    return values.to(torch.bfloat16)


def _make_norm_weight(width: int) -> Tensor:
    return (1 + _make_values(1, width, 9)[0].float() / 4).to(torch.bfloat16)


def _norm(hidden: Tensor, weight: Tensor, cast_order: str = "fp32_epilogue") -> Tensor:
    contract = RMSNormContract(hidden=len(weight), eps=EPS, cast_order=cast_order)
    return contract_rms_norm(hidden, weight, contract=contract)


def _reference(hidden: Tensor, weight: Tensor, dtype: torch.dtype) -> Tensor:
    """``LLaDA3LiveRMSNorm`` of the released model before its rounding."""
    output = hidden.to(dtype)
    output = output * torch.rsqrt(output.square().mean(-1, keepdim=True) + EPS)
    return output * weight.to(dtype)


def _assert_close(actual: Tensor, expected: Tensor, judgment: str, dtype: str) -> None:
    limit = resolve_tolerance(load_contract(), judgment=judgment, op_class="reduction", dtype=dtype)
    torch.testing.assert_close(actual.double(), expected.double(), atol=limit.atol, rtol=limit.rtol)


@pytest.mark.parametrize("width", WIDTHS)
def test_norm_accuracy(width: int) -> None:
    """Output, both gradients and the output before its rounding against FP64."""
    hidden, grad = _make_values(512, width, 1), _make_values(512, width, 2)
    hidden[:, ::97] *= 64  # a residual has a few large channels
    weight = _make_norm_weight(width)
    leaves = [hidden.clone().requires_grad_(), weight.clone().requires_grad_()]
    output = _norm(leaves[0], leaves[1])
    wide = [leaf.detach().double().requires_grad_() for leaf in leaves]
    expected = _reference(wide[0], wide[1], torch.float64)
    _assert_close(output, expected, "forward_accuracy", "bfloat16")
    gradients = torch.autograd.grad(output, leaves, grad)
    references = torch.autograd.grad(expected, wide, grad.double())
    for actual, reference in zip(gradients, references, strict=True):
        _assert_close(actual, reference, "gradient_accuracy", "bfloat16")

    _, rstd = _C.k31_rmsnorm_forward(hidden, weight, EPS, False)
    product = hidden.float() * rstd[:, None] * weight.float()
    assert bits_equal(product.to(torch.bfloat16), output)
    _assert_close(product, expected, "forward_accuracy", "float32")


def test_rounding_points() -> None:
    """A residual that is not rounded and the form of Ling-3.3-flash both change bytes."""
    residual, update = _make_values(512, HIDDEN, 1), _make_values(512, HIDDEN, 2)
    weight = _make_norm_weight(HIDDEN)
    hidden = residual + update
    output = _norm(hidden, weight)

    def share_equal(other: Tensor) -> float:
        return float((other == output).float().mean())

    assert share_equal(_reference(hidden, weight, torch.float32).to(torch.bfloat16)) > 0.999
    unrounded = _reference(residual.float() + update.float(), weight, torch.float32)
    assert share_equal(unrounded.to(torch.bfloat16)) < 0.9
    assert share_equal(_norm(hidden, weight, "round_then_weight")) < 0.9


@pytest.mark.parametrize("width", WIDTHS)
def test_norm_rows(width: int) -> None:
    """A token has the same output and gradient alone, in a verify tile, a chunk or a long batch."""
    weight = _make_norm_weight(width)

    def run(rows: list[Tensor]) -> list[Tensor]:
        hidden = rows[0].detach().requires_grad_()
        output = _norm(hidden, weight)
        return [output.detach(), *torch.autograd.grad(output, hidden, rows[1])]

    case = RowwiseCase(
        name="rms_norm",
        output_names=("output", "gradient"),
        run=run,
        make_rows=lambda m, seed: [_make_values(m, width, seed), _make_values(m, width, seed + 1)],
    )
    for m in (1, 8, 17, 256, 4096):
        assert differing_in_batch(case, m) == []
    for check in (
        differing_after_chunk_reorder_pad,
        differing_after_restride,
        differing_between_runs,
        differing_with_special_values,
    ):
        assert check(case, 256) == []


def test_latent_slice() -> None:
    """Without gradients, the latent columns of a wider projection give the bits of their copy."""
    projected, weight = _make_values(8, 576, 1), _make_norm_weight(512)
    latent = projected[:, :512]
    assert bits_equal(_norm(latent, weight), _norm(latent.clone(), weight))


def test_norm_weight_gradient() -> None:
    """The same bits with padding rows between the tokens, whose gradient is zero."""
    hidden, grad = _make_values(300, HIDDEN, 1), _make_values(300, HIDDEN, 2)
    padded_x = _make_values(512, HIDDEN, 3)
    padded_gradient = torch.zeros_like(padded_x)
    kept = torch.randperm(512, generator=torch.Generator().manual_seed(0))[:300].sort().values
    padded_x[kept], padded_gradient[kept] = hidden, grad
    weight = _make_norm_weight(HIDDEN).requires_grad_()
    gradients = [
        torch.autograd.grad(_norm(rows, weight), weight, upstream)[0]
        for rows, upstream in ((hidden, grad), (padded_x, padded_gradient))
    ]
    assert bits_equal(*gradients)


def test_embedding_rows() -> None:
    table = _make_values(VOCABULARY, HIDDEN, 1).requires_grad_()
    generator = torch.Generator("cuda").manual_seed(2)
    ids = torch.randint(0, VOCABULARY, (4096,), generator=generator, device="cuda")
    ids[::5] = 157204  # the listen token
    ids[:2] = torch.tensor([0, VOCABULARY - 1])
    grad = _make_values(4096, HIDDEN, 3)

    def run(chosen: Tensor) -> tuple[Tensor, Tensor]:
        output = contract_embedding(ids[chosen], table, contract=TABLE, dw_impl="fold")
        return output.detach(), torch.autograd.grad(output, table, grad[chosen])[0]

    every = torch.arange(4096, device="cuda")
    output, gradient = run(every)
    assert bits_equal(output, table.detach()[ids])
    wide = torch.zeros(VOCABULARY, HIDDEN, dtype=torch.float64, device="cuda")
    wide.index_add_(0, ids, grad.double())
    limit = resolve_tolerance(
        load_contract(), judgment="gradient_accuracy", op_class="elementwise", dtype="bfloat16"
    )
    torch.testing.assert_close(gradient.double(), wide, atol=limit.atol, rtol=limit.rtol)

    # Without the other tokens, the rows of these tokens keep their bits.
    some = every[ids % 7 == 0]
    part, part_gradient = run(some)
    assert bits_equal(part, output[some])
    assert bits_equal(part_gradient[ids[some]], gradient[ids[some]])

    # The gradient of a sum is one value with zero strides.
    ones = torch.ones((), dtype=torch.bfloat16, device="cuda").expand_as(grad)
    output = contract_embedding(ids, table, contract=TABLE, dw_impl="fold")
    (counts,) = torch.autograd.grad(output, table, ones)
    assert torch.equal(counts[:, 0], ids.bincount(minlength=VOCABULARY).to(counts.dtype))
