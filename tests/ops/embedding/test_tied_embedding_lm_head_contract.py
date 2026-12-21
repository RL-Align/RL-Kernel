# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tied embedding / LM head contract for Gemma 4 (``tie_word_embeddings=true``).

One tensor feeds the scaled token embedding and the LM head, and its gradient is the two
site gradients added once in the weight dtype. Every comparison here is bitwise; accuracy
against the fp32 reference stays with each site's own tests.
"""

from dataclasses import dataclass
from typing import Callable

import pytest
import torch

from rl_engine.models.gemma.tied_embedding import require_tied
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.embedding.canonical_embedding import canonical_embedding
from rl_engine.ops.embedding.canonical_lm_head import canonical_row_lm_head
from rl_engine.reference.embedding.lm_head import NativeLMHeadOp
from rl_engine.reference.embedding.scaled_embedding import (
    NativeScaledTokenEmbeddingOp,
    embedding_scale_for_dtype,
)

_VOCAB = 97
_HIDDEN = 48
_LENGTHS = (5, 3, 7, 4)  # tokens per sample of the logical batch
_GEMMA_VOCAB = 262144
_GEMMA_HIDDEN = 5376


@dataclass(frozen=True)
class _Sites:
    device: str
    family: str
    embed: Callable  # (token_ids, weight, embed_scale) -> rows
    head: Callable  # (hidden, weight, bias=None) -> logits
    matmul: Callable  # fp32-accumulated a @ b for the canonical LM-head backward


@dataclass(frozen=True)
class _Case:
    weight: torch.Tensor
    gain: torch.Tensor
    ids: list[torch.Tensor]
    grad_logits: list[torch.Tensor]


def _rowwise_matmul(a, b):
    """One fp32 GEMV per row, so a row's bits do not depend on the rows around it."""
    b_t = b.float().t().contiguous()
    return torch.stack([torch.mv(b_t, row) for row in a.float()])


def _native_sites():
    return _Sites(
        "cpu", "pytorch", NativeScaledTokenEmbeddingOp(), NativeLMHeadOp().forward, _rowwise_matmul
    )


def _triton_sites():
    if not torch.cuda.is_available():
        pytest.skip("A CUDA or ROCm GPU is required")
    # On a GPU host a missing Triton backend must fail, not silently skip.
    from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp
    from rl_engine.backends.shared.triton.embedding.scaled_embedding import (
        TritonScaledTokenEmbeddingOp,
    )
    from rl_engine.backends.shared.triton.gemm.det_gemm import TritonDetGemmOp

    return _Sites(
        "cuda",
        "triton",
        TritonScaledTokenEmbeddingOp(),
        TritonLMHeadOp().forward,
        TritonDetGemmOp().forward_accum_fp32,
    )


def _cpu_fp16_gemv_supported() -> bool:
    try:
        torch.mv(torch.ones(2, 2, dtype=torch.float16), torch.ones(2, dtype=torch.float16))
        return True
    except RuntimeError:
        return False


_BACKENDS = [
    pytest.param(_native_sites, torch.float32, id="native-fp32"),
    pytest.param(_native_sites, torch.bfloat16, id="native-bf16"),
    pytest.param(
        _native_sites,
        torch.float16,
        marks=pytest.mark.skipif(
            not _cpu_fp16_gemv_supported(), reason="CPU float16 GEMV unsupported on this backend"
        ),
        id="native-fp16",
    ),
    # The Triton LM head is BF16 only.
    pytest.param(_triton_sites, torch.bfloat16, id="triton-bf16"),
]


def _bits(value):
    return value.detach().view({2: torch.int16, 4: torch.int32}[value.element_size()])


def _leaf(weight):
    return weight.detach().clone().requires_grad_(True)


def _make_case(sites, dtype, ids_kind="random", *, vocab=_VOCAB, hidden=_HIDDEN, seed=415):
    generator = torch.Generator(device=sites.device).manual_seed(seed)

    def rand(*shape, std=1.0):
        # Drawn on the device in the target dtype: the real table does not fit twice in fp32.
        values = torch.empty(shape, device=sites.device, dtype=dtype)
        return values.normal_(std=std, generator=generator)

    id_generator = torch.Generator().manual_seed(seed)
    if ids_kind == "distinct":
        flat = torch.randperm(vocab, generator=id_generator)[: sum(_LENGTHS)]
    else:
        flat = torch.randint(0, vocab, (sum(_LENGTHS),), generator=id_generator)
    if ids_kind == "pad_flood":
        flat[::2] = 0
    return _Case(
        weight=rand(vocab, hidden),
        # Stands in for the decoder stack: any row-local map between the two sites will do.
        gain=rand(hidden, std=0.1),
        ids=list(flat.to(sites.device).split(_LENGTHS)),
        grad_logits=[rand(length, vocab, std=0.01) for length in _LENGTHS],
    )


def _embed_scale(weight):
    return weight.shape[1] ** 0.5


def _run_flat(sites, case, embed_weight, head_weight):
    """One flat pass through both sites, without a session."""
    rows = sites.embed(torch.cat(case.ids), embed_weight, _embed_scale(embed_weight))
    logits = sites.head(rows * case.gain, head_weight)
    logits.backward(torch.cat(case.grad_logits))
    return rows.detach(), logits.detach()


def _run_layout(sites, case, layout, embed_weight, head_weight):
    """Run the logical batch as ``[(samples, padded_width), ...]`` chunks in one session."""
    device, dtype = case.weight.device, case.weight.dtype
    vocab = case.weight.shape[0]
    embed_scale = _embed_scale(case.weight)
    outputs, grads = [], []
    with canonical_backward_session() as session:
        for samples, width in layout:
            ids = torch.zeros((len(samples), width), dtype=torch.long, device=device)
            keys = torch.full((len(samples), width, 2), -1, dtype=torch.long, device=device)
            grad = torch.zeros((len(samples), width, vocab), dtype=dtype, device=device)
            for row, sample in enumerate(samples):
                length = _LENGTHS[sample]
                ids[row, :length] = case.ids[sample]
                keys[row, :length, 0] = sample
                keys[row, :length, 1] = torch.arange(length, device=device)
                grad[row, :length] = case.grad_logits[sample]
            rows = canonical_embedding(
                ids,
                embed_weight,
                keys,
                forward_op=lambda token_ids, table: sites.embed(token_ids, table, embed_scale),
                family=sites.family,
                scale=embedding_scale_for_dtype(embed_scale, dtype),
            )
            outputs.append(
                canonical_row_lm_head(
                    rows * case.gain,
                    head_weight,
                    keys.reshape(-1, 2),
                    forward_op=sites.head,
                    matmul_op=sites.matmul,
                )
            )
            grads.append(grad)
        torch.autograd.backward(outputs, grads)
        session.validate_complete()


def _merge(token_ids, grad_rows, head_grad, embed_scale=1.0):
    """Tied gradient from the real embedding site and a given LM-head site gradient."""
    weight = torch.zeros_like(head_grad).requires_grad_(True)
    rows = NativeScaledTokenEmbeddingOp()(token_ids, weight, embed_scale)
    torch.autograd.backward([rows, weight.clone()], [grad_rows, head_grad])
    return weight.grad


def test_require_tied_returns_the_shared_tensor():
    weight = torch.nn.Parameter(torch.zeros(4, 2))
    assert require_tied(weight, weight) is weight


@pytest.mark.parametrize(
    "untie",
    [
        pytest.param(lambda weight: weight.detach().clone(), id="equal_copy"),
        pytest.param(lambda weight: weight.detach().requires_grad_(True), id="same_storage"),
    ],
)
def test_require_tied_rejects_a_second_tensor(untie):
    weight = torch.nn.Parameter(torch.zeros(4, 2))
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        require_tied(weight, untie(weight))


@pytest.mark.parametrize("make_sites,dtype", _BACKENDS)
def test_tying_does_not_change_forward_bits(make_sites, dtype):
    sites = make_sites()
    case = _make_case(sites, dtype)
    tied = _leaf(case.weight)

    tied_rows, tied_logits = _run_flat(sites, case, tied, tied)
    rows, logits = _run_flat(sites, case, _leaf(case.weight), _leaf(case.weight))

    assert torch.equal(_bits(tied_rows), _bits(rows))
    assert torch.equal(_bits(tied_logits), _bits(logits))
    assert torch.equal(_bits(tied), _bits(case.weight))


@pytest.mark.parametrize("ids_kind", ["random", "pad_flood", "distinct"])
@pytest.mark.parametrize("make_sites,dtype", _BACKENDS)
def test_tied_gradient_is_the_sum_of_the_site_gradients(make_sites, dtype, ids_kind):
    sites = make_sites()
    case = _make_case(sites, dtype, ids_kind)
    tied, embed, head = (_leaf(case.weight) for _ in range(3))

    _run_flat(sites, case, tied, tied)
    _run_flat(sites, case, embed, head)

    assert tied.grad.dtype == dtype
    assert torch.equal(_bits(tied.grad), _bits(head.grad + embed.grad))
    assert torch.equal(_bits(tied.grad), _bits(embed.grad + head.grad))


def test_merge_is_dense_over_rows_without_tokens():
    head_grad = torch.full((4, 2), -0.0, dtype=torch.bfloat16)
    grad = _merge(torch.tensor([1]), torch.ones(1, 2, dtype=torch.bfloat16), head_grad)

    # (-0) + (+0) = +0: a merge that skipped the untouched rows would keep the sign bit.
    assert (_bits(head_grad) != 0).all()
    assert (_bits(grad[[0, 2, 3]]) == 0).all()


def test_embedding_rows_are_reduced_before_merging():
    # In bf16, 1 + 2^-8 is a tie that rounds back to 1, while 1 + 2^-7 is exact.
    head_grad = torch.ones(1, 1, dtype=torch.bfloat16)
    grad_rows = torch.full((2, 1), 2.0**-8, dtype=torch.bfloat16)

    grad = _merge(torch.tensor([0, 0]), grad_rows, head_grad)
    assert grad.item() == 1 + 2.0**-7

    folded = head_grad.clone()
    for row in grad_rows:
        folded = folded + row
    assert folded.item() == 1.0


def test_existing_grad_is_added_after_the_site_gradients():
    # A .grad from an earlier microbatch is a third operand, added to the site sum:
    # 1 + (2^-8 + 2^-8) = 1 + 2^-7 in bf16, while folding it in first rounds back to 1.
    weight = torch.zeros(1, 1, dtype=torch.bfloat16, requires_grad=True)
    weight.grad = torch.ones(1, 1, dtype=torch.bfloat16)
    rows = NativeScaledTokenEmbeddingOp()(torch.tensor([0]), weight, 1.0)
    site = torch.full((1, 1), 2.0**-8, dtype=torch.bfloat16)

    torch.autograd.backward([rows, weight.clone()], [site, site])
    assert weight.grad.item() == 1 + 2.0**-7


@pytest.mark.parametrize("make_sites,dtype", _BACKENDS)
def test_tied_gradient_is_invariant_to_batch_layout(make_sites, dtype):
    sites = make_sites()
    # Token 0 fills every other position, so its row sum depends on the order.
    case = _make_case(sites, dtype, "pad_flood")
    width = max(_LENGTHS)
    layouts = {
        "padded_batch": [((0, 1, 2, 3), width)],
        "per_sample": [((sample,), _LENGTHS[sample]) for sample in range(4)],
        "shuffled": [((2, 0, 3, 1), width)],
        "extra_padding": [((0, 1, 2, 3), width + 3)],
        "uneven_chunks": [((3,), width), ((1, 0, 2), width + 1)],
    }

    embed, head = _leaf(case.weight), _leaf(case.weight)
    _run_layout(sites, case, layouts["padded_batch"], embed, head)
    expected = _bits(head.grad + embed.grad)

    for name, layout in layouts.items():
        tied = _leaf(case.weight)
        _run_layout(sites, case, layout, tied, tied)
        assert torch.equal(_bits(tied.grad), expected), name


def _enough_gpu_memory(num_bytes: int) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        free, _ = torch.cuda.mem_get_info()
    except RuntimeError:
        return False
    return free > int(num_bytes * 1.5)


@pytest.mark.skipif(
    # The weight, three leaves and their gradients, and the merged sum.
    not _enough_gpu_memory(_GEMMA_VOCAB * _GEMMA_HIDDEN * 2 * 8),
    reason="needs ~34 GB of free GPU memory for the bf16 Gemma 4 table and its gradients",
)
def test_tied_gradient_real_shape():
    sites = _triton_sites()
    case = _make_case(sites, torch.bfloat16, vocab=_GEMMA_VOCAB, hidden=_GEMMA_HIDDEN)
    tied, embed, head = (_leaf(case.weight) for _ in range(3))

    _run_flat(sites, case, tied, tied)
    _run_flat(sites, case, embed, head)

    assert torch.equal(_bits(tied.grad), _bits(head.grad + embed.grad))
