# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen3.8-27B embedding, vocabulary 248320 x hidden 5120, untied (RFC #954 row 08).

Synthetic table and token ids; no checkpoint.

* Forward is a row gather: bitwise equal to the reference gather and invariant to the
  batch shape, the packing of sequences, the order of rows and the contents of padding
  positions.
* dW goes through ``canonical_embedding``: contributions are folded in logical-key order
  (sequence, position), so the bits depend on the set of logical contributions and not
  on their physical order, chunking or padding rows (RFC #954 section 4 item 17: extra
  unmasked tokens change the gradient and are not covered). It matches an FP64
  reference within one BF16 ulp, and rows that no token reaches (including the padded
  vocabulary rows) stay exactly zero.

The lookup implementations are the reference gather, the Triton port and, on Hopper
builds with ``KERNEL_ALIGN_FORCE_SM90=1``, the SM90 CUDA kernel. Each is skipped when it
is not available on the device.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.embedding.canonical_embedding import canonical_embedding

try:
    from rl_engine.backends.shared.triton.embedding.embedding import TritonEmbeddingOp

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - Triton is optional
    _HAS_TRITON = False

# table, FP32 temporary and full-table FP32 gradients with their reduction buffers
_MIN_FREE_BYTES = 20 * 1024**3

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < _MIN_FREE_BYTES,
    reason="the 248320 x 5120 table needs a CUDA GPU with 20 GiB free",
)

VOCAB = 248320
HIDDEN = 5120
# The last table rows are vocabulary padding: the tokenizer never emits them.
PAD_ROWS_START = 248320 - 243


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _lookup_impls() -> list[str]:
    impls = ["reference"]
    if _HAS_TRITON:
        impls.append("triton")
    if _EXT_AVAILABLE and _C is not None and hasattr(_C, "embedding_sm90_forward") and _is_sm90():
        impls.append("sm90")
    return impls


def _lookup(name: str):
    if name == "reference":
        return lambda ids, table: torch.nn.functional.embedding(ids.long(), table)
    if name == "triton":
        op = TritonEmbeddingOp()
        return lambda ids, table: op(ids, table)
    from rl_engine.backends.cuda.embedding.embedding import SM90EmbeddingOp

    op = SM90EmbeddingOp()
    return lambda ids, table: op(ids, table)


@pytest.fixture(scope="module")
def table() -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(0)
    value = torch.randn(VOCAB, HIDDEN, generator=gen, device="cuda", dtype=torch.float32) * 0.02
    return value.to(torch.bfloat16)


def _bytes_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    return (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and torch.equal(
            actual.contiguous().reshape(-1).view(torch.uint8),
            expected.contiguous().reshape(-1).view(torch.uint8),
        )
    )


def _token_ids(count: int, seed: int) -> torch.Tensor:
    """Ids with hot tokens (many duplicates), the table edges and padded-vocabulary rows."""

    gen = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(0, PAD_ROWS_START, (count,), generator=gen, device="cuda")
    hot = torch.tensor([5, 5, 5, 271, 271, 99999], device="cuda")
    ids[: hot.numel()] = hot
    ids[hot.numel() : hot.numel() + 4] = torch.tensor([0, VOCAB - 1, VOCAB - 2, 5], device="cuda")
    ids[hot.numel() + 4 :: 7] = 5
    return ids


@pytest.mark.parametrize("impl", _lookup_impls())
def test_forward_is_a_bitwise_gather_invariant_to_layout(table, impl):
    lookup = _lookup(impl)
    ids = _token_ids(384, seed=1)
    reference = table[ids]  # plain indexing, so the "reference" impl is checked too
    assert _bytes_equal(lookup(ids, table), reference)

    # batch shape and packing: one flat stream, [B, S] and a padded [B, S_max] layout.
    assert _bytes_equal(lookup(ids.reshape(3, 128), table).reshape(-1, HIDDEN), reference)
    assert _bytes_equal(lookup(ids.reshape(12, 32), table).reshape(-1, HIDDEN), reference)
    lengths = (100, 7, 200, 77)
    pad_id = VOCAB - 1
    padded = torch.full((len(lengths), max(lengths)), pad_id, device="cuda", dtype=ids.dtype)
    mask = torch.zeros_like(padded, dtype=torch.bool)
    start = 0
    for row, length in enumerate(lengths):
        padded[row, :length] = ids[start : start + length]
        mask[row, :length] = True
        start += length
    out = lookup(padded, table)
    assert _bytes_equal(out, table[padded.long()])  # padding positions gather their row too
    assert _bytes_equal(out[mask], reference[:start])
    # Padding positions hold the padding row; changing them never changes active rows.
    mutated = padded.clone()
    mutated[~mask] = 0
    assert _bytes_equal(lookup(mutated, table)[mask], out[mask])

    # row order and row count
    perm = torch.randperm(ids.numel(), generator=torch.Generator().manual_seed(3)).cuda()
    assert _bytes_equal(lookup(ids[perm], table), reference[perm])
    for count in (1, 2, 33, 127):
        assert _bytes_equal(lookup(ids[:count], table), reference[:count])


def _reference_grad_fp64(ids, rows, keys) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact sum on the touched rows only: ``(row ids, [touched, HIDDEN] FP64)``."""

    valid = keys[:, 0] >= 0
    touched, slot = torch.unique(ids[valid].long(), return_inverse=True)
    grad = torch.zeros(touched.numel(), HIDDEN, dtype=torch.float64, device="cuda")
    grad.index_add_(0, slot, rows[valid].double())
    return touched, grad


def _bf16_ulp(value: torch.Tensor) -> torch.Tensor:
    """BF16 spacing in the binade of each FP64 value (subnormal spacing around zero)."""

    exponent = torch.frexp(value.abs()).exponent - 1
    exponent = torch.where(value == 0, -126, exponent).clamp_min(-126)
    return torch.ldexp(torch.ones_like(value), exponent - 7)


def _canonical_grad(family, table, chunks) -> torch.Tensor:
    """``chunks`` is a list of (ids, keys, grad_rows) fed as separate uses of the table."""

    weight = table.clone().requires_grad_(True)
    forward_op = _lookup("reference")
    with canonical_backward_session() as session:
        outputs = [
            canonical_embedding(ids, weight, keys, forward_op=forward_op, family=family)
            for ids, keys, _ in chunks
        ]
        torch.autograd.backward(outputs, [rows for _, _, rows in chunks])
        session.validate_complete()
    assert weight.grad is not None
    return weight.grad.detach()


def _families() -> list[str]:
    families = ["cuda"]
    if _HAS_TRITON:
        families.append("triton")
    return families


@pytest.mark.parametrize("family", _families())
def test_weight_gradient_is_invariant_to_row_order_chunking_and_padding_rows(table, family):
    count = 1024
    ids = _token_ids(count, seed=2)
    gen = torch.Generator(device="cuda").manual_seed(3)
    rows = (torch.randn(count, HIDDEN, generator=gen, device="cuda") * 0.1).to(torch.bfloat16)
    keys = torch.stack(
        [torch.arange(count, device="cuda") // 256, torch.arange(count, device="cuda") % 256], dim=1
    )

    reference = _canonical_grad(family, table, [(ids, keys, rows)])

    perm = torch.randperm(count, generator=torch.Generator().manual_seed(4)).cuda()
    permuted = _canonical_grad(family, table, [(ids[perm], keys[perm], rows[perm].contiguous())])
    assert _bytes_equal(permuted, reference), f"{family}: physical row order"
    del permuted  # each full-table BF16 gradient is about 2.5 GB

    cuts = ((0, 300), (300, 301), (301, count))
    chunked = _canonical_grad(
        family,
        table,
        [(ids[lo:hi], keys[lo:hi], rows[lo:hi].contiguous()) for lo, hi in cuts],
    )
    assert _bytes_equal(chunked, reference), f"{family}: chunking"
    del chunked

    # Padding positions carry any id and any gradient but a negative logical key.
    pad = 64
    pad_ids = torch.randint(0, VOCAB, (pad,), device="cuda")
    pad_rows = (torch.randn(pad, HIDDEN, generator=gen, device="cuda") * 5.0).to(torch.bfloat16)
    pad_keys = torch.full((pad, 2), -1, device="cuda", dtype=keys.dtype)
    with_padding = _canonical_grad(
        family,
        table,
        [
            (
                torch.cat([ids, pad_ids]),
                torch.cat([keys, pad_keys]),
                torch.cat([rows, pad_rows]),
            )
        ],
    )
    assert _bytes_equal(with_padding, reference), f"{family}: padding rows"
    del with_padding

    # Rows no token reaches, including the padded vocabulary rows, are exactly zero.
    touched = torch.zeros(VOCAB, dtype=torch.bool, device="cuda")
    touched[ids.long()] = True
    nonzero = reference.view(torch.int16).ne(0).any(dim=1)  # bits, so -0.0 counts
    assert not bool((nonzero & ~touched).any()), f"{family}: untouched rows are not zero"
    assert not bool(nonzero[PAD_ROWS_START : VOCAB - 2].any())

    # FP64 reference: the BF16 result is within one BF16 ulp of the exact sum.
    row_ids, exact = _reference_grad_fp64(ids, rows, keys)
    error = (reference[row_ids].double() - exact).abs() / _bf16_ulp(exact)
    print(f"[embedding-dW-vs-fp64] {family} max_bf16_ulps={float(error.max()):.3f}")
    assert float(error.max()) <= 1.0, f"{family}: beyond 1 bf16 ulp of FP64"


@pytest.mark.skipif(
    not (
        _EXT_AVAILABLE and _C is not None and hasattr(_C, "embedding_sm90_forward") and _is_sm90()
    ),
    reason="SM90 embedding kernel is not available",
)
def test_sm90_embedding_canonical_gradient_matches_the_reference_lookup(table):
    from rl_engine.backends.cuda.embedding.embedding import SM90EmbeddingOp

    op = SM90EmbeddingOp()
    count = 512
    ids = _token_ids(count, seed=5)
    gen = torch.Generator(device="cuda").manual_seed(6)
    rows = (torch.randn(count, HIDDEN, generator=gen, device="cuda") * 0.1).to(torch.bfloat16)
    keys = torch.stack([torch.zeros_like(ids), torch.arange(count, device="cuda")], dim=1)
    weight = table.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out = canonical_embedding(
            ids, weight, keys, forward_op=lambda i, t: op(i, t), family="cuda"
        )
        out.backward(rows)
        session.validate_complete()
    assert _bytes_equal(weight.grad, _canonical_grad("cuda", table, [(ids, keys, rows)]))


@pytest.mark.skipif(
    not (
        _EXT_AVAILABLE and _C is not None and hasattr(_C, "embedding_sm90_forward") and _is_sm90()
    ),
    reason="SM90 embedding kernel is not available",
)
def test_raw_sm90_backward_layout_report(table, capsys):
    """The raw SM90 op backward is repeatable; its permuted-order bits are only reported.

    The raw backward folds duplicates in physical order; the canonical session above is
    the contract for order-independent dW.
    """

    from rl_engine.backends.cuda.embedding.embedding import SM90EmbeddingOp

    op = SM90EmbeddingOp()
    count = 512
    ids = _token_ids(count, seed=7)
    gen = torch.Generator(device="cuda").manual_seed(8)
    rows = (torch.randn(count, HIDDEN, generator=gen, device="cuda") * 0.1).to(torch.bfloat16)
    perm = torch.randperm(count, generator=torch.Generator().manual_seed(9)).cuda()

    def run(i, r):
        weight = table.clone().requires_grad_(True)
        op(i, weight).backward(r)
        return weight.grad.detach()

    base = run(ids, rows)
    again = run(ids, rows)
    permuted = run(ids[perm], rows[perm].contiguous())
    with capsys.disabled():
        print(f"[embedding-raw-dW] permuted_equal={_bytes_equal(permuted, base)}")
    assert _bytes_equal(again, base), "raw SM90 dW is not repeatable"
