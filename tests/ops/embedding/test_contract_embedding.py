# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 embedding contract (RFC #924 item 08): exact gather, pad row, deterministic dW."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.embedding_norm import EmbeddingContract
from rl_engine.ops.embedding.contract_embedding import contract_embedding

VOCAB, HIDDEN, PAD = 1024, 256, 1023
C = EmbeddingContract(vocab_size=VOCAB, hidden=HIDDEN, padding_idx=PAD)


def _table(vocab=VOCAB, hidden=HIDDEN, device="cpu", seed=0):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(vocab, hidden, generator=gen) * 0.02).to(torch.bfloat16).to(device)


def _ids(n, *, seed=1, vocab=VOCAB, hot=8, device="cpu"):
    """Token ids with a few very frequent tokens (many updates to the same row)."""
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab - 1, (n,), generator=gen)
    ids[torch.rand(n, generator=gen) < 0.3] = torch.randint(0, hot, (1,), generator=gen)
    return ids.to(device)


def _grad(n, hidden=HIDDEN, seed=2, device="cpu"):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, hidden, generator=gen).to(torch.bfloat16).to(device)


def _fold_oracle(ids, dy, vocab=VOCAB, pad=PAD):
    """Independent single-rounding dW: per id, an FP32 left fold in token order, then BF16."""
    acc = torch.zeros(vocab, dy.shape[-1], dtype=torch.float32)
    seen = torch.zeros(vocab, dtype=torch.bool)
    for t, i in enumerate(ids.reshape(-1).tolist()):
        if i == pad:
            continue
        row = dy.reshape(-1, dy.shape[-1])[t].float()
        acc[i] = row if not seen[i] else acc[i] + row
        seen[i] = True
    return acc.to(torch.bfloat16)


def _dw(ids, dy, weight, impl="torch"):
    w = weight.clone().requires_grad_()
    out = contract_embedding(ids, w, contract=C, impl=impl)
    (g,) = torch.autograd.grad(out, w, dy.view_as(out))
    return g


def test_forward_is_exact_gather_without_scale():
    w = _table()
    ids = _ids(300).view(3, 100)
    y = contract_embedding(ids, w, contract=C)
    assert y.dtype == torch.bfloat16 and y.shape == (3, 100, HIDDEN)
    assert torch.equal(y, w[ids])
    assert torch.equal(contract_embedding(ids.int(), w, contract=C), y)


def test_out_of_range_ids_fail_closed():
    w = _table()
    for bad in (VOCAB, -1):
        with pytest.raises(ValueError, match="token ids must lie"):
            contract_embedding(torch.tensor([0, bad]), w, contract=C)
    with pytest.raises(ValueError, match="impl"):
        contract_embedding(torch.tensor([0]), w, contract=C, impl="triton")
    with pytest.raises(RuntimeError, match="Hopper"):
        contract_embedding(torch.tensor([0]), w, contract=C, impl="sm90")


def test_weight_grad_matches_fp64_and_skips_padding_row():
    w = _table()
    ids = _ids(2000)
    ids[::7] = PAD
    dy = _grad(2000)
    g = _dw(ids, dy, w)
    assert g.dtype == torch.bfloat16
    assert not g[PAD].any()  # nn.Embedding(padding_idx=PAD) semantics
    ref = torch.zeros(VOCAB, HIDDEN, dtype=torch.float64)
    keep = ids != PAD
    ref.index_add_(0, ids[keep], dy[keep].double())
    # The contract is one FP32 left fold per id then a single BF16 rounding: check the bytes
    # against an independent replay (a BF16 accumulator or a second rounding would differ) ...
    assert torch.equal(g, _fold_oracle(ids, dy))
    # ... and, coarsely, that the FP32 fold stays near the exact FP64 sum.
    torch.testing.assert_close(g.double(), ref.to(torch.bfloat16).double(), rtol=8e-3, atol=1e-6)
    untouched = torch.ones(VOCAB, dtype=torch.bool)
    untouched[ids] = False
    assert not g[untouched].any()


def test_weight_grad_matches_torch_embedding_with_padding_idx():
    w = _table()
    ids = _ids(512, seed=3)
    ids[:5] = PAD
    dy = _grad(512, seed=4)
    ref_w = w.float().clone().requires_grad_()
    torch.nn.functional.embedding(ids, ref_w, padding_idx=PAD).backward(dy.float())
    torch.testing.assert_close(_dw(ids, dy, w).float(), ref_w.grad, rtol=8e-3, atol=1e-6)


def test_weight_grad_is_layout_invariant():
    """Packed vs right-padded (pad token) layouts of the same documents: identical dW bytes."""
    w = _table()
    docs = [_ids(n, seed=10 + n) for n in (37, 64, 5)]
    grads = [_grad(n, seed=20 + n) for n in (37, 64, 5)]
    packed = _dw(torch.cat(docs), torch.cat(grads), w)
    width = 64
    ids_pad = torch.full((3, width), PAD)
    dy_pad = _grad(3 * width, seed=99).view(3, width, HIDDEN)  # garbage grads on pad positions
    for i, (d, g) in enumerate(zip(docs, grads, strict=True)):
        ids_pad[i, : d.numel()] = d
        dy_pad[i, : d.numel()] = g
    assert torch.equal(packed, _dw(ids_pad, dy_pad, w))
    assert torch.equal(packed, _dw(torch.cat(docs), torch.cat(grads), w))  # run-to-run


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gather_and_grad():
    w = _table(device="cuda")
    ids = _ids(4096, device="cuda")
    y = contract_embedding(ids, w, contract=C)
    assert torch.equal(y, w[ids])
    dy = _grad(4096, device="cuda")
    g1, g2 = _dw(ids, dy, w), _dw(ids, dy, w)
    assert torch.equal(g1, g2)
    assert torch.equal(g1.cpu(), _dw(ids.cpu(), dy.cpu(), w.cpu()))  # device-independent bytes


def _has_fold_kernel():
    if not torch.cuda.is_available():
        return False
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    return _EXT_AVAILABLE and hasattr(_C, "k31_embedding_dw_fold")


def test_dw_impl_selection():
    w = _table()
    ids, dy = _ids(64), _grad(64)
    with pytest.raises(ValueError, match="dw_impl"):
        contract_embedding(ids, w, contract=C, dw_impl="triton")
    wr = w.clone().requires_grad_()
    out = contract_embedding(ids, wr, contract=C, dw_impl="fold")
    with pytest.raises(RuntimeError, match="fold"):
        out.backward(dy)  # CPU: the fold kernel is CUDA-only and does not fall back
    wa = w.clone().requires_grad_()
    contract_embedding(ids, wa, contract=C, dw_impl="auto").backward(dy)  # CPU -> reference
    wr = w.clone().requires_grad_()
    contract_embedding(ids, wr, contract=C, dw_impl="reference").backward(dy)
    assert torch.equal(wa.grad, wr.grad)
    assert torch.equal(wa.grad, _fold_oracle(ids, dy))  # independent of both code paths


def _repeated_ids(n, vocab, *, hot, repeats, device):
    """Uniform ids plus ``hot`` ids repeated ``repeats`` times each, shuffled."""
    gen = torch.Generator().manual_seed(7)
    ids = torch.randint(0, vocab - 1, (n,), generator=gen)
    hot_ids = torch.randint(0, vocab - 1, (hot,), generator=gen)
    ids[: hot * repeats] = hot_ids.repeat_interleave(repeats)
    return ids[torch.randperm(n, generator=gen)].to(device)


def test_all_padding_batch_gives_a_zero_gradient():
    from rl_engine.ops.embedding.contract_embedding import embedding_grad_weight

    ids = torch.full((7,), PAD)
    g = embedding_grad_weight(
        ids, _grad(7), contract=C, weight_dtype=torch.bfloat16, dw_impl="reference"
    )
    assert g.shape == (VOCAB, HIDDEN) and g.dtype == torch.bfloat16 and not g.any()
    if _has_fold_kernel():
        f = embedding_grad_weight(
            ids.cuda(),
            _grad(7, device="cuda"),
            contract=C,
            weight_dtype=torch.bfloat16,
            dw_impl="fold",
        )
        assert torch.equal(f.cpu(), g)


def test_backward_range_check_only_when_forward_skipped_it(monkeypatch):
    """No second device sync when the forward already validated the ids."""
    w = _table()
    ids, dy = _ids(32), _grad(32)
    # The forward check is real: with check_ids=True an out-of-range id is rejected there.
    for bad in (VOCAB, -1):
        with pytest.raises(ValueError, match="token ids must lie"):
            contract_embedding(torch.tensor([0, bad]), w, contract=C, check_ids=True)
    real = torch.aminmax
    for check, expected in ((True, 0), (False, 1)):
        wr = w.clone().requires_grad_()
        y = contract_embedding(ids, wr, contract=C, check_ids=check)
        calls = []  # count range checks issued by the backward only
        monkeypatch.setattr(torch, "aminmax", lambda t, calls=calls: calls.append(1) or real(t))
        y.backward(dy)
        monkeypatch.setattr(torch, "aminmax", real)
        assert len(calls) == expected, (check, len(calls))
        assert torch.equal(wr.grad, _fold_oracle(ids, dy))


def test_autograd_function_rejects_unknown_impl():
    """The autograd entry fails closed itself, not only through contract_embedding."""
    from rl_engine.ops.embedding.contract_embedding import _ContractEmbedding

    with pytest.raises(ValueError, match="impl must be"):
        _ContractEmbedding.apply(_ids(4), _table(), C, "SM90", "auto", True)


def test_weight_grad_fails_closed_on_out_of_range_ids():
    """The public dW entry point checks ids itself; check_ids=False in the forward is not a hole."""
    from rl_engine.ops.embedding.contract_embedding import embedding_grad_weight

    for bad in (VOCAB, -1):
        with pytest.raises(ValueError, match="token ids must lie"):
            embedding_grad_weight(
                torch.tensor([0, bad]), _grad(2), contract=C, weight_dtype=torch.bfloat16
            )
    for impl in ("reference", "auto"):
        with pytest.raises(ValueError, match="token ids must lie"):
            embedding_grad_weight(
                torch.tensor([VOCAB]),
                _grad(1),
                contract=C,
                weight_dtype=torch.bfloat16,
                dw_impl=impl,
            )


@pytest.mark.skipif(not _has_fold_kernel(), reason="needs CUDA + k31_embedding_dw_fold")
def test_fold_binding_ignores_malformed_groups():
    """Direct calls with bad groups write nothing out of bounds (the binding is exported)."""
    from rl_engine.backends.extension import _C

    hidden, vocab, tokens = 256, 16, 4
    grad = torch.ones(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    canary = torch.zeros(vocab + 8, hidden, dtype=torch.bfloat16, device="cuda")
    out = canary.narrow(0, 0, vocab)  # rows past ``out`` must stay zero

    def i64(*v):
        return torch.tensor(v, dtype=torch.long, device="cuda")

    _C.k31_embedding_dw_fold(
        grad,
        i64(0, 1, 99),  # order with an out-of-range position
        i64(0, 1, 0, 2, 0),  # starts
        i64(1, 0, 3, 1, 1),  # counts: valid, zero, past the end, bad position, valid
        i64(2, 3, 4, 5, 999),  # ids: the last one is out of range
        out,
    )
    torch.cuda.synchronize()
    assert torch.equal(out[2], torch.ones(hidden, dtype=torch.bfloat16, device="cuda"))
    others = torch.cat([out[:2], out[3:]])
    assert not others.any() and not canary[vocab:].any()


@pytest.mark.skipif(not _has_fold_kernel(), reason="needs CUDA + k31_embedding_dw_fold")
def test_fold_binding_rejects_cpu_and_empty_hidden_tensors():
    """Single-GPU coverage of the binding's tensor guards."""
    from rl_engine.backends.extension import _C

    grad = torch.ones(2, 256, dtype=torch.bfloat16, device="cuda")
    idx = torch.zeros(1, dtype=torch.long, device="cuda")
    one = torch.ones(1, dtype=torch.long, device="cuda")
    out = torch.zeros(4, 256, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="k31_embedding_dw_fold"):
        _C.k31_embedding_dw_fold(grad, idx, idx, one, idx, out.cpu())
    with pytest.raises(RuntimeError, match="k31_embedding_dw_fold"):
        _C.k31_embedding_dw_fold(grad, idx.cpu(), idx, one, idx, out)
    empty = torch.ones(2, 0, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="H must be positive"):
        _C.k31_embedding_dw_fold(empty, idx, idx, one, idx, out[:, :0].contiguous())


@pytest.mark.skipif(
    not _has_fold_kernel() or torch.cuda.device_count() < 2, reason="needs two GPUs + fold kernel"
)
def test_fold_binding_rejects_cross_device_tensors():
    from rl_engine.backends.extension import _C

    grad = torch.ones(2, 256, dtype=torch.bfloat16, device="cuda:0")
    idx = torch.zeros(1, dtype=torch.long, device="cuda:0")
    one = torch.ones(1, dtype=torch.long, device="cuda:0")
    out = torch.zeros(4, 256, dtype=torch.bfloat16, device="cuda:0")
    with pytest.raises(RuntimeError, match="device of grad"):
        _C.k31_embedding_dw_fold(grad, idx, idx, one, idx, out.to("cuda:1"))
    with pytest.raises(RuntimeError, match="device of grad"):
        _C.k31_embedding_dw_fold(grad, idx.to("cuda:1"), idx, one, idx, out)


@pytest.mark.skipif(not _has_fold_kernel(), reason="needs CUDA + k31_embedding_dw_fold")
@pytest.mark.parametrize(
    "vocab, hidden, n, hot, repeats",
    [
        (1024, 256, 4096, 4, 600),  # very hot ids, small table
        (32768, 7168, 2048, 16, 40),  # K3.1 hidden width and long segments; fits small CI GPUs
        (163840, 7168, 4096, 16, 40),  # K3.1 table; the reference pads to [unique, 40, 7168] FP32
    ],
)
def test_fold_kernel_is_byte_equal_to_reference(vocab, hidden, n, hot, repeats):
    """Repeated ids, pad tokens and untouched rows give the same bytes as the reference."""
    if vocab * hidden > 1 << 30 and torch.cuda.mem_get_info()[0] < (20 << 30):
        # Table + clone + BF16 dW + the reference's FP32 table and padded buffer: ~16 GB peak.
        pytest.skip("needs about 20 GB of free GPU memory for the K3.1-shape comparison")
    c = EmbeddingContract(vocab_size=vocab, hidden=hidden, padding_idx=vocab - 1)
    w = _table(vocab, hidden, device="cuda")
    ids = _repeated_ids(n, vocab, hot=hot, repeats=repeats, device="cuda")
    ids[::9] = vocab - 1
    dy = _grad(n, hidden, device="cuda")

    def dw(impl):
        wr = w.clone().requires_grad_()
        out = contract_embedding(ids, wr, contract=c, dw_impl=impl)
        (g,) = torch.autograd.grad(out, wr, dy)
        return g

    fold, ref = dw("fold"), dw("reference")
    assert torch.equal(fold, ref)
    assert torch.equal(fold, dw("fold"))  # run-to-run
    assert not fold[vocab - 1].any()


def _is_hopper_with_kernel():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    return _EXT_AVAILABLE and hasattr(_C, "embedding_sm90_forward")


@pytest.mark.skipif(not _is_hopper_with_kernel(), reason="needs Hopper + embedding_sm90_forward")
def test_sm90_kernel_is_byte_equal_to_gather_at_k31_shape():
    c = EmbeddingContract(vocab_size=163840, hidden=7168, padding_idx=163839)
    gen = torch.Generator(device="cuda").manual_seed(0)
    w = torch.randn(163840, 7168, device="cuda", generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 163840, (8192,), device="cuda", generator=gen)
    ids[:4] = torch.tensor([0, 163839, 163838, 1], device="cuda")
    a = contract_embedding(ids, w, contract=c, impl="sm90")
    b = contract_embedding(ids, w, contract=c, impl="torch")
    assert torch.equal(a, b)
    # The binding normalises ids itself (reshape + to(int64) + contiguous).
    assert torch.equal(contract_embedding(ids.int(), w, contract=c, impl="sm90"), b)
    strided = torch.stack([ids, ids], dim=1)[:, 0]
    assert not strided.is_contiguous()
    assert torch.equal(contract_embedding(strided, w, contract=c, impl="sm90"), b)
