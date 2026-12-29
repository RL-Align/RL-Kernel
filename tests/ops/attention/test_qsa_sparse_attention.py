# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 QSA accuracy, gradient invariance and paged decode parity."""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.attention.qsa_sparse_attention import (
    _blocks,
    _gate,
    _gate_backward,
    _packed,
    _paged,
    _reverse,
    qwen4_qsa_paged_decode,
    qwen4_qsa_sparse_attention,
)

_INT = torch.int32
_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _fixture(long=False):
    pos = torch.tensor([0, 1, 2, 3, 4, 0, 3, 7, 9, 16, -1], dtype=_INT)
    base = torch.tensor([0] * 5 + [5] * 5 + [0], dtype=_INT)
    if long:
        pos = torch.tensor([2050, 2054], dtype=_INT)
        base = torch.zeros_like(pos)
    blocks = torch.full((len(pos), 512), -1, dtype=_INT)
    for row, p in enumerate(pos.tolist()):
        n = (p + 1) // 4
        blocks[row, : min(n, 512)] = torch.arange(n - 1, max(-1, n - 513), -1)
    if long:
        # Skip an interior block to distinguish sparse selection from a sliding window.
        blocks[1, 256] = 0
    return blocks, pos, base


def _tokens(blocks, pos):
    return [
        [4 * b + i for b in ids if b >= 0 for i in range(4)] + list(range((p + 1) // 4 * 4, p + 1))
        for ids, p in zip(blocks.tolist(), pos.tolist(), strict=True)
    ]


def _expand(starts, counts):
    return [
        [b + i for b in row if b >= 0 for i in range(4)][:n]
        for row, n in zip(starts.tolist(), counts.tolist(), strict=True)
    ]


@pytest.mark.unit
@pytest.mark.parametrize("long", [False, True])
def test_block_order_and_reverse_edges(long):
    blocks, pos, base = _fixture(long)
    total = int((base + pos).max()) + 1
    starts, counts = _blocks(blocks, pos)
    packed = _packed(starts, pos, base, total)
    expected = [
        [b + t for t in row] for b, row in zip(base.tolist(), _tokens(blocks, pos), strict=True)
    ]
    assert _expand(packed, counts) == expected
    rows, bounds = _reverse(packed, total, base + pos)
    ends = (base + pos).tolist()
    rows, bounds = rows.tolist(), bounds.tolist()
    for t in range(total):
        candidates = rows[bounds[t] : bounds[t + 4]]
        assert [i for i in candidates if t <= ends[i]] == [
            i for i, row in enumerate(expected) if t in row
        ]


@pytest.mark.unit
def test_paged_addressing_and_invalid_metadata():
    blocks, pos, base = _fixture()
    starts, counts = _blocks(blocks, pos)
    table = torch.tensor([[3, -1, -1], [2, 0, 1]], dtype=_INT)
    requests = (base != 0).int()
    pages = _paged(starts, table, requests, 4, 8)
    assert _expand(pages, counts) == [
        [int(table[r, t // 8]) * 8 + t % 8 for t in row]
        for r, row in zip(requests, _tokens(blocks, pos), strict=True)
    ]
    blocks[7, :2] = torch.tensor([2, 2**31 - 1])
    assert (_blocks(blocks, pos)[0][7] == -1).all()
    with pytest.raises(ValueError, match="page"):
        _paged(starts, table, requests + 2, 4, 8)
    assert (_packed(starts, pos, base + 22, 22) == -1).all()


@pytest.mark.unit
def test_gate_rounding_and_gradients():
    gen = torch.Generator().manual_seed(37)
    raw = torch.randn(2, 16, 256, generator=gen, requires_grad=True)
    gate = torch.randn(raw.shape, generator=gen).bfloat16().requires_grad_()
    dout = torch.randn(raw.shape, generator=gen).bfloat16()
    ref = (raw.bfloat16().float() * gate.float().sigmoid()).bfloat16()
    ref.backward(dout)
    assert not torch.equal(ref, (raw * gate.float().sigmoid()).bfloat16())
    assert torch.equal(_gate(raw, gate), ref)
    dy, dg = _gate_backward(raw, gate, dout)
    assert torch.equal(dy, raw.grad)
    torch.testing.assert_close(dg, gate.grad, atol=0, rtol=0.008)


@pytest.mark.unit
def test_reject_cpu_fallback_and_invalid_shapes():
    blocks, pos, base = _fixture()
    q, k, v, gate = _inputs(len(pos), 22)
    with pytest.raises(ValueError, match="requires CUDA"):
        qwen4_qsa_sparse_attention(q, k, v, gate, blocks, pos, seq_starts=base)
    with pytest.raises(ValueError, match="block_ids"):
        qwen4_qsa_sparse_attention(q, k, v, gate, blocks.long(), pos, seq_starts=base)
    with pytest.raises(ValueError, match="aligned pages"):
        qwen4_qsa_paged_decode(
            q, k[None], v[None], gate, blocks, pos, page_table=base[None], request_ids=base
        )


def _inputs(n, tokens):
    gen = torch.Generator().manual_seed(24)
    return tuple(
        torch.randn(rows, heads, 256, generator=gen).bfloat16()
        for rows, heads in [(n, 16), (tokens, 2), (tokens, 2), (n, 16)]
    )


def _golden(inputs, blocks, pos, base, *, round_before_gate):
    q, k, v, gate = inputs
    outputs, lses = [], []
    for r, local in enumerate(_tokens(blocks, pos)):
        if not local:
            outputs.append(q[r] * 0)
            lses.append(torch.full((16,), -torch.inf))
            continue
        ids = torch.tensor(local) + base[r]
        keys = k[ids].repeat_interleave(8, dim=1)
        values = v[ids].repeat_interleave(8, dim=1)
        scores = torch.einsum("hd,thd->ht", q[r], keys) / 16
        raw = torch.einsum("ht,thd->hd", scores.softmax(-1), values)
        if round_before_gate:
            raw = raw.bfloat16().float()
        outputs.append(raw * gate[r].sigmoid())
        lses.append(scores.logsumexp(-1))
    return torch.stack(outputs), torch.stack(lses)


@pytest.mark.ws1
@pytest.mark.cuda_only
@_CUDA
@pytest.mark.parametrize("long", [False, True])
def test_cuda_train_against_fp32(long):
    blocks, pos, base = _fixture(long)
    inputs = _inputs(len(pos), int((base + pos).max()) + 1)
    ref = [x.float().requires_grad_() for x in inputs]
    expected, expected_lse = _golden(ref, blocks, pos, base, round_before_gate=True)
    dout = torch.randn(expected.shape, generator=torch.Generator().manual_seed(7)).bfloat16()
    expected.backward(dout.float())
    args = [x.cuda().requires_grad_() for x in inputs]
    previous = None
    for _ in range(2):
        out, lse = qwen4_qsa_sparse_attention(
            *args, blocks.cuda(), pos.cuda(), seq_starts=base.cuda()
        )
        assert not lse.requires_grad and lse.dtype == torch.float32
        grads = torch.autograd.grad(out, args, dout.cuda())
        torch.testing.assert_close(lse.cpu(), expected_lse.detach(), atol=1e-5, rtol=1e-5)
        for value, target in zip((out, *grads), (expected, *(x.grad for x in ref)), strict=True):
            assert value.dtype == torch.bfloat16
            torch.testing.assert_close(value.float().cpu(), target, atol=2e-5, rtol=0.008)
        bits = [x.detach().view(torch.uint8) for x in (out, lse, *grads)]
        if previous is not None:
            assert all(torch.equal(a, b) for a, b in zip(bits, previous, strict=True))
        previous = bits


@pytest.mark.unit
def test_fp32_reference_preserves_gate_input_and_gradient():
    # Uniform attention puts the mean halfway between two BF16 values.
    q = torch.zeros(1, 16, 256)
    k = torch.zeros(2, 2, 256)
    v = torch.ones_like(k)
    v[1, 0, 0] += 2**-7
    gate = torch.ones_like(q)
    blocks = torch.full((1, 512), -1, dtype=_INT)
    pos = torch.tensor([1], dtype=_INT)
    out, _ = _golden(
        (q, k, v.requires_grad_(), gate),
        blocks,
        pos,
        torch.zeros_like(pos),
        round_before_gate=False,
    )
    (dv,) = torch.autograd.grad(out[0, 0, 0], v)
    sigmoid = gate[0, 0, 0].sigmoid()
    assert out[0, 0, 0] == (1 + 2**-8) * sigmoid
    assert dv[0, 0, 0] == sigmoid / 2


@pytest.mark.ws1
@pytest.mark.cuda_only
@_CUDA
@pytest.mark.parametrize("long", [False, True])
def test_cuda_train_against_pure_fp32(long):
    blocks, pos, base = _fixture(long)
    inputs = _inputs(len(pos), int((base + pos).max()) + 1)
    dout = torch.randn(inputs[0].shape, generator=torch.Generator().manual_seed(7)).bfloat16()
    with torch.autocast("cpu", enabled=False):
        ref = [x.float().requires_grad_() for x in inputs]
        expected, expected_lse = _golden(ref, blocks, pos, base, round_before_gate=False)
        expected_grads = torch.autograd.grad(expected, ref, dout.float())

    args = [x.cuda().requires_grad_() for x in inputs]
    out, lse = qwen4_qsa_sparse_attention(*args, blocks.cuda(), pos.cuda(), seq_starts=base.cuda())
    grads = torch.autograd.grad(out, args, dout.cuda())
    contract = load_contract()

    def check(name, actual, target, judgment):
        assert target.dtype == torch.float32
        tol = resolve_tolerance(
            contract, judgment=judgment, op_class="attention", dtype=actual.dtype
        )
        torch.testing.assert_close(
            actual.detach().float().cpu(),
            target.detach(),
            atol=tol.atol,
            rtol=tol.rtol,
            msg=lambda message: f"{name}: {message}",
        )

    check("O", out, expected, "forward_accuracy")
    check("LSE", lse, expected_lse, "forward_accuracy")
    for name, actual, target in zip(
        ("dQ", "dK", "dV", "dGate"), grads, expected_grads, strict=True
    ):
        check(name, actual, target, "gradient_accuracy")


@pytest.mark.ws1
@pytest.mark.cuda_only
@_CUDA
@pytest.mark.parametrize("long", [False, True])
def test_cuda_train_chunk_and_reordered_decode(long):
    blocks, pos, base = _fixture(long)
    lengths = [2055] if long else [5, 17]
    q, k, v, gate = [x.cuda() for x in _inputs(len(pos), sum(lengths))]
    blocks, pos, base = blocks.cuda(), pos.cuda(), base.cuda()
    packed = qwen4_qsa_sparse_attention(q, k, v, gate, blocks, pos, seq_starts=base)
    # NaN padding exposes reads past the valid prefix.
    size = 16
    pages = sum((n + size - 1) // size for n in lengths)
    table = torch.full((len(lengths), (max(lengths) + size - 1) // size), -1, dtype=_INT)
    kp = k.new_full((pages, size, 2, 256), torch.nan)
    vp = torch.full_like(kp, torch.nan)
    offset = 0
    for req, n in enumerate(lengths):
        for col, start in enumerate(range(0, n, size)):
            pages -= 1
            table[req, col] = pages
            count = min(size, n - start)
            kp[pages, :count] = k[offset : offset + count]
            vp[pages, :count] = v[offset : offset + count]
            offset += count
    requests = (base > 0).int()
    order = torch.arange(len(pos), device="cuda").flip(0)
    for rows in (order[1:2], *order.split(3)):
        chunk = qwen4_qsa_sparse_attention(
            q[rows], k, v, gate[rows], blocks[rows], pos[rows], seq_starts=base[rows]
        )
        decoded = qwen4_qsa_paged_decode(
            q[rows],
            kp,
            vp,
            gate[rows],
            blocks[rows],
            pos[rows],
            page_table=table.cuda(),
            request_ids=requests[rows],
        )
        assert all(not x.requires_grad for x in decoded)
        for full, part, paged in zip(packed, chunk, decoded, strict=True):
            bits = full[rows].view(torch.uint8)
            assert torch.equal(part.view(torch.uint8), bits)
            assert torch.equal(paged.view(torch.uint8), bits)


@pytest.mark.unit
@pytest.mark.parametrize("table", [[[0]], [[0, -1]], [[0, 2]], [[-1, 1]]])
def test_missing_selected_page_fails(table):
    blocks = torch.full((1, 512), -1, dtype=_INT)
    blocks[0, :4] = torch.tensor([3, 1, 2, 0])
    starts, _ = _blocks(blocks, torch.tensor([16], dtype=_INT))
    with pytest.raises(ValueError, match="page"):
        _paged(starts, torch.tensor(table, dtype=_INT), torch.tensor([0], dtype=_INT), 2, 16)


@pytest.mark.unit
def test_only_selected_pages_are_required():
    starts = torch.tensor([[0, 32, -1], [-1, -1, -1]], dtype=_INT)
    table = torch.tensor([[1, -1, 0]], dtype=_INT)
    actual = _paged(starts, table, torch.tensor([0, -1], dtype=_INT), 2, 16)
    assert actual.tolist() == [[16, 0, -1], [-1, -1, -1]]


@pytest.mark.unit
def test_reverse_uses_logical_query_order():
    starts = torch.tensor([[0], [0], [0]], dtype=_INT)
    starts = torch.nn.functional.pad(starts, (0, 512), value=-1)
    ends = torch.tensor([1, 7, 3], dtype=_INT)
    rows, bounds = _reverse(starts, 8, ends)
    assert rows[bounds[0] : bounds[4]].tolist() == [0, 2, 1]


@pytest.mark.ws1
@pytest.mark.cuda_only
@_CUDA
def test_cuda_permuted_query_gradients():
    # Summing row 2 before rows 0 and 1 cancel loses its contribution to dK and dV.
    pos = torch.tensor([1, 3, 7], dtype=_INT, device="cuda")
    ids = torch.full((3, 512), -1, dtype=_INT, device="cuda")
    ids[1:, 0] = 0
    ids[2, 1] = 1
    q = torch.zeros((3, 16, 256), dtype=torch.bfloat16, device="cuda")
    q[:, 0, 0] = 1
    gate = torch.zeros_like(q)
    k = torch.zeros((8, 2, 256), dtype=q.dtype, device="cuda")
    v = torch.zeros_like(k)
    v[0, 0, 0], v[1, 0, 0] = 1, -1
    dout = torch.zeros_like(q)
    dout[:, 0, 0] = q.new_tensor([1, -2, 2**-24])

    def gradients(order):
        args = [x.requires_grad_() for x in (q[order], k, v, gate[order])]
        out, _ = qwen4_qsa_sparse_attention(
            *args, ids[order], pos[order], seq_starts=torch.zeros_like(pos)
        )
        dq, dk, dv, dg = torch.autograd.grad(out, args, dout[order])
        inverse = order.argsort()
        return dq[inverse], dk, dv, dg[inverse]

    ref = gradients(torch.arange(3, device="cuda"))
    assert ref[1][0, 0, 0] != 0 and ref[2][0, 0, 0] != 0
    perm = gradients(torch.tensor([0, 2, 1], device="cuda"))
    for a, b in zip(ref, perm, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.ws1
@pytest.mark.cuda_only
@_CUDA
@pytest.mark.parametrize("layout", ["strided_v", "strided_k", "token_contiguous"])
def test_cuda_strided_pages_and_required_tail(layout):
    q, k, v, gate = [x.cuda() for x in _inputs(1, 17)]
    pos = torch.tensor([16], device="cuda", dtype=_INT)
    ids = torch.full((1, 512), -1, device="cuda", dtype=_INT)
    ids[0, :4] = ids.new_tensor([3, 1, 2, 0])
    req = torch.zeros_like(pos)
    table = ids.new_tensor([[8, 2]])
    expected = qwen4_qsa_sparse_attention(q, k, v, gate, ids, pos, seq_starts=req)
    kp = k.new_full((256, 2, 16, 256), torch.nan).transpose(1, 2)
    vp = v.new_full((256, 16, 2, 512), torch.nan)[..., 1::2]
    if layout == "strided_k":
        kp, vp = vp, kp
    elif layout == "token_contiguous":
        kp = k.new_full((256, 2, 256, 16), torch.nan).permute(0, 3, 1, 2)
    for cache, source in ((kp, k), (vp, v)):
        cache[8] = source[:16]
        cache[2, 0] = source[16]

    def decode(mapping):
        return qwen4_qsa_paged_decode(
            q, kp, vp, gate, ids, pos, page_table=mapping, request_ids=req
        )

    with pytest.raises(ValueError, match="page"):
        decode(table[:, :1])
    decode(table)  # Exclude JIT compilation from peak memory.
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    actual = decode(table)
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak < kp.numel() * kp.element_size()
    for a, b in zip(expected, actual, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.ws1
@pytest.mark.cuda_only
@_CUDA
def test_cuda_kv_tiles_and_unaligned_requests():
    pos = torch.cat((torch.arange(35), torch.arange(11), torch.tensor([-1]))).int()
    starts = torch.zeros_like(pos)
    starts[35:] = 35
    cols = torch.arange(512, dtype=_INT)
    blocks = torch.where(cols < ((pos + 1) // 4)[:, None], cols, -1)
    inputs = _inputs(len(pos), 53)
    ref = [x.float().requires_grad_() for x in inputs]
    expected, expected_lse = _golden(ref, blocks, pos, starts, round_before_gate=True)
    dout = torch.randn(expected.shape, generator=torch.Generator().manual_seed(31)).bfloat16()
    grads = torch.autograd.grad(expected, ref, dout.float())

    args = [x.cuda().requires_grad_() for x in inputs]
    out, lse = qwen4_qsa_sparse_attention(
        *args, blocks.cuda(), pos.cuda(), seq_starts=starts.cuda()
    )
    actual = torch.autograd.grad(out, args, dout.cuda())
    torch.testing.assert_close(lse.cpu(), expected_lse.detach(), atol=1e-5, rtol=1e-5)
    for a, b in zip((out, *actual), (expected, *grads), strict=True):
        torch.testing.assert_close(a.detach().float().cpu(), b.detach(), atol=0.05, rtol=0.02)
    for grad in actual[1:3]:
        assert grad[46:].count_nonzero() == 0


@pytest.mark.ws1
@pytest.mark.cuda_only
@_CUDA
def test_cuda_indexer_gate_rounding():
    from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
    from rl_engine.kernels.ops.pytorch.indexer.qsa_indexer import qsa_indexer_score_packed
    from rl_engine.ops.attention.qsa_block_select import qsa_select_blocks

    pos = torch.tensor([0, *range(11), *range(33), 0, *range(2044, 2055)], dtype=_INT)
    qcu = torch.tensor([0, 1, 12, 12, 45, 57], dtype=_INT)
    kcu = torch.tensor([0, 0, 2, 2, 10, 523], dtype=_INT)
    starts = torch.repeat_interleave(torch.tensor([0, 1, 12, 12, 45], dtype=_INT), qcu.diff())
    gen = torch.Generator().manual_seed(77)
    scores = qsa_indexer_score_packed(
        torch.randn(len(pos), 4, 128, generator=gen).bfloat16(),
        torch.randn(523, 1, 128, generator=gen).bfloat16(),
        qcu,
        kcu,
        (pos + 1) // 4,
    )
    blocks = qsa_select_blocks(scores, pos, contract=QSABlockSelectContract(512, 4), impl="golden")
    inputs = _inputs(len(pos), 2100)
    out, lse = qwen4_qsa_sparse_attention(
        *(x.cuda() for x in inputs), blocks.cuda(), pos.cuda(), seq_starts=starts.cuda()
    )
    q, k, v, gate = [x.float() for x in inputs]
    for i, local in enumerate(_tokens(blocks, pos)):
        ids = torch.tensor(local) + starts[i]
        score = (k[ids].repeat_interleave(8, 1) * q[i]).sum(-1) / 16
        raw = (score.softmax(0)[:, :, None] * v[ids].repeat_interleave(8, 1)).sum(0)
        expected = raw.bfloat16().float() * gate[i].sigmoid()
        torch.testing.assert_close(out[i].float().cpu(), expected, atol=2e-5, rtol=0.008)
        torch.testing.assert_close(lse[i].cpu(), score.logsumexp(0), atol=1e-5, rtol=1e-5)


@pytest.mark.ws1
@pytest.mark.cuda_only
@_CUDA
def test_cuda_split_boundaries_and_empty_tiles():
    pos = torch.tensor([62, 63, 64, 65, 127, 128, 251, 255], dtype=_INT, device="cuda")
    starts = torch.zeros_like(pos)
    cols = torch.arange(512, device="cuda", dtype=_INT)
    blocks = torch.where(cols < ((pos + 1) // 4)[:, None], cols, -1)
    blocks[-2, :48] = -1
    blocks[-1] = -1
    q, k, v, gate = [x.cuda() for x in _inputs(len(pos), 256)]
    out, lse = qwen4_qsa_sparse_attention(q, k, v, gate, blocks, pos, seq_starts=starts)
    assert out[-1].count_nonzero() == 0 and lse[-1].isneginf().all()
    assert out[:-1].isfinite().all() and lse[:-1].isfinite().all()
    table = torch.arange(15, -1, -1, device="cuda", dtype=_INT)[None]
    kp = k.view(16, 16, 2, 256).flip(0)
    vp = v.new_full((16, 16, 2, 512), torch.nan)[..., 1::2]
    vp.copy_(v.view_as(kp).flip(0))
    for i in range(len(pos)):
        row = slice(i, i + 1)
        actual = qwen4_qsa_paged_decode(
            q[row],
            kp,
            vp,
            gate[row],
            blocks[row],
            pos[row],
            page_table=table,
            request_ids=starts[row],
        )
        for packed, paged in zip((out, lse), actual, strict=True):
            assert torch.equal(packed[row].view(torch.uint8), paged.view(torch.uint8))
