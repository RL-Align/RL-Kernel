# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v4 shared strict math: the invariances the trainer/rollout equality relies on.

CPU tests cover the PyTorch parts (trees, indexer logits, sparse attention, MXFP4 dequant, slot
combine). The det-GEMM and the CUDA kernels are checked by the CUDA-only tests at the end.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_env as env
from rl_engine.integrations.common import kimi_k31_strict_math as sm


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    return t


def test_v4_contract_binds_every_full_group_and_v3_leaves_them_native():
    v3 = env.backend_names({env.STRICT: "1", env.ARITH: "v3"})
    v4 = env.backend_names({env.STRICT: "1", env.ARITH: "v4"})
    for op in env.FULL_GROUPS:
        assert v3[op] == "native"
        assert v4[op] == "cuda"
        assert env.profile_id(op, "cuda", "v4")
    for op in set(env.OP_GROUPS) - set(env.FULL_GROUPS):
        assert v3[op] == v4[op]


def test_fixed_tree_matches_pairwise_rank_order():
    g = torch.Generator().manual_seed(0)
    parts = [torch.randn(5, 64, generator=g).to(torch.bfloat16) for _ in range(8)]
    level = [((parts[i].float() + parts[i + 1].float()).to(torch.bfloat16)) for i in range(0, 8, 2)]
    level = [((level[i].float() + level[i + 1].float()).to(torch.bfloat16)) for i in range(0, 4, 2)]
    want = (level[0].float() + level[1].float()).to(torch.bfloat16)
    assert torch.equal(_bits(sm.fixed_tree(parts)), _bits(want))
    with pytest.raises(ValueError):
        sm.fixed_tree(parts[:3])


def test_kernels_without_a_backward_refuse_autograd(monkeypatch):
    """An extension call cuts the graph without a word. Where a gradient is needed, it has to have a
    backward or to raise."""
    from rl_engine.backends import extension

    class Extension:
        def __getattr__(self, name):
            pytest.fail(f"{name} ran under autograd")

    monkeypatch.setattr(extension, "_C", Extension())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    x = torch.zeros(4, 16, dtype=torch.bfloat16, requires_grad=True)
    heads = x.view(4, 2, 8)
    ids = torch.zeros(4, 1, dtype=torch.int64)
    n = torch.tensor([4], dtype=torch.int32)
    plan = sm.ExpertRows(ids[:, 0], ids[:, 0].int(), torch.tensor([0, 4]).int(), n, ids[:, 0] == 0)
    for name, run in {
        "fixed_tree": lambda: sm.fixed_tree([x, x], n),
        "situ": lambda: sm.situ(x, 2.0, 4.0, n),
        "sparse_attention": lambda: sm.sparse_attention(heads, heads, heads, ids, scale=1.0),
        "take_rows": lambda: sm.take_rows(x, ids[:, 0]),
        "gather_rows": lambda: sm.gather_rows(x, plan, 1),
        "scatter_rows": lambda: sm.scatter_rows([x], plan.inv, plan.has),
        "lora_add_rows": lambda: sm.lora_add_rows(x.detach(), [x], torch.tensor(2.0), plan.has),
    }.items():
        with pytest.raises(RuntimeError, match=f"{name} has no backward"):
            run()


def test_indexer_logits_are_row_and_key_chunk_invariant():
    g = torch.Generator().manual_seed(1)
    t, h, d, s = 13, 4, 16, 37
    q, k = torch.randn(t, h, d, generator=g), torch.randn(s, d, generator=g)
    w = torch.randn(t, h, generator=g).abs()
    q8, w_eff = sm.indexer_quantize_q(q, w)
    k8, ksc = sm.indexer_quantize_k(k)
    ks = torch.zeros(t, dtype=torch.int64)
    ke = torch.arange(s - t + 1, s + 1)
    full = sm.indexer_logits_tree(q8, w_eff, k8, ksc, ks, ke, row_chunk=8, key_chunk=4096)
    other = sm.indexer_logits_tree(q8, w_eff, k8, ksc, ks, ke, row_chunk=3, key_chunk=5)
    assert torch.equal(_bits(full), _bits(other))
    # one row alone (a decode step) gives the same bits as inside the packed table
    one = sm.indexer_logits_tree(q8[6:7], w_eff[6:7], k8, ksc, ks[6:7], ke[6:7])
    assert torch.equal(_bits(one[0]), _bits(full[6]))


def test_sparse_attention_is_row_and_chunk_invariant():
    g = torch.Generator().manual_seed(2)
    t, s, h, dq, dv = 9, 21, 3, 8, 4
    q = torch.randn(t, h, dq, generator=g)
    k = torch.randn(s, h, dq, generator=g)
    v = torch.randn(s, h, dv, generator=g)
    idx = torch.full((t, 16), -1, dtype=torch.int32)
    for i in range(t):
        n = 1 + (i * 5) % 16
        idx[i, :n] = torch.randperm(s, generator=g)[:n].to(torch.int32)
    a = sm.sparse_attention(q, k, v, idx, scale=0.3, chunk=1)
    b = sm.sparse_attention(q, k, v, idx, scale=0.3, chunk=8)
    assert torch.equal(_bits(a), _bits(b))
    # a decode row over a gathered history equals the packed row
    one = sm.sparse_attention(q[4:5], k, v, idx[4:5], scale=0.3)
    assert torch.equal(_bits(one[0]), _bits(a[4]))


def test_sparse_attention_autograd_matches_forward_and_has_grads():
    g = torch.Generator().manual_seed(3)
    q = torch.randn(5, 2, 8, generator=g, requires_grad=True)
    k = torch.randn(7, 2, 8, generator=g, requires_grad=True)
    v = torch.randn(7, 2, 4, generator=g, requires_grad=True)
    idx = torch.tensor([[0, -1], [1, 0], [2, 1], [3, 0], [4, 2]], dtype=torch.int32)
    o = sm.sparse_attention_autograd(q, k, v, idx, scale=0.5)
    assert torch.equal(_bits(o.detach()), _bits(sm.sparse_attention(q, k, v, idx, scale=0.5)))
    o.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert torch.all(k.grad[5:] == 0)


def _sparse_case(seed, sharp=1.0, dtype=torch.float32):
    """Two packed sequences, 40 rows, up to 16 distinct ids per row inside the row's sequence."""
    g = torch.Generator().manual_seed(seed)
    t, h, dk, dv, cu = 40, 3, 24, 16, (0, 17, 40)
    q, k = (torch.randn(t, h, dk, generator=g).mul_(sharp).to(dtype) for _ in range(2))
    v, do = torch.randn(t, h, dv, generator=g).to(dtype), torch.randn(t, h, dv, generator=g)
    idx = torch.full((t, 16), -1, dtype=torch.int32)
    for i in range(t):
        lo = max(c for c in cu if c <= i)
        pick = lo + torch.randperm(i + 1 - lo, generator=g)[:16]
        idx[i, : pick.numel()] = pick.to(torch.int32)
    return q, k, v, idx, do, dk**-0.5


def _sparse_grads_f64(q, k, v, idx, do, scale):
    """Autograd through a dense masked softmax in FP64."""
    q, k, v = (x.double().requires_grad_() for x in (q, k, v))
    mask = torch.zeros(q.shape[0], k.shape[0] + 1, dtype=torch.bool)
    mask.scatter_(1, torch.where(idx >= 0, idx, k.shape[0]).long(), True)
    s = torch.einsum("thd,shd->hts", q, k) * scale
    p = s.masked_fill(~mask[:, :-1], float("-inf")).softmax(-1)
    return torch.autograd.grad(torch.einsum("hts,shd->thd", p, v), (q, k, v), do.double())


def _sparse_grads_tree(q, k, v, idx, do, scale):
    """FP32 autograd through the strict trees: the backward before the matmul version."""
    q, k, v = (x.float().requires_grad_() for x in (q, k, v))
    _, valid, gk, gv = sm._gather_chunk(k, v, idx)
    return torch.autograd.grad(sm._chunk_attention(q, gk, gv, valid, scale), (q, k, v), do)


def _rel(got, want):
    return [float((a.double() - b).norm() / b.norm()) for a, b in zip(got, want)]


@pytest.mark.parametrize("sharp", [1.0, 4.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("block", [None, 1, 4 * 3 * 40 * 7])
def test_sparse_attention_backward_is_as_accurate_as_the_tree_autograd(
    monkeypatch, sharp, dtype, block
):
    if block is not None:  # one row, and seven rows, at a time
        monkeypatch.setattr(sm, "SPARSE_BWD_BLOCK_BYTES", block)
    case = _sparse_case(11, sharp, dtype)
    want = _sparse_grads_f64(*case)
    new = _rel(sm.sparse_attention_backward(*case), want)
    old = _rel(_sparse_grads_tree(*case), want)
    for a, b in zip(new, old):
        assert a <= max(4 * b, 2e-6), (new, old)


def test_sparse_attention_backward_reaches_only_selected_keys():
    q, k, v, idx, do, scale = _sparse_case(12)
    idx[idx == 5] = -1  # key 5 is never read, and padding sits inside the row
    idx[3] = -1  # a row without ids
    do[20:] = 0  # the second sequence's later rows carry no gradient
    dq, dk, dv = sm.sparse_attention_backward(q, k, v, idx, do, scale)
    assert all(torch.isfinite(x).all() for x in (dq, dk, dv))
    assert torch.all(dq[3] == 0) and torch.all(dq[20:] == 0)
    for x in (dk, dv):
        assert torch.all(x[5] == 0) and torch.all(x[20:] == 0)
        assert torch.all(x[4].abs().sum(-1) > 0)


def test_sparse_attention_backward_runs_without_tf32_and_restores_it():
    seen, native = [], torch.Tensor.softmax

    def softmax(self, *a, **k):
        seen.append(torch.backends.cuda.matmul.allow_tf32)
        return native(self, *a, **k)

    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.Tensor.softmax = softmax
    try:
        sm.sparse_attention_backward(*_sparse_case(13))
        assert seen and not any(seen) and torch.backends.cuda.matmul.allow_tf32
    finally:
        torch.Tensor.softmax = native
        torch.backends.cuda.matmul.allow_tf32 = before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_sparse_attention_backward_on_cuda():
    """Accurate with TF32 allowed by the process, and the same bits twice."""
    case = _sparse_case(14, 2.0, torch.bfloat16)
    want = _sparse_grads_f64(*case)
    old = _rel(_sparse_grads_tree(*case), want)
    dev = [x.cuda() if torch.is_tensor(x) else x for x in case]
    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        a, b = (sm.sparse_attention_backward(*dev) for _ in range(2))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before
    assert all(torch.equal(_bits(x), _bits(y)) for x, y in zip(a, b))
    for x, y in zip(_rel([g.cpu() for g in a], want), old):
        assert x <= max(4 * y, 2e-6)


def _indexer_rows(t, s, seed, tables=None):
    """FP8 queries, head weights of both signs and FP8 keys at the model's 32 x 128, with the
    largest, the subnormal and the zero codes among the payloads."""
    g = torch.Generator().manual_seed(seed)
    q8, w = sm.indexer_quantize_q(
        torch.randn(t, 32, 128, generator=g) * torch.exp2(torch.randn(t, 32, 128, generator=g) * 4),
        torch.randn(t, 32, generator=g),
    )
    lead = (s,) if tables is None else (tables, s)
    k8, ksc = sm.indexer_quantize_k(
        torch.randn(*lead, 128, generator=g) * torch.exp2(torch.randn(*lead, 128, generator=g) * 4)
    )
    return q8, w, k8, ksc


def _kernel_order_scores(q8, w, k8, ksc):
    """``k31_indexer_scores.cu`` in PyTorch, threads as array axes ``[T, S, warp, group, r]``."""
    t, s = q8.shape[0], k8.shape[0]
    q, k = q8.double(), k8.double()
    head = torch.arange(8)[None, :] * 2 + torch.arange(2)[:, None]  # [warp, group]
    dim = torch.arange(4)[:, None] + 4 * torch.arange(32)[None, :]  # [r, c]

    def dots(heads):
        # [T, 1, warp, group, r, c] x [1, S, 1, 1, r, c]
        qq = q[:, heads][..., dim][:, None]
        kk = k[:, dim][None, :, None, None]
        # fma: the exact sum of two products (16 bits apart at most 2^36) rounded once
        x = (qq[..., :16] * kk[..., :16] + qq[..., 16:] * kk[..., 16:]).float()
        for m in (8, 4, 2, 1):
            x = x[..., :m] + x[..., m:]
        x = x[..., 0]
        x = x[..., :2] + x[..., 2:]
        return x[..., 0] + x[..., 1]  # [T, S, warp, group]

    def weighted(heads):
        x = dots(heads) * ksc[None, :, None, None]
        return torch.where(x <= 0, 0.0, x) * w[:, heads][:, None]

    x = weighted(head) + weighted(head + 16)
    for m in (4, 2, 1):
        x = x[..., :m] + x[..., m:]
    assert x.shape == (t, s, 2, 1)
    return x[:, :, 0, 0] + x[:, :, 1, 0]


def test_kernel_score_order_equals_the_reference_trees():
    q8, w, k8, ksc = _indexer_rows(6, 40, 31)
    t = q8.shape[0]
    ks, ke = torch.zeros(t, dtype=torch.int64), torch.full((t,), 40)
    want = sm.indexer_logits_reference(q8, w, k8, ksc, ks, ke)
    assert torch.equal(_bits(_kernel_order_scores(q8, w, k8, ksc)), _bits(want))


def _kernel_order_attention(q, k, v, idx, scale, classes=2):
    """``k31_sparse_attn_tree.cu`` in PyTorch: per-row width, value tree by residue class in
    bit-reversed order, tiles folded pairwise. FP32 ``[T, H, Dv]``."""
    out = []
    for t in range(q.shape[0]):
        used = int((idx[t] >= 0).nonzero().max()) + 1
        log_l = max(0, (used - 1).bit_length())
        ids = torch.full((1 << log_l,), -1, dtype=torch.long)
        ids[:used] = idx[t, :used]
        none = (ids < 0)[:, None]
        safe = ids.clamp(min=0)
        s = sm.tree_sum(q[t].float()[None] * k[safe].float(), -1) * scale  # [L, H]
        s = s.masked_fill(none, float("-inf"))
        p = torch.exp(s - s.amax(0, keepdim=True))
        log_g = min(classes.bit_length() - 1, log_l)
        log_c = log_l - log_g
        parts = []
        for r in range(1 << log_g):
            rev = [int(f"{c:0{log_c}b}"[::-1], 2) if log_c else 0 for c in range(1 << log_c)]
            slots = torch.tensor([r + (c << log_g) for c in rev])
            x = (p[slots][..., None] * v[safe[slots]].float()).masked_fill(
                none[slots][..., None], 0.0
            )
            while x.shape[0] > 1:
                x = x[0::2] + x[1::2]
            parts.append(x[0])
        out.append(sm.tree_sum(torch.stack(parts), 0) / sm.tree_sum(p, 0)[:, None])
    return torch.stack(out)


def _attention_rows(lengths, slots, seed, h=3, dq=192, dv=128, keys=None, gaps=False):
    """BF16 q / k / v and top-k style ids with ``lengths[t]`` used slots."""
    g = torch.Generator().manual_seed(seed)
    keys = keys or max(max(lengths) + 7, 16)
    q, k = (torch.randn(n, h, dq, generator=g).to(torch.bfloat16) for n in (len(lengths), keys))
    v = torch.randn(keys, h, dv, generator=g).to(torch.bfloat16)
    idx = torch.full((len(lengths), slots), -1, dtype=torch.int32)
    for t, n in enumerate(lengths):
        idx[t, :n] = torch.randperm(keys, generator=g)[:n].to(torch.int32)
        if gaps and n > 2:
            idx[t, 1 : n - 1 : 3] = -1
    return q, k, v, idx


LENGTHS = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 64, 65, 100]


@pytest.mark.parametrize("classes", [1, 2, 4])
@pytest.mark.parametrize("gaps", [False, True])
def test_kernel_tree_order_equals_the_reference_trees(classes, gaps):
    q, k, v, idx = _attention_rows(LENGTHS, 128, 21, h=2, dq=24, dv=5, gaps=gaps)
    want = sm.sparse_attention_reference(q, k, v, idx, scale=0.2)
    assert torch.equal(_bits(_kernel_order_attention(q, k, v, idx, 0.2, classes)), _bits(want))


def _cuda(*xs):
    return [x.cuda() for x in xs]


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@gpu
@pytest.mark.parametrize("dims", [(192, 128), (128, 128), (24, 5), (64, 300), (256, 64)])
@pytest.mark.parametrize("gaps", [False, True])
def test_sparse_attention_kernel_has_the_reference_bits(dims, gaps):
    q, k, v, idx = _cuda(*_attention_rows(LENGTHS, 100, 22, dq=dims[0], dv=dims[1], gaps=gaps))
    want = sm.sparse_attention_reference(q, k, v, idx, scale=0.07)
    got = sm.sparse_attention(q, k, v, idx, scale=0.07)
    assert got.dtype == torch.float32 and torch.equal(_bits(got), _bits(want))


@gpu
def test_sparse_attention_kernel_at_the_model_width():
    """2,048 slots over 2,500 keys, views into the MLA key/value tables, sharp and flat rows."""
    n = [2048, 2047, 1025, 1024, 1500, 600, 1]
    q, k, v, idx = _cuda(*_attention_rows(n, 2048, 23, h=12, keys=2500))
    q = q * torch.tensor([1, 4, 1, 8, 1, 1, 1], device="cuda")[:, None, None].to(q.dtype)
    kv = torch.cat([k, v], -1)  # last dim contiguous, the others strided
    k, v = kv[..., :192], kv[..., 192:]
    want = sm.sparse_attention_reference(q, k, v, idx, scale=192**-0.5, chunk=2)
    got = sm.sparse_attention(q, k, v, idx, scale=192**-0.5)
    assert torch.equal(_bits(got), _bits(want))
    # a row alone, over a wider table and with more padding
    more = torch.nn.functional.pad(idx[4:5], (0, 2048), value=-1)
    one = sm.sparse_attention(q[4:5], torch.cat([k, k]), torch.cat([v, v]), more, scale=192**-0.5)
    assert torch.equal(_bits(one[0]), _bits(want[4]))


@gpu
def test_sparse_attention_kernel_fails_visibly_on_bad_ids():
    q, k, v, idx = _cuda(*_attention_rows([5, 5, 5], 8, 24))
    idx[0] = -1  # no slot at all: NaN, as in the reference
    idx[1, 2] = k.shape[0]  # past the key table: not read
    out = sm.sparse_attention(q, k, v, idx, scale=0.1)
    assert out[:2].isnan().all() and out[2].isfinite().all()


@gpu
@pytest.mark.parametrize("count", [2, 4, 8, 16, 32])
def test_fixed_tree_kernel_has_the_reference_bits(count):
    """Over 24 binades (roundings, cancellations), odd sizes, strided parts, and the gradient."""
    g = torch.Generator().manual_seed(27)
    for shape in ((1,), (5, 4097), (128, 3584), (3, 2, 7)):
        mag = torch.exp2(torch.randint(-12, 13, (count, *shape), generator=g).float())
        x = (torch.randn(count, *shape, generator=g) * mag).to(torch.bfloat16).cuda()
        x[1] = torch.where(torch.rand(shape, generator=g).cuda() < 0.2, -x[0], x[1])
        want = sm.fixed_tree_reference(list(x))
        assert torch.equal(_bits(sm.fixed_tree(x.unbind(0))), _bits(want))
        turned = [p.mT.contiguous().mT if p.dim() > 1 else p for p in x]
        assert torch.equal(_bits(sm.fixed_tree(turned)), _bits(want))
    assert sm.fixed_tree([p[:0] for p in x]).shape == (0, 2, 7)
    leaves = [p.clone().requires_grad_() for p in x]
    y, dy = sm.fixed_tree(leaves), torch.randn(x.shape[1:], device="cuda").to(x.dtype)
    assert torch.equal(_bits(y.detach()), _bits(want))
    y.backward(dy)
    assert all(torch.equal(_bits(p.grad), _bits(dy)) for p in leaves)
    # zeros of both signs, subnormals, the smallest normals and the largest finite value: alone,
    # with a zero, and with each other
    pos = [0, 1, 2, 3, 0x3F, 0x40, 0x7E, 0x7F, 0x80, 0x81, 0x7F7F]
    vals = torch.tensor(pos + [p - 0x8000 for p in pos], dtype=torch.int16).view(torch.bfloat16)
    n = len(vals)
    x = torch.zeros(count, n, n, dtype=torch.bfloat16)
    x[0], x[count // 2] = vals[:, None], vals[None]
    want = _bits(sm.fixed_tree_reference(list(x)))
    got = _bits(sm.fixed_tree(list(x.cuda().unbind(0)))).cpu()
    bad = [
        (hex(pos[i % 11]), i >= 11, hex(pos[j % 11]), j >= 11) for i, j in (got != want).nonzero()
    ]
    assert not bad, bad[:8]


@gpu
@pytest.mark.parametrize("shared", [8, 64, 100])
def test_sparse_attention_kernel_reads_the_shared_key_dims_apart(shared):
    q, k, v, idx = _cuda(*_attention_rows(LENGTHS, 100, 28, gaps=True))
    extra = k[:, 0, -shared:]
    kv = torch.cat([k[..., :-shared], v], -1)  # one GEMM output holds both, as in the model
    own, v2 = kv[..., :-128], kv[..., -128:]
    joined = torch.cat([own, extra[:, None].expand(-1, k.shape[1], -1)], -1)
    want = sm.sparse_attention_reference(q, joined, v, idx, scale=0.07)
    wide = torch.cat([extra, extra], -1)[:, :shared]  # a view with a wider row stride
    for tail in (extra, wide):
        got = sm.sparse_attention(q, own, v2, idx, scale=0.07, k_extra=tail)
        assert torch.equal(_bits(got), _bits(want))
    with pytest.raises(RuntimeError, match="shapes do not match"):
        sm.sparse_attention(q, own, v2, idx, scale=0.07, k_extra=extra[:, 1:])


def test_shared_key_dims_may_stay_apart_on_the_reference_path():
    q, k, v, idx = _attention_rows([5, 9, 1], 16, 29)
    k[..., -64:] = k[:, :1, -64:]
    want = sm.sparse_attention(q, k, v, idx, scale=0.1)
    got = sm.sparse_attention(q, k[..., :-64], v, idx, scale=0.1, k_extra=k[:, 0, -64:])
    assert torch.equal(_bits(got), _bits(want))


@gpu
def test_decode_rows_kernel_equals_the_packed_rows_and_replays():
    """A decode batch over its own latents has the packed bits, eagerly and in a CUDA graph."""
    from rl_engine.backends.extension import _C  # noqa: F401  (loaded before the capture)

    t, h, width, s = 5, 4, 64, 80
    g = torch.Generator().manual_seed(25)
    latent = torch.randn(t, s, 16, generator=g).cuda().to(torch.bfloat16)
    mk, mv = (torch.randn(h, 16, d, generator=g).cuda().to(torch.bfloat16) for d in (12, 8))
    q = torch.randn(t, h, 192, generator=g).cuda().to(torch.bfloat16)
    _, _, _, idx = _attention_rows([1, 9, 33, 64, 50], width, 26, keys=s)
    idx, rows = idx.cuda(), torch.arange(t, device="cuda")

    def expand(lat):  # elementwise, so a row's bits do not depend on the batch
        x = lat[:, None, :, None]
        return (x * mk).reshape(-1, h, 192), (x * mv).reshape(-1, h, 128)

    def run():
        return sm.sparse_attention_latent_rows(
            q, latent, rows, idx, expand, scale=0.1, max_valid=width, chunk=2
        )

    def want():
        out = []
        for b in range(t):
            k, v = expand(latent[b])
            one = idx[b : b + 1]
            out.append(sm.sparse_attention_reference(q[b : b + 1], k, v, one, scale=0.1))
        return torch.cat(out)

    first = want()
    assert torch.equal(_bits(run()), _bits(first))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    graph.replay()
    assert torch.equal(_bits(out), _bits(first))
    q.copy_(torch.randn(t, h, 192, generator=g))
    idx.copy_(idx.flip(0))
    graph.replay()
    second = want()
    assert torch.equal(_bits(out), _bits(second)) and not torch.equal(first, second)


@gpu
def test_indexer_scores_kernel_has_the_reference_bits():
    """Packed segments, ranges that cross the kernel's 32-key tiles and 256-key CTAs, empty rows."""
    q8, w, k8, ksc = _cuda(*_indexer_rows(40, 1100, 32))
    ks = torch.tensor([0, 0, 0, 5, 31, 255, 256, 300, 700, 1099] * 4, device="cuda")
    ke = torch.tensor([1, 32, 1100, 5, 33, 257, 512, 1000, 701, 1100] * 4, device="cuda")
    want = sm.indexer_logits_reference(q8, w, k8, ksc, ks, ke)
    got = sm.indexer_logits_tree(q8, w, k8, ksc, ks, ke)
    assert torch.equal(_bits(got), _bits(want))
    assert got[3].isneginf().all() and got[2].isfinite().all()
    # rows alone and in another order
    for rows in ([2], [17, 8, 2]):
        some = sm.indexer_logits_tree(q8[rows], w[rows], k8, ksc, ks[rows], ke[rows])
        assert torch.equal(_bits(some), _bits(want[rows]))


@gpu
def test_indexer_scores_kernel_decodes_every_fp8_code():
    """Every e4m3 code in every dim class, as key and as query; a NaN code gives NaN."""
    _, w, _, _ = _cuda(*_indexer_rows(4, 4, 33))
    codes = (torch.arange(256 * 128).view(256, 128) * 131 % 256).to(torch.uint8)
    codes[codes & 0x7F == 0x7F] = 1
    fp8 = torch.float8_e4m3fn
    k8 = codes.cuda().view(fp8)
    q8 = codes.view(8, 32, 128)[:4].contiguous().cuda().view(fp8)
    ksc = torch.exp2(torch.arange(256) % 9 - 4.0).cuda()
    ks, ke = torch.zeros(4, dtype=torch.int64).cuda(), torch.full((4,), 256).cuda()
    want = sm.indexer_logits_reference(q8, w, k8, ksc, ks, ke)
    assert torch.equal(_bits(sm.indexer_logits_tree(q8, w, k8, ksc, ks, ke)), _bits(want))
    codes[7, 90] = 0x7F
    k8 = codes.cuda().view(fp8)
    want = sm.indexer_logits_reference(q8, w, k8, ksc, ks, ke)
    got = sm.indexer_logits_tree(q8, w, k8, ksc, ks, ke)
    assert torch.equal(got.isnan(), want.isnan()) and got[:, 7].isnan().all()


@gpu
def test_indexer_scores_kernel_for_decode_rows_and_in_a_graph():
    """One key table per row has the packed bits, eagerly and replayed with new inputs."""
    from rl_engine.backends.extension import _C  # noqa: F401  (loaded before the capture)

    q8, w, k8, ksc = _cuda(*_indexer_rows(5, 600, 34, tables=5))
    ends = torch.tensor([1, 256, 257, 600, 40], device="cuda")

    def want():
        out = []
        for b in range(5):
            one = slice(b, b + 1)
            lo = torch.zeros_like(ends[one])
            out.append(sm.indexer_logits_reference(q8[one], w[one], k8[b], ksc[b], lo, ends[one]))
        return torch.cat(out)

    first = want()
    assert torch.equal(_bits(sm.indexer_logits_rows(q8, w, k8, ksc, ends)), _bits(first))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sm.indexer_logits_rows(q8, w, k8, ksc, ends)
    graph.replay()
    assert torch.equal(_bits(out), _bits(first))
    for old, new in zip((q8, w, k8, ksc), _indexer_rows(5, 600, 35, tables=5)):
        old.copy_(new)
    ends.copy_(ends.flip(0))
    graph.replay()
    second = want()
    assert torch.equal(_bits(out), _bits(second)) and not torch.equal(first, second)


def test_mxfp4_dequant_values():
    # byte 0x21: low nibble 1 (0.5), high nibble 2 (1.0); scale 127 -> 2^0, 128 -> 2^1
    packed = torch.full((2, 16), 0x21, dtype=torch.uint8)
    scale = torch.tensor([[127], [128]], dtype=torch.uint8)
    w = sm.dequant_mxfp4(packed, scale, 32)
    assert w.dtype == torch.bfloat16 and w.shape == (2, 32)
    assert w[0, 0] == 0.5 and w[0, 1] == 1.0 and w[1, 0] == 1.0 and w[1, 1] == 2.0
    neg = sm.dequant_mxfp4(
        torch.full((1, 16), 0x9F, dtype=torch.uint8), torch.tensor([[127]], dtype=torch.uint8), 32
    )
    assert neg[0, 0] == -6.0 and neg[0, 1] == -0.5


def test_combine_slots_is_sequential_fp32_with_one_rounding():
    g = torch.Generator().manual_seed(4)
    out = torch.randn(3, 16, 8, generator=g).to(torch.bfloat16)
    w = torch.rand(3, 16, generator=g)
    acc = out[:, 0].float() * w[:, :1]
    for s in range(1, 16):
        acc = acc + out[:, s].float() * w[:, s : s + 1]
    assert torch.equal(_bits(sm.combine_slots(out, w)), _bits(acc.to(torch.bfloat16)))


def _lora_rows(rows: int, cols: int, k: int = 1):
    """Values over 16 binades with zeros of both signs and subnormals, a mask, and slot weights."""
    g = torch.Generator().manual_seed(rows + cols)

    def bf(s):
        mag = torch.exp2(torch.randint(-8, 9, (rows, k, cols), generator=g).float())
        x = (torch.randn(rows, k, cols, generator=g) * mag * s).to(torch.bfloat16)
        special = torch.tensor([0, -0x8000, 1, -0x7FFF, 0x7F, 0x80], dtype=torch.int16)
        n = min(cols, 6)
        x[::2, :, :n] = special[:n].view(torch.bfloat16)
        return x

    return bf(1.0), bf(0.3), torch.rand(rows, generator=g) < 0.6, torch.rand(rows, k, generator=g)


def test_combine_slots_adds_the_adapter_first():
    out, delta, mask, w = _lora_rows(7, 40, 16)
    joined = out.clone()
    joined[mask] = sm.lora_add(out[mask], delta[mask], 2.0)
    got = sm.combine_slots(out, w, (delta, torch.tensor(2.0), mask))
    assert torch.equal(_bits(got), _bits(sm.combine_slots(joined, w)))
    assert not torch.equal(_bits(got), _bits(sm.combine_slots(out, w)))
    rows = out.flatten(1).clone()
    parts = delta.flatten(1).split([100, 540], dim=1)
    sm.lora_add_rows(rows, parts, torch.tensor(2.0), mask)
    assert torch.equal(_bits(rows), _bits(joined.flatten(1)))


@gpu
@pytest.mark.parametrize("cols", [1, 5, 2048, 3584, 7169])
@pytest.mark.parametrize("scale", [1.0, 0.5, 4.0])
def test_lora_and_combine_kernels_have_the_reference_bits(cols, scale):
    out, delta, mask, w = _lora_rows(37, cols, 16)
    s = torch.tensor(scale)
    want = sm.combine_slots(out, w)
    want_lora = sm.combine_slots(out, w, (delta, s, mask))
    o, d, m, wc, sc = _cuda(out, delta, mask, w, s)
    assert torch.equal(_bits(sm.combine_slots(o, wc)).cpu(), _bits(want))
    assert torch.equal(_bits(sm.combine_slots(o, wc, (d, sc, m))).cpu(), _bits(want_lora))
    assert torch.equal(_bits(o).cpu(), _bits(out))  # only read
    # in place, in a wider buffer whose other columns stay, with the delta in one or two pieces
    base, dl = out[:, 0], delta[:, 0]
    want_rows = base.clone()
    sm.lora_add_rows(want_rows, [dl], s, mask)
    for sizes in ([cols], [cols // 3, cols - cols // 3]):
        wide = torch.full((37, cols + 3), 7.0, dtype=torch.bfloat16, device="cuda")
        wide[:, 1 : cols + 1] = o[:, 0]
        sm.lora_add_rows(wide[:, 1 : cols + 1], d[:, 0].split(sizes, dim=1), sc, m)
        assert torch.equal(_bits(wide[:, 1 : cols + 1]).cpu(), _bits(want_rows))
        assert (wide[:, 0] == 7).all() and (wide[:, cols + 1 :] == 7).all()


@gpu
def test_lora_and_combine_kernels_refuse_wrong_inputs():
    from rl_engine import _C

    out, delta, mask, w = _cuda(*_lora_rows(4, 8, 2))
    s = torch.tensor(1.0, device="cuda")
    with pytest.raises(RuntimeError, match="columns"):
        _C.k31_lora_add_rows(out[:, 0].contiguous(), [delta[:, 0, :4]], s, mask)
    with pytest.raises(RuntimeError, match="mask"):
        _C.k31_lora_add_rows(out[:, 0].contiguous(), [delta[:, 0]], s, mask[:2])
    with pytest.raises(RuntimeError, match="come together"):
        _C.k31_combine_slots(out, w, delta)


def test_expert_plan_orders_rows_by_expert_then_token_slot():
    ids = torch.tensor([[3, 1], [1, 3], [5, 1]])
    plan = sm.expert_plan(ids, 0, 4)
    assert [e for e, _, _ in plan] == [1, 3]
    e1 = plan[0]
    assert e1[1].tolist() == [0, 1, 2] and e1[2].tolist() == [1, 0, 1]


def _ext():
    from rl_engine.backends.extension import _C

    return _C


def _has_det_gemm() -> bool:
    try:
        from rl_engine.backends.extension import _C
    except Exception:  # pragma: no cover
        return False
    return torch.cuda.is_available() and hasattr(_C, "det_gemm_fwd_rhs_transposed")


@pytest.mark.skipif(not _has_det_gemm(), reason="needs CUDA and rl_engine._C")
def test_det_tree_linear_is_row_invariant_and_tp_subtree_consistent():
    torch.manual_seed(0)
    x = torch.randn(37, 3072, device="cuda").to(torch.bfloat16)
    w = torch.randn(64, 3072, device="cuda").to(torch.bfloat16)
    full = sm.det_tree_linear(x, w)
    assert torch.equal(_bits(sm.det_tree_linear(x[5:6], w)[0]), _bits(full[5]))
    # TP8 row-parallel: K slices of 384 are subtrees of the 96-leaf midpoint tree
    parts = [
        sm.det_tree_linear(
            x[:, i * 384 : (i + 1) * 384].contiguous(), w[:, i * 384 : (i + 1) * 384].contiguous()
        )
        for i in range(8)
    ]
    assert torch.equal(_bits(sm.fixed_tree(parts)), _bits(full))


def _all_mxfp4_codes():
    """Every nibble under every valid E8M0 code (255 is NaN): ``[255, 16]`` bytes, a block a row."""
    lo = torch.arange(16, dtype=torch.uint8)
    return (lo | (lo.flip(0) << 4)).expand(255, 16).contiguous(), torch.arange(
        255, dtype=torch.uint8
    )[:, None]


def test_mxfp4_reference_equals_the_weight_operator_reference():
    from rl_engine.reference.moe.mxfp4_weight_dequant import mxfp4_dequant_bf16

    packed, scales = _all_mxfp4_codes()
    got = sm.dequant_mxfp4_reference(packed, scales, 32)
    want = mxfp4_dequant_bf16(packed, scales)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(_ext(), "k31_mxfp4_dequant_indexed"),
    reason="needs CUDA and the K3.1 MXFP4 operators",
)
def test_mxfp4_indexed_kernel_equals_both_references():
    packed, scales = _all_mxfp4_codes()
    rows = 255
    packed = torch.stack([packed, packed.roll(1, 0), packed.flip(1)])
    scales = torch.stack([scales, scales.roll(1, 0), scales])
    index = torch.tensor([2, -1, 0, 1])
    out = torch.full((4, rows, 32), 7.0, dtype=torch.bfloat16, device="cuda")
    got = _ext().k31_mxfp4_dequant_indexed(packed.cuda(), scales.cuda(), index.cuda(), out)
    assert got.data_ptr() == out.data_ptr()
    assert bool((got[1] == 7).all())  # a negative index leaves its block unwritten
    for g, e in ((0, 2), (2, 0), (3, 1)):
        want = sm.dequant_mxfp4_reference(packed[e], scales[e], 32)
        assert torch.equal(got[g].cpu().view(torch.int16), want.view(torch.int16))
    if torch.cuda.get_device_capability() == (9, 0):  # the weight operator serves SM90 only
        want = _ext().k31_mxfp4_dequant_bf16(packed.cuda(), scales.cuda())
        assert torch.equal(got[0].view(torch.int16), want[2].view(torch.int16))
