# SPDX-License-Identifier: Apache-2.0
"""Triton CUDA development path for the DSv4.1 sparse attention vs an FP64 oracle."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _op():
    from rl_engine.backends.rocm.attention.dsv41_sparse_triton import TritonSparseAttention

    return TritonSparseAttention()


def reference(q, kv, sink, indices, scale):
    outputs, lses = [], []
    for row in range(q.shape[0]):
        values = kv[indices[row][indices[row] >= 0].long()].double()
        logits = q[row].double() @ values.t() * scale
        logits = torch.cat((logits, sink.double()[:, None]), 1)
        lse = logits.logsumexp(1)
        probs = (logits[:, :-1] - lse[:, None]).exp()
        out = probs @ values
        outputs.append(out)
        lses.append(lse)
    return torch.stack(outputs), torch.stack(lses)


def reference_autograd(q, kv, sink, indices, scale):
    valid = indices >= 0
    vals = kv[indices.clamp(min=0).long()]
    logits = torch.einsum("mhd,mkd->mhk", q, vals) * scale
    logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
    logits = torch.cat((logits, sink[None, :, None].expand(q.shape[0], -1, 1)), 2)
    lse = logits.logsumexp(2)
    probs = (logits[..., :-1] - lse[..., None]).exp()
    return torch.einsum("mhk,mkd->mhd", probs, vals), lse


def make(m, h, d, n, k, seed=0, dtype=torch.bfloat16):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(m, h, d, device="cuda", generator=g).to(dtype)
    kv = torch.randn(n, d, device="cuda", generator=g).to(dtype)
    sink = torch.randn(h, device="cuda", generator=g)
    indices = torch.randint(0, n, (m, k), device="cuda", generator=g)
    pad = torch.rand(m, k, device="cuda", generator=g) < 0.4
    indices[pad] = -1
    indices[1 % m] = -1  # a row with no valid slot
    return q, kv, sink, indices.to(torch.int32), d**-0.5


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item()


CASES = [(512, 1, 640), (512, 8, 640), (512, 64, 160), (128, 1, 96), (128, 8, 640), (128, 64, 160)]


@pytest.mark.parametrize("d,h,k", CASES)
def test_forward_matches_oracle(d, h, k):
    q, kv, sink, idx, scale = make(12, h, d, 200, k)
    out, lse = _fwd(q, kv, sink, idx, scale)
    want, want_lse = reference(q, kv, sink, idx, scale)
    assert out.dtype == q.dtype and lse.dtype == torch.float32
    assert rel(out, want) < 1e-2
    assert rel(lse, want_lse) < 1e-4
    empty = torch.where((idx < 0).all(1))[0]
    assert len(empty) >= 1
    assert torch.all(out[empty] == 0)
    assert torch.allclose(lse[empty], sink[None].expand(len(empty), -1))


def _fwd(q, kv, sink, idx, scale):
    from rl_engine.backends.rocm.attention.dsv41_sparse_triton import _forward

    return _forward(q, kv, sink, idx, scale)


def _grads(q, kv, sink, idx, scale, dout):
    q, kv, sink = (t.detach().clone().requires_grad_(True) for t in (q, kv, sink))
    out = _op()(q, kv, sink, idx, scale)
    out.backward(dout)
    return out, q.grad, kv.grad, sink.grad


@pytest.mark.parametrize("d,h,k", CASES)
def test_backward_matches_autograd(d, h, k):
    q, kv, sink, idx, scale = make(12, h, d, 200, k, seed=1)
    dout = torch.randn(q.shape, device="cuda", dtype=q.dtype)
    _, dq, dkv, dsink = _grads(q, kv, sink, idx, scale, dout)
    q64, kv64, s64 = (t.double().requires_grad_(True) for t in (q, kv, sink))
    out64, _ = reference_autograd(q64, kv64, s64, idx, scale)
    out64.backward(dout.double())
    for got, want in ((dq, q64.grad), (dkv, kv64.grad), (dsink, s64.grad)):
        assert cos(got, want) > 0.999
        assert rel(got, want) < 2e-2
    assert dsink.dtype == torch.float32


def test_determinism_and_row_invariance():
    q, kv, sink, idx, scale = make(40, 8, 512, 150, 640, seed=2)
    dout = torch.randn(q.shape, device="cuda", dtype=q.dtype)
    a = _grads(q, kv, sink, idx, scale, dout)
    b = _grads(q, kv, sink, idx, scale, dout)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
    perm = torch.randperm(40, device="cuda", generator=torch.Generator("cuda").manual_seed(3))[:17]
    sub = _op()(q[perm], kv, sink, idx[perm], scale)
    assert torch.equal(sub, a[0][perm])


def test_empty_rows():
    q, kv, sink, idx, scale = make(4, 8, 128, 20, 16)
    q0, idx0 = q[:0], idx[:0]
    out = _op()(q0, kv, sink, idx0, scale)
    assert out.shape == q0.shape
    q0 = q0.clone().requires_grad_(True)
    kv0 = kv.clone().requires_grad_(True)
    sink0 = sink.clone().requires_grad_(True)
    out = _op()(q0, kv0, sink0, idx0, scale)
    out.backward(torch.zeros_like(out))
    assert torch.all(kv0.grad == 0) and torch.all(sink0.grad == 0)


def test_no_kv_rows():
    q, kv, sink, idx, scale = make(4, 8, 128, 20, 16)
    out = _op()(q, kv[:0], sink, torch.full_like(idx, -1), scale)
    assert torch.all(out == 0)
