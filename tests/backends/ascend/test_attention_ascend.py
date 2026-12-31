# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend NPU deterministic standard-softmax attention.

Validates the same two orthogonal properties as the CUDA deterministic op:
1. **Correctness** - output matches the ``NativeAttentionOp.forward_fp32``
   ground truth within the reduction tolerances.
2. **Batch-invariance** - a query row's output is bitwise identical regardless
   of batch size, batch position, or how many AI-core blocks were launched
   (each row is reduced end-to-end by one block; no split-K merge exists).
"""

import math
from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.reference.attention.standard_attn import NativeAttentionOp

_D = 128

# Accuracy tolerance from the gtest contract, "attention" op class.
_ATOL = {torch.bfloat16: 5.0e-2, torch.float16: 1.0e-3}
_RTOL = {torch.bfloat16: 2.0e-2, torch.float16: 1.0e-3}

_CONTRACT = load_contract()


def _grad_tol(dtype: torch.dtype) -> tuple[float, float]:
    """C1 attention gradient_accuracy row -- no private per-kernel thresholds."""
    spec = resolve_tolerance(
        _CONTRACT, judgment="gradient_accuracy", op_class="attention", dtype=dtype
    )
    return spec.atol, spec.rtol


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ascend_kernel_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine.backends.ascend.attention.deterministic_attn import (
            _NPU_EXT_AVAILABLE,
            _C_npu,
        )
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "deterministic_attention_ascend")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="deterministic_attention_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _assert_same_bits(actual, expected):
    assert actual.dtype == expected.dtype
    bits = torch.int32 if actual.dtype == torch.float32 else torch.int16
    assert torch.equal(actual.cpu().contiguous().view(bits), expected.cpu().contiguous().view(bits))


def _get_op():
    from rl_engine.backends.ascend.attention.deterministic_attn import (
        DeterministicAttentionAscendOp,
    )

    return DeterministicAttentionAscendOp()


def _gold(q, k, v, causal=True, scale=None, key_padding_mask=None):
    """fp32 ground truth: NativeAttentionOp.forward_fp32."""
    return NativeAttentionOp().forward_fp32(
        q, k, v, causal=causal, scale=scale, key_padding_mask=key_padding_mask
    )


def _make_qkv(batch, hq, hkv, sq, skv, dtype, seed=0, dim=_D):
    # Independent generator per tensor: batch size must not shift the k/v
    # content (a shared generator would make k[0] differ between batch sizes,
    # breaking the batch-invariance comparisons below).
    gq = torch.Generator(device="cpu").manual_seed(seed)
    gk = torch.Generator(device="cpu").manual_seed(seed + 1)
    gv = torch.Generator(device="cpu").manual_seed(seed + 2)
    q = torch.randn(batch, hq, sq, dim, dtype=dtype, generator=gq).to("npu")
    k = torch.randn(batch, hkv, skv, dim, dtype=dtype, generator=gk).to("npu")
    v = torch.randn(batch, hkv, skv, dim, dtype=dtype, generator=gv).to("npu")
    return q, k, v


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@requires_ascend
class TestAscendAttentionCorrectness:
    @pytest.mark.parametrize("batch,sq,skv", [(0, 2, 3), (1, 0, 3), (1, 2, 0)])
    def test_empty_attention(self, dtype, batch, sq, skv):
        inputs = tuple(t.requires_grad_() for t in _make_qkv(batch, 2, 1, sq, skv, dtype))
        mask = torch.ones(batch, skv, dtype=torch.bool, device="npu")
        out, lse = _get_op().forward_with_lse(*inputs, key_padding_mask=mask)
        _assert_same_bits(out, torch.zeros_like(inputs[0]))
        assert lse.shape == (batch, 2, sq) and lse.dtype == torch.float32
        assert lse.cpu().isneginf().all()
        for grad, tensor in zip(torch.autograd.grad(out.sum(), inputs), inputs, strict=True):
            _assert_same_bits(grad, torch.zeros_like(tensor))

    @pytest.mark.parametrize("causal", [True, False])
    def test_256_gqa_masked_output_lse_and_gradients(self, dtype, causal):
        op = _get_op()
        qkv = _make_qkv(2, 16, 2, 4, 131, dtype, dim=256)
        mask = torch.arange(131)[None, :] >= torch.tensor([[3], [131]])
        mask[0, 8::9] = False
        q, k, v = (t.requires_grad_() for t in qkv)
        out, lse = op.forward_with_lse(q, k, v, causal=causal, key_padding_mask=mask.to("npu"))
        grad = torch.randn_like(out.cpu())
        grads = torch.autograd.grad(out, qkv, grad.to("npu"))

        refs = tuple(t.detach().cpu().float().requires_grad_() for t in qkv)
        qr, kr, vr = refs
        scores = qr @ kr.repeat_interleave(8, dim=1).transpose(-1, -2) / 16
        keep = mask[:, None, None]
        if causal:
            keep = keep & (torch.arange(131) <= torch.arange(127, 131)[:, None])
        scores = scores.masked_fill(~keep, float("-inf"))
        ref_lse = scores.logsumexp(-1)
        probs = scores.masked_fill(~mask.any(-1)[:, None, None, None], 0).softmax(-1)
        probs = probs.masked_fill(~mask.any(-1)[:, None, None, None], 0)
        expected = probs @ vr.repeat_interleave(8, dim=1)
        ref_grads = torch.autograd.grad(expected, refs, grad.float())

        torch.testing.assert_close(
            out.cpu().float(), expected, atol=_ATOL[dtype], rtol=_RTOL[dtype]
        )
        torch.testing.assert_close(lse.cpu(), ref_lse, atol=1e-3, rtol=1e-3)
        assert not lse.requires_grad
        atol, rtol = _grad_tol(dtype)
        for actual, ref in zip(grads, ref_grads, strict=True):
            torch.testing.assert_close(actual.cpu().float(), ref, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dim,skv", [(128, 4096), (256, 131)])
    def test_score_cache_boundary_with_left_padding(self, dtype, dim, skv):
        op = _get_op()
        q, k, v = _make_qkv(1, 2, 1, 2, skv, dtype, dim=dim)
        # One left pad crosses the cache limit at D=128. Both D=256 calls
        # must fit a single score tile, even for an unaligned first key.
        mask = torch.ones(1, skv, dtype=torch.bool, device="npu")
        mask[:, 9::37] = False
        ref = op.forward_with_lse(q, k, v, causal=True, key_padding_mask=mask)
        padded = op.forward_with_lse(
            q,
            torch.cat((k[:, :, :1], k), dim=2),
            torch.cat((v[:, :, :1], v), dim=2),
            causal=True,
            key_padding_mask=torch.cat((~mask[:, :1], mask), dim=1),
        )
        for actual, expected in zip(padded, ref, strict=True):
            _assert_same_bits(actual, expected)

    def test_prefill_causal(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 128, 128, dtype)
        out = op(q, k, v, causal=True)
        gold = _gold(q, k, v, causal=True)
        assert out.dtype == dtype
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_gqa(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 64, 64, dtype)  # g = 8/2 = 4
        out = op(q, k, v, causal=True)
        gold = _gold(q, k, v, causal=True)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_decode_window(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 4, 96, dtype)  # Sq < Skv
        out = op(q, k, v, causal=True)
        gold = _gold(q, k, v, causal=True)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_non_causal(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 64, 64, dtype)
        out = op(q, k, v, causal=False)
        gold = _gold(q, k, v, causal=False)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_key_padding_mask(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 64, 100, dtype)  # Skv not a multiple of 64
        mask = torch.ones(2, 100, dtype=torch.bool, device="npu")
        mask[:, 80:] = False
        out = op(q, k, v, causal=True, key_padding_mask=mask)
        gold = _gold(q, k, v, causal=True, key_padding_mask=mask)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    @pytest.mark.parametrize("dim", [128, 256])
    def test_mixed_length_suffix_queries_with_right_padded_kv(self, dtype, dim):
        op = _get_op()
        qkv = tuple(t.requires_grad_() for t in _make_qkv(3, 4, 2, 3, 131, dtype, dim=dim))
        lengths = (66, 131, 131)
        mask = torch.arange(131, device="npu") < torch.tensor(lengths, device="npu")[:, None]
        mask[:, 8] = False
        starts = [length - qkv[0].size(2) for length in lengths]
        out, lse = op.forward_with_lse(*qkv, key_padding_mask=mask, query_start=starts)
        # This seed exercises negative zero in the FP16 D=256 dK.
        dout = torch.randn(out.shape, dtype=dtype, generator=torch.Generator().manual_seed(0))
        dout = dout.to(out.device)
        dq, dk, dv = torch.autograd.grad(out, qkv, dout)

        for i, length in enumerate(lengths):
            batch = slice(i, i + 1)
            qi, ki, vi = (
                t[batch, :, :n].detach().requires_grad_()
                for t, n in zip(qkv, (qkv[0].size(2), length, length), strict=True)
            )
            expected, expected_lse = op.forward_with_lse(
                qi, ki, vi, key_padding_mask=mask[batch, :length]
            )
            expected_grads = torch.autograd.grad(expected, (qi, ki, vi), dout[batch])
            actual = (
                out[batch],
                lse[batch],
                dq[batch],
                dk[batch, :, :length],
                dv[batch, :, :length],
            )
            for a, b in zip(actual, (expected, expected_lse, *expected_grads), strict=True):
                _assert_same_bits(a, b)
        assert dk[0, :, lengths[0] :].count_nonzero() == dv[0, :, lengths[0] :].count_nonzero() == 0

    def test_fully_masked_row_is_zero(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 4, 4, 2, 32, dtype)
        mask = torch.ones(2, 32, dtype=torch.bool, device="npu")
        mask[1, :] = False  # batch 1 has no valid key at all
        out, lse = op.forward_with_lse(q, k, v, causal=True, key_padding_mask=mask)
        # Batch 1 has zero valid keys -> defined as 0, lse = -inf.
        assert torch.equal(out[1], torch.zeros_like(out[1]))
        assert torch.all(lse[1] == float("-inf"))
        # Batch 0 still finite.
        assert torch.isfinite(out[0]).all()
        assert torch.isfinite(lse[0]).all()

    @pytest.mark.parametrize("dim", [128, 256])
    def test_causal_masked_gradient_tiles(self, dtype, dim):
        # The first queries have no visible keys despite a live KV suffix.
        # The mask also crosses a 64-key boundary and ends on a partial tile.
        qkv = _make_qkv(1, 2, 1, 5, 69, dtype, dim=dim)
        q, k, v = (x.requires_grad_() for x in qkv)
        mask = torch.zeros(1, 69, dtype=torch.bool, device="npu")
        mask[:, 66::2] = True
        op = _get_op()
        out = op(q, k, v, causal=True, key_padding_mask=mask)
        dout = torch.ones_like(out)
        grads = torch.autograd.grad(out, qkv, dout)
        suffix = (q[:, :, 2:].contiguous(), k, v)
        ref = op(*suffix, causal=True, key_padding_mask=mask)
        dq, dk, dv = torch.autograd.grad(ref, suffix, dout[:, :, 2:].contiguous())
        _assert_same_bits(grads[0][:, :, 2:], dq)
        _assert_same_bits(grads[1], dk)
        _assert_same_bits(grads[2], dv)
        assert torch.count_nonzero(grads[0][:, :, :2].cpu()) == 0
        for grad in grads[1:]:
            assert torch.count_nonzero(grad.cpu()[:, :, ~mask[0].cpu()]) == 0

    def test_causal_future_tiles_have_zero_gradients(self, dtype):
        # Query 63 sees exactly the first 64 keys. The next two tiles are future keys.
        op = _get_op()
        qkv = _make_qkv(1, 2, 1, 129, 129, dtype)
        q, k, v = (x.requires_grad_() for x in qkv)
        out = op(q, k, v, causal=True)
        dout = torch.zeros_like(out)
        dout[:, :, :64] = 1
        dq, dk, dv = torch.autograd.grad(out, qkv, dout)
        prefix = tuple(x[:, :, :64].contiguous() for x in qkv)
        ref = op(*prefix, causal=True)
        grads = torch.autograd.grad(ref, prefix, torch.ones_like(ref))
        for actual, expected in zip((dq, dk, dv), grads, strict=True):
            _assert_same_bits(actual[:, :, :64], expected)
            assert torch.count_nonzero(actual[:, :, 64:].cpu()) == 0

    def test_explicit_scale(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 4, 32, 32, dtype)
        out = op(q, k, v, causal=False, scale=0.05)
        gold = _gold(q, k, v, causal=False, scale=0.05)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_forward_with_lse(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 4, 64, 64, dtype)
        out, lse = op.forward_with_lse(q, k, v, causal=True)
        scale = 1.0 / math.sqrt(_D)
        qf, kf = q.float(), k.float()
        scores = qf @ kf.transpose(-1, -2) * scale
        cm = torch.triu(torch.ones(64, 64, dtype=torch.bool, device="npu"), 1)
        scores = scores.masked_fill(cm, float("-inf"))
        ref_lse = torch.logsumexp(scores, dim=-1)
        assert lse.dtype == torch.float32
        assert lse.shape == (1, 4, 64)
        assert torch.allclose(lse, ref_lse, atol=1e-3, rtol=1e-3)

    def test_rounds_output_ties_to_even(self, dtype):
        from rl_engine.ops.attention.paged import paged_attention_with_lse

        op = _get_op()
        q = torch.zeros(1, 1, 1, _D, dtype=dtype, device="npu")
        k = torch.zeros(1, 1, 2, _D, dtype=dtype, device=q.device)
        v = torch.zeros_like(k)
        eps = torch.finfo(dtype).eps
        values = torch.tensor([[1, 1 + eps], [1 + eps, 1 + 2 * eps]])
        v[0, 0, :, :4] = torch.cat((values, -values), dim=1).to(q.device, dtype)
        expected = torch.tensor([1, 1 + 2 * eps, -1, -1 - 2 * eps], dtype=dtype)

        cache = (k[0].transpose(0, 1).unsqueeze(1), v[0].transpose(0, 1).unsqueeze(1))
        pages = torch.arange(2, device=q.device)
        split, _ = paged_attention_with_lse(
            op.forward_with_lse, q, *cache, pages, 2, pages_per_chunk=1
        )
        for out in (op(q, k, v), op.forward_fp32(q, k, v).to(dtype), split):
            assert torch.equal(out[0, 0, 0, :4].cpu(), expected)

    def test_backward_grads(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 4, 32, 48, dtype)
        q.requires_grad_(True)
        k.requires_grad_(True)
        v.requires_grad_(True)
        out = op(q, k, v, causal=True)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        assert all(g is not None for g in (q.grad, k.grad, v.grad))
        assert all(torch.isfinite(g).all() for g in (q.grad, k.grad, v.grad))

        # Gradient accuracy vs the FP32 reference VJP at the contract row:
        # the reference consumes the same (already-quantized) inputs upcast
        # to FP32 and keeps its gradients in FP32, while the backward kernel
        # accumulates in FP32 and rounds the grads back to the execution
        # dtype -- so the comparison is candidate-grad-in-fp32 vs
        # reference-grad-in-fp32, never reference grads rounded down first.
        atol, rtol = _grad_tol(dtype)
        with torch.enable_grad():
            q_ref = q.detach().float().requires_grad_(True)
            k_ref = k.detach().float().requires_grad_(True)
            v_ref = v.detach().float().requires_grad_(True)
            ref_out = NativeAttentionOp().forward_fp32(q_ref, k_ref, v_ref, causal=True)
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(
            ref_out, (q_ref, k_ref, v_ref), grad_out.float()
        )
        assert torch.allclose(q.grad.float(), dq_ref, atol=atol, rtol=rtol)
        assert torch.allclose(k.grad.float(), dk_ref, atol=atol, rtol=rtol)
        assert torch.allclose(v.grad.float(), dv_ref, atol=atol, rtol=rtol)


@requires_ascend
class TestAscendAttentionRejects:
    """Out-of-domain inputs must be rejected up front."""

    def test_rejects_fp32(self):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 4, 32, 32, torch.float32)
        with pytest.raises(ValueError, match="only FP16/BF16"):
            op(q, k, v)

    @pytest.mark.parametrize(
        "starts, causal", [((), True), ((-1,), True), ((4,), True), ((1,), False)]
    )
    def test_rejects_invalid_query_start(self, starts, causal):
        qkv = _make_qkv(1, 4, 2, 2, 5, torch.float16)
        with pytest.raises(ValueError, match="query_start"):
            _get_op()(*qkv, causal=causal, query_start=starts)

    def test_rejects_bad_head_dim(self):
        op = _get_op()
        q = torch.randn(1, 4, 32, 64, device="npu", dtype=torch.float16)
        k = torch.randn(1, 4, 32, 64, device="npu", dtype=torch.float16)
        v = torch.randn(1, 4, 32, 64, device="npu", dtype=torch.float16)
        with pytest.raises(ValueError, match="head dim D must be 128"):
            op(q, k, v)


@requires_ascend
@pytest.mark.parametrize("dim,hq,hkv", [(128, 32, 8), (256, 16, 2)])
def test_paged_rollout_matches_dense_prefill_and_decode(dim, hq, hkv):
    from rl_engine.integrations.engines.rollout.vllm.ascend_attention import AscendPagedAttention
    from rl_engine.ops.attention.paged import paged_attention_with_lse

    op = _get_op()
    page_size, length, sq = 128, 1031, 10
    q, k, v = _make_qkv(1, hq, hkv, sq, 1152, torch.bfloat16, dim=dim)
    dense, dense_lse = op.forward_with_lse(q, k[:, :, :length], v[:, :, :length])
    order = torch.tensor([6, 1, 4, 7, 3, 5, 8, 2, 0])
    kv_cache = tuple(
        t.squeeze(0).transpose(0, 1).reshape(-1, page_size, hkv, dim)[order].contiguous()
        for t in (k, v)
    )
    pages = torch.cat((order.argsort(), torch.tensor([-1]))).to("npu")
    paged, paged_lse = paged_attention_with_lse(op.forward_with_lse, q, *kv_cache, pages, length)
    assert torch.equal(paged.cpu(), dense.cpu())
    assert torch.equal(paged_lse.cpu(), dense_lse.cpu())

    chunked, chunked_lse = paged_attention_with_lse(
        op.forward_with_lse, q, *kv_cache, pages, length, pages_per_chunk=2
    )
    torch.testing.assert_close(chunked.cpu(), dense.cpu(), atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(chunked_lse.cpu(), dense_lse.cpu(), atol=1e-3, rtol=1e-3)

    # One packed prefill continuation plus a one-token decode on another
    # request sharing the prefix. The adapter uses each request's KV length.
    query = q[0].transpose(0, 1)
    packed = torch.cat((query, query[-1:]))
    metadata = SimpleNamespace(
        causal=True,
        block_tables=pages.repeat(2, 1),
        seq_lens_list=[length, length],
        actual_seq_lengths_q=[sq, sq + 1],
        num_actual_tokens=sq + 1,
    )
    expected = torch.cat((dense[0].transpose(0, 1), dense[0, :, -1:].transpose(0, 1)))
    out = AscendPagedAttention()(packed, kv_cache, metadata)
    assert torch.equal(out.cpu(), expected.cpu())

    with pytest.raises(ValueError, match="page IDs"):
        paged_attention_with_lse(op.forward_with_lse, q, *kv_cache, pages[1:], length)


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


@requires_ascend
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_paged_kv_gradients(dtype):
    from rl_engine.ops.attention.paged import paged_attention_with_lse

    q, k, v = _make_qkv(1, 4, 2, 3, 32, dtype)
    q.requires_grad_()
    caches = [t[0].transpose(0, 1).reshape(2, 16, 2, _D).flip(0).requires_grad_() for t in (k, v)]
    ids = torch.tensor([1, 0], device=q.device)
    op = _get_op()
    out, lse = paged_attention_with_lse(op.forward_with_lse, q, *caches, ids, 19)
    dense_kv = [t[:, :, :19].requires_grad_() for t in (k, v)]
    expected, expected_lse = op.forward_with_lse(q, *dense_kv)
    grad = torch.randn_like(out)
    dq, dk, dv = torch.autograd.grad(out, (q, *caches), grad)
    ref_dq, ref_dk, ref_dv = torch.autograd.grad(expected, (q, *dense_kv), grad)
    for a, b in ((out, expected), (lse, expected_lse), (dq, ref_dq)):
        _assert_same_bits(a, b)
    for actual, ref in ((dk, ref_dk), (dv, ref_dv)):
        logical = actual.flip(0).flatten(0, 1)
        _assert_same_bits(logical[:19].transpose(0, 1).unsqueeze(0), ref)
        assert logical[19:].count_nonzero() == 0


@requires_ascend
@pytest.mark.parametrize("page_table", [(0, 1), (0, 1, 1)])
def test_paged_kv_gradient_preserves_negative_zero(page_table):
    from rl_engine.ops.attention.paged import paged_attention_with_lse

    op = _get_op()
    q = torch.full((1, 1, 1, _D), 2**-14, dtype=torch.float16, device="npu")
    k = torch.zeros(2, 1, 1, _D, dtype=q.dtype, device=q.device).requires_grad_()
    v = torch.zeros_like(k)
    v[1, :, :, 0] = 1
    v.requires_grad_()
    dout = torch.zeros_like(q)
    dout[..., 0] = 2**-8

    pages = torch.tensor(page_table, device=q.device)
    logical = tuple(
        t.detach().index_select(0, pages).permute(1, 2, 0, 3).requires_grad_() for t in (k, v)
    )
    expected_k, expected_v = torch.autograd.grad(op(q, *logical), logical, dout)
    assert (expected_k[0, 0, 0].cpu().view(torch.int16) == -32768).all()
    out, _ = paged_attention_with_lse(op.forward_with_lse, q, k, v, pages, len(page_table))
    actual_k, actual_v = torch.autograd.grad(out, (k, v), dout)
    _assert_same_bits(actual_k[0, 0, 0], expected_k[0, 0, 0])
    _assert_same_bits(actual_v[1, 0, 0], expected_v[0, 0, 1:].cpu().float().sum(0).to(q.dtype))


@requires_ascend
@pytest.mark.parametrize("share_partial_page", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_paged_shared_cache_batch_gradients(share_partial_page, reverse):
    from rl_engine.ops.attention.paged import (
        paged_attention_batch_with_lse,
        paged_attention_with_lse,
    )

    attend = _get_op().forward_with_lse
    q = torch.full((1, 1, 1, _D), 2**-14, dtype=torch.float16, device="npu")
    dout = torch.zeros_like(q)
    dout[..., 0] = 2**-8
    k = torch.zeros(4, 2, 1, _D, dtype=q.dtype, device=q.device).requires_grad_()
    v = torch.zeros_like(k)
    v[1::2, :, :, 0] = 1
    v.requires_grad_()

    first = (q, torch.tensor([0, 1], device=q.device), 3)
    second = (
        (q, torch.tensor([0], device=q.device), 1)
        if share_partial_page
        else (q, torch.tensor([2, 3], device=q.device), 3)
    )
    requests = (second, first) if reverse else (first, second)
    expected = [
        paged_attention_with_lse(attend, qi, k, v, ids, length) for qi, ids, length in requests
    ]
    grads = [torch.autograd.grad(out, (k, v), dout) for out, _ in expected]
    actual = paged_attention_batch_with_lse(attend, requests, k, v)
    for (out, lse), (ref, ref_lse) in zip(actual, expected, strict=True):
        _assert_same_bits(out, ref)
        _assert_same_bits(lse, ref_lse)
    # An unused request can still reference a page needed by the loss.
    first_idx = int(reverse)
    grads_one = torch.autograd.grad(actual[first_idx][0], (k, v), dout, retain_graph=True)
    for grad, ref in zip(grads_one, grads[first_idx], strict=True):
        _assert_same_bits(grad, ref)
    dk, dv = torch.autograd.grad(tuple(out for out, _ in actual), (k, v), (dout, dout))
    first_dk = grads[first_idx][0]
    assert (first_dk[0, 1].cpu().view(torch.int16) == -32768).all()
    if share_partial_page:
        _assert_same_bits(dk[0, 1], first_dk[0, 1])
    else:
        _assert_same_bits(dk[:2], first_dk[:2])
    expected_dv = (grads[0][1].cpu().float() + grads[1][1].cpu().float()).to(q.dtype)
    _assert_same_bits(dv, expected_dv)


@requires_ascend
class TestAscendAttentionBatchInvariance:
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("dim,hq,hkv", [(128, 32, 8), (256, 16, 2)])
    def test_backward_is_independent_of_other_requests(self, dtype, dim, hq, hkv):
        op = _get_op()
        length = 79
        qkv = _make_qkv(2, hq, hkv, length, length, dtype, seed=563, dim=dim)
        mask = (torch.arange(length)[None, :] >= torch.tensor([[7], [19]])).to("npu")
        grad = qkv[0].masked_fill(~mask[:, None, :, None], 0)

        def backward(inputs, keep, dout):
            inputs = tuple(t.detach().requires_grad_() for t in inputs)
            out = op(*inputs, key_padding_mask=keep)
            return torch.autograd.grad(out, inputs, dout)

        solo = backward(tuple(t[:1] for t in qkv), mask[:1], grad[:1])
        together = backward(qkv, mask, grad)
        # This row precedes the other request's first valid key. A nonzero
        # upstream gradient here used to switch the VJP for the entire batch.
        grad[1, :, 18] = 1
        swapped = backward(tuple(t.flip(0) for t in qkv), mask.flip(0), grad.flip(0))
        for a, b, c in zip(solo, together, swapped, strict=True):
            bits = a[0].cpu().contiguous().view(torch.int16)
            assert torch.equal(b[0].cpu().contiguous().view(torch.int16), bits)
            assert torch.equal(c[1].cpu().contiguous().view(torch.int16), bits)

    def _run_row(self, batch, hq, hkv, sq, skv, dtype, pos, seed=7):
        """One fixed query row embedded at position `pos` of a random batch."""
        op = _get_op()
        q, k, v = _make_qkv(batch, hq, hkv, sq, skv, dtype, seed=seed)
        out = op(q, k, v, causal=True)
        return out[0, 0, pos, :].clone()

    def test_batch_size_1_vs_n(self):
        dtype = torch.float16
        alone = self._run_row(1, 8, 2, 64, 64, dtype, pos=0, seed=7)
        for batch in (2, 4, 8):
            in_batch = self._run_row(batch, 8, 2, 64, 64, dtype, pos=0, seed=7)
            assert torch.equal(alone, in_batch), f"drift at batch_size={batch}"

    def test_different_positions_in_batch(self):
        # Non-causal: every position attends to the same full window. Copy the
        # same query row content into every position, then require
        # bitwise-identical output wherever it sits. (Causal windows differ
        # per position, so a causal sweep would compare different reductions.)
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 64, 64, dtype, seed=11)
        q[0, :, :, :] = q[0, :, 0:1, :]  # same row content at every position
        out = op(q, k, v, causal=False)
        baseline = out[0, 0, 0, :].clone()
        for pos in range(1, 16):
            assert torch.equal(baseline, out[0, 0, pos, :]), f"drift at position={pos}"

    def test_block_striding(self):
        # 2 * 8 * 128 = 2048 work items > MAX_BLOCKS (512): rows are strided
        # across blocks, so numerics must not depend on block assignment.
        # The small run (1 * 4 * 32 = 128 items, one block per item) and the
        # strided run must give the bitwise-identical row for the same content.
        dtype = torch.float16
        op = _get_op()
        small_q, small_k, small_v = _make_qkv(1, 4, 2, 32, 32, dtype, seed=3)
        small = op(small_q, small_k, small_v, causal=True)
        big_q, big_k, big_v = _make_qkv(2, 8, 2, 128, 128, dtype, seed=3)
        big_q[:, 0, 0, :] = small_q[0, 0, 0, :]
        big_k[:, 0, :32, :] = small_k[0, 0, :, :]
        big_v[:, 0, :32, :] = small_v[0, 0, :, :]
        big = op(big_q, big_k, big_v, causal=True)
        # Row (0, head 0, pos 0): causal window is j <= 0 in both runs, so the
        # other 96 keys cannot influence the result.
        assert torch.equal(big[0, 0, 0, :], small[0, 0, 0, :])

    def test_repeated_runs_deterministic(self):
        dtype = torch.bfloat16
        q, k, v = _make_qkv(2, 8, 2, 128, 128, dtype, seed=5)
        op = _get_op()
        first = op(q, k, v, causal=True)
        for _ in range(3):
            again = op(q, k, v, causal=True)
            assert torch.equal(first, again)


# ---------------------------------------------------------------------------
# Registry dispatch
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendRegistryDispatch:
    def test_get_op_attention(self):
        from rl_engine.runtime.registry import kernel_registry

        op = kernel_registry.get_op("attention", device="npu")
        assert type(op).__name__ == "DeterministicAttentionAscendOp"

    def test_get_op_attn_falls_back_to_sdpa(self):
        from rl_engine.runtime.registry import kernel_registry

        op = kernel_registry.get_op("attn", device="npu")
        assert type(op).__name__ == "NativeAttentionOp"


@requires_ascend
@pytest.mark.parametrize("poison_k", [False, True])
def test_backward_masked_nonfinite_v_does_not_propagate_nan(poison_k):
    op = _get_op()
    q = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu", requires_grad=True)
    k = torch.zeros(1, 1, 2, _D, dtype=torch.bfloat16, device="npu")
    if poison_k:
        k[0, 0, 1, :] = float("nan")
    k.requires_grad_(True)
    v = torch.ones(1, 1, 2, _D, dtype=torch.bfloat16, device="npu")
    v[0, 0, 1, :] = float("nan")
    v.requires_grad_(True)
    mask = torch.tensor([[True, False]], dtype=torch.bool, device="npu")

    out = op(q, k, v, causal=False, key_padding_mask=mask)
    grad_out = torch.full_like(out, 0.5)
    out.backward(grad_out)
    for grad in (q.grad, k.grad, v.grad):
        assert grad is not None and torch.isfinite(grad).all()
    assert torch.equal(
        v.grad[0, 0, 0].cpu().view(torch.uint16),
        torch.full((_D,), 0.5, dtype=torch.bfloat16).view(torch.uint16),
    )
    assert v.grad[0, 0, 1].cpu().view(torch.uint16).eq(0).all()
    assert k.grad[0, 0, 1].cpu().view(torch.uint16).eq(0).all()


@requires_ascend
def test_uncached_causal_backward_overflow_dov_no_nan(monkeypatch):
    # Uncached backward Pass 3 (Skv=4097 > 4096): finite BF16_MAX * 4.0 overflows
    # dOV to +Inf at causal-masked key 4095 for row 0 (visible keys 0..4094).
    op = _get_op()
    skv = 4097
    bf16_max = torch.finfo(torch.bfloat16).max
    q = torch.zeros(1, 1, 3, _D, dtype=torch.bfloat16, device="npu")
    k = torch.ones(1, 1, skv, _D, dtype=torch.bfloat16, device="npu")
    v = torch.zeros(1, 1, skv, _D, dtype=torch.bfloat16, device="npu")
    v[0, 0, 4095, 0] = bf16_max
    grad_out = torch.zeros(1, 1, 3, _D, dtype=torch.bfloat16, device="npu")
    grad_out[0, 0, 0, 0] = 4.0

    def run(mode):
        monkeypatch.setenv("RL_KERNEL_ASCEND_DETATTN_BWD", mode)
        qc = q.detach().clone().requires_grad_(True)
        kc = k.detach().clone().requires_grad_(True)
        vc = v.detach().clone().requires_grad_(True)
        out = op(qc, kc, vc, causal=True)
        out.backward(grad_out)
        return qc.grad.detach().cpu(), kc.grad.detach().cpu(), vc.grad.detach().cpu()

    dq_cv, dk_cv, dv_cv = run("cube")
    dq_vec, dk_vec, dv_vec = run("vector")
    assert torch.isfinite(dq_cv[:, :, 0, :]).all()
    assert torch.isfinite(dk_cv).all()
    assert torch.isfinite(dv_cv).all()
    assert torch.equal(dq_cv[:, :, 0, :].view(torch.uint16), dq_vec[:, :, 0, :].view(torch.uint16))
    assert torch.equal(dk_cv.view(torch.uint16), dk_vec.view(torch.uint16))
    torch.testing.assert_close(dv_cv.float(), dv_vec.float(), atol=1e-3, rtol=1e-2)


@requires_ascend
@pytest.mark.parametrize("poison_k", [False, True])
@pytest.mark.parametrize("use_all_true_mask", [False, True])
def test_backward_causal_same_tile_nonfinite_v_or_k_matches_vector(
    monkeypatch, poison_k, use_all_true_mask
):
    # Same-tile causal-masked non-finite V or K must not contaminate row 0 grads.
    op = _get_op()
    q = torch.zeros(1, 1, 2, _D, dtype=torch.bfloat16, device="npu")
    k = torch.zeros(1, 1, 2, _D, dtype=torch.bfloat16, device="npu")
    if poison_k:
        k[0, 0, 1, :] = float("nan")
    v = torch.ones(1, 1, 2, _D, dtype=torch.bfloat16, device="npu")
    if not poison_k:
        v[0, 0, 1, :] = float("nan")
    mask = torch.ones(1, 2, dtype=torch.bool, device="npu") if use_all_true_mask else None
    grad_out = torch.zeros(1, 1, 2, _D, dtype=torch.bfloat16, device="npu")
    grad_out[0, 0, 0, :] = 0.5

    def run(mode):
        monkeypatch.setenv("RL_KERNEL_ASCEND_DETATTN_BWD", mode)
        qc = q.detach().clone().requires_grad_(True)
        kc = k.detach().clone().requires_grad_(True)
        vc = v.detach().clone().requires_grad_(True)
        out = op(qc, kc, vc, causal=True, key_padding_mask=mask)
        out.backward(grad_out)
        return qc.grad.detach().cpu(), kc.grad.detach().cpu(), vc.grad.detach().cpu()

    dq_cv, dk_cv, dv_cv = run("cube")
    dq_vec, dk_vec, dv_vec = run("vector")
    assert torch.isfinite(dq_cv[0, 0, 0]).all()
    if not poison_k:
        assert torch.isfinite(dv_cv[0, 0, 0]).all()
    for cv_t, vec_t in ((dq_cv, dq_vec), (dk_cv, dk_vec), (dv_cv, dv_vec)):
        assert torch.equal(torch.isnan(cv_t), torch.isnan(vec_t))
        valid = ~torch.isnan(vec_t)
        assert torch.equal(cv_t[valid].view(torch.uint16), vec_t[valid].view(torch.uint16))


@requires_ascend
@pytest.mark.parametrize("pollute", ["v", "do"])
@pytest.mark.parametrize("order", ["ab", "ba"])
def test_backward_mixed_batch_nonfinite_preserves_clean_request_bitwise(
    monkeypatch, pollute, order
):
    # A non-finite V or dO in request B must not switch clean request A from Cube to Vector.
    op = _get_op()
    qa = torch.zeros(1, 1, 3, _D, dtype=torch.bfloat16, device="npu")
    ka = torch.zeros(1, 1, 3, _D, dtype=torch.bfloat16, device="npu")
    va = torch.zeros(1, 1, 3, _D, dtype=torch.bfloat16, device="npu")
    va[0, 0, :, 0] = (
        torch.tensor([129, 260, 388], dtype=torch.float32, device="npu").to(torch.bfloat16) / 256.0
    )
    doa = torch.zeros(1, 1, 3, _D, dtype=torch.bfloat16, device="npu")
    doa[0, 0, 2, 0] = 1.0
    doa[0, 0, 0, 1] = 0.5

    qb = qa.clone()
    kb = ka.clone()
    vb = va.clone()
    dob = doa.clone()
    if pollute == "v":
        vb[0, 0, 2, 0] = float("nan")
    else:
        dob[0, 0, 2, 0] = float("nan")

    def run(q_in, k_in, v_in, do_in, mode):
        monkeypatch.setenv("RL_KERNEL_ASCEND_DETATTN_BWD", mode)
        qc = q_in.detach().clone().requires_grad_(True)
        kc = k_in.detach().clone().requires_grad_(True)
        vc = v_in.detach().clone().requires_grad_(True)
        out = op(qc, kc, vc, causal=True)
        out.backward(do_in)
        return qc.grad.detach().cpu(), kc.grad.detach().cpu(), vc.grad.detach().cpu()

    dqa_cube, dka_cube, dva_cube = run(qa, ka, va, doa, "cube")
    dqb_vec, dkb_vec, dvb_vec = run(qb, kb, vb, dob, "vector")

    if order == "ab":
        q_mix = torch.cat([qa, qb], dim=0)
        k_mix = torch.cat([ka, kb], dim=0)
        v_mix = torch.cat([va, vb], dim=0)
        do_mix = torch.cat([doa, dob], dim=0)
        idx_a, idx_b = 0, 1
    else:
        q_mix = torch.cat([qb, qa], dim=0)
        k_mix = torch.cat([kb, ka], dim=0)
        v_mix = torch.cat([vb, va], dim=0)
        do_mix = torch.cat([dob, doa], dim=0)
        idx_a, idx_b = 1, 0

    dq_m, dk_m, dv_m = run(q_mix, k_mix, v_mix, do_mix, "cube")
    for got, ref in (
        (dq_m[idx_a : idx_a + 1], dqa_cube),
        (dk_m[idx_a : idx_a + 1], dka_cube),
        (dv_m[idx_a : idx_a + 1], dva_cube),
    ):
        assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))

    for got, ref in (
        (dq_m[idx_b : idx_b + 1], dqb_vec),
        (dk_m[idx_b : idx_b + 1], dkb_vec),
        (dv_m[idx_b : idx_b + 1], dvb_vec),
    ):
        assert torch.equal(torch.isnan(got), torch.isnan(ref))
        valid = ~torch.isnan(ref)
        assert torch.equal(got[valid].view(torch.uint16), ref[valid].view(torch.uint16))


@requires_ascend
@pytest.mark.parametrize("causal", [True, False])
def test_backward_flt_max_grad_out_no_nan(monkeypatch, causal):
    # Finite FP32 grad_out=FLT_MAX overflows BF16 RNE split to Inf; per-(b, hkv) scan
    # must route to Vector fallback for both causal=True and causal=False without NaN.
    op = _get_op()
    q = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu")
    k = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu")
    v = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu")
    grad_out = torch.zeros(1, 1, 1, _D, dtype=torch.float32, device="npu")
    grad_out[0, 0, 0, 0] = torch.finfo(torch.float32).max

    def run(mode):
        monkeypatch.setenv("RL_KERNEL_ASCEND_DETATTN_BWD", mode)
        qc = q.detach().clone().requires_grad_(True)
        kc = k.detach().clone().requires_grad_(True)
        vc = v.detach().clone().requires_grad_(True)
        out = op.forward_fp32(qc, kc, vc, causal=causal)
        out.backward(grad_out)
        return qc.grad.detach().cpu(), kc.grad.detach().cpu(), vc.grad.detach().cpu()

    dq_cv, dk_cv, dv_cv = run("cube")
    dq_vec, dk_vec, dv_vec = run("vector")
    zeros = torch.zeros_like(dq_cv)
    assert torch.equal(dq_cv.view(torch.uint16), zeros.view(torch.uint16))
    assert torch.equal(dk_cv.view(torch.uint16), zeros.view(torch.uint16))
    assert not torch.isnan(dv_cv).any()
    assert torch.equal(dv_cv[..., 1:].view(torch.uint16), zeros[..., 1:].view(torch.uint16))
    assert torch.equal(dq_cv.view(torch.uint16), dq_vec.view(torch.uint16))
    assert torch.equal(dk_cv.view(torch.uint16), dk_vec.view(torch.uint16))
    assert torch.equal(dv_cv.view(torch.uint16), dv_vec.view(torch.uint16))


@requires_ascend
@pytest.mark.parametrize("skv", [2, 4097])
@pytest.mark.parametrize("causal", [False, True])
def test_backward_unmasked_exp_underflow_inf_dov_no_nan(monkeypatch, skv, causal):
    # Finite BF16 inputs yielding unmasked logits [0, -1024, ...] with dOV = 4 * BF16_MAX
    # (+Inf in FP32) must zero dOV wherever exp/P underflows to 0.0f in both Pass 2 and
    # Pass 3 (cached Skv<=4096 and uncached Skv>4096), avoiding 0 * Inf = NaN gradients.
    op = _get_op()
    bf16_max = torch.finfo(torch.bfloat16).max
    q = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu")
    q[0, 0, 0, 0] = 32.0
    k = torch.zeros(1, 1, skv, _D, dtype=torch.bfloat16, device="npu")
    k[0, 0, 1:, 0] = -32.0
    v = torch.zeros(1, 1, skv, _D, dtype=torch.bfloat16, device="npu")
    v[0, 0, 0, 0] = 1.0
    v[0, 0, 1, 0] = bf16_max
    if skv > 2:
        v[0, 0, skv - 1, 0] = bf16_max
    grad_out = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu")
    grad_out[0, 0, 0, 0] = 4.0

    def run(mode):
        monkeypatch.setenv("RL_KERNEL_ASCEND_DETATTN_BWD", mode)
        qc = q.detach().clone().requires_grad_(True)
        kc = k.detach().clone().requires_grad_(True)
        vc = v.detach().clone().requires_grad_(True)
        out = op(qc, kc, vc, causal=causal, scale=1.0)
        out.backward(grad_out)
        return qc.grad.detach().cpu(), kc.grad.detach().cpu(), vc.grad.detach().cpu()

    dq_cv, dk_cv, dv_cv = run("cube")
    dq_vec, dk_vec, dv_vec = run("vector")

    for grad in (dq_cv, dk_cv, dv_cv):
        assert torch.isfinite(grad).all()

    expected_dv = torch.zeros_like(dv_cv)
    expected_dv[0, 0, 0, 0] = 4.0
    assert torch.equal(dq_cv.view(torch.uint16), torch.zeros_like(dq_cv).view(torch.uint16))
    assert torch.equal(dk_cv.view(torch.uint16), torch.zeros_like(dk_cv).view(torch.uint16))
    assert torch.equal(dv_cv.view(torch.uint16), expected_dv.view(torch.uint16))
    assert torch.equal(dq_cv.view(torch.uint16), dq_vec.view(torch.uint16))
    assert torch.equal(dk_cv.view(torch.uint16), dk_vec.view(torch.uint16))
    assert torch.equal(dv_cv.view(torch.uint16), dv_vec.view(torch.uint16))


@requires_ascend
@pytest.mark.parametrize("skv", [3, 4097])
@pytest.mark.parametrize("causal", [False, True])
def test_backward_multi_live_high_dov_no_raw_rowsum_overflow(monkeypatch, skv, causal):
    # Logits [0, 0, -1024, ...] with dOV = [BF16_MAX, BF16_MAX, +Inf, ...]:
    # unnormalized sum(exp * dOV) overflows FP32 to +Inf even though the
    # normalized rowSumNorm = 0.5*BF16_MAX + 0.5*BF16_MAX = BF16_MAX is finite.
    # Both Cube and Vector backward must stay finite and match analytical grads.
    op = _get_op()
    bf16_max = torch.finfo(torch.bfloat16).max
    q = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu")
    q[0, 0, 0, 0] = 32.0
    k = torch.zeros(1, 1, skv, _D, dtype=torch.bfloat16, device="npu")
    k[0, 0, 2:, 0] = -32.0
    v = torch.zeros(1, 1, skv, _D, dtype=torch.bfloat16, device="npu")
    v[0, 0, 0, 0] = bf16_max / 4.0
    v[0, 0, 1, 0] = bf16_max / 4.0
    v[0, 0, 2, 0] = bf16_max
    if skv > 3:
        v[0, 0, skv - 1, 0] = bf16_max
    grad_out = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu")
    grad_out[0, 0, 0, 0] = 4.0

    def run(mode):
        monkeypatch.setenv("RL_KERNEL_ASCEND_DETATTN_BWD", mode)
        qc = q.detach().clone().requires_grad_(True)
        kc = k.detach().clone().requires_grad_(True)
        vc = v.detach().clone().requires_grad_(True)
        out = op(qc, kc, vc, causal=causal, scale=1.0)
        out.backward(grad_out)
        return qc.grad.detach().cpu(), kc.grad.detach().cpu(), vc.grad.detach().cpu()

    dq_cv, dk_cv, dv_cv = run("cube")
    dq_vec, dk_vec, dv_vec = run("vector")

    for grad in (dq_cv, dk_cv, dv_cv, dq_vec, dk_vec, dv_vec):
        assert torch.isfinite(grad).all()

    expected_dv = torch.zeros_like(dv_cv)
    expected_dv[0, 0, :2, 0] = 2.0
    assert torch.equal(dq_cv.view(torch.uint16), torch.zeros_like(dq_cv).view(torch.uint16))
    assert torch.equal(dk_cv.view(torch.uint16), torch.zeros_like(dk_cv).view(torch.uint16))
    assert torch.equal(dv_cv.view(torch.uint16), expected_dv.view(torch.uint16))
    assert torch.equal(dq_cv.view(torch.uint16), dq_vec.view(torch.uint16))
    assert torch.equal(dk_cv.view(torch.uint16), dk_vec.view(torch.uint16))
    assert torch.equal(dv_cv.view(torch.uint16), dv_vec.view(torch.uint16))


@requires_ascend
@pytest.mark.parametrize("skv", [5, 4097])
@pytest.mark.parametrize("causal", [False, True])
def test_backward_normalization_only_underflow_inf_dov_no_nan(monkeypatch, skv, causal):
    # Logits [0, 0, 0, 0, -103, ...] with dOV = [4, 4, 4, 4, +Inf, ...]:
    # exp(-103) is subnormal (~1.4e-45) and underflows to 0.0f only after
    # dividing by sumExp = 4. Guarding normalized P == 0.0f in both Cube and
    # Vector prevents 0 * Inf = NaN in both cached and uncached paths.
    op = _get_op()
    bf16_max = torch.finfo(torch.bfloat16).max
    q = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu")
    q[0, 0, 0, 0] = 1.0
    k = torch.zeros(1, 1, skv, _D, dtype=torch.bfloat16, device="npu")
    k[0, 0, 4:, 0] = -103.0
    v = torch.zeros(1, 1, skv, _D, dtype=torch.bfloat16, device="npu")
    v[0, 0, :4, 0] = 1.0
    v[0, 0, 4, 0] = bf16_max
    if skv > 5:
        v[0, 0, skv - 1, 0] = bf16_max
    grad_out = torch.zeros(1, 1, 1, _D, dtype=torch.bfloat16, device="npu")
    grad_out[0, 0, 0, 0] = 4.0

    def run(mode):
        monkeypatch.setenv("RL_KERNEL_ASCEND_DETATTN_BWD", mode)
        qc = q.detach().clone().requires_grad_(True)
        kc = k.detach().clone().requires_grad_(True)
        vc = v.detach().clone().requires_grad_(True)
        out = op(qc, kc, vc, causal=causal, scale=1.0)
        out.backward(grad_out)
        return qc.grad.detach().cpu(), kc.grad.detach().cpu(), vc.grad.detach().cpu()

    dq_cv, dk_cv, dv_cv = run("cube")
    dq_vec, dk_vec, dv_vec = run("vector")

    for grad in (dq_cv, dk_cv, dv_cv, dq_vec, dk_vec, dv_vec):
        assert torch.isfinite(grad).all()

    expected_dv = torch.zeros_like(dv_cv)
    expected_dv[0, 0, :4, 0] = 1.0
    assert torch.equal(dq_cv.view(torch.uint16), torch.zeros_like(dq_cv).view(torch.uint16))
    assert torch.equal(dk_cv.view(torch.uint16), torch.zeros_like(dk_cv).view(torch.uint16))
    assert torch.equal(dv_cv.view(torch.uint16), expected_dv.view(torch.uint16))
    assert torch.equal(dq_cv.view(torch.uint16), dq_vec.view(torch.uint16))
    assert torch.equal(dk_cv.view(torch.uint16), dk_vec.view(torch.uint16))
    assert torch.equal(dv_cv.view(torch.uint16), dv_vec.view(torch.uint16))
