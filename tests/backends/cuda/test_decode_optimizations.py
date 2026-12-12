import pytest
import torch

from rl_engine.backends.cuda.attention.flash_attn import (
    StrictFlashAttention4Core,
    StrictFlashAttentionUnavailable,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@requires_cuda
@pytest.mark.parametrize("batch", [1, 4, 64])
def test_strided_linear_forward_backward_matches_contiguous(batch, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt_nosplitk")
    from rl_engine.backends.cuda.gemm.det_gemm import DetGemmOp

    torch.manual_seed(1234)
    x = (
        torch.randn(batch, 1024, device="cuda", dtype=torch.bfloat16)[:, 512:]
        .detach()
        .requires_grad_()
    )
    w = (
        torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16)[:, 512:]
        .detach()
        .requires_grad_()
    )
    xc, wc = x.detach().contiguous().requires_grad_(), w.detach().contiguous().requires_grad_()
    op = DetGemmOp()
    result, reference = op.linear(x, w), op.linear(xc, wc)
    assert torch.equal(result, reference)
    dy = torch.randn_like(result)
    result.backward(dy)
    reference.backward(dy)
    assert torch.equal(x.grad, xc.grad)
    assert torch.equal(w.grad, wc.grad)


@requires_cuda
@pytest.mark.parametrize("batch", [1, 4, 64])
@pytest.mark.parametrize("length", [513, 4097, 7168])
@pytest.mark.parametrize("heads", [(4, 1), (8, 2), (16, 4)])
def test_small_query_tile_is_bitwise_equal_with_shuffled_pages(batch, length, heads):
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("Hopper query tile")
    torch.manual_seed(1234 + length)
    page = 16
    pages = (length + page - 1) // page
    q = torch.randn(batch, 1, heads[0], 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch * pages, page, heads[1], 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    kwargs = dict(
        page_table=torch.randperm(batch * pages, device="cuda", dtype=torch.int32).reshape(
            batch, pages
        ),
        seqused_k=torch.randint(
            max(1, length - 200), length + 1, (batch,), device="cuda", dtype=torch.int32
        ),
        max_seqlen_k=pages * page,
    )
    core = StrictFlashAttention4Core()
    assert core._paged_decode_fwd is not None
    result = core.forward_paged_bshd_with_lse(q, k, v, **kwargs)
    core._paged_decode_fwd = None
    reference = core.forward_paged_bshd_with_lse(q, k, v, **kwargs)
    assert torch.equal(result.out, reference.out)
    assert torch.equal(result.lse, reference.lse)


@requires_cuda
@pytest.mark.parametrize("batch", [1, 4, 64])
def test_captured_full_support_matches_independent_policy(batch):
    from vllm.v1.sample.ops import topk_topp_sampler as native

    from rl_engine.integrations.engines.rollout.vllm.sampling_support import (
        capture_support,
        install_capture,
    )
    from rl_engine.ops.sampling.policy import sampling_keep_mask

    torch.manual_seed(1234)
    logits = torch.randn(batch, 151936, device="cuda", dtype=torch.float32)
    p = torch.linspace(0.8, 1.0, batch, device="cuda")
    k = torch.full((batch,), logits.size(1), device="cuda", dtype=torch.int32)
    expected = sampling_keep_mask(logits, temperature=0.7, top_p=p, top_k=k)
    original = native.apply_top_k_top_p(logits.clone() / 0.7, k, p)
    install_capture()
    with capture_support(True) as support:
        result = native.apply_top_k_top_p(logits.clone() / 0.7, k, p)
    assert torch.equal(result, original)
    assert torch.equal(support["mask"], expected)
    with capture_support(False) as disabled:
        native.apply_top_k_top_p(logits.clone(), k, p)
    assert not disabled


@pytest.fixture
def paged_core(monkeypatch):
    def public_without_out(
        q,
        k,
        v,
        *,
        page_table,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        num_splits,
        pack_gqa,
        deterministic,
        return_lse,
    ):
        assert return_lse and num_splits == 1
        lse = torch.full((q.size(0), q.size(2), q.size(1)), 2, dtype=torch.float32)
        return q + 1, lse

    core = StrictFlashAttention4Core(_op=public_without_out, _paged_op=public_without_out)
    monkeypatch.setattr(core, "_validate_paged_bshd_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))
    return core


@pytest.mark.parametrize("route", ["public", "public_kwargs", "decode"])
@pytest.mark.parametrize("writes_out", [True, False])
def test_paged_attention_requires_out_pointer_only_if_forwarded(paged_core, route, writes_out):
    public_without_out = paged_core._paged_op

    def public_accepts_out(q, k, v, *, out=None, **kwargs):
        result, lse = public_without_out(q, k, v, **kwargs)
        return (out.copy_(result) if writes_out else result), lse

    def public_accepts_kwargs(q, k, v, **kwargs):
        assert "out" in kwargs
        return public_accepts_out(q, k, v, **kwargs)

    def private_decode(q, k, v, *, out=None, tile_mn, **kwargs):
        assert tile_mn == (64, 128)
        assert "deterministic" not in kwargs
        result, lse = public_accepts_out(q, k, v, out=out, deterministic=True, **kwargs)
        return result, lse, None

    if route == "decode":
        paged_core._paged_decode_fwd = private_decode
    else:
        paged_core._paged_op = public_accepts_out if route == "public" else public_accepts_kwargs
    q = torch.ones(1, 1, 4, 128, dtype=torch.bfloat16)
    cache = torch.ones(1, 16, 1, 128, dtype=q.dtype)
    out = torch.zeros_like(q)
    kwargs = dict(
        page_table=torch.tensor([[0]], dtype=torch.int32),
        seqused_k=torch.tensor([16], dtype=torch.int32),
        max_seqlen_k=16,
        out=out,
    )
    if writes_out:
        result = paged_core.forward_paged_bshd_with_lse(q, cache, cache, **kwargs)
        assert result.out is out
        assert result.provenance["output_buffer_reused"] is True
        torch.testing.assert_close(out, q + 1)
        torch.testing.assert_close(result.lse, torch.full((1, 4, 1), 2.0))
    else:
        with pytest.raises(StrictFlashAttentionUnavailable, match="requested output buffer"):
            paged_core.forward_paged_bshd_with_lse(q, cache, cache, **kwargs)
        assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize("provide_out", [True, False])
def test_paged_attention_accepts_public_op_without_out(paged_core, provide_out):
    q = torch.ones(1, 2, 2, 64, dtype=torch.bfloat16)
    cache = torch.ones(1, 16, 1, 64, dtype=q.dtype)
    out = torch.zeros_like(q) if provide_out else None
    result = paged_core.forward_paged_bshd_with_lse(
        q,
        cache,
        cache,
        page_table=torch.tensor([[0]], dtype=torch.int32),
        seqused_k=torch.tensor([16], dtype=torch.int32),
        max_seqlen_k=16,
        out=out,
    )
    if provide_out:
        assert result.out is out
    assert result.provenance["output_buffer_reused"] is False
    torch.testing.assert_close(result.out, q + 1)
    torch.testing.assert_close(result.lse, torch.full((1, 2, 2), 2.0))
