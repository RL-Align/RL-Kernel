# SPDX-License-Identifier: Apache-2.0
"""INK-56 WS1 Triton rows: INK-06/10/16/17/22/32/40 on CUDA.

Checks, per row: agreement with the eager reference (bitwise where the
arithmetic is the same), batch invariance (a row's bits do not depend on the
other rows, their count or the packing), varlen / chunked-prefill / decode
bit equality for the convolutions, run-to-run identical backward, and CUDA
graph capture.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")

DEV = "cuda"


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _randn(*shape, seed=0, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(*shape, device=DEV, generator=_gen(seed)) * scale).to(dtype)


def _positions(lengths, start=0):
    return torch.cat([torch.arange(start, start + n) for n in lengths]).to(DEV)


def _cu(lengths):
    total = [0]
    for n in lengths:
        total.append(total[-1] + n)
    return torch.tensor(total, device=DEV, dtype=torch.int32)


def _capture(fn):
    """Warm up, capture ``fn`` in a CUDA graph, replay it and return the replay result."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return out


# --------------------------------------------------------------------------- INK-06


def _ordered_embedding_grad(ids, grad, vocab):
    ref = torch.zeros(vocab, grad.shape[-1], device=DEV, dtype=torch.float32)
    for i, token in enumerate(ids.tolist()):
        ref[token] += grad[i].float()
    return ref.to(grad.dtype)


@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_embedding_forward_and_ordered_backward(id_dtype, dtype):
    from rl_engine.models.inkling2.token_embedding import token_embedding, token_embedding_triton

    vocab, hidden = 1000, 2304
    weight = _randn(vocab, hidden, dtype=dtype).requires_grad_()
    ids = torch.randint(0, 40, (257,), device=DEV, generator=_gen(1)).to(id_dtype)
    ids[7] = vocab - 1  # a padded-vocabulary row is a valid row
    out = token_embedding_triton(ids, weight)
    assert torch.equal(out, token_embedding(ids, weight))
    grad = _randn(*out.shape, seed=2, dtype=dtype)
    (first,) = torch.autograd.grad(out, weight, grad)
    (second,) = torch.autograd.grad(token_embedding_triton(ids, weight), weight, grad)
    assert torch.equal(first, second)
    assert torch.equal(first, _ordered_embedding_grad(ids, grad, vocab))


def test_embedding_shapes_validation_and_graph():
    from rl_engine.models.inkling2.token_embedding import token_embedding_triton

    weight = _randn(64, 256)
    ids = torch.randint(0, 64, (3, 5), device=DEV, generator=_gen(3))
    out = token_embedding_triton(ids, weight)
    assert out.shape == (3, 5, 256)
    assert torch.equal(out[1, 2], weight[ids[1, 2]])
    with pytest.raises(ValueError, match="token ids must be in"):
        token_embedding_triton(torch.tensor([64], device=DEV), weight)
    static_ids = ids.reshape(-1).clone()
    replay = _capture(lambda: token_embedding_triton(static_ids, weight, validate=False))
    assert torch.equal(replay, weight[static_ids])


def test_embedding_backward_graph_capture():
    from rl_engine.backends.shared.triton.inkling2_ws1.embedding import embedding_backward

    ids = torch.randint(0, 16, (300,), device=DEV, generator=_gen(4))
    grad = _randn(300, 512, seed=5)
    eager = embedding_backward(ids, grad, 128)
    replay = _capture(lambda: embedding_backward(ids, grad, 128))
    assert torch.equal(eager, replay)


# --------------------------------------------------------------------------- INK-10 / INK-16

LENGTHS = [5, 37, 1, 70, 2, 3]


def _static_case(dtype=torch.bfloat16, channels=2304):
    from rl_engine.models.inkling2.short_conv_triton import inkling_short_conv

    tokens = sum(LENGTHS)
    x = _randn(tokens, channels, seed=10, dtype=dtype)
    weight = torch.randn(channels, 1, 4, device=DEV, generator=_gen(11)) * 0.4
    return x, weight, inkling_short_conv


def _dynamic_case(dtype=torch.bfloat16):
    tokens = sum(LENGTHS)
    x = _randn(tokens, 1024, seed=20, dtype=dtype)
    static_w = torch.randn(4, 1024, device=DEV, generator=_gen(21)) * 0.3
    weight_proj = _randn(32, 2304, seed=22, scale=0.02)
    dynamic_input = _randn(tokens, 2304, seed=23)
    return x, static_w, weight_proj, dynamic_input


def test_static_conv_matches_miles_bitwise():
    from rl_engine.models.inkling2.short_conv_triton import miles_short_conv_reference

    x, weight, conv = _static_case()
    pos = _positions(LENGTHS)
    out, _ = conv(x, pos, weight)
    assert torch.equal(out, miles_short_conv_reference(x, pos, weight=weight))
    out_cu, _ = conv(x, pos, weight, cu_seqlens=_cu(LENGTHS))
    assert torch.equal(out_cu, out)


def test_dynamic_conv_with_coefficients_matches_miles_bitwise():
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm
    from rl_engine.models.inkling2.short_conv_triton import (
        dynamic_conv_coefficients,
        inkling_dynamic_kv_conv,
        miles_short_conv_reference,
    )

    x, static_w, weight_proj, dynamic_input = _dynamic_case()
    pos = _positions(LENGTHS)
    out, _ = inkling_dynamic_kv_conv(x, pos, static_w, weight_proj, dynamic_input, heads=8)
    coef = dynamic_conv_coefficients(dynamic_input, weight_proj)
    gemm = _triton_gemm(dynamic_input, weight_proj.t(), output_dtype=torch.float32)
    assert torch.equal(coef, gemm.to(torch.bfloat16))
    expected = miles_short_conv_reference(x, pos, static_w=static_w, coef=coef, heads=8)
    assert torch.equal(out, expected)
    # Same semantics as Miles up to the coefficient GEMM's rounding (cuBLAS there).
    miles_coef = torch.nn.functional.linear(dynamic_input, weight_proj)
    miles = miles_short_conv_reference(x, pos, static_w=static_w, coef=miles_coef, heads=8)
    torch.testing.assert_close(out.float(), miles.float(), atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize("dynamic", [False, True])
def test_conv_prefill_chunks_and_decode_are_bitwise_equal(dynamic):
    from rl_engine.models.inkling2.short_conv_triton import (
        dynamic_conv_coefficients,
        inkling_dynamic_conv_with_coefficients,
        inkling_short_conv,
        short_conv_rows,
    )

    if dynamic:
        x, kernel, weight_proj, dynamic_input = _dynamic_case()
        coef = dynamic_conv_coefficients(dynamic_input, weight_proj)

        def run(rows, pos, cu=None, state=None):
            return inkling_dynamic_conv_with_coefficients(
                x[rows], pos, kernel, coef[rows], heads=8, cu_seqlens=cu, state=state
            )

    else:
        x, kernel, _ = _static_case()
        coef = None

        def run(rows, pos, cu=None, state=None):
            return inkling_short_conv(x[rows], pos, kernel, cu_seqlens=cu, state=state)

    all_rows = slice(0, x.shape[0])
    pos = _positions(LENGTHS)
    full, final = run(
        all_rows,
        pos,
        _cu(LENGTHS),
        torch.zeros(len(LENGTHS), 3, x.shape[1], device=DEV, dtype=x.dtype),
    )
    doc_start = sum(LENGTHS[:3])
    length = LENGTHS[3]
    doc = slice(doc_start, doc_start + length)
    # Chunked prefill with a carried state, odd chunk sizes (one shorter than K-1).
    state = torch.zeros(1, 3, x.shape[1], device=DEV, dtype=x.dtype)
    pieces = []
    for a, b in [(0, 2), (2, 3), (3, 41), (41, length)]:
        rows = slice(doc_start + a, doc_start + b)
        out, state = run(rows, pos[rows], _cu([b - a]), state)
        pieces.append(out)
    assert torch.equal(torch.cat(pieces), full[doc])
    assert torch.equal(state, final[3:4])
    # Decode one token at a time, batched with another document's decode rows.
    state = torch.zeros(1, 3, x.shape[1], device=DEV, dtype=x.dtype)
    steps = []
    for i in range(length):
        rows = slice(doc_start + i, doc_start + i + 1)
        out, state = run(rows, pos[rows], _cu([1]), state)
        steps.append(out)
    assert torch.equal(torch.cat(steps), full[doc])
    # Row-history form (one history per row), all rows of every document at once.
    history = torch.zeros(x.shape[0], 3, x.shape[1], device=DEV, dtype=x.dtype)
    for lag in range(1, 4):
        prev = torch.zeros_like(x)
        prev[lag:] = x[:-lag]
        history[:, lag - 1] = prev
    if dynamic:
        rows_out = short_conv_rows(x, history, pos, kernel, dynamic=coef, heads=8)
    else:
        rows_out = short_conv_rows(x, history, pos, kernel)
    assert torch.equal(rows_out, full)


def test_conv_rows_do_not_depend_on_batch_or_packing():
    x, weight, conv = _static_case()
    pos = _positions(LENGTHS)
    full, _ = conv(x, pos, weight)
    # Reverse the document order and pad with 600 extra rows of another document.
    starts = _cu(LENGTHS).tolist()
    order = list(range(len(LENGTHS)))[::-1]
    rows = torch.cat([torch.arange(starts[i], starts[i + 1]) for i in order]).to(DEV)
    extra = _randn(600, x.shape[1], seed=30)
    packed = torch.cat([extra, x[rows]])
    packed_pos = torch.cat([torch.arange(600, device=DEV), pos[rows]])
    out, _ = conv(packed, packed_pos, weight)
    assert torch.equal(out[600:], full[rows])
    single, _ = conv(x[42:43], pos[42:43] * 0, weight)
    assert torch.equal(
        single,
        conv(x[42:43].repeat(3, 1), torch.zeros(3, device=DEV, dtype=torch.long), weight)[0][:1],
    )


def _reference_with_state(x, pos, state, *, weight=None, static_w=None, coef=None, heads=1):
    """Miles reference on [state rows (oldest first); x]; returns (out, next_state)."""
    from rl_engine.models.inkling2.short_conv_triton import miles_short_conv_reference

    prefix = state[0].flip(0)
    rows = torch.cat([prefix, x])
    prefix_pos = pos[:1] - torch.arange(3, 0, -1, device=DEV)
    rows_pos = torch.cat([prefix_pos, pos])
    if coef is not None:
        coef = torch.cat([coef.new_zeros(3, coef.shape[1]), coef])
    out = miles_short_conv_reference(
        rows, rows_pos, weight=weight, static_w=static_w, coef=coef, heads=heads
    )[3:]
    return out, rows[-3:].flip(0).unsqueeze(0)


@pytest.mark.parametrize("dynamic", [False, True])
def test_conv_backward_matches_autograd_and_is_deterministic(dynamic):
    from rl_engine.models.inkling2.short_conv_triton import (
        inkling_dynamic_conv_with_coefficients,
        inkling_short_conv,
    )

    dtype = torch.float32
    length, start = 70, 2
    channels = 1024 if dynamic else 2304
    pos = torch.arange(start, start + length, device=DEV)
    x0 = _randn(length, channels, seed=40, dtype=dtype)
    state0 = _randn(1, 3, channels, seed=41, dtype=dtype)
    w0 = torch.randn(4, channels, device=DEV, generator=_gen(42)) * 0.3
    if not dynamic:
        w0 = w0.t().reshape(channels, 1, 4).contiguous()
    coef0 = _randn(length, 32, seed=43, dtype=dtype) if dynamic else None
    grad_out = _randn(length, channels, seed=44, dtype=dtype)
    grad_next = _randn(1, 3, channels, seed=45, dtype=dtype)

    def triton_grads():
        leaves = [t.clone().requires_grad_() for t in (x0, state0, w0)]
        coef = coef0.clone().requires_grad_() if dynamic else None
        if dynamic:
            out, nxt = inkling_dynamic_conv_with_coefficients(
                leaves[0], pos, leaves[2], coef, heads=8, cu_seqlens=_cu([length]), state=leaves[1]
            )
        else:
            out, nxt = inkling_short_conv(
                leaves[0], pos, leaves[2], cu_seqlens=_cu([length]), state=leaves[1]
            )
        torch.autograd.backward((out, nxt), (grad_out, grad_next))
        return out, nxt, [t.grad for t in leaves] + ([coef.grad] if dynamic else [])

    out, nxt, grads = triton_grads()
    _, _, again = triton_grads()
    for first, second in zip(grads, again):
        assert torch.equal(first, second)

    leaves = [t.clone().double().requires_grad_() for t in (x0, state0, w0)]
    coef = coef0.clone().double().requires_grad_() if dynamic else None
    kwargs = dict(static_w=leaves[2], coef=coef, heads=8) if dynamic else dict(weight=leaves[2])
    ref_out, ref_next = _reference_with_state(leaves[0], pos, leaves[1], **kwargs)
    torch.autograd.backward((ref_out, ref_next), (grad_out.double(), grad_next.double()))
    ref_grads = [t.grad for t in leaves] + ([coef.grad] if dynamic else [])
    torch.testing.assert_close(out.double(), ref_out, atol=1e-5, rtol=1e-5)
    assert torch.equal(nxt.double(), ref_next)
    for got, want in zip(grads, ref_grads):
        torch.testing.assert_close(got.double(), want, atol=2e-4, rtol=1e-4)


def test_dynamic_conv_full_backward_through_coefficients():
    from rl_engine.models.inkling2.qkv_projection import _FixedFP32Linear
    from rl_engine.models.inkling2.short_conv_triton import (
        inkling_dynamic_kv_conv,
        miles_short_conv_reference,
    )

    x0, static_w0, proj0, din0 = _dynamic_case()
    pos = _positions(LENGTHS)
    grad = _randn(*x0.shape, seed=50)
    leaves = [t.clone().requires_grad_() for t in (x0, static_w0, proj0, din0)]
    out, _ = inkling_dynamic_kv_conv(leaves[0], pos, leaves[1], leaves[2], leaves[3], heads=8)
    out.backward(grad)
    ref_leaves = [t.clone().requires_grad_() for t in (x0, static_w0, proj0, din0)]
    coef = _FixedFP32Linear.apply(ref_leaves[3], ref_leaves[2])
    ref = miles_short_conv_reference(ref_leaves[0], pos, static_w=ref_leaves[1], coef=coef, heads=8)
    assert torch.equal(out, ref)
    ref.backward(grad)
    for got, want in zip(leaves, ref_leaves):
        scale = want.grad.float().abs().max().item()
        torch.testing.assert_close(
            got.grad.float(), want.grad.float(), atol=2e-2 * scale, rtol=2e-2
        )


def test_conv_graph_capture_decode_step():
    from rl_engine.models.inkling2.short_conv_triton import inkling_short_conv

    x, weight, _ = _static_case()
    rows = x[:16].clone()
    pos = torch.arange(16, device=DEV) + 5
    cu = torch.arange(17, device=DEV, dtype=torch.int32)
    state = _randn(16, 3, x.shape[1], seed=60)
    eager = inkling_short_conv(rows, pos, weight, cu_seqlens=cu, state=state)
    replay = _capture(lambda: inkling_short_conv(rows, pos, weight, cu_seqlens=cu, state=state))
    assert torch.equal(eager[0], replay[0]) and torch.equal(eager[1], replay[1])


# --------------------------------------------------------------------------- INK-17


def _o_case(tokens=333, seed=70):
    attention = _randn(tokens, 3072, seed=seed)
    weight = _randn(2304, 3072, seed=seed + 1, scale=0.02)
    residual = _randn(tokens, 2304, seed=seed + 2)
    return attention, residual, weight


def test_o_residual_equals_det_gemm_plus_residual_and_reference():
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm
    from rl_engine.models.inkling2.attention_residual import (
        attention_o_residual,
        attention_o_residual_triton,
    )

    attention, residual, weight = _o_case()
    out = attention_o_residual_triton(attention, residual, weight)
    composed = _triton_gemm(attention, weight.t(), output_dtype=torch.float32) + residual.float()
    assert torch.equal(out, composed.to(torch.bfloat16))
    bias = _randn(2304, seed=75, scale=0.1)
    with_bias = attention_o_residual_triton(attention, residual, weight, bias)
    composed_bias = (
        _triton_gemm(attention, weight.t(), output_dtype=torch.float32) + bias.float()
    ) + residual.float()
    assert torch.equal(with_bias, composed_bias.to(torch.bfloat16))
    # The scalar-fold reference (square case) agrees to BF16 rounding.
    square = attention_o_residual_triton(attention[:64, :2304], residual[:64], weight[:, :2304])
    ref = attention_o_residual(attention[:64, :2304], residual[:64], weight[:, :2304])
    torch.testing.assert_close(square.float(), ref.float(), atol=3e-2, rtol=1e-2)


@pytest.mark.parametrize("rows", [1, 7, 64, 129])
def test_o_residual_rows_are_batch_invariant(rows):
    from rl_engine.models.inkling2.attention_residual import attention_o_residual_triton

    attention, residual, weight = _o_case(tokens=1000)
    full = attention_o_residual_triton(attention, residual, weight)
    picked = torch.randperm(1000, generator=torch.Generator().manual_seed(rows))[:rows].to(DEV)
    part = attention_o_residual_triton(attention[picked], residual[picked], weight)
    assert torch.equal(part, full[picked])


def test_o_residual_backward_and_graph():
    from rl_engine.models.inkling2.attention_residual import attention_o_residual_triton

    attention, residual, weight = _o_case(tokens=200)
    grad = _randn(200, 2304, seed=80)

    def grads():
        leaves = [t.clone().requires_grad_() for t in (attention, residual, weight)]
        attention_o_residual_triton(*leaves).backward(grad)
        return [t.grad for t in leaves]

    first, second = grads(), grads()
    for a, b in zip(first, second):
        assert torch.equal(a, b)
    leaves = [t.clone().float().requires_grad_() for t in (attention, residual, weight)]
    (leaves[0] @ leaves[2].t() + leaves[1]).backward(grad.float())
    assert torch.equal(first[1], grad)
    for got, want in ((first[0], leaves[0].grad), (first[2], leaves[2].grad)):
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=1e-2)
    replay = _capture(lambda: attention_o_residual_triton(attention, residual, weight))
    assert torch.equal(replay, attention_o_residual_triton(attention, residual, weight))


# --------------------------------------------------------------------------- INK-22


def test_visit_cache_records_or_refuses_fallback(monkeypatch):
    import rl_engine.backends.extension as extension
    from rl_engine.models.inkling2.visit_cache import VisitKey, VisitStateCache

    state = _randn(2, 3)
    key = VisitKey(0, 0, 0)
    if extension._EXT_AVAILABLE and hasattr(extension._C, "inkling2_visit_state_clone"):
        native = VisitStateCache(strict=True)
        native.put(key, kv=state)
        assert native.fallback() is None
        assert torch.equal(native.require(key).kv, state)
    monkeypatch.setattr(extension, "_EXT_AVAILABLE", False)
    loose = VisitStateCache()
    loose.put(key, kv=state, conv=state)
    assert torch.equal(loose.require(key).kv, state)
    assert loose.fallback() is not None and "unavailable" in loose.fallback()
    with pytest.raises(RuntimeError, match="strict visit cache"):
        VisitStateCache(strict=True).put(key, kv=state)
    cpu = VisitStateCache(strict=True)
    cpu.put(key, kv=torch.ones(2))
    assert cpu.fallback() is None


# --------------------------------------------------------------------------- INK-32 / INK-40


def _lm_case(tokens=96, vocab=4000, valid=3900):
    hidden = _randn(tokens, 2304, seed=90)
    weight = _randn(vocab, 2304, seed=91, scale=0.05)
    targets = torch.randint(0, valid, (tokens,), device=DEV, generator=_gen(92))
    targets[[3, 50]] = -100
    return hidden, weight, targets, valid


def test_lm_head_fused_softcap_is_bitwise_equal():
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob, lm_head_logprob_fused

    hidden, weight, targets, valid = _lm_case()

    def run(fn):
        h = hidden.clone().requires_grad_()
        w = weight.clone().requires_grad_()
        out = fn(h, w, targets, valid_vocab_size=valid)
        out.backward(torch.linspace(-1, 1, out.numel(), device=DEV))
        return out, h.grad, w.grad

    for a, b in zip(run(lm_head_logprob), run(lm_head_logprob_fused)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("rows", [1, 5, 33])
def test_lm_head_fused_rows_are_batch_invariant(rows):
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob_fused

    hidden, weight, targets, valid = _lm_case()
    full = lm_head_logprob_fused(hidden, weight, targets, valid_vocab_size=valid)
    picked = torch.arange(rows, device=DEV) * 2
    part = lm_head_logprob_fused(hidden[picked], weight, targets[picked], valid_vocab_size=valid)
    assert torch.equal(part, full[picked])


def test_lm_head_fused_graph_capture():
    from rl_engine.models.inkling2.lm_head_logprob import softcap_selected_logprob

    raw = _randn(64, 3000, seed=95, scale=30.0, dtype=torch.float32)
    targets = torch.randint(0, 3000, (64,), device=DEV, generator=_gen(96))
    eager = softcap_selected_logprob(raw, targets)
    replay = _capture(lambda: softcap_selected_logprob(raw, targets, validate=False))
    assert torch.equal(eager, replay)


def test_vocab_logprob_fused_matches_without_host_mask(monkeypatch):
    import rl_engine.contracts.operators.logprob as contracts
    from rl_engine.models.inkling2.vocab_logprob import vocab_logprob, vocab_logprob_fused

    raw0 = _randn(24, 201024, seed=100, scale=20.0, dtype=torch.float32)
    targets = torch.randint(0, 200058, (24,), device=DEV, generator=_gen(101))
    targets[[0, 9]] = -100
    targets[5] = 200057

    def run(fn):
        raw = raw0.clone().requires_grad_()
        logp, lse = fn(raw, targets, platform="cuda")
        (logp.sum() + 0.25 * lse.sum()).backward()
        return logp, lse, raw.grad

    unfused = run(vocab_logprob)

    def no_mask_spec(*args, **kwargs):
        raise AssertionError("fused path must not build a host MaskSpec")

    monkeypatch.setattr(contracts.MaskSpec, "__init__", no_mask_spec)
    fused = run(vocab_logprob_fused)
    for a, b in zip(unfused, fused):
        assert torch.equal(a, b)
    replay = _capture(lambda: vocab_logprob_fused(raw0, targets, platform="cuda", validate=False))
    assert torch.equal(replay[0], fused[0]) and torch.equal(replay[1], fused[1])


# --------------------------------------------------------------------------- INK-32 v2 (O3)


def _tc_case(tokens=300, vocab=201024, valid=200058, seed=110):
    hidden = _randn(tokens, 2304, seed=seed)
    weight = _randn(vocab, 2304, seed=seed + 1, scale=0.05)
    targets = torch.randint(0, valid, (tokens,), device=DEV, generator=_gen(seed + 2))
    targets[::7] = -100
    targets[1] = valid - 1
    return hidden, weight, targets, valid


def test_lm_head_tc_matches_fp64_reference():
    from rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc import materialized_logits
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob, lm_head_logprob_tc

    hidden, weight, targets, valid = _tc_case()
    logp, lse = lm_head_logprob_tc(hidden, weight, targets, return_lse=True)
    capped = 30.0 * torch.tanh(materialized_logits(hidden, weight[:valid]).double() / 30.0)
    ref_lse = torch.logsumexp(capped, dim=-1)
    safe = torch.where(targets == -100, 0, targets)
    ref = torch.where(targets == -100, 0.0, capped.gather(1, safe[:, None])[:, 0] - ref_lse)
    torch.testing.assert_close(lse.double(), ref_lse, atol=1e-5, rtol=0)
    torch.testing.assert_close(logp.double(), ref, atol=1e-5, rtol=0)
    assert torch.all(logp[targets == -100] == 0)
    # Same contract as the FP32-FFMA INK-32 path, different GEMM rounding.
    torch.testing.assert_close(logp, lm_head_logprob(hidden, weight, targets), atol=1e-4, rtol=0)


@pytest.mark.parametrize("rows", [1, 5, 129])
def test_lm_head_tc_rows_are_batch_invariant(rows):
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob_tc

    hidden, weight, targets, _ = _tc_case()
    picked = torch.randperm(300, generator=torch.Generator().manual_seed(rows))[:rows].to(DEV)

    def run(h, t):
        h = h.clone().requires_grad_()
        logp, lse = lm_head_logprob_tc(h, weight, t, return_lse=True)
        logp.backward(torch.linspace(0.5, 1.5, logp.numel(), device=DEV))
        return logp, lse, h.grad

    full = run(hidden, targets)
    part = run(hidden[picked], targets[picked])
    grad_full = run(hidden[picked].repeat(3, 1), targets[picked].repeat(3))
    assert torch.equal(part[0], full[0][picked]) and torch.equal(part[1], full[1][picked])
    assert torch.equal(part[0], grad_full[0][:rows])
    # dH of a row depends only on the row and its own upstream gradient.
    scale = torch.linspace(0.5, 1.5, 300, device=DEV)[picked]
    h = hidden[picked].clone().requires_grad_()
    lm_head_logprob_tc(h, weight, targets[picked]).backward(scale)
    assert torch.equal(h.grad, full[2][picked])


def test_lm_head_tc_backward_is_deterministic_and_close():
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob_tc

    hidden, weight, targets, valid = _tc_case(tokens=200, vocab=5000, valid=4900)
    grad = torch.randn(200, device=DEV, generator=_gen(120))

    def run():
        h = hidden.clone().requires_grad_()
        w = weight.clone().requires_grad_()
        lm_head_logprob_tc(h, w, targets, valid_vocab_size=valid).backward(grad)
        return h.grad, w.grad

    first, second = run(), run()
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert not first[1][valid:].any()
    h = hidden.float().requires_grad_()
    w = weight[:valid].float().requires_grad_()
    capped = 30.0 * torch.tanh((h @ w.t()) / 30.0)
    safe = torch.where(targets == -100, 0, targets)
    ref = torch.log_softmax(capped, -1).gather(1, safe[:, None])[:, 0]
    torch.where(targets == -100, 0.0, ref).backward(grad)
    for got, want in ((first[0], h.grad), (first[1][:valid], w.grad)):
        rel = (got.float() - want).norm() / want.norm()
        assert rel < 5e-3, rel


def test_lm_head_tc_graph_capture():
    from rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc import lm_head_backward
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob_tc

    hidden, weight, targets, valid = _tc_case(tokens=64, vocab=5000, valid=4900)
    eager = lm_head_logprob_tc(hidden, weight, targets, valid_vocab_size=valid, return_lse=True)
    replay = _capture(
        lambda: lm_head_logprob_tc(
            hidden, weight, targets, valid_vocab_size=valid, validate=False, return_lse=True
        )
    )
    assert torch.equal(eager[0], replay[0]) and torch.equal(eager[1], replay[1])
    grad = torch.ones(64, device=DEV)

    def backward():
        return lm_head_backward(hidden, weight, targets, eager[1], grad, valid, 30.0, -100)

    eager_grads = backward()
    replay_grads = _capture(backward)
    assert torch.equal(eager_grads[0], replay_grads[0])
    assert torch.equal(eager_grads[1], replay_grads[1])


def test_det_gemm_fp32_large_output_offsets():
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm

    # 10800 x 200058 FP32 outputs pass 2**31 elements: int32 row offsets would wrap.
    a = _randn(10800, 32, seed=130)
    b = _randn(32, 200058, seed=131)
    full = _triton_gemm(a, b, output_dtype=torch.float32)
    tail = _triton_gemm(a[-5:].contiguous(), b, output_dtype=torch.float32)
    assert torch.equal(full[-5:], tail)
    del full


def test_lm_head_tc_fused_entropy():
    from rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc import materialized_logits
    from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob_tc

    hidden, weight, targets, valid = _tc_case()
    grad = torch.linspace(-1, 1, hidden.shape[0], device=DEV)

    def run(with_entropy):
        h = hidden.clone().requires_grad_()
        out = lm_head_logprob_tc(
            h, weight, targets, return_lse=True, return_entropy=with_entropy, validate=False
        )
        out[0].backward(grad)
        return out, h.grad

    (logp, lse, entropy), dh = run(True)
    (logp0, lse0), dh0 = run(False)
    # The entropy statistic leaves logp, lse and the gradient bit-identical.
    assert torch.equal(logp, logp0) and torch.equal(lse, lse0) and torch.equal(dh, dh0)
    assert not entropy.requires_grad
    capped = 30.0 * torch.tanh(materialized_logits(hidden, weight[:valid]).double() / 30.0)
    logq = torch.log_softmax(capped, dim=-1)
    ref = -(logq.exp() * logq).sum(-1)
    torch.testing.assert_close(entropy.double(), ref, atol=1e-4, rtol=1e-5)
    picked = torch.arange(1, hidden.shape[0], 7, device=DEV)
    part = lm_head_logprob_tc(
        hidden[picked], weight, targets[picked], return_entropy=True, validate=False
    )
    assert torch.equal(part[1], entropy[picked])
    replay = _capture(
        lambda: lm_head_logprob_tc(hidden, weight, targets, return_entropy=True, validate=False)
    )
    assert torch.equal(replay[1], entropy)
