# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Nemotron NoPE qualification. Compare logical bytes after undoing layout changes."""

from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.attention import SplitKVSpec
from rl_engine.contracts.operators.nope_gqa import NoPEGQAAttentionContract
from rl_engine.ops.attention.nope_gqa import (
    NoPEKVCache,
    nope_gqa_attention,
    nope_gqa_attention_decode,
    nope_gqa_attention_packed,
    nope_gqa_attention_prefill,
)
from rl_engine.reference.attention.nope_gqa import reference_nope_gqa
from rl_engine.runtime.registry import kernel_registry
from rl_engine.runtime.semantic_registry import OperatorRequirements, OperatorResolutionError

hopper = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires CUDA Hopper",
)
PROFILE = NoPEGQAAttentionContract()


def _bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.equal(actual, expected)
    view = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
    assert torch.equal(actual.contiguous().view(view), expected.contiguous().view(view))


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_ownership(tp):
    for rank in range(tp):
        profile = NoPEGQAAttentionContract(tp, rank)
        assert profile.q_heads * tp == 32
        assert profile.kv_heads == max(1, 2 // tp)
        assert profile.first_kv_head == (32 * rank // tp) // 16
        profile.validate_shapes((2, profile.q_heads, 1, 128), *((2, profile.kv_heads, 3, 128),) * 2)


@pytest.mark.parametrize(
    "bad",
    [
        dict(rope=False),
        dict(rope=object()),
        dict(causal=False),
        dict(sliding_window=1),
        dict(tp_size=3),
        dict(tp_size=True),
        dict(tp_rank=-1),
        dict(tp_rank=1),
        dict(head_dim=64),
        dict(split_kv=SplitKVSpec.auto()),
        dict(split_kv=SplitKVSpec.fixed(64)),
    ],
)
def test_contract_fails_closed(bad):
    with pytest.raises(ValueError):
        replace(PROFILE, **bad)


def test_exact_dispatch():
    session = kernel_registry.semantic.session()

    def resolve(cp):
        return session.resolve(
            semantic_op="nope_gqa_attention",
            requested_backend="nemotron3.cuda.nope_gqa.fa4.v1",
            target="training",
            requirements=OperatorRequirements(
                device="cuda",
                dtype="bfloat16",
                topology={"context_parallel_size": cp, "tensor_parallel_size": 2},
            ),
        )

    assert resolve(1).trace.status == "resolved"
    with pytest.raises(OperatorResolutionError):
        resolve(2)


@pytest.mark.parametrize(
    "table",
    [
        [[0, 1], [2, 0]],
        [[-1, 1], [2, 0]],
        [[0, 1], [2, 4]],
        [[0], [1]],
        [[0, 1]],
        [[True, 0], [2, 3]],
    ],
)
def test_invalid_pages(table):
    with pytest.raises(ValueError):
        NoPEKVCache(2, 17, device="cpu", page_size=16, block_table=table)


def test_reference_uses_right_aligned_causality():
    q = torch.zeros(1, 32, 2, 128)
    k = torch.zeros(1, 2, 3, 128)
    v = torch.arange(3.0)[None, None, :, None].expand_as(k)
    out, lse = reference_nope_gqa(q, k, v)
    assert out[0, 0, :, 0].tolist() == [0.5, 1]
    torch.testing.assert_close(lse[0, 0], torch.tensor([2, 3], dtype=torch.float64).log())
    with pytest.raises(ValueError, match="CUDA"):
        nope_gqa_attention(q, k, v)


@pytest.fixture
def fp32_reference():
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _inputs(n, *, batch=1, profile=PROFILE):
    g = torch.Generator(device="cuda").manual_seed(434 + n)
    return tuple(
        torch.randn(batch, h, n, 128, device="cuda", generator=g).bfloat16()
        for h in (profile.q_heads, profile.kv_heads, profile.kv_heads)
    )


def _train(inputs, grad, backend="fa4", profile=PROFILE):
    xyz = [x.detach().requires_grad_() for x in inputs]
    result = nope_gqa_attention(*xyz, contract=profile, backend=backend)
    assert result.provenance["fallback"] is False
    assert result.provenance["num_splits"] == 1 and not result.lse.requires_grad
    assert result.out.dtype == torch.bfloat16 and result.lse.dtype == torch.float32
    return (result.out.detach(), result.lse, *torch.autograd.grad(result.out, xyz, grad))


@hopper
@pytest.mark.parametrize("backend", ["fa4", "materialized"])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_forward_backward(tp, backend, fp32_reference):
    profile = NoPEGQAAttentionContract(tp, tp - 1)
    xs = _inputs(131, profile=profile)
    grad = _inputs(132, profile=profile)[0][:, :, :131]
    actual = _train(xs, grad, backend, profile)
    repeated = _train(xs, grad, backend, profile)
    for a, b in zip(actual, repeated, strict=True):
        _bits(a, b)
    for dtype in (torch.float32, torch.float64):
        ref_inputs = [x.to(dtype).requires_grad_() for x in xs]
        out, lse = reference_nope_gqa(*ref_inputs, contract=profile, dtype=dtype)
        targets = (out, lse, *torch.autograd.grad(out, ref_inputs, grad.to(dtype)))
        for i, (a, target) in enumerate(zip(actual, targets, strict=True)):
            tol = resolve_tolerance(
                load_contract(),
                op_class="attention",
                dtype=a.dtype,
                judgment="forward_accuracy" if i < 2 else "gradient_accuracy",
            )
            torch.testing.assert_close(a.to(dtype), target, atol=tol.atol, rtol=tol.rtol)


@hopper
@pytest.mark.parametrize("backend", ["fa4", "materialized"])
def test_nope_and_batch_gradient_invariance(backend):
    one = _inputs(143)
    grad = _inputs(144)[0][:, :, :143]
    expected = _train(one, grad, backend)
    pos = torch.arange(143, device="cuda")[None].flip(1)
    other = nope_gqa_attention(*one, backend=backend, position_ids=pos, rope_theta=1e7)
    _bits(other.out, expected[0])
    _bits(other.lse, expected[1])
    for batch in (4, 16, 64):
        data = _inputs(143, batch=batch)
        g = _inputs(144, batch=batch)[0][:, :, :143]
        index = batch // 2
        for target, source in zip((*data, g), (*one, grad), strict=True):
            target[index].copy_(source[0])
        for x, y in zip(_train(data, g, backend), expected, strict=True):
            _bits(x[index], y[0])


@hopper
@pytest.mark.parametrize("backend", ["fa4", "materialized"])
@pytest.mark.parametrize("zero_grad", [False, True])
def test_packed(backend, zero_grad):
    inputs = tuple(t.transpose(1, 2).squeeze(0).requires_grad_() for t in _inputs(145))
    offsets = [0, 19, 144, 145]
    result = nope_gqa_attention_packed(*inputs, offsets, backend=backend)
    grad = _inputs(146)[0][0, :, :145].transpose(0, 1)
    if zero_grad:
        grad = torch.zeros_like(grad)
    dx = torch.autograd.grad(result.out, inputs, grad)
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        separate = _train(
            [x[lo:hi].transpose(0, 1)[None] for x in inputs],
            grad[lo:hi].transpose(0, 1)[None],
            backend,
        )
        for a, b in zip((result.out, result.lse, *dx), separate, strict=True):
            _bits(a[lo:hi].transpose(0, 1), b[0])
    with pytest.raises(ValueError):
        nope_gqa_attention_packed(*inputs, [0, 1, 1, 145])


@hopper
@pytest.mark.parametrize("page_size", [None, 16, 64, 128])
@pytest.mark.parametrize("backend", ["fa4", "materialized"])
def test_cached_prefix_and_decode(page_size, backend):
    n = 1024
    data = _inputs(n)
    exact = nope_gqa_attention(*data, backend=backend)
    table = None if page_size is None else [list(reversed(range(n // page_size)))]
    cache = NoPEKVCache(
        1, n, device="cuda", page_size=page_size, block_table=table, backend=backend
    )
    for ends in ([n], [1, 17, 64, 100, 128, 257, 512, n], range(1, n + 1)):
        cache.reset()
        outputs, lses = [], []
        for end in ends:
            piece = [x[:, :, cache.length : end] for x in data]
            fn = (
                nope_gqa_attention_decode if end == cache.length + 1 else nope_gqa_attention_prefill
            )
            result = fn(*piece, cache=cache)
            assert cache.length == end
            outputs.append(result.out)
            lses.append(result.lse)
        _bits(torch.cat(outputs, 2), exact.out)
        _bits(torch.cat(lses, 2), exact.lse)
    with pytest.raises(ValueError, match="capacity"):
        cache.append(*[x[:, :, :1] for x in data])
    assert cache.length == n


@hopper
def test_paged_multi_request_and_inference_mode():
    data = _inputs(33, batch=4)
    cache = NoPEKVCache(
        4, 33, device="cuda", page_size=16, block_table=[[j, j + 4, j + 8] for j in range(4)]
    )
    with torch.inference_mode():
        target = nope_gqa_attention(*data)
        for lo, hi in [(0, 15), (15, 32), (32, 33)]:
            r = cache.append(*[t[:, :, lo:hi] for t in data])
            _bits(r.out, target.out[:, :, lo:hi])
            _bits(r.lse, target.lse[:, :, lo:hi])


@hopper
def test_bad_cache_and_backend():
    q, k, v = _inputs(5)
    cache = NoPEKVCache(1, 8, device="cuda")
    with pytest.raises(ValueError, match="decode"):
        nope_gqa_attention_decode(q, k, v, cache=cache)
    with pytest.raises(ValueError, match="inference-only"):
        cache.append(q.requires_grad_(), k, v)
    with pytest.raises(ValueError, match="bfloat16"):
        cache.append(q, k.float(), v)
    with pytest.raises(ValueError, match="backend"):
        nope_gqa_attention(q, k, v, backend="auto")
    assert cache.length == 0


def test_missing_fa4_has_no_fallback(monkeypatch):
    from rl_engine.backends.cuda.attention import flash_attn
    from rl_engine.backends.cuda.attention.nope_gqa import NoPEGQACudaOp

    def missing():
        raise flash_attn.StrictFlashAttentionUnavailable("missing FA4")

    monkeypatch.setattr(flash_attn, "_load_fa4_cute_op", missing)
    with pytest.raises(flash_attn.StrictFlashAttentionUnavailable, match="missing FA4"):
        NoPEGQACudaOp()


def test_missing_native_backward_has_no_fallback(monkeypatch):
    from types import SimpleNamespace

    from rl_engine.backends.cuda.attention import deterministic_attn
    from rl_engine.backends.cuda.attention.nope_gqa import NoPEGQACudaOp

    monkeypatch.setattr(deterministic_attn, "_EXT_AVAILABLE", True)
    fake = SimpleNamespace(deterministic_attention_forward=lambda: None)
    monkeypatch.setattr(deterministic_attn, "_C", fake)
    with pytest.raises(RuntimeError, match="backward"):
        NoPEGQACudaOp(backend="materialized")


@hopper
@pytest.mark.parametrize("backend", ["fa4", "materialized"])
def test_row_permutation_and_suffix_gradient(backend):
    q, k, v = _inputs(159, batch=4)
    data = (q[:, :, -33:], k, v)
    grad = _inputs(160, batch=4)[0][:, :, :33]
    perm = torch.tensor([2, 0, 3, 1], device=q.device)
    target = _train(data, grad, backend)
    observed = _train([x[perm] for x in data], grad[perm], backend)
    for a, b in zip(observed, target, strict=True):
        _bits(a, b[perm])
    ref = [x.double().requires_grad_() for x in data]
    out, lse = reference_nope_gqa(*ref)
    expected = (out, lse, *torch.autograd.grad(out, ref, grad.double()))
    for i, (a, b) in enumerate(zip(target, expected, strict=True)):
        tol = resolve_tolerance(
            load_contract(),
            op_class="attention",
            dtype=a.dtype,
            judgment="forward_accuracy" if i < 2 else "gradient_accuracy",
        )
        torch.testing.assert_close(a.double(), b, atol=tol.atol, rtol=tol.rtol)


@hopper
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
def test_reset_hides_unwritten_pages_and_partial_tail(tp, page_size):
    profile = NoPEGQAAttentionContract(tp, tp - 1)
    batch, n = 3, 259
    width = (n + page_size - 1) // page_size
    table = [[j * batch + i for j in reversed(range(width))] for i in range(batch)]
    cache = NoPEKVCache(
        batch, n, device="cuda", page_size=page_size, block_table=table, contract=profile
    )
    data = _inputs(n, batch=batch, profile=profile)
    reference = nope_gqa_attention(*data, contract=profile)
    with torch.inference_mode():
        # NaNs represent unwritten pages or stale values from a previous owner.
        cache.append(*(torch.full_like(t, float("nan")) for t in data))
        cache.reset()
        for end in (1, 2, 15, 16, 17, 32, 33, 64, 65, 127, 128, 129, 256, 257, 258, n):
            start = cache.length
            out = cache.append(*(t[:, :, start:end] for t in data))
            direct = end - start == 1 and page_size != 128
            assert out.provenance["kv_cache_layout"] == (
                "paged_direct" if direct else "paged_gather"
            )
            assert out.provenance["fallback"] is False
            assert out.provenance["num_splits"] == 1
            assert out.provenance["tp_rank"] == profile.tp_rank
            _bits(out.out, reference.out[:, :, start:end])
            _bits(out.lse, reference.lse[:, :, start:end])


@hopper
def test_missing_paged_entry_point_preserves_cursor(monkeypatch):
    from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttentionUnavailable
    from rl_engine.ops.attention.nope_gqa import _operator

    cache = NoPEKVCache(1, 3, device="cuda", page_size=16)
    data = _inputs(3)
    cache.append(*(x[:, :, :2] for x in data))
    last = tuple(x[:, :, 2:] for x in data)
    with monkeypatch.context() as patch:
        patch.setattr(_operator("fa4").flash, "_paged_op", None)
        with pytest.raises(StrictFlashAttentionUnavailable, match="flash_attn_varlen_func"):
            cache.append(*last)
        assert cache.length == 2
    _bits(cache.append(*last).out, nope_gqa_attention(*data).out[:, :, 2:])
