# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.backends.cuda.attention.flash_attn import (
    StrictFlashAttention4Core,
    StrictFlashAttentionUnavailable,
    packed_kernel_id,
)
from tests.backends.cuda.packed_checks import check_accuracy, check_packed, require_packed_core


@pytest.mark.parametrize(
    "qs,ks,causal",
    [
        ((), (), False),
        ((3,), (1, 2), False),
        ((3, 0), (2, 1), False),
        ((2,), (3,), False),
        ((1, 2), (2, 1), True),
    ],
)
def test_bad_layout(qs, ks, causal):
    x = torch.empty(3, 2, 128)

    def unused(*args, softmax_scale, causal, num_splits, pack_gqa, deterministic, return_lse):
        pytest.fail("invalid inputs should fail before dispatch")

    core = StrictFlashAttention4Core(_op=unused)
    with pytest.raises(ValueError, match="segment"):
        core.forward_packed_with_lse(x, x, x, q_lengths=qs, kv_lengths=ks, causal=causal)


@pytest.mark.cuda_only
@pytest.mark.parametrize("causal,hk", [(True, 4), (False, 2)])
def test_packed(causal, hk):
    torch.manual_seed(12)
    core = require_packed_core(gqa=hk != 4)
    qs = (271, 303)
    ks = qs if causal else (280, 340)
    q, k, v, dy = [
        torch.randn(sum(ns), h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for ns, h in ((qs, 4), (ks, hk), (ks, hk), (qs, 4))
    ]
    result = core.forward_packed_with_lse(q, k, v, q_lengths=qs, kv_lengths=ks, causal=causal)
    assert result.provenance["fa_function"] == "flash_attn_varlen_func"
    assert result.provenance["split_kv"]["actual_split_boundaries"] == [[0, k.size(0)]]
    assert result.provenance["deterministic_backward"] and not result.provenance["fallback"]
    inputs = tuple(t.detach().double().requires_grad_() for t in (q, k, v))
    outs = []
    lses = []
    for a, b, c in zip(inputs[0].split(qs), inputs[1].split(ks), inputs[2].split(ks), strict=True):
        b, c = [x.repeat_interleave(4 // hk, 1) for x in (b, c)]
        scores = a.transpose(0, 1) @ b.permute(1, 2, 0) / 128**0.5
        if causal:
            scores = scores.masked_fill(
                torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf
            )
        outs.append((scores.softmax(-1) @ c.transpose(0, 1)).transpose(0, 1))
        lses.append(scores.logsumexp(-1))
    torch.testing.assert_close(result.lse, torch.cat(lses, 1).float(), atol=2e-5, rtol=1e-5)

    def values(out, tensors):
        return out, *torch.autograd.grad(out, tensors, dy.to(out.dtype))

    actual = values(result.out, (q, k, v))
    check_accuracy(actual, values(torch.cat(outs), inputs))
    repeat = core.forward_packed_with_lse(q, k, v, q_lengths=qs, kv_lengths=ks, causal=causal)
    for x, y in zip(actual, values(repeat.out, (q, k, v)), strict=True):
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


@pytest.mark.cuda_only
def test_offset_cache_across_rollout_and_training():
    core = require_packed_core()
    x = torch.randn(90, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(ns):
        return core.forward_packed_with_lse(x, x, x, q_lengths=ns, kv_lengths=ns, causal=False).out

    with torch.inference_mode():
        first = run((40, 50))
    offsets = next(iter(core._packed_offsets.values()))
    assert not offsets.is_inference()
    train = run((40, 50))
    assert next(iter(core._packed_offsets.values())) is offsets
    assert torch.equal(first.view(torch.uint8), train.view(torch.uint8))
    assert torch.isfinite(torch.autograd.grad(train, x, torch.ones_like(train))[0]).all()
    assert not torch.equal(first, run((50, 40)))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        other = run((40, 50))
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(first, other)
    assert len(core._packed_offsets) == 3


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
def test_single_unmasked_requires_varlen():
    def plain(*args, softmax_scale, causal, num_splits, pack_gqa, deterministic, return_lse):
        pytest.fail("unexpected plain fallback")

    core = StrictFlashAttention4Core(_op=plain, _paged_op=None)
    q = torch.empty(320, 4, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.empty(512, 4, 128, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(StrictFlashAttentionUnavailable, match="varlen"):
        core.forward_packed_with_lse(q, k, k, q_lengths=(320,), kv_lengths=(512,), causal=False)


def test_refuse_unqualified_width():
    def plain(*args, softmax_scale, causal, num_splits, pack_gqa, deterministic, return_lse):
        pytest.fail("unexpected plain fallback")

    core = StrictFlashAttention4Core(_op=plain)
    x = torch.empty(64, 4, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="head width 128"):
        core.forward_packed_with_lse(x, x, x, q_lengths=(64,), kv_lengths=(64,), causal=False)


_SHORT_MIX = (1, 64, 77, 128, 256, 2100)


@pytest.mark.cuda_only
@pytest.mark.parametrize(
    "heads,kv_heads,qs,ks,causal",
    [
        (32, 32, _SHORT_MIX, _SHORT_MIX, False),
        (32, 32, _SHORT_MIX, _SHORT_MIX, True),
        (24, 24, _SHORT_MIX, _SHORT_MIX, False),
        (16, 8, _SHORT_MIX, _SHORT_MIX, False),
        (16, 8, _SHORT_MIX, _SHORT_MIX, True),
        (32, 32, (271, 700, 4096), (271, 700, 4096), True),
        (32, 32, (271, 700, 4096), (309, 789, 4608), False),
        (24, 24, (1536, 4608, 700), (1536, 4608, 700), False),
        (16, 8, (321, 700, 4000), (364, 767, 4512), False),
    ],
)
def test_packed_sequences_and_controls(heads, kv_heads, qs, ks, causal, monkeypatch):
    torch.manual_seed(1475)
    core = require_packed_core(gqa=heads != kv_heads)
    plain, packed = core._op, core._paged_op
    gqa = heads != kv_heads

    calls = []

    def dispatch(*args, **kwargs):
        calls.append(kwargs["cu_seqlens_q"].numel() - 1)
        assert kwargs["max_seqlen_q"] >= 257
        assert kwargs["max_seqlen_k"] >= 257
        assert kwargs["pack_gqa"] is gqa
        assert kwargs["deterministic"] and kwargs["num_splits"] == 1
        assert kwargs["causal"] is causal
        return packed(*args, **kwargs)

    monkeypatch.setattr(core, "_op", lambda *a, **kw: pytest.fail("unexpected plain fallback"))
    monkeypatch.setattr(core, "_paged_op", dispatch)

    def rand(n, h):
        return torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16)

    q, k, v, dy = (
        rand(sum(qs), heads),
        rand(sum(ks), kv_heads),
        rand(sum(ks), kv_heads),
        rand(sum(qs), heads),
    )

    def evaluate(a, b, c, grad, lq, lk):
        inputs = tuple(t.detach().requires_grad_() for t in (a, b, c))
        result = core.forward_packed_with_lse(*inputs, q_lengths=lq, kv_lengths=lk, causal=causal)
        assert f"pack_gqa={gqa}" in packed_kernel_id(result)
        assert "length_floor=257" in packed_kernel_id(result)
        return (
            result.out.detach(),
            result.lse.detach().T,
            *torch.autograd.grad(result.out, inputs, grad),
        )

    def exact(values):
        for x, y in zip(expected, values, strict=True):
            assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))

    expected = evaluate(q, k, v, dy, qs, ks)
    for _ in range(4):
        exact(evaluate(q, k, v, dy, qs, ks))
    samples = list(zip(q.split(qs), k.split(ks), v.split(ks), dy.split(qs), strict=True))
    singles = [evaluate(a, b, c, g, (len(a),), (len(b),)) for a, b, c, g in samples]
    exact(tuple(torch.cat(parts) for parts in zip(*singles, strict=True)))
    assert calls == [len(qs)] * 5 + [1] * len(qs)
    if causal or qs == _SHORT_MIX:
        return
    # Some implementations agree even on this control. The dispatch checks
    # above must still catch a wrong entry point or a missing explicit flag.
    if gqa:

        def boundaries(ns):
            return torch.tensor([0, *ns], device=q.device, dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )

        other = packed(
            q,
            k,
            v,
            cu_seqlens_q=boundaries(qs),
            cu_seqlens_k=boundaries(ks),
            max_seqlen_q=max(qs),
            max_seqlen_k=max(ks),
            pack_gqa=False,
            causal=False,
            deterministic=True,
            num_splits=1,
            return_lse=True,
        )[0]
    else:
        other = torch.cat(
            [
                plain(
                    a[None],
                    b[None],
                    c[None],
                    pack_gqa=False,
                    causal=False,
                    deterministic=True,
                    num_splits=1,
                    return_lse=True,
                )[0][0]
                for a, b, c, _ in samples
            ]
        )
    changed = (expected[0].view(torch.int16) != other.view(torch.int16)).count_nonzero().item()
    print(f"control {heads}/{kv_heads} changed={changed}/{other.numel()}")


def test_reject_auto_backward_fold(monkeypatch):
    import sys
    from types import SimpleNamespace

    def getter():
        return None

    api = SimpleNamespace(utils=SimpleNamespace(_get_bwd_pack_gqa_override=getter))
    monkeypatch.setitem(sys.modules, "test_packed_api", api)
    with pytest.raises(StrictFlashAttentionUnavailable, match="FLASH_ATTENTION_BWD_PACK_GQA"):
        StrictFlashAttention4Core._packed_backward_fold("test_packed_api")


@pytest.mark.cuda_only
def test_prefix_gradients_and_stored_keys():
    core = require_packed_core(gqa=True)

    def call(batch):
        q, k, v, pk, pv = zip(*batch, strict=True)
        return core.forward_packed_with_lse(
            torch.cat(q),
            torch.cat([x for pair in zip(pk, k, strict=True) for x in pair]),
            torch.cat([x for pair in zip(pv, v, strict=True) for x in pair]),
            q_lengths=tuple(map(len, q)),
            kv_lengths=tuple(len(a) + len(b) for a, b in zip(pk, k, strict=True)),
            causal=False,
        ).out

    check_packed(call, heads=4, kv_heads=2, lengths=(287, 351), prefix=(17, 61))


def test_missing_cute_provider_skips_gpu_cases(monkeypatch):
    from tests.backends.cuda import packed_checks

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(packed_checks, "find_spec", lambda module: None)
    with pytest.raises(pytest.skip.Exception, match="CuTe provider"):
        require_packed_core()


def test_packed_gqa_qualification_requires_backward_pin(monkeypatch):
    from types import SimpleNamespace

    from tests.backends.cuda import packed_checks

    def missing_pin(source):
        raise StrictFlashAttentionUnavailable("missing backward pin")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(packed_checks, "find_spec", lambda module: object())
    core = SimpleNamespace(api_source="test", _packed_backward_fold=missing_pin)
    monkeypatch.setattr(packed_checks, "StrictFlashAttention4Core", lambda: core)
    monkeypatch.delenv("RL_KERNEL_REQUIRE_PACKED_GQA", raising=False)
    with pytest.raises(pytest.skip.Exception, match="missing backward pin"):
        require_packed_core(gqa=True)
    monkeypatch.setenv("RL_KERNEL_REQUIRE_PACKED_GQA", "1")
    with pytest.raises(StrictFlashAttentionUnavailable, match="missing backward pin"):
        require_packed_core(gqa=True)
