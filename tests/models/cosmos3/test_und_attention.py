# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import os
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch

from rl_engine.backends.cuda.attention.flash_attn import _FA4_API_SOURCES, StrictFlashAttention4Core
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.cosmos3.und_attention import und_causal_attention


def test_reject_bad_lengths():
    q = torch.empty(1, 2, 16, 128, dtype=torch.bfloat16)
    k = q[:, :, :8]
    for lengths in ((), (3,), (0,), (True,), (1, 2)):
        with pytest.raises(ValueError, match="lengths"):
            und_causal_attention(None, q, k, k, und_lengths=lengths, gen_k=k)


def _bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _reference(inputs, dy):
    leaves = [t.detach().double().requires_grad_() for t in inputs]
    q, k, v = [x.transpose(1, 2) for x in leaves]
    scores = q @ k.repeat_interleave(2, 1).transpose(-1, -2) / 128**0.5
    future = torch.ones_like(scores, dtype=torch.bool).triu(1)
    out = (
        scores.masked_fill(future, -torch.inf).softmax(-1) @ v.repeat_interleave(2, 1)
    ).transpose(1, 2)
    return (out, *torch.autograd.grad(out, leaves, dy.double()))


def _check(core, samples):
    ns = tuple(row[0].size(1) for row in samples)

    def run(inputs, lengths, dy):
        leaves = [x.detach().requires_grad_() for x in inputs]
        gen_k = leaves[1].detach().clone().neg()
        saved = gen_k.clone(), leaves[2].detach().clone()
        records = []
        out, keys, values = und_causal_attention(
            core,
            *leaves,
            und_lengths=lengths,
            gen_k=gen_k,
            readback=lambda **kwargs: records.append(kwargs),
        )
        assert keys is gen_k and values is leaves[2]
        _bits(keys, saved[0])
        _bits(values, saved[1])
        assert records[0]["operator"] == "text_attention"
        assert "flash_attn_func" in records[0]["kernel_id"]
        assert "/bwd_pack_gqa_override=" in records[0]["kernel_id"]
        return (out, *torch.autograd.grad(out, leaves, dy))

    def pad(t):
        return torch.nn.functional.pad(t, (0, 0, 0, 0, 0, max(ns) + 7 - t.size(1)), value=100)

    padded = [torch.cat([pad(x) for x in group]) for group in zip(*samples, strict=True)]
    dy = torch.randn_like(padded[0])
    mixed = run(padded, ns, dy)
    # Rollout uses inference tensors and the same padded layout as training.
    with torch.inference_mode():
        q, k, v = (t.clone() for t in padded)
        gen_k = -k
        rollout, keys, values = und_causal_attention(core, q, k, v, und_lengths=ns, gen_k=gen_k)
        _bits(rollout, mixed[0])
        assert keys is gen_k and values is v
        _bits(keys, -padded[1])
        _bits(values, padded[2])
    for i, (inputs, n) in enumerate(zip(samples, ns, strict=True)):
        grad = dy[i : i + 1, :n].contiguous()
        alone = run(inputs, (n,), grad)
        repeat = run(inputs, (n,), grad)
        for j, (x, y, z, ref) in enumerate(
            zip(alone, repeat, mixed, _reference(inputs, grad), strict=True)
        ):
            _bits(x, y)
            _bits(x, z[i : i + 1, :n])
            assert not z[i, n:].count_nonzero()
            tol = resolve_tolerance(
                load_contract(),
                judgment="gradient_accuracy" if j else "forward_accuracy",
                op_class="attention",
                dtype="bfloat16",
            )
            torch.testing.assert_close(x.double(), ref, atol=tol.atol, rtol=tol.rtol)
        wrong = core.forward_bshd_with_lse(*inputs, causal=False).out
        assert not torch.equal(wrong, alone[0])


@pytest.mark.cuda_only
@pytest.mark.parametrize("native", [False, True])
def test_edge(native):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    for provider in _FA4_API_SOURCES:
        try:
            if find_spec(provider) is not None:
                break
        except ModuleNotFoundError as exc:
            if not provider.startswith(f"{exc.name}."):
                raise
    else:
        pytest.skip("FA4 provider required")
    core = StrictFlashAttention4Core()
    cases = json.loads(
        (Path(__file__).resolve().parents[3] / "rl_engine/models/cosmos3/edge_t2i.json").read_text()
    )["cases"]
    samples = []
    for case in cases:
        torch.manual_seed(case["seed"])
        n = len(case["token_ids"])
        if native:
            samples.append(_native_inputs(n))
        else:
            # Keep the larger V case reproducible for FA4 backward diagnostics.
            v_scale = 2.0 if os.environ.get("COSMOS3_UND_STRESS") == "1" else 1.5
            samples.append(
                [
                    torch.randn(1, n, h, 128, device="cuda", dtype=torch.bfloat16) * scale
                    for h, scale in ((16, 1.5), (8, 1.5), (8, v_scale))
                ]
            )
    _check(core, samples)
    with torch.inference_mode():
        q, k, v = samples[0]
        _, keys, values = und_causal_attention(core, q, k, v, und_lengths=(q.size(1),), gen_k=k)
        assert keys is k and values is v


@torch.no_grad()
def _native_inputs(n):
    from unittest.mock import patch

    native = pytest.importorskip("diffusers.models.transformers.transformer_cosmos3")

    module = native.Cosmos3PackedMoTAttention(
        2048,
        128,
        16,
        8,
        False,
        1e-5,
        qk_norm_for_text=False,
        use_und_k_norm_for_gen=True,
        norm_type="nemotron_rms_norm",
    ).to("cuda", torch.bfloat16)
    rope = native.Cosmos3VLTextRotaryEmbedding(128, 1e8, (24, 20, 20))
    hidden = torch.randn(n, 2048, device="cuda", dtype=torch.bfloat16)
    cos, sin = rope(torch.arange(n, device="cuda")[None], hidden.device, hidden.dtype)
    captured = []

    class StopAtCall(Exception):
        pass

    def capture(q, k, v, **kw):
        assert kw["is_causal"] and kw["enable_gqa"]
        captured.extend((q, k, v))
        raise StopAtCall

    with patch.object(native, "dispatch_attention_fn", capture):
        try:
            module(hidden, hidden[:1], (cos[0], sin[0], cos[0, :1], sin[0, :1]))
        except StopAtCall:
            pass
    assert len(captured) == 3
    return captured
