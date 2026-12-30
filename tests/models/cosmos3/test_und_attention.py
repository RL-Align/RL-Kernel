# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import os
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.backends.cuda.attention.flash_attn import _FA4_API_SOURCES, StrictFlashAttention4Core
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.cosmos3.und_attention import und_causal_attention


def test_reject_bad_lengths():
    q = torch.empty(1, 2, 16, 128, dtype=torch.bfloat16)
    k = q[:, :, :8]
    for lengths in ((), (3,), (0,), (True,), (1, 2)):
        with pytest.raises(ValueError, match="lengths"):
            und_causal_attention(None, q, k, k, und_lengths=lengths, gen_k=k)


def _check_override(kernel_id):
    requested = os.getenv("FLASH_ATTENTION_BWD_PACK_GQA")
    if requested in (None, ""):
        assert "/bwd_pack_gqa_override=" in kernel_id
        return
    expected = None if requested == "auto" else int(requested)
    assert f"/bwd_pack_gqa_override={expected}/" in kernel_id


def test_explicit_override_readback(monkeypatch):
    monkeypatch.setenv("FLASH_ATTENTION_BWD_PACK_GQA", "0")
    _check_override("fa4/bwd_pack_gqa_override=0/num_splits=1")
    for value in ("unknown", "backend", "1", "00", "None"):
        with pytest.raises(AssertionError):
            _check_override(f"fa4/bwd_pack_gqa_override={value}/num_splits=1")
    monkeypatch.setenv("FLASH_ATTENTION_BWD_PACK_GQA", "auto")
    _check_override("fa4/bwd_pack_gqa_override=None/num_splits=1")


def test_readback_provider(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    info = {
        "fa_api_source": 42,
        "fa_package_version": "test",
        "strict_schedule": "test",
        "num_splits": 1,
        "deterministic_backward": True,
    }
    q = torch.empty(1, 2, 16, 128, dtype=torch.bfloat16)
    k = q[:, :, :8]
    core = Mock()
    core.forward_bshd_with_lse.return_value = SimpleNamespace(out=q, provenance=info)
    records = []

    def run():
        und_causal_attention(
            core,
            q,
            k,
            k,
            und_lengths=(2,),
            gen_k=k,
            readback=lambda **kwargs: records.append(kwargs),
        )

    with pytest.raises(TypeError, match="API source"):
        run()
    info["fa_api_source"] = "math"  # No provider-specific getter.
    run()
    assert "/bwd_pack_gqa_override=unknown/" in records[0]["kernel_id"]
    monkeypatch.setenv("FLASH_ATTENTION_BWD_PACK_GQA", "0")
    with pytest.raises(AssertionError):
        _check_override(records[0]["kernel_id"])


def _bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _reference(inputs, dy, *, omit_key=False):
    leaves = [t.detach().double().requires_grad_() for t in inputs]
    q, k, v = [x.transpose(1, 2) for x in leaves]
    scores = q @ k.repeat_interleave(2, 1).transpose(-1, -2) / 128**0.5
    future = torch.ones_like(scores, dtype=torch.bool).triu(1)
    if omit_key:
        future[..., 1] = True
    out = (
        scores.masked_fill(future, -torch.inf).softmax(-1) @ v.repeat_interleave(2, 1)
    ).transpose(1, 2)
    return (out, *torch.autograd.grad(out, leaves, dy.double()))


def _gradient_errors(inputs, grad, actual, refs, seed):
    q, k, v = [t.detach().requires_grad_() for t in inputs]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        flash = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2).repeat_interleave(2, 1),
            v.transpose(1, 2).repeat_interleave(2, 1),
            is_causal=True,
        ).transpose(1, 2)
    baseline = torch.autograd.grad(flash, (q, k, v), grad)
    wrong = _reference(inputs, grad, omit_key=True)[1:]
    tol = resolve_tolerance(
        load_contract(), judgment="gradient_accuracy", op_class="attention", dtype="bfloat16"
    )
    errors = []
    for name, gradients in (("FA4", actual), ("flash", baseline), ("missing key", wrong)):
        row = []
        for label, x, ref in zip(("dQ", "dK", "dV"), gradients, refs, strict=True):
            diff = (x.double() - ref).abs()
            if name != "missing key":
                misses = diff > tol.atol + tol.rtol * ref.abs()
                if misses.any():
                    print(
                        "WS1",
                        name,
                        q.size(1),
                        seed,
                        label,
                        misses.nonzero().tolist(),
                        diff[misses].tolist(),
                    )
            row.append(
                torch.stack((diff.norm() / ref.norm(), diff.max() / ref.square().mean().sqrt()))
            )
        errors.append(torch.stack(row))
    return torch.stack(errors)


def _check(core, samples, seeds=None):
    errors = []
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
        _check_override(records[0]["kernel_id"])
        return (out, *torch.autograd.grad(out, leaves, dy))

    def pad(t):
        return torch.nn.functional.pad(
            t, (0, 0, 0, 0, 0, max(ns) + 7 - t.size(1)), value=float("nan")
        )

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
        for x, y, z in zip(alone, repeat, mixed, strict=True):
            assert torch.isfinite(z).all()
            _bits(x, y)
            _bits(x, z[i : i + 1, :n])
            assert not z[i, n:].count_nonzero()
        if seeds is not None:
            refs = _reference(inputs, grad)
            errors.append(_gradient_errors(inputs, grad, alone[1:], refs[1:], seeds[i]))
            tol = resolve_tolerance(
                load_contract(),
                judgment="forward_accuracy",
                op_class="attention",
                dtype="bfloat16",
            )
            torch.testing.assert_close(alone[0].double(), refs[0], atol=tol.atol, rtol=tol.rtol)
        wrong = core.forward_bshd_with_lse(*inputs, causal=False).out
        assert not torch.equal(wrong, alone[0])
    return errors


def _check_peaks(errors):
    # RFC #1476 row 11 compares maxima over the entire fixed set, separately
    # for dQ/dK/dV and for relative L2 and maximum error over reference RMS.
    data = torch.stack(errors)
    assert torch.isfinite(data).all()
    fa, flash, _ = data.amax(0)
    print("FA4 and flash peaks", fa, flash, "ratio", fa / flash)
    assert (fa <= 2 * flash).all()
    assert (data[:, 2] > 2 * flash).any(-1).any(-1).all()


@pytest.fixture
def core():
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
    return StrictFlashAttention4Core()


@pytest.mark.cuda_only
def test_long_padded_batch(core):
    # Long prefixes exercise a different backward GQA schedule than Edge prompts.
    torch.manual_seed(17)
    samples = [
        [torch.randn(1, n, heads, 128, device="cuda", dtype=torch.bfloat16) for heads in (16, 8, 8)]
        for n in (1024, 17, 700, 513)
    ]
    _check(core, samples)


@pytest.mark.cuda_only
@pytest.mark.parametrize("v_scale", [1.5, 2.0, None], ids=["synthetic", "stress", "native"])
def test_edge(core, v_scale):
    cases = json.loads(
        (Path(__file__).resolve().parents[3] / "rl_engine/models/cosmos3/edge_t2i.json").read_text()
    )["cases"]
    lengths = tuple(len(case["token_ids"]) for case in cases)
    assert lengths == (43, 49, 56, 67)
    errors = []
    # Keep the original four seed/length pairs and their padded upstream
    # gradient, then rotate the seeds so every length sees all four seeds.
    seeds = (17, 42, 73, 1337)
    for offset in range(4):
        batch_seeds = seeds[offset:] + seeds[:offset]
        samples = []
        for seed, n in zip(batch_seeds, lengths, strict=True):
            torch.manual_seed(seed)
            if v_scale is None:
                samples.append(_native_inputs(n))
            else:
                samples.append(
                    [
                        torch.randn(1, n, h, 128, device="cuda", dtype=torch.bfloat16) * scale
                        for h, scale in ((16, 1.5), (8, 1.5), (8, v_scale))
                    ]
                )
        errors.extend(_check(core, samples, batch_seeds))
    assert len(errors) == 16
    _check_peaks(errors)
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
