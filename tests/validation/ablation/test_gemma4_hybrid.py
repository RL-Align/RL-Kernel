# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json

import pytest
import torch

from rl_engine.models.gemma.gemma4_operator_trace import FULL_ATTENTION, SLIDING_ATTENTION
from rl_engine.reference.attention.stateful_kv import StatefulKVCache
from rl_engine.validation.ablation.gemma4_hybrid import (
    _attention,
    run_hybrid_kv_cache_ablation,
    run_hybrid_layer_type_ablation,
)

from . import test_gemma4_overlay

gemma_device = test_gemma4_overlay.device


def _prefix(device, layer, length, dtype=torch.bfloat16):
    heads, dim = (4, 512) if layer % 6 == 5 else (16, 256)
    q = torch.zeros(32, dim, dtype=dtype, device=device)
    k = torch.zeros(length, heads, dim, dtype=dtype, device=device)
    return q, k, torch.zeros_like(k)


@pytest.mark.parametrize("layer", [4, 5])
@pytest.mark.parametrize("length", [1024, 1025])
def test_hybrid_tail_switch(gemma_device, layer, length):
    q, k, v = _prefix(gemma_device, layer, length)
    v[0, :, 0] = 1
    result = run_hybrid_layer_type_ablation(q, k, v, layer_index=layer)
    assert result["layer_type"] == (SLIDING_ATTENTION if layer == 4 else FULL_ATTENTION)
    assert result["injected_layer_type"] != result["layer_type"]
    gate = result["arms"]["wrong_layer_geometry"]
    assert gate["probe"]["task"] == "ablation_hybrid_layer_type"
    assert gate["probe"]["row"] == "A4" and gate["rejected"]
    assert gate["captured_kv_shape"] == list(k.shape[1:])
    assert gate["injected_kv_shape"] == ([4, 512] if layer == 4 else [16, 256])
    assert "mismatches" not in gate
    arm = result["arms"]["sliding_vs_full_attention"]
    assert arm["probe"]["task"] == "ablation_hybrid_layer_type"
    drift = length - 1024
    assert arm["probe"]["row"] == "A3"
    assert arm["first_drift"] == ("allowed" if drift else None)
    assert arm["mismatches"] == {"allowed": drift, "lse": 32 * drift, "output": 32 * drift}
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("layer", [0, 59])
def test_hybrid_cache_wrap(gemma_device, layer):
    q, k, v = _prefix(gemma_device, layer, 1025)
    k[0, :, 0], k[-1, :, 0] = 1, 2
    v[0, :, 0], v[-1, :, 0] = 1, 3
    before = [x.clone() for x in (q, k, v)]
    result = run_hybrid_kv_cache_ablation(q, k, v, layer_index=layer, prefill_chunk_size=257)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert all(torch.equal(a, b) for a, b in zip(before, (q, k, v), strict=True))
    sliding = layer == 0
    assert result["active_tokens"] == (1024 if sliding else 1025)
    arms = result["arms"]
    assert all(a["probe"]["task"] == "ablation_hybrid_kv_cache" for a in arms.values())
    tail = arms["cache_prefill_decode_tail"]
    assert tail["probe"]["row"] == "C2" and tail["control_passed"]
    assert all(n == 0 for n in tail["mismatches"].values())
    layout = arms["sliding_vs_full_cache_layout"]
    assert layout["probe"]["row"] == "A5" and layout["first_drift"] == "position"
    # Sliding rotates the retained suffix. A full cache misread as a ring
    # aliases position 1024 to 0, changing exactly one value per query head.
    assert layout["mismatches"] == {
        "position": 1024 if sliding else 1,
        "key": 32 if sliding else 4,
        "value": 32 if sliding else 4,
        "lse": 0,
        "output": 0 if sliding else 32,
    }


@pytest.mark.parametrize("layer", [4, 5])
@pytest.mark.parametrize("length", [2048, 2049])
def test_hybrid_second_wrap_identical_content(gemma_device, layer, length):
    # Equal contents conceal a bad read unless we also compare position tags.
    q, k, v = _prefix(gemma_device, layer, length)
    result = run_hybrid_kv_cache_ablation(
        q, k, v, layer_index=layer, block_size=127, prefill_chunk_size=511
    )
    assert result["arms"]["cache_prefill_decode_tail"]["control_passed"]
    count = (0 if length == 2048 else 1024) if layer == 4 else length - 1024
    layout = result["arms"]["sliding_vs_full_cache_layout"]
    assert layout["mismatches"] == {
        "position": count,
        "key": 0,
        "value": 0,
        "lse": 0,
        "output": 0,
    }


@pytest.mark.parametrize("layer", [4, 5])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_hybrid_cache_reduction_order(gemma_device, layer, dtype):
    q, k, v = _prefix(gemma_device, layer, 4, dtype)
    # In FP32 the tiny final addend survives a left fold but is rounded
    # away both in the last pair and at the start of a right fold.
    v[0, :, 0], v[2, :, 0], v[3, :, 0] = 2**15, -(2**15), 2**-11
    result = run_hybrid_kv_cache_ablation(q, k, v, layer_index=layer, block_size=1)
    arms = result["arms"]
    assert arms["cache_prefill_decode_tail"]["control_passed"]
    assert arms["sliding_vs_full_cache_layout"]["first_drift"] is None
    for name in ("cache_block_plan", "cache_merge_order"):
        assert arms[name]["probe"]["row"] == "A7"
        assert arms[name]["first_drift"] == "output"
        assert arms[name]["mismatches"] == {"lse": 0, "output": 32}
    assert _attention(q, k, v, 1)["output"][0, 0].item() == 2**-13


@pytest.mark.parametrize("changed", ["cache_block_plan", "cache_merge_order"])
def test_hybrid_block_plan_and_merge_are_independent(gemma_device, changed):
    q, k, v = _prefix(gemma_device, 5, 4)
    # Re-pairing and reversing give distinguishable FP32 cancellation signatures.
    big, small = 2**15, 2**-11
    data = [small, big, -big, small] if changed == "cache_block_plan" else [big, -big, small, small]
    v[:, :, 0] = torch.tensor(data, dtype=v.dtype, device=v.device)[:, None]
    arms = run_hybrid_kv_cache_ablation(q, k, v, layer_index=5, block_size=1)["arms"]
    assert {name for name, arm in arms.items() if arm["first_drift"]} == {changed}


def test_hybrid_mask_excludes_large_score_and_merge_rescales(gemma_device):
    q, k, v = _prefix(gemma_device, 4, 1025)
    q[:, 0] = 1
    k[0, :, 0], k[-1, :, 0] = 1024, 512
    v[0, :, 0], v[-1, :, 0] = 2, -1
    arm = run_hybrid_layer_type_ablation(q, k, v, layer_index=4)["arms"][
        "sliding_vs_full_attention"
    ]
    assert arm["mismatches"] == {"allowed": 1, "lse": 32, "output": 32}
    for reverse in (False, True):
        row = _attention(q, k, v, 127, reverse=reverse)
        assert bool((row["lse"] == 1024).all())
        assert bool((row["output"][:, 0] == 2).all())


@pytest.mark.parametrize("layer", [4, 5])
def test_hybrid_gqa_against_dense_oracle(gemma_device, layer):
    # Compare unequal block sizes and non-contiguous inputs with dense,
    # double-precision attention and explicit per-query KV head expansion.
    q, k, v = _prefix("cpu", layer, 13)
    rng = torch.Generator().manual_seed(415)
    for x in (q, k, v):
        x.copy_(torch.randn(x.shape, generator=rng) * 0.25)
    group = 32 // k.size(1)
    keys = k.double().repeat_interleave(group, dim=1)
    values = v.double().repeat_interleave(group, dim=1)
    scores = (q.double() * keys).sum(dim=-1)
    expected = (scores.softmax(dim=0).unsqueeze(-1) * values).sum(dim=0)
    q, k, v = (x.to(gemma_device) for x in (q, k, v))
    k = k.transpose(0, 1).contiguous().transpose(0, 1)
    for reverse in (False, True):
        result = _attention(q, k, v, 5, reverse=reverse)
        torch.testing.assert_close(result["output"].cpu(), expected.float(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(result["lse"].cpu(), scores.logsumexp(0).float())
    arms = run_hybrid_kv_cache_ablation(
        q, k, v, layer_index=layer, block_size=5, prefill_chunk_size=5
    )["arms"]
    assert arms["cache_prefill_decode_tail"]["control_passed"]
    assert arms["sliding_vs_full_cache_layout"]["first_drift"] is None


def test_hybrid_corrupt_decode_fails_control(gemma_device, monkeypatch):
    q, k, v = _prefix(gemma_device, 5, 7)
    original = StatefulKVCache.write
    chunks = []

    def corrupt(self, key, value):
        chunks.append(key.size(2))
        original(self, key, value)
        if len(chunks) == 3:
            self.v[0, 0, 0, -1, 0] = 1

    monkeypatch.setattr(StatefulKVCache, "write", corrupt)
    arms = run_hybrid_kv_cache_ablation(q, k, v, layer_index=5, prefill_chunk_size=3)["arms"]
    assert chunks == [3, 3, 1]
    control = arms["cache_prefill_decode_tail"]
    assert control["control_passed"] is False
    assert control["first_drift"] == "value"
    assert control["mismatches"] == {"position": 0, "key": 0, "value": 1, "lse": 0, "output": 8}
    # Both layout readers see the same corruption. Only the C2 control compares
    # that cache with the direct input.
    assert all(a["first_drift"] is None for a in arms.values() if a is not control)


@pytest.mark.parametrize("probe", [run_hybrid_layer_type_ablation, run_hybrid_kv_cache_ablation])
def test_hybrid_rejects_incomparable_captures(probe):
    q, k, v = _prefix("cpu", 4, 2)
    for layer in (-1, 60, True):
        with pytest.raises(ValueError, match="layer_index"):
            probe(q, k, v, layer_index=layer)
    for foreign in (3, 5, True, 4.0):
        with pytest.raises(ValueError, match="A4"):
            probe(q, k, v, layer_index=4, captured_layer_index=foreign)
    with pytest.raises(ValueError, match="wrong_layer_geometry"):
        probe(q, k, v, layer_index=5)
    for bad in ((q[:16], k, v), (q, k[:, :4], v[:, :4]), (q, k, v[:1])):
        with pytest.raises(ValueError, match="wrong_layer_geometry"):
            probe(*bad, layer_index=4)
    with pytest.raises(ValueError, match="device and dtype"):
        probe(q, k, v.float(), layer_index=4)
    with pytest.raises(ValueError, match="finite"):
        probe(q, k, v.fill_(torch.inf), layer_index=4)
    for invalid in (q.flatten(), q[:, :0], q.long(), q.to("meta")):
        with pytest.raises(ValueError, match="rank-2"):
            probe(invalid, k, v, layer_index=4)


def test_hybrid_rejects_invalid_plans():
    q, k, v = _prefix("cpu", 0, 2)
    for field in ("block_size", "prefill_chunk_size"):
        for invalid in (True, -1, 0, 1.5):
            with pytest.raises(ValueError, match=field):
                run_hybrid_kv_cache_ablation(q, k, v, layer_index=0, **{field: invalid})
    with pytest.raises(ValueError, match="two tokens"):
        run_hybrid_kv_cache_ablation(q, k[:1], v[:1], layer_index=0)
