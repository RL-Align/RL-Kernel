# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 29: full 93-layer chain helpers (CPU) and Blackwell strict operators (CUDA).

The full-checkpoint cells themselves run under torchrun on two 8-GPU nodes
(``benchmarks/kimi_k31_full93_chain.py``); these tests pin the pieces they rely on.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

from rl_engine.validation.k31_chain.config import DIMS, layer_schedule
from rl_engine.validation.k31_full93 import checkpoint as ck
from rl_engine.validation.k31_full93.cells import fixture_from_ids, random_requests, row_mask
from rl_engine.validation.k31_full93.ops import canonical_k_chunks, fixed_tree
from rl_engine.validation.k31_full93.weights import EXPERT_SHAPE, dequant_mxfp4

# --------------------------------------------------------------------------- CPU


def test_schedule_is_69_kda_24_dsa():
    s = layer_schedule(ck.NUM_LAYERS)
    assert s.count("kda") == 69 and s.count("dsa") == 24
    assert [i for i, k in enumerate(s) if k == "dsa"][:3] == [3, 7, 11]


@pytest.mark.parametrize("stages", [1, 2, 8, 12, 16, 24, 93])
def test_plan_stages_contiguous_and_optimal(stages):
    gen = torch.Generator().manual_seed(stages)
    lb = (torch.randint(10, 20, (ck.NUM_LAYERS,), generator=gen) * 1000).tolist()
    plan = ck.plan_stages(lb, stages, first_extra=7000, last_extra=9000)
    assert len(plan) == stages and plan[0][0] == 0 and plan[-1][1] == ck.NUM_LAYERS
    assert all(a < b for a, b in plan)
    assert all(b == c for (_, b), (c, _) in zip(plan, plan[1:]))
    sb = ck.stage_bytes(plan, lb, first_extra=7000, last_extra=9000)
    # no contiguous split can beat the max: brute-force lower bound by the greedy at max - 1
    cost = list(lb)
    cost[0] += 7000
    cost[-1] += 9000
    cap = max(sb) - 1
    parts, acc = 1, 0
    for c in cost:
        if c > cap:
            parts = stages + 1
            break
        if acc + c > cap:
            parts, acc = parts + 1, 0
        acc += c
    assert parts > stages


def test_plan_stages_rejects_too_many_stages():
    with pytest.raises(ValueError):
        ck.plan_stages([1] * 4, 5)


def test_canonical_k_chunks_matches_item31():
    assert canonical_k_chunks(DIMS.hidden) == 1
    assert canonical_k_chunks(DIMS.dense_inter) == 2  # 33792 > 32768 TMA tree limit
    assert canonical_k_chunks(DIMS.heads * DIMS.head_dim) == 1
    with pytest.raises(ValueError):
        canonical_k_chunks(32768 * 16)


def test_fixed_tree_order():
    parts = [torch.tensor([1.0, 3.0], dtype=torch.bfloat16) * (i + 1) for i in range(4)]
    want = ((parts[0].float() + parts[1].float()).bfloat16().float()
            + (parts[2].float() + parts[3].float()).bfloat16().float()).bfloat16()  # fmt: skip
    assert torch.equal(fixed_tree(parts), want)


def test_dequant_mxfp4_matches_mx_dequantize():
    from rl_engine.moe.mx_format import MXTensor, mx_dequantize

    gen = torch.Generator().manual_seed(3)
    for w in ("w1", "w2"):
        rows, cols = EXPERT_SHAPE[w]
        rows = 64  # a row block is enough: rows are independent
        packed = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen)
        scale = torch.randint(90, 160, (rows, cols // 32), dtype=torch.uint8, generator=gen)
        got = dequant_mxfp4(packed, scale, (rows, cols))
        want = mx_dequantize(MXTensor(packed, scale, "e2m1", (rows, cols))).to(torch.bfloat16)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_fixture_from_ids_and_masks():
    reqs = random_requests([5, 3], DIMS.vocab, seed=1)
    fx = fixture_from_ids(reqs, "cpu")
    assert fx.lengths == (5, 3) and fx.cu == [0, 5, 8]
    assert torch.equal(fx.targets[0], torch.tensor(reqs[0][1:]))
    m = row_mask(fx, [1], "cpu")
    assert m.tolist() == [False] * 5 + [True] * 3
    with pytest.raises(ValueError):
        fixture_from_ids([[1]], "cpu")


def test_shards_for_layers_selects_embedding_and_head():
    wm = {
        ck.EMBED: "a",
        ck.LM_HEAD: "z",
        ck.TEXT_PREFIX + "norm.weight": "z",
        ck.TEXT_PREFIX + "layers.0.input_layernorm.weight": "a",
        ck.TEXT_PREFIX + "layers.1.input_layernorm.weight": "b",
        ck.TEXT_PREFIX + "layers.92.input_layernorm.weight": "y",
    }
    assert ck.shards_for_layers(wm, 0, 1) == ["a"]
    assert ck.shards_for_layers(wm, 1, 2) == ["b"]
    assert ck.shards_for_layers(wm, 92, 93) == ["y", "z"]
    assert ck.shards_for_layers(wm, 1, 2, head=True) == ["b", "z"]


def test_require_verified_fails_closed(tmp_path):
    pytest.importorskip("rl_engine.models.kimi_k31.checkpoint_identity")
    from rl_engine.models.kimi_k31.checkpoint_identity import (
        compute_manifest_digest,
        load_pinned_manifest,
    )

    m = load_pinned_manifest()
    rep = {
        "manifest_digest": compute_manifest_digest(m),
        "mode": "partial_shards",
        "all_shards_verified_locally": False,
        "verification_scope_summary": "partial",
        "verified_shards": [],
    }
    path = tmp_path / "rep.json"
    path.write_text(json.dumps(rep))
    with pytest.raises(ck.CheckpointError, match="not fully verified"):
        ck.require_verified(str(tmp_path), str(path))
    rep.update(mode="full", all_shards_verified_locally=True, verified_shards=sorted(m.shard_map))
    rep["manifest_digest"] = "0" * 64
    path.write_text(json.dumps(rep))
    with pytest.raises(ck.CheckpointError, match="another manifest"):
        ck.require_verified(str(tmp_path), str(path))
    rep["manifest_digest"] = compute_manifest_digest(m)
    path.write_text(json.dumps(rep))
    with pytest.raises(ck.CheckpointError, match="missing or resized"):
        ck.require_verified(str(tmp_path), str(path))


# --------------------------------------------------------------------------- CUDA


def _cuda_ext():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    if not _EXT_AVAILABLE or not hasattr(_C, "det_gemm_fwd_rhs_transposed"):
        pytest.skip("rl_engine._C with det_gemm required")
    return _C


@pytest.mark.parametrize("k", [DIMS.hidden, DIMS.dense_inter, DIMS.moe_inter])
def test_det_tree_linear_row_invariant(k):
    _cuda_ext()
    from rl_engine.validation.k31_full93.ops import det_tree_linear

    gen = torch.Generator(device="cuda").manual_seed(k)
    w = (torch.randn(384, k, device="cuda", generator=gen) * 0.02).bfloat16()
    x = torch.randn(257, k, device="cuda", generator=gen).bfloat16()
    full = det_tree_linear(x, w)
    for rows in ((0, 1), (5, 6), (3, 131), (200, 257)):
        part = det_tree_linear(x[rows[0] : rows[1]], w)
        assert torch.equal(part.view(torch.int16), full[rows[0] : rows[1]].view(torch.int16))


def test_indexer_logits_tree_packed_equals_history():
    _cuda_ext()
    from rl_engine.validation.k31_chain.ops import indexer_quantize_k, indexer_quantize_q
    from rl_engine.validation.k31_full93.ops import indexer_logits_tree

    gen = torch.Generator(device="cuda").manual_seed(7)
    lens = [37, 70]
    t = sum(lens)
    q = torch.randn(t, DIMS.idx_heads, DIMS.idx_dim, device="cuda", generator=gen)
    w = torch.randn(t, DIMS.idx_heads, device="cuda", generator=gen)
    k = torch.randn(t, DIMS.idx_dim, device="cuda", generator=gen)
    q8, w_eff = indexer_quantize_q(q, w)
    k8, ksc = indexer_quantize_k(k)
    ks = torch.tensor([0] * lens[0] + [lens[0]] * lens[1], dtype=torch.int32, device="cuda")
    ke = torch.cat([torch.arange(1, lens[0] + 1), torch.arange(lens[0] + 1, t + 1)]).int().cuda()
    packed = indexer_logits_tree(q8, w_eff, k8, ksc, ks, ke)
    # request 1 alone, as the rollout history reads it (keys re-based at 0), decode-style rows
    a = lens[0]
    for row_chunk in (1, 3, 8):
        hist = indexer_logits_tree(
            q8[a:], w_eff[a:], k8[a:], ksc[a:], ks[a:] - a, ke[a:] - a, row_chunk=row_chunk
        )
        for i in range(lens[1]):
            n = int(ke[a + i]) - a
            assert torch.equal(hist[i, :n], packed[a + i, a : a + n])
    # FP32 reference of the formula on the same payload
    ref = (
        torch.relu(torch.einsum("thd,sd->ths", q8.float(), k8.float()) * ksc[None, None])
        * w_eff[:, :, None]
    ).sum(1)
    valid = torch.isfinite(packed)
    assert torch.allclose(packed[valid], ref[valid], rtol=1e-5, atol=1e-5)


def test_selected_logp_tp1_row_invariant():
    _cuda_ext()
    from rl_engine.validation.k31_full93 import ops

    gen = torch.Generator(device="cuda").manual_seed(11)
    vocab = 64 * 128
    w = (torch.randn(vocab, DIMS.hidden, device="cuda", generator=gen) * 0.02).bfloat16()
    h = torch.randn(300, DIMS.hidden, device="cuda", generator=gen).bfloat16()
    tgt = torch.randint(0, vocab, (300,), device="cuda", generator=gen)
    old = ops.LOGP_ROW_CHUNK
    try:
        lp, lse = ops.selected_logp_tp1(h, w, tgt)
        ops.LOGP_ROW_CHUNK = 7
        lp2, lse2 = ops.selected_logp_tp1(h, w, tgt)
    finally:
        ops.LOGP_ROW_CHUNK = old
    assert torch.equal(lp.view(torch.int32), lp2.view(torch.int32))
    assert torch.equal(lse.view(torch.int32), lse2.view(torch.int32))
    ref = torch.log_softmax(ops.det_tree_linear(h, w).float(), -1).gather(1, tgt[:, None])[:, 0]
    assert torch.allclose(lp, ref, atol=1e-4)


@pytest.mark.skipif(
    not os.environ.get("K31_FULL_CKPT"), reason="set K31_FULL_CKPT to a verified full checkpoint"
)
def test_stage_weights_layer1_full_experts():
    _cuda_ext()
    from rl_engine.validation.k31_full93.weights import StageWeights

    w = StageWeights(os.environ["K31_FULL_CKPT"], 1, 2, end=ck.NUM_LAYERS)
    lw = w.layers[1]
    assert lw.mlp == "moe" and len(lw.packed) == DIMS.experts == len(lw.expert_ids)
    assert bool(lw.expert_mask.all())
    e = lw.expert(DIMS.experts - 1)
    assert tuple(e["w2"].shape) == EXPERT_SHAPE["w2"] and e["w2"].dtype == torch.bfloat16
