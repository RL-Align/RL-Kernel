# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""L1 Muse Glimmer model on the CPU reference backend: one token's bytes are the same in a
training pack, a prefill, a chunked prefill (across the 512-chunk and 2048-window edges, with
local eviction) and a decode step, in any batch composition, KV-cache grouping and autograd
mode. These compare the model with itself; ``test_l1_oracle.py`` checks what it computes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from rl_engine.models.muse_glimmer.model import (
    _LAYER_NAMES,
    TP1,
    MuseHidden,
    MuseModel,
    MuseWeights,
    TPContext,
    decoder_layer,
    embed,
)
from rl_engine.models.muse_glimmer.paged import MuseKVPool, MuseLayerKV, MuseStepKV, MuseStepLayout
from rl_engine.models.muse_glimmer.workload import (
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    MuseGlimmerWorkloadError,
)
from tests.models.muse_glimmer.l1_toy import (
    regroup_step,
    run_chunks,
    tokens,
    toy_model,
    vllm_style_groups,
)

VOCAB = 512


@pytest.fixture(scope="module")
def model4(tmp_path_factory):
    return toy_model(tmp_path_factory.mktemp("toy4") / "ckpt", layers=4)


@pytest.fixture(scope="module")
def model8(tmp_path_factory):
    return toy_model(tmp_path_factory.mktemp("toy8") / "ckpt", layers=8)


def _train(model, seqs):
    layout = MuseStepLayout.from_lens([len(s) for s in seqs])
    hidden = model.forward_train(torch.cat(seqs), layout)
    rows = layout.cu_seqlens.tolist()
    return [hidden[a:b] for a, b in zip(rows, rows[1:])]


def _logp(model, hidden, ids):
    return model.selected_logprob(hidden[:-1], ids[1:])


def test_train_prefill_chunked_decode_bitwise_across_window_edge(model4):
    n = 2600
    ids = tokens(n, VOCAB, seed=1)
    (train,) = _train(model4, [ids])
    # Whole prefill, then chunked prefill splitting 512 / 1024 / 2048 edges and decode steps
    # past the first local eviction (kv_origin 512 once a query reaches 2559).
    for chunks, origin in (
        ([n], 0),
        ([512, 1000, 600, 455, 1, 1, 1, 30], 512),
        ([2047, 1, 1, 520, 31], 512),
    ):
        pool = model4.new_kv_pool({"sliding_attention": 256, "full_attention": 256})
        pool.add("a")
        got = run_chunks(model4, pool, ["a"], {"a": ids}, [{"a": c} for c in chunks])["a"]
        assert torch.equal(got, train), chunks
        assert torch.equal(_logp(model4, got, ids), _logp(model4, train, ids)), chunks
        assert pool._seqs["a"].origin == origin, chunks


def test_batch_composition_invariance(model8):
    lens = {"a": 150, "b": 70, "c": 333}
    ids = {s: tokens(n, VOCAB, seed=i) for i, (s, n) in enumerate(lens.items())}
    alone = {s: _train(model8, [ids[s]])[0] for s in ids}
    packed = dict(zip("bac", _train(model8, [ids["b"], ids["a"], ids["c"]]), strict=True))
    for s in ids:
        assert torch.equal(packed[s], alone[s]), s
        assert torch.equal(_logp(model8, packed[s], ids[s]), _logp(model8, alone[s], ids[s]))
    # Mixed batches: different prefill splits, then decodes in varying company and order.
    pool = model8.new_kv_pool({"sliding_attention": 128, "full_attention": 128})
    for s in ids:
        pool.add(s)
    steps = [
        {"a": 100, "b": 64},
        {"c": 300, "a": 49},
        {"b": 5, "c": 32, "a": 1},
        {"c": 1, "b": 1},
    ]
    got = run_chunks(model8, pool, list(ids), ids, steps)
    for s in ids:
        assert torch.equal(got[s], alone[s]), s


def test_from_positions_segments_like_thd_packing(model8):
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 0, 1, 2, 0])
    layout = MuseStepLayout.from_positions(positions)
    assert layout.q_lens == (4, 2, 3, 1)
    assert layout.cu_seqlens.tolist() == [0, 4, 6, 9, 10]
    assert torch.equal(layout.positions, positions)
    ref = MuseStepLayout.from_lens([4, 2, 3, 1])
    ids = tokens(10, VOCAB, seed=3)
    assert torch.equal(model8.forward_train(ids, layout), model8.forward_train(ids, ref))
    for bad in ([1, 2, 3], [0, 1, 3], [0, 1, 1], [0, 2]):
        with pytest.raises(ValueError, match="segment"):
            MuseStepLayout.from_positions(torch.tensor(bad))
    with pytest.raises(ValueError):
        MuseStepLayout.from_positions(torch.tensor([0.0, 1.0]))


def test_paged_layout_is_not_a_training_layout(model8):
    layout = MuseStepLayout.from_lens([3], starts=[5])
    with pytest.raises(ValueError, match="whole sequences"):
        model8.forward_train(tokens(3, VOCAB, seed=0), layout)


def test_vllm_style_cache_groups_match_training(model8):
    """Several single-kind groups, each with its own table over permuted pages (vLLM's hybrid
    allocator), give the same bytes as one table per kind; so does a pre-opened layer list."""
    n, pages = 2700, 176
    ids = tokens(n, VOCAB, seed=4)
    (train,) = _train(model8, [ids])
    groups = vllm_style_groups(model8.config.layer_types)
    assert groups == ("sliding0", "sliding1", "sliding2", "full") * 2
    g = torch.Generator().manual_seed(0)
    perms = {group: torch.randperm(pages, generator=g) for group in set(groups)}
    pool = model8.new_kv_pool({SLIDING_ATTENTION: pages, FULL_ATTENTION: pages})
    pool.add("a")
    rows, start = [], 0
    for i, chunk in enumerate((700, 1400, 460, 1, 139)):  # evicts at 2560
        layout, step = pool.prepare(["a"], [chunk])
        feed = ids[start : start + chunk]
        grouped = regroup_step(step, groups, perms)
        if i % 2:
            rows.append(model8.forward_paged(feed, layout, grouped))
        else:
            with grouped.open(layout, backend="reference") as layer_kv:
                rows.append(model8.forward_paged(feed, layout, layer_kv))
        start += chunk
    assert pool._seqs["a"].origin == 512
    assert torch.equal(torch.cat(rows), train)


def test_step_kv_refuses_inconsistent_groups(model8):
    pool = model8.new_kv_pool({SLIDING_ATTENTION: 8, FULL_ATTENTION: 8})
    pool.add("a")
    layout, step = pool.prepare(["a"], [5])
    ids = tokens(5, VOCAB, seed=0)
    bad = {
        "mixes attention kinds": dict(layer_groups=("x",) * 8),
        "no block table": dict(layer_groups=vllm_style_groups(model8.config.layer_types)),
        "kv_origin is required": dict(kv_origin={}),
        "kv_origin is required for sliding groups and refused": dict(
            kv_origin={**step.kv_origin, FULL_ATTENTION: step.kv_origin[SLIDING_ATTENTION]}
        ),
    }
    for message, change in bad.items():
        broken = MuseStepKV(**{**step.__dict__, **change})
        with pytest.raises(ValueError, match=message):
            model8.forward_paged(ids, layout, broken)
    with step.open(layout, backend="reference") as layer_kv:
        with pytest.raises(ValueError, match="one MuseLayerKV per loaded layer"):
            model8.forward_paged(ids, layout, layer_kv[:-1])
        first = layer_kv[0]
        unopened = [MuseLayerKV(first.k_cache, first.v_cache, first.block_table, first.write_slots)]
        with pytest.raises(ValueError, match="open paged_attention_step"):
            model8.forward_paged(ids, layout, unopened + layer_kv[1:])


@pytest.mark.parametrize("kind", [SLIDING_ATTENTION, FULL_ATTENTION])
def test_pool_serves_one_kind_only(kind):
    """A pool for one attention kind allocates, evicts and builds a step for that kind alone
    (the per-layer benchmark's decode setup)."""
    pool = MuseKVPool([kind], kv_heads=2, pages={kind: 4 * (4096 // 16 + 2)})
    seqs = list(range(4))
    for s in seqs:
        pool.add(s)
    pool.prepare(seqs, [4095] * 4)
    layout, step = pool.prepare(seqs, [1] * 4)
    assert set(step.tables) == set(step.slots) == {kind}
    assert set(step.kv_origin) == ({kind} if kind == SLIDING_ATTENTION else set())
    if kind == SLIDING_ATTENTION:
        assert step.kv_origin[kind].tolist() == [2048] * 4  # (4095 - 2047) // 512 * 512
        assert step.tables[kind].shape == (4, (4096 - 2048) // 16)
    else:
        assert step.tables[kind].shape == (4, 4096 // 16)
    with step.open(layout, backend="reference") as layer_kv:
        assert len(layer_kv) == 1 and layer_kv[0].write_slots.shape == (4,)
    with pytest.raises(ValueError, match="no layer uses"):
        MuseKVPool([kind], kv_heads=2, pages={SLIDING_ATTENTION: 1, FULL_ATTENTION: 1})


def test_pool_prepare_is_all_or_nothing():
    kinds = [SLIDING_ATTENTION, FULL_ATTENTION]
    pool = MuseKVPool(kinds, kv_heads=2, pages={SLIDING_ATTENTION: 64, FULL_ATTENTION: 10})
    pool.add("a")
    pool.add("b")
    pool.prepare(["a"], [100])  # 7 full pages
    free = {k: list(v) for k, v in pool._free.items()}
    pages = {k: list(v) for k, v in pool._seqs["a"].pages.items()}
    with pytest.raises(RuntimeError, match="full_attention"):
        pool.prepare(["a", "b"], [10, 50])  # a fits, b does not
    assert pool._free == free and pool._seqs["a"].pages == pages
    assert (pool.length("a"), pool.length("b")) == (100, 0)
    # Pages a sequence frees by eviction in a step are available to that step.
    big = MuseKVPool([SLIDING_ATTENTION], kv_heads=2, pages={SLIDING_ATTENTION: 160})
    big.add("a")
    big.prepare(["a"], [2559])  # 160 pages
    big.prepare(["a"], [512])  # evicts 32 pages (origin 512), then needs 32 more
    assert big._seqs["a"].origin == 512 and len(big._free[SLIDING_ATTENTION]) == 0


def test_forward_train_is_the_same_with_and_without_autograd(model8):
    """verl's old-logprob pass runs under no_grad and the actor pass with grad: same bytes."""
    w = model8.weights
    ids = tokens(300, VOCAB, seed=6)
    layout = MuseStepLayout.from_lens([200, 99, 1])
    with torch.no_grad():
        want = model8.forward_train(ids, layout)
        want_logp = model8.selected_logprob(want, torch.roll(ids, -1))
    params = [w.lm_head, w.layers[0].q_proj, w.layers[5].mlp_up_proj]
    for recompute in (False, True):
        for p in params:
            p.requires_grad_(True)
        try:
            hidden = model8.forward_train(ids, layout, recompute=recompute)
            logp = model8.selected_logprob(hidden, torch.roll(ids, -1))
            assert hidden.requires_grad and logp.requires_grad
        finally:
            for p in params:
                p.requires_grad_(False)
        assert torch.equal(hidden.detach(), want) and torch.equal(logp.detach(), want_logp)


def test_recompute_matches_saved_activations(model8):
    w = model8.weights
    params = [w.lm_head, w.layers[0].q_proj, w.layers[3].mlp_down_proj, w.norm]
    ids = tokens(40, VOCAB, seed=5)
    layout = MuseStepLayout.from_lens([25, 15])
    results = []
    for recompute in (False, True):
        for p in params:
            p.requires_grad_(True)
            p.grad = None
        try:
            hidden = model8.forward_train(ids, layout, recompute=recompute)
            loss = model8.selected_logprob(hidden, torch.roll(ids, -1)).sum()
            grads = torch.autograd.grad(loss, params)
        finally:
            for p in params:
                p.requires_grad_(False)
        results.append((loss.detach(), [g.clone() for g in grads]))
    (l0, g0), (l1, g1) = results
    assert torch.equal(l0, l1)
    for a, b in zip(g0, g1, strict=True):
        assert torch.isfinite(a).all() and torch.equal(a, b)


def test_from_getter_equals_from_checkpoint(model8):
    w = model8.weights
    root = w.provenance["path"]
    index = json.loads((Path(root) / "model.safetensors.index.json").read_text())
    state = {}
    for shard in set(index["weight_map"].values()):
        state.update(load_file(str(Path(root) / shard)))
    got = MuseWeights.from_getter(state, w.config)
    assert torch.equal(got.embed_tokens, w.embed_tokens)
    assert torch.equal(got.lm_head, w.lm_head) and torch.equal(got.norm, w.norm)
    for a, b in zip(got.layers, w.layers, strict=True):
        for name in a.__dataclass_fields__:
            x, y = getattr(a, name), getattr(b, name)
            assert (x is None and y is None) or (
                not isinstance(x, torch.Tensor) and x == y or torch.equal(x, y)
            ), name
    assert got.layers[2].next_input_layernorm is got.layers[3].input_layernorm
    assert got.layers[-1].next_input_layernorm is None
    assert not got.closeout_eligible
    ids = tokens(20, VOCAB, seed=9)
    layout = MuseStepLayout.from_lens([20])
    other = MuseModel(got, backend="reference", rope_length=8192)
    assert torch.equal(other.forward_train(ids, layout), model8.forward_train(ids, layout))
    # The getter path fails closed too.
    with pytest.raises(MuseGlimmerWorkloadError, match="fused"):
        MuseWeights.from_getter({**state, "x.self_attn.qkv_proj.weight": w.norm}, w.config)
    bad = dict(state)
    name = "model.language_model.layers.1.self_attn.k_proj.weight"
    bad[name] = bad[name].float()
    with pytest.raises(MuseGlimmerWorkloadError, match="BF16"):
        MuseWeights.from_getter(bad, w.config)
    bad[name] = state[name][:-1]
    with pytest.raises(MuseGlimmerWorkloadError, match="shape"):
        MuseWeights.from_getter(bad, w.config)


def test_tp_context_seam(model8):
    with pytest.raises(ValueError, match="collective"):
        TPContext(world=2)
    with pytest.raises(ValueError, match="collective"):
        TPContext(collective=object())
    with pytest.raises(ValueError, match="rank"):
        TPContext(collective=object(), rank=2, world=2)
    tp2 = TPContext(collective=object(), rank=1, world=2)
    w = model8.weights
    x = MuseHidden(torch.zeros(1, w.config.hidden).bfloat16(), torch.zeros(1, w.config.hidden))
    layout = MuseStepLayout.from_lens([1])
    with pytest.raises(NotImplementedError, match="TP > 1"):
        decoder_layer(w.layers[0], x, layout, tp2, kernels=model8.kernels)
    with pytest.raises(TypeError, match="MuseLayerLora"):  # adapters: test_l1_lora.py
        decoder_layer(w.layers[0], x, layout, TP1, lora_i=object(), kernels=model8.kernels)


def test_tp2_load_shards_weights(model8):
    w = model8.weights
    tp = MuseWeights.from_checkpoint(
        w.provenance["path"], "1.0", fixture=True, tp=2, tp_rank=1, collective=object()
    )
    cfg = w.config
    layer, full = tp.layers[0], w.layers[0]
    assert torch.equal(layer.q_proj, full.q_proj[full.q_proj.shape[0] // 2 :])
    assert torch.equal(layer.k_proj, full.k_proj[cfg.head_dim :])  # one of two KV heads
    assert torch.equal(layer.o_proj, full.o_proj[:, full.o_proj.shape[1] // 2 :])
    assert torch.equal(layer.input_layernorm, full.input_layernorm)
    assert tp.lm_head.shape == (512, cfg.hidden)  # padded 1024-row vocabulary, half of it
    with pytest.raises(NotImplementedError, match="TP > 1"):
        embed(tp, torch.zeros(1, dtype=torch.long))
    # Engines whose parameters are already this rank's shards pass them as local shards.
    index = json.loads((Path(w.provenance["path"]) / "model.safetensors.index.json").read_text())
    logical = {}
    for shard in set(index["weight_map"].values()):
        logical.update(load_file(str(Path(w.provenance["path"]) / shard)))
    local = {
        "model.language_model.embed_tokens.weight": tp.embed_tokens,
        "model.language_model.norm.weight": tp.norm,
        "lm_head.weight": tp.lm_head,
    }
    for i, layer in enumerate(tp.layers):
        for attr, suffix in _LAYER_NAMES.items():
            local[f"model.language_model.layers.{i}.{suffix}"] = getattr(layer, attr)
    ctx = tp.tp
    got = MuseWeights.from_getter(local, cfg, ctx, local_shards=True)
    assert torch.equal(got.lm_head, tp.lm_head) and torch.equal(got.embed_tokens, tp.embed_tokens)
    assert all(torch.equal(a.o_proj, b.o_proj) for a, b in zip(got.layers, tp.layers))
    with pytest.raises(MuseGlimmerWorkloadError, match="not this rank's shard"):
        MuseWeights.from_getter(logical, cfg, ctx, local_shards=True)
    with pytest.raises(MuseGlimmerWorkloadError, match="schema"):
        MuseWeights.from_getter(local, cfg, ctx)
    padded = dict(local, **{"lm_head.weight": tp.lm_head.clone()})
    padded["lm_head.weight"][-1] = 1  # rank 1 holds the vocabulary padding rows
    with pytest.raises(MuseGlimmerWorkloadError, match="padding"):
        MuseWeights.from_getter(padded, cfg, ctx, local_shards=True)
