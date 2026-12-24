# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""L1 Muse Glimmer model on the strict GPU kernels (SM80+): train == prefill == chunked
prefill == decode bitwise and batch-composition invariance, on a toy with the real head
layout (32 query heads, 2 KV heads, head width 128), vLLM-style KV-cache groups and autograd
on or off. The CUDA softcap LM head is SM90 only, so below SM90 the CUDA run takes its selected
log-probabilities from Triton."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from tests.models.muse_glimmer.l1_toy import (
    regroup_step,
    run_chunks,
    tokens,
    toy_model,
    vllm_style_groups,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA GPU"
)
VOCAB = 2048
DIMS = dict(hidden=256, intermediate=512, heads=32, kv_heads=2, vocab=VOCAB)


@pytest.fixture(scope="module", params=["triton", "cuda"])
def model(request, tmp_path_factory):
    backend = request.param
    if backend == "cuda":
        from rl_engine.backends.extension import _C

        if _C is None:
            pytest.skip("rl_engine._C is not built")
    sm90 = torch.cuda.get_device_capability()[0] == 9
    return toy_model(
        tmp_path_factory.mktemp(f"toy-{backend}") / "ckpt",
        backend=backend,
        device="cuda",
        rope_length=8192,
        logprob_backend=backend if backend == "triton" or sm90 else "triton",
        layers=4,
        **DIMS,
    )


def _train(model, seqs):
    layout = MuseStepLayout.from_lens([len(s) for s in seqs], device="cuda")
    hidden = model.forward_train(torch.cat(seqs).cuda(), layout)
    rows = layout.cu_seqlens.tolist()
    return [hidden[a:b] for a, b in zip(rows, rows[1:])]


def _logp(model, hidden, ids):
    return model.selected_logprob(hidden[:-1], ids[1:].cuda())


def test_train_prefill_chunked_decode_bitwise(model):
    n = 4700
    ids = tokens(n, VOCAB, seed=1)
    with torch.no_grad():
        (train,) = _train(model, [ids])
        want = _logp(model, train, ids)
    # One prefill; chunks across the 512 / 2048 edges with decodes; a late long chunk. The
    # last two evict local pages (kv_origin 512 and 2560 when their final chunk starts).
    for chunks, origin in (
        ([n], 0),
        ([512, 1000, 600, 455, 1, 1, 1, 30, 2100], 512),
        ([2047, 1, 1, 2600, 51], 2560),
    ):
        pool = model.new_kv_pool({"sliding_attention": 400, "full_attention": 400})
        pool.add("a")
        got = run_chunks(model, pool, ["a"], {"a": ids}, [{"a": c} for c in chunks])["a"]
        assert torch.equal(got, train), chunks
        assert torch.equal(_logp(model, got, ids), want), chunks
        assert pool._seqs["a"].origin == origin, chunks


def test_batch_composition_invariance(model):
    lens = {"a": 1500, "b": 70, "c": 2333}
    ids = {s: tokens(n, VOCAB, seed=i) for i, (s, n) in enumerate(lens.items())}
    with torch.no_grad():
        alone = {s: _train(model, [ids[s]])[0] for s in ids}
        packed = dict(zip("bac", _train(model, [ids["b"], ids["a"], ids["c"]]), strict=True))
    for s in ids:
        assert torch.equal(packed[s], alone[s]), s
        assert torch.equal(_logp(model, packed[s], ids[s]), _logp(model, alone[s], ids[s]))
    pool = model.new_kv_pool({"sliding_attention": 600, "full_attention": 600})
    for s in ids:
        pool.add(s)
    steps = [
        {"a": 1000, "b": 64},
        {"c": 2300, "a": 499},
        {"b": 5, "c": 32, "a": 1},
        {"c": 1, "b": 1},
    ]
    got = run_chunks(model, pool, list(ids), ids, steps)
    for s in ids:
        assert torch.equal(got[s], alone[s]), s


def test_vllm_style_cache_groups_match_training(model):
    n, pages = 2700, 176
    ids = tokens(n, VOCAB, seed=4)
    with torch.no_grad():
        (train,) = _train(model, [ids])
    groups = vllm_style_groups(model.config.layer_types)
    g = torch.Generator().manual_seed(0)
    perms = {group: torch.randperm(pages, generator=g) for group in set(groups)}
    pool = model.new_kv_pool({"sliding_attention": pages, "full_attention": pages})
    pool.add("a")
    rows, start = [], 0
    for chunk in (700, 1400, 460, 1, 139):  # evicts at 2560
        layout, step = pool.prepare(["a"], [chunk])
        feed = ids[start : start + chunk].cuda()
        rows.append(model.forward_paged(feed, layout, regroup_step(step, groups, perms)))
        start += chunk
    assert pool._seqs["a"].origin == 512
    assert torch.equal(torch.cat(rows), train)


def test_training_backward_runs_and_recompute_matches(model):
    w = model.weights
    params = [w.lm_head, w.layers[0].q_proj, w.layers[3].mlp_down_proj]
    ids = tokens(300, VOCAB, seed=5).cuda()
    layout = MuseStepLayout.from_lens([200, 100], device="cuda")
    with torch.no_grad():
        want = model.selected_logprob(model.forward_train(ids, layout), torch.roll(ids, -1))
    results = []
    for recompute in (False, True):
        for p in params:
            p.requires_grad_(True)
        try:
            hidden = model.forward_train(ids, layout, recompute=recompute)
            logp = model.selected_logprob(hidden, torch.roll(ids, -1))
            grads = torch.autograd.grad(logp.sum(), params)
        finally:
            for p in params:
                p.requires_grad_(False)
        results.append((logp.detach(), grads))
    (l0, g0), (l1, g1) = results
    assert torch.equal(l0, want) and torch.equal(l1, want)  # autograd on == off
    assert all(torch.isfinite(a).all() and torch.equal(a, b) for a, b in zip(g0, g1))
