# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Block-causal chunk KV cache rules (RFC #1015 row 13)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.vidu_s3.config import NUMERICS
from rl_engine.models.vidu_s3.kv_cache import BlockCausalKVCache, ConditionCache
from rl_engine.models.vidu_s3.streaming import random_fixture, random_inputs, rollout, tiny_config
from rl_engine.reference.vidu_s3.rope import apply_rotary, video_rotary

BF = torch.bfloat16


def _kv(layout: str, tag: float, tokens: int = 6, audio: int = 2):
    shape = (tokens, 1, 128)
    if layout == "editing":
        return (torch.full(shape, tag), torch.full(shape, -tag))
    a = (audio, 1, 128)
    return (
        torch.full(shape, tag),
        torch.full(shape, -tag),
        torch.full(a, tag),
        torch.full(a, -tag),
    )


def _fill(variant: str, layout: str, chunks: int) -> tuple[BlockCausalKVCache, list]:
    cache = BlockCausalKVCache(NUMERICS[variant], 1, layout)  # type: ignore[arg-type]
    history = []
    for c in range(chunks):
        cache.commit([_kv(layout, float(c))], audio_tokens=2, commit_step=cache.commit_step(c))
        history.append((cache.kept_chunks, cache.past_frames))
    return cache, history


def test_pro_eviction_keeps_head_sink_and_newest_window():
    cache, hist = _fill("avatar-pro", "avatar-pro", 12)
    # 1-frame head + 3-frame chunks; sink 4 frames = chunks 0,1; cache 19 frames
    assert hist[5] == ((0, 1, 2, 3, 4, 5), 16)
    assert hist[6] == ((0, 1, 2, 3, 4, 5, 6), 19)
    assert hist[7] == ((0, 1, 3, 4, 5, 6, 7), 19)
    assert hist[11] == ((0, 1, 7, 8, 9, 10, 11), 19)
    assert cache.evicted == [2, 3, 4, 5, 6]
    assert all(frames <= 19 for _, frames in hist)
    assert cache.past_audio == 2 * 7


def test_frame_rule_equals_chunk_rule_for_whole_chunks():
    pro, _ = _fill("avatar-pro", "avatar-pro", 20)
    mini, _ = _fill("avatar-mini", "avatar-mini", 20)
    assert pro.kept_chunks == mini.kept_chunks and pro.evicted == mini.evicted
    assert (mini.sink_chunks, mini.window_chunks) == (2, 5)


def test_editing_eviction_one_frame_chunks():
    cache, hist = _fill("editing-pro", "editing", 10)
    assert hist[6] == (tuple(range(7)), 7)
    assert hist[7] == ((0, 2, 3, 4, 5, 6, 7), 7)
    assert cache.kept_chunks == (0, 4, 5, 6, 7, 8, 9)
    assert [e.roped for e in cache.entries] == [True] + [False] * 6


def test_commit_step_rule():
    c = BlockCausalKVCache(NUMERICS["avatar-pro"], 1, "avatar-pro")
    assert [c.commit_step(i) for i in range(4)] == [0, 0, 1, 1]
    assert [c.is_clean_sink(i) for i in range(4)] == [False, True, False, False]
    off = BlockCausalKVCache(NUMERICS["avatar-pro"], 1, "avatar-pro", sink_clean=False)
    assert [off.commit_step(i) for i in range(3)] == [0, 1, 1]
    ed = BlockCausalKVCache(NUMERICS["editing-mini"], 1, "editing")
    assert not ed.is_clean_sink(1)


def test_layout_fails_closed():
    with pytest.raises(ValueError):
        BlockCausalKVCache(NUMERICS["avatar-mini"], 1, "avatar-pro")
    with pytest.raises(ValueError):
        BlockCausalKVCache(NUMERICS["avatar-pro"], 1, "avatar-mini")
    c = BlockCausalKVCache(NUMERICS["avatar-pro"], 2, "avatar-pro")
    with pytest.raises(ValueError):
        c.commit([_kv("avatar-pro", 0.0)], audio_tokens=2, commit_step=0)
    with pytest.raises(ValueError):
        c.commit([_kv("editing", 0.0)] * 2, audio_tokens=2, commit_step=0)


def test_detached_commit():
    c = BlockCausalKVCache(NUMERICS["avatar-mini"], 1, "avatar-mini")
    kv = tuple(t.requires_grad_(True) for t in _kv("avatar-mini", 1.0))
    entry = c.commit([kv], audio_tokens=2, commit_step=0, detach=True)
    assert not any(t.requires_grad for t in entry.layers[0])


def test_head_swap_after_window_fills():
    c = BlockCausalKVCache(NUMERICS["avatar-pro"], 1, "avatar-pro")
    c.commit([_kv("avatar-pro", 0.0)], audio_tokens=2, commit_step=0)
    noisy = (torch.full((6, 1, 128), 9.0), torch.full((6, 1, 128), -9.0))
    c.stage_head_video([noisy])
    assert c.head_swap_chunk == 7
    for chunk in range(1, 9):
        c.before_chunk()
        swapped = c.entries[0].layers[0][0][0, 0, 0].item() == 9.0
        assert swapped == (chunk >= 7), chunk
        if chunk < 7:
            assert c.pending_head_video is not None
        c.commit([_kv("avatar-pro", float(chunk))], audio_tokens=2, commit_step=1)
    head = c.entries[0].layers[0]
    assert head[2][0, 0, 0].item() == 0.0  # audio K of the head is kept


def test_condition_cache_invalidation():
    cc = ConditionCache()
    kv = [(torch.zeros(1), torch.zeros(1))]
    assert cc.caption_kv(0) is None
    cc.store_caption(0, kv)
    assert cc.caption_kv(0) is not None
    assert cc.caption_kv(4) is None and cc.caption_kv(0) is None  # prompt change drops it
    refs_a, refs_b = object(), object()
    cc.store_references(refs_a, kv)
    assert cc.reference_kv(refs_a, cache=True) is not None
    assert cc.reference_kv(refs_b, cache=True) is None  # new references object
    cc.store_references(refs_a, kv)
    assert cc.reference_kv(refs_a, cache=False) is None  # caching not requested


def test_editing_history_sink_fixed_window_reroped():
    n = NUMERICS["editing-pro"]
    cache = BlockCausalKVCache(n, 1, "editing")
    g = torch.Generator().manual_seed(0)
    stored = []
    for _ in range(9):
        kv = (
            torch.randn(6, 1, 128, generator=g).to(BF),
            torch.randn(6, 1, 128, generator=g).to(BF),
        )
        stored.append(kv)
        cache.commit([kv], audio_tokens=0, commit_step=1)
    past = cache.past_frames
    window = video_rotary(((past - n.sink_frames, 2, 3),), n.sink_frames, 128, "cpu", mode="pow")

    def rot(x, phases):
        return apply_rotary(x, phases, fused=True)

    keys, values = cache.editing_history(0, rot, window)
    assert len(keys) == 2 and keys[0] is cache.entries[0].layers[0][0]  # sink as stored
    kept = cache.entries[1:]
    expect = rot(torch.cat([e.layers[0][0] for e in kept]), window)
    assert torch.equal(keys[1], expect)
    assert torch.equal(values[1], torch.cat([e.layers[0][1] for e in kept]))
    # window positions start right after the sink, whatever was evicted
    assert cache.kept_chunks == (0, 3, 4, 5, 6, 7, 8) and window.cos.shape[0] == 6 * 6


@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini"])
def test_rollout_cache_is_compacted(variant):
    cfg = tiny_config(variant)
    fx = random_fixture(cfg, seed=0)
    inputs = random_inputs(cfg, chunks=8)
    ro = rollout(fx, inputs, record_layers=False)
    assert ro.evicted == [2, 3]
    assert [t.commit_step for t in ro.trace] == [0, 0] + [1] * 7
    # committed latents: head clean; chunk 1 the denoised latent; later the t=.75 input
    assert torch.equal(ro.trace[0].committed_latent, ro.latents[0])
    assert torch.equal(ro.trace[1].committed_latent, ro.latents[1])
    assert not torch.equal(ro.trace[2].committed_latent, ro.latents[2])
    kv = [e for e in ro.ledger.entries if e.key.stream == "kv" and e.key.name == "k"]
    assert sorted({e.key.chunk for e in kv}) == list(range(9))
