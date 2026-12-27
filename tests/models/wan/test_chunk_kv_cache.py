# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""K/V cache on three blocks, a batch of two and 30 frames of 2 x 3 tokens (RFC #1354 row 07)."""

import pytest
import torch

from rl_engine.models.wan.chunk_kv_cache import SELF_FORCING, TEMPACT, CacheRule, ChunkKVCache
from rl_engine.models.wan.stream_record import digest
from rl_engine.ops.rope.multi_axis_rope import get_multi_axis_rope_op
from rl_engine.ops.rope.wan_rope import build_wan_rope_cos_sin, wan_rope_positions

NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=NEEDS_CUDA)])
def device(request):
    return request.param


@pytest.fixture
def stream(device):
    """K and V of the timestep-0 passes, ``[2, blocks, batch, frames, tokens, heads, head_dim]``."""
    rng = torch.Generator().manual_seed(1354)
    return torch.randn(2, 3, 2, 30, 6, 2, 128, generator=rng).bfloat16().to(device)


def make_store(rule, device, page_size=180, pages=2):
    """Pages in random order. A page of 180 tokens holds a whole batch entry."""
    rng = torch.Generator().manual_seed(1)
    page_table = torch.randperm(pages, generator=rng, dtype=torch.int32)
    page_table = page_table[: 2 * -(-180 // page_size)].view(2, -1).to(device)
    shape = (3, 2, pages, page_size, 2, 128)
    storage = torch.full(shape, torch.nan, dtype=torch.bfloat16, device=device)
    return ChunkKVCache(rule, storage, page_table, frame_tokens=6, adapter_version="lora-1")


def kv_of(stream, block, frames):
    return stream[:, block, :, frames].flatten(2, 3).unbind()


def digests(tensors):
    return [digest(x).tolist() for x in tensors]


def page_contents(cache, block, frames):
    """The bytes of these frames, read through the page table."""
    tokens = slice(6 * frames.start, 6 * frames.stop)
    return cache.storage[block][:, cache.page_table].flatten(2, 3)[:, :, tokens].unbind()


@pytest.mark.parametrize("rule", [SELF_FORCING, TEMPACT])
@pytest.mark.parametrize("page_size,pages", [(180, 2), (200, 2), (16, 40), (4, 90)])
def test_stream(stream, device, rule, page_size, pages):
    """A05: every pass of a chunk reads the K/V of the earlier timestep-0 passes."""
    cache = make_store(rule, device, page_size, pages)
    for start_frame in range(0, 30, 3):
        frames = list(range(start_frame))
        if rule is TEMPACT and start_frame > 9:
            del frames[1:-8]
        places = (tuple(frames), tuple(range(len(frames))), rule is SELF_FORCING)
        own = range(start_frame, start_frame + 3)
        for block in range(3):
            history = digests(kv_of(stream, block, frames))
            clean = kv_of(stream, block, own)
            for noise in (2, 1, 0):  # two denoising steps and the timestep-0 pass
                entry = cache.read(block, start_frame)
                assert (entry.frames, entry.positions, entry.rotated) == places
                assert digests((entry.keys, entry.values)) == history
                if rule is SELF_FORCING or noise == 0:  # TempAct writes only the clean pass
                    chunk = tuple(kv + noise for kv in clean)
                    cache.write(block, start_frame, *chunk, clean=noise == 0)
                    assert digests(page_contents(cache, block, own)) == digests(chunk)
    for block in range(3):
        kept = page_contents(cache, block, range(30))
        assert digests(kept) == digests(kv_of(stream, block, range(30)))


def test_rotated_storage(stream, device):
    """A06: the stored bytes differ, K after the rotation does not."""

    def rotation(keys, start_frame):
        positions = wan_rope_positions(keys.shape[1] // 6, 2, 3, start_frame=start_frame)
        tables = build_wan_rope_cos_sin(positions, device=device)
        return get_multi_axis_rope_op(device=device)(keys, *tables)

    caches = [make_store(rule, device) for rule in (SELF_FORCING, CacheRule(rotated=False))]
    for start_frame in (0, 3, 6, 9):
        keys, values = kv_of(stream, 0, range(start_frame, start_frame + 3))
        caches[0].write(0, start_frame, rotation(keys, start_frame), values, clean=True)
        caches[1].write(0, start_frame, keys, values, clean=True)
    rotated, unrotated = (cache.read(0, 12) for cache in caches)
    assert (rotated.rotated, unrotated.rotated) == (True, False)
    assert rotated.positions == unrotated.positions == tuple(range(12))
    assert digests([rotated.keys]) != digests([unrotated.keys])
    expected = rotation(unrotated.keys, 0), unrotated.values
    assert digests([rotated.keys, rotated.values]) == digests(expected)


@pytest.mark.parametrize("rule", [SELF_FORCING, TEMPACT])
def test_skipped_pass(stream, device, rule):
    """A02: Self-Forcing leaves the K/V of the last denoising step, TempAct leaves none."""
    cache = make_store(rule, device)
    chunk = kv_of(stream, 0, range(3))
    for block, start_frame in ((0, 0), (1, 0), (0, 3)):
        cache.write(block, start_frame, *chunk, clean=True)
    if rule is SELF_FORCING:
        cache.write(1, 3, *chunk, clean=False)
    with pytest.raises(ValueError, match="block 1: a chunk before 6 had no timestep-0 pass"):
        cache.read(1, 6)
    for clean in (False, True):
        with pytest.raises(ValueError, match="block 1: the chunk at frame 6 does not follow the 3"):
            cache.write(1, 6, *chunk, clean=clean)


def test_sealed_history(stream, device):
    """Neither a later write nor a gradient reaches the history. A reset forgets it."""
    cache = make_store(TEMPACT, device)
    chunk, other = (kv_of(stream.requires_grad_(), block, range(3)) for block in (0, 1))
    cache.write(0, 0, *chunk, clean=True)
    for clean in (False, True):
        with pytest.raises(ValueError, match="block 0: the chunk at frame 0 does not follow the 3"):
            cache.write(0, 0, *other, clean=clean)
    entry = cache.read(0, 3)
    assert entry.adapter_version == "lora-1"
    assert digests((entry.keys, entry.values)) == digests(chunk)
    assert not entry.keys.requires_grad and not entry.values.requires_grad
    for adapter_version in ("lora-1", "lora-2"):
        cache.reset(adapter_version)
        with pytest.raises(ValueError, match="had no timestep-0 pass"):
            cache.read(0, 3)
        cache.write(0, 0, *chunk, clean=True)
        assert cache.read(0, 3).adapter_version == adapter_version


def test_text_reuse(stream, device):
    cache = make_store(TEMPACT, device)
    calls = []

    def project(block, prompt_id):
        calls.append((block, prompt_id))
        return kv_of(stream, block, range(prompt_id, prompt_id + 5))

    for call in ((0, 0), (1, 0), (0, 0), (1, 0), (0, 1), (0, 0)):
        text = cache.read_text(*call, lambda: project(*call))
        block, prompt_id = call
        expected = kv_of(stream, block, range(prompt_id, prompt_id + 5))
        assert digests(text) == digests(expected)
    cache.reset("lora-1")
    cache.read_text(0, 0, lambda: project(0, 0))
    assert calls == [(0, 0), (1, 0), (0, 1), (0, 0), (0, 0)]


def test_rotated_positions(stream, device):
    cache = make_store(CacheRule(rotated=True, max_frames=4), device)
    cache.write(0, 0, *kv_of(stream, 0, range(6)), clean=True)
    entry = cache.read(0, 6)
    assert entry.frames == entry.positions == (0, 3, 4, 5)
