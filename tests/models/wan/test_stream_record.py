# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record of a synthetic rollout with three chunks and two blocks (RFC #1354 row 02)."""

import hashlib
import json
import re
from dataclasses import replace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rl_engine.models.wan.stream_record import (
    CacheEntry,
    Chunk,
    Step,
    digest,
    first_divergence,
    load_chunk,
    save_chunk,
)

ENTRY = [
    *("frames[0]", "frames[1]", "frames[2]", "positions[0]", "positions[1]", "positions[2]"),
    *("rotated", "adapter_version", "keys", "values"),
]
STEP = [
    *("adapter_version", "timestep", "sigmas", "latents", "blocks[0]", "blocks[1]"),
    *("velocity", "clean_estimate", "noise", "log_prob"),
]
# Every value of a chunk in the order in which the model reaches it.
PLACES = [
    *("index", "start_frame", "prompt_id", "noise"),
    *(f"history[{block}].{name}" for block in (0, 1) for name in ENTRY),
    *(f"steps[{idx}].{name}" for idx in range(4) for name in STEP),
    *("steps[4].adapter_version", "steps[4].timestep", "steps[4].latents"),
    *(f"steps[4].blocks[{block}].{name}" for block in (0, 1) for name in ENTRY),
]


@pytest.fixture
def rollout():
    rng = torch.Generator().manual_seed(1354)
    sigmas = torch.tensor([1.0, 0.9375, 0.8333333, 0.625, 0.0])
    log_probs = torch.randn(1, 3, generator=rng)

    def make_latents():
        return torch.randn(1, 2, 3, 4, 4, generator=rng).transpose(1, 2)

    def make_entry(rotated, frames):
        keys, values = torch.randn(2, 1, 4 * len(frames), 2, 8, generator=rng).bfloat16()
        positions = frames if rotated else tuple(range(len(frames)))
        return CacheEntry(frames, positions, rotated, "lora-1", keys, values)

    def make_step(idx):
        return Step(
            adapter_version="lora-1",
            timestep=torch.full((1, 3), 1000 * sigmas[idx]),
            sigmas=sigmas[idx : idx + 2],
            latents=make_latents(),
            blocks=(torch.randn(1, 12, 16, generator=rng), digest(torch.full((1, 12, 16), idx))),
            velocity=make_latents(),
            clean_estimate=make_latents(),
            noise=make_latents() if idx < 3 else None,
            log_prob=log_probs[:, idx] if idx < 3 else None,
        )

    chunks = []
    for index, (rotated, kept) in enumerate([(True, ()), (True, (0, 1, 2)), (False, (0, 4, 5))]):
        frames = tuple(range(3 * index, 3 * index + 3))
        last = Step(
            adapter_version="lora-1",
            timestep=torch.zeros(1, 3),
            latents=make_latents(),
            blocks=(make_entry(rotated, frames), make_entry(rotated, frames)),
        )
        history = (make_entry(rotated, kept), make_entry(rotated, kept)) if kept else ()
        steps = (*map(make_step, range(4)), last)
        chunks.append(Chunk(index, frames[0], f"p{index}", make_latents(), history, steps))
    return chunks


def make_variant(node, place, change):
    """The same record with ``change`` applied at one place, such as ``steps[0].noise``."""
    part = re.search(r"\w+", place)
    if not part:
        return change(node)
    rest = place[part.end() :]
    if isinstance(node, tuple):
        idx = int(part[0])
        return (*node[:idx], make_variant(node[idx], rest, change), *node[idx + 1 :])
    return replace(node, **{part[0]: make_variant(getattr(node, part[0]), rest, change)})


def chunk_text(chunk):
    """Every value of a chunk as text, a kept tensor with its dtype."""
    return json.dumps(
        chunk,
        default=lambda node: (
            [str(node.dtype), node.tolist()] if isinstance(node, torch.Tensor) else vars(node)
        ),
    )


def test_digest():
    table = torch.tensor([[1.0, -0.0, 3.0]])
    for tensor in (table, table[:, 1]):
        sha256 = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        assert digest(tensor) == f"torch.float32{list(tensor.shape)} {sha256}"


def test_round_trip(rollout, tmp_path):
    """Three chunks with tensors, and one with only their digests, which compares as equal."""
    dropped = rollout[1]
    for place in PLACES:
        dropped = make_variant(
            dropped, place, lambda node: digest(node) if isinstance(node, torch.Tensor) else node
        )
    assert first_divergence(rollout, [rollout[0], dropped, rollout[2]]) is None
    for idx, chunk in enumerate([*rollout, dropped]):
        path = tmp_path / f"{idx}.safetensors"
        save_chunk(chunk, path)
        loaded = load_chunk(path)
        assert chunk_text(loaded) == chunk_text(chunk)
        assert first_divergence([chunk], [loaded]) is None


def test_first_divergence(rollout):
    """From the last value to the first, change one more. The comparison has to stop there."""

    def change(value):
        if isinstance(value, torch.Tensor):
            value = value.clone(memory_format=torch.contiguous_format)
            value.view(-1)[-1] += 1
            return value
        return value + 1 if isinstance(value, int) else "changed"

    assert first_divergence(rollout, rollout) is None
    chunk = rollout[1]
    for place in reversed(PLACES):
        chunk = make_variant(chunk, place, change)
        assert first_divergence(rollout, [rollout[0], chunk, rollout[2]]) == f"chunk[1].{place}"
        assert first_divergence([rollout[1]], [chunk]) == f"chunk[1].{place}"


def test_missing_parts(rollout):
    chunk = rollout[1]
    skipped = replace(chunk, steps=chunk.steps[:-1])
    sparse = make_variant(chunk, "steps[0].blocks", lambda _: ())
    silent = make_variant(chunk, "steps[1].noise", lambda _: None)
    for other, place in (
        ([rollout[0]], "chunk[1]"),
        ([rollout[0], skipped], "chunk[1].steps[4]"),
        ([rollout[0], sparse], "chunk[1].steps[0].blocks[0]"),
        ([rollout[0], silent], "chunk[1].steps[1].noise"),
    ):
        assert first_divergence(rollout[:2], other) == place
        assert first_divergence(other, rollout[:2]) == place


def test_swapped_noise(rollout):
    first, second = (rollout[1].steps[idx].noise for idx in (0, 1))
    swapped = make_variant(rollout[1], "steps[0].noise", lambda _: second)
    swapped = make_variant(swapped, "steps[1].noise", lambda _: first)
    assert first_divergence(rollout, [rollout[0], swapped, rollout[2]]) == "chunk[1].steps[0].noise"
    initial = [replace(rollout[idx], noise=rollout[1 - idx].noise) for idx in (0, 1)]
    assert first_divergence(rollout, [*initial, rollout[2]]) == "chunk[0].noise"


def test_changed_file(rollout, tmp_path):
    path = tmp_path / "chunk.safetensors"
    save_chunk(rollout[1], path)
    with safe_open(path, framework="pt") as file:
        tensors, metadata = {name: file.get_tensor(name) for name in file.keys()}, file.metadata()
    for name, tensor in tensors.items():
        for changed in (tensor + 1, tensor.unsqueeze(0)):
            save_file({**tensors, name: changed}, path, metadata=metadata)
            with pytest.raises(ValueError, match="holds"):
                load_chunk(path)
    record = metadata["chunk"].replace('"start_frame": 3', '"start_frame": 6')
    save_file(tensors, path, metadata={**metadata, "chunk": record})
    with pytest.raises(ValueError, match="record in .* has changed"):
        load_chunk(path)


def test_adapter_version(rollout, tmp_path):
    path = tmp_path / "chunk.safetensors"
    # The KL forwards of TempAct run without the adapter on history built with it, and write no K/V.
    forwards = tuple(replace(step, adapter_version=None) for step in rollout[1].steps[:4])
    reference = replace(rollout[1], steps=forwards)
    save_chunk(reference, path)
    assert chunk_text(load_chunk(path)) == chunk_text(reference)
    for chunk, nodes, version in (
        (rollout[0], ["steps[1]"], "lora-0"),
        (rollout[0], ["steps[4].blocks[1]"], "lora-0"),
        (rollout[0], ["steps[4].blocks[0]", "steps[4].blocks[1]"], "lora-0"),
        (rollout[1], ["history[0]", "history[1]"], "lora-0"),
        (rollout[1], ["steps[4]"], None),
        (reference, ["history[1]"], "lora-0"),
    ):
        for node in nodes:
            chunk = make_variant(chunk, f"{node}.adapter_version", lambda _: version)
        save_chunk(chunk, path)
        with pytest.raises(ValueError, match=f"chunk {chunk.index} mixes .*'{version}'"):
            load_chunk(path)
