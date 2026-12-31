# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record of a synthetic rollout with three chunks, four steps and two blocks (RFC #1354 row 02)."""

import hashlib
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch

from rl_engine.models.wan.backend_profile import (
    WanBackendProfile,
    WanBackendReadback,
    WanEnvironment,
    WanKernel,
    WanKernelReadback,
)
from rl_engine.models.wan.stream_record import CacheEntry, StreamChunk, compare_streams, digest
from rl_engine.models.wan.trajectory import TrajectoryMismatch

pytestmark = pytest.mark.unit


@pytest.fixture
def rollout():
    rng = torch.Generator().manual_seed(1354)
    sigma = torch.tensor([1.0, 0.9375, 0.8333333, 0.625, 0.0]).expand(2, -1)
    timesteps = 1000 * sigma[:, :-1]
    adapter_version = np.str_("lora-1")  # a string that ``load`` rejects

    def make_entries(rotated, frames):
        frames = np.array(frames, dtype=int)  # integers that ``load`` rejects too
        positions = frames if rotated else np.arange(len(frames))
        pairs = torch.randn(2, 2, 2, 4 * len(frames), 2, 8, generator=rng).bfloat16()
        return tuple(
            CacheEntry(frames, positions, np.bool_(rotated), adapter_version, *pair)
            for pair in pairs
        )

    def make_chunk(index, rotated, kept):
        frames = tuple(range(3 * index, 3 * index + 3))
        latents = torch.randn(2, 5, 2, 3, 4, 4, generator=rng)
        return StreamChunk(
            profile_id="sf-short",
            adapter_version=adapter_version,
            cfg_branches=("positive",),
            cfg_scale=1.0,
            prompt_embeds=torch.randn(2, 3, 4, generator=rng).bfloat16(),
            negative_prompt_embeds=None,
            all_latents=latents,
            all_timesteps=timesteps,
            model_timesteps=timesteps,
            sigma=sigma[:, :-1],
            sigma_next=sigma[:, 1:],
            velocity=torch.randn_like(latents[:, 1:]).bfloat16(),
            noise=torch.randn_like(latents[:, 2:]),
            all_log_probs=torch.randn(2, 3, generator=rng),
            index=np.int64(index),
            start_frame=np.int64(frames[0]),
            prompt_id=np.str_(f"prompt-{index}"),
            step_versions=(adapter_version,) * 4,
            history=make_entries(rotated, kept),
            block_outputs=torch.randn(2, 4, 2, 12, 16, generator=rng).bfloat16(),
            clean_estimates=torch.randn_like(latents[:, 1:]),
            clean_pass=make_entries(rotated, frames),
        )

    return [
        make_chunk(0, True, ()),
        make_chunk(1, True, (0, 1, 2)),
        make_chunk(2, False, (0, 4, 5)),
    ]


def make_variant(chunk, name, block, **changes):
    """The entries of a chunk with changes to that of one block."""
    entries = [*getattr(chunk, name)]
    entries[block] = entries[block]._replace(**changes)
    return tuple(entries)


def test_first_mismatch(rollout):
    """From the last place to the first, change one more. The comparison has to stop there."""
    changed = replace(rollout[1])
    actual = [rollout[0], changed, rollout[2]]

    def check(field, step=None, tensor=None):
        if tensor is not None:
            tensor[1].view(-1)[-1] += 1
        place = (1, TrajectoryMismatch(field, step, int(tensor is not None)))
        assert compare_streams(rollout, actual) == compare_streams(actual, rollout) == place

    def check_entries(name):
        for block in (1, 0):
            entry = getattr(changed, name)[block]
            check(f"{name}[{block}].values", None, entry.values)
            check(f"{name}[{block}].keys", None, entry.keys)
            object.__setattr__(changed, name, make_variant(changed, name, block, frames=(9, 9, 9)))
            check(f"{name}[{block}]")

    check_entries("clean_pass")
    for step in (3, 2, 1, 0):
        if step < 3:
            check("all_log_probs", step, changed.all_log_probs[:, step])
        check("all_latents", step, changed.all_latents[:, step + 1])
        for name in (*["noise"] * (step < 3), "clean_estimates", "velocity"):
            check(name, step, getattr(changed, name)[:, step])
        for block in (1, 0):
            check(f"block_outputs[{block}]", step, changed.block_outputs[:, step, block])
        for name in ("sigma_next", "sigma", "model_timesteps", "all_timesteps"):
            check(name, step, getattr(changed, name)[:, step])
    check("all_latents", None, changed.all_latents[:, 0])
    check_entries("history")


def test_first_changed_identity(rollout):
    chunk = rollout[2]
    for changes, field, sample in (
        ({"start_frame": 0}, "start_frame", 0),
        ({"prompt_id": "prompt-1"}, "prompt_id", 0),
        ({"step_versions": ("none",) * 4, "clean_pass": ()}, "step_versions", 0),
        ({"history": chunk.history[:1]}, "history[1]", None),
        ({"history": make_variant(chunk, "history", 1, positions=(0, 1, 3))}, "history[1]", 0),
        ({"history": make_variant(chunk, "history", 1, rotated=True)}, "history[1]", 0),
        ({"clean_pass": ()}, "clean_pass[0]", None),
    ):
        changed = [*rollout[:2], replace(chunk, **changes)]
        place = (2, TrajectoryMismatch(field, None, sample))
        assert compare_streams(rollout, changed) == compare_streams(changed, rollout) == place
    shorter = [replace(chunk, block_outputs=chunk.block_outputs[:, :, :1])]
    place = (2, TrajectoryMismatch("block_outputs[1]", 0))
    assert compare_streams([chunk], shorter) == compare_streams(shorter, [chunk]) == place
    skipped = [*rollout[:2], replace(chunk, index=3)]
    assert compare_streams(rollout, skipped) == (2, TrajectoryMismatch("index", None, 0))
    missing = (2, TrajectoryMismatch("index"))
    assert compare_streams(rollout, rollout[:2]) == compare_streams(rollout[:2], rollout) == missing


def test_profile_replay(rollout):
    """A replay on the right kernels has to be the replay of the same chunk."""
    environment = WanEnvironment("cuda", "sm89", {"torch": "2.7.1", "cuda": "12.8"}, "bf16")
    kernel = WanKernel("gemm", (16, 16), "bf16", {"tp": 1}, compiled=False)
    profile = WanBackendProfile(**environment.to_dict(), operators={"to_q": kernel})
    launch = WanKernelReadback(**kernel.to_dict(), fallback=False)

    def provider():
        return environment, iter([("to_q", launch, 24)])

    profile_id = WanBackendReadback(profile, provider).profile_id
    recorded = replace(rollout[1], profile_id=profile_id)
    assert profile.compare(recorded, replace(recorded), provider) is None
    replay = replace(recorded, index=2)
    assert profile.compare(recorded, replay, provider) == TrajectoryMismatch("index", None, 0)


def test_swapped_noise(rollout):
    chunk = rollout[1]
    swapped = replace(chunk, noise=chunk.noise[:, [0, 2, 1]])
    assert compare_streams([chunk], [swapped]) == (1, TrajectoryMismatch("noise", 1, 0))
    swapped = [replace(x) for x in rollout[:2]]
    for actual, expected in zip(swapped, rollout[1::-1]):
        actual.all_latents[:, 0] = expected.all_latents[:, 0]
    assert compare_streams(rollout[:2], swapped) == (0, TrajectoryMismatch("all_latents", None, 0))


def test_digest():
    """The digest of a sample does not depend on the others, but on dtype and shape."""
    tensor = torch.tensor([[1.0, -0.0, 3.0], [1.0, 0.0, 3.0]])
    for columns in (slice(None), slice(None, None, 2), 1):
        rows = tensor[:, columns]
        for row, actual in zip(rows, digest(rows), strict=True):
            header = f"torch.float32{list(row.shape)}".encode()
            assert bytes(actual) == hashlib.sha256(header + row.numpy().tobytes()).digest()


def test_round_trip(rollout, tmp_path):
    """Each chunk is stored on its own, chunk 2 with digests, which equal the tensors."""

    def make_digests(entries):
        return tuple(x._replace(keys=digest(x.keys), values=digest(x.values)) for x in entries)

    chunk = rollout[2]
    hashed = replace(
        chunk,
        history=make_digests(chunk.history),
        block_outputs=digest(chunk.block_outputs.flatten(0, 2)).view(2, 4, 2, 32),
        clean_pass=make_digests(chunk.clean_pass),
    )
    loaded = []
    for saved in (*rollout[:2], hashed):
        saved.save(tmp_path / "chunk.pt")
        loaded.append(StreamChunk.load(tmp_path / "chunk.pt"))
    assert compare_streams(rollout, loaded) is None
    actual, expected = loaded[1], rollout[1]
    assert actual != expected  # and no error about the truth value of a tensor
    assert not StreamChunk.__match_args__  # keywords only
    assert actual.prompt_id == "prompt-1"
    assert loaded[2].history[1][:3] == ((0, 4, 5), (0, 1, 2), False)
    assert torch.equal(actual.block_outputs, expected.block_outputs)
    pairs = zip(actual.history + actual.clean_pass, expected.history + expected.clean_pass)
    assert all(torch.equal(x, y) for pair in pairs for x, y in zip(pair[0][4:], pair[1][4:]))


def test_shared_buffer(rollout):
    """K/V are copied without the rest of the cache. Only whole buffers can be handed over."""
    cache = torch.randn(2, 8, 2, 8, requires_grad=True)
    views = cache[:, :4], cache[:, 4:6]
    buffers = [x.clone() for x in views]
    pairs = views, (buffers[0], views[1]), (views[0], buffers[1]), buffers
    for pair, take_ownership in product(pairs, (False, True)):
        entry = rollout[0].clean_pass[0]._replace(keys=pair[0], values=pair[1])
        chunk = replace(
            rollout[0], history=(entry,), clean_pass=(entry,), take_ownership=take_ownership
        )
        assert (chunk.velocity.data_ptr() == rollout[0].velocity.data_ptr()) == take_ownership
        for recorded in chunk.history + chunk.clean_pass:
            for tensor, source, buffer in zip(recorded[4:], pair, buffers):
                assert torch.equal(tensor, source) and not tensor.requires_grad
                is_shared = tensor.data_ptr() == source.data_ptr()
                assert is_shared == (take_ownership and source is buffer)
                assert tensor.untyped_storage().nbytes() == tensor.nbytes


def test_invalid_tensor(rollout):
    chunk = rollout[1]
    entry = chunk.history[0]
    broken = entry.values.clone()
    broken[0, 0, 0, 0] = float("nan")
    for changes, message in (
        ({"block_outputs": chunk.block_outputs[:, [0, 1, 2, 3, 3]]}, "block_outputs"),
        ({"block_outputs": chunk.block_outputs[:1]}, "block_outputs"),
        ({"clean_estimates": chunk.clean_estimates[:, [0, 1, 2, 3, 3]]}, "clean_estimates"),
        ({"history": (entry._replace(values=broken),)}, "finite"),
        ({"clean_pass": (entry._replace(keys=broken),)}, "finite"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(chunk, **changes)


def test_adapter_version(rollout):
    chunk = rollout[1]
    # The KL forward of TempAct runs without the adapter on history built with it, if there is any.
    replace(rollout[0], step_versions=("none",) * 4, history=(), clean_pass=())
    reference = replace(chunk, step_versions=("none",) * 4, clean_pass=())
    for base, changes in (
        (chunk, {"step_versions": ("old",) * 4}),
        (chunk, {"step_versions": ("none",) * 4}),
        (chunk, {"step_versions": ("lora-1",) * 3}),
        (chunk, {"step_versions": ("lora-1",) * 3 + ("none",)}),
        (chunk, {"history": make_variant(chunk, "history", 1, adapter_version="old")}),
        (chunk, {"clean_pass": make_variant(chunk, "clean_pass", 1, adapter_version="old")}),
        (reference, {"adapter_version": "lora-2"}),
        (reference, {"step_versions": ("lora-1",) + ("none",) * 3}),
        (reference, {"history": make_variant(chunk, "history", 0, adapter_version="none")}),
    ):
        with pytest.raises(ValueError, match="mixes adapters") as error:
            replace(base, **changes)
    assert str(error.value) == (
        "chunk 1 of lora-1 mixes adapters: steps ('none', 'none', 'none', 'none'), "
        "cache ['lora-1', 'none']"
    )
