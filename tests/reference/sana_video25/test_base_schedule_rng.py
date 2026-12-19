# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 04 tests against values NVIDIA's pinned sampler produced when executed as-is on CPU
(``make_upstream_fixture.py``). No network, no Sana checkout, no GPU."""

import functools
import json
import platform

import pytest
import torch

from rl_engine.moe.contract import tensor_sha256 as sha
from rl_engine.reference.sana_video25 import base_schedule_rng as ref
from tests.reference.sana_video25.make_upstream_fixture import (
    BLOB_SHA,
    CASES,
    FIXTURE,
    bits,
    cpu_profile,
    stub,
)

pytestmark = pytest.mark.unit
FX = json.loads(FIXTURE.read_text(encoding="utf-8"))
# linspace and randn bits depend on the CPU's SIMD dispatch, so upstream baselines are per profile.
# They do not depend on the PyTorch version among those checked (2.4.1, 2.7.1, 2.14.1), so the
# version is not part of the key: a release that changes these bits must fail here, not skip.
CAPABILITY = cpu_profile()
GOLD = FX["profiles"].get(CAPABILITY)
GOLD = FX["profiles"][GOLD] if isinstance(GOLD, str) else GOLD
golden = pytest.mark.skipif(
    GOLD is None, reason=f"no upstream baseline for CPU profile {CAPABILITY}"
)
each_case = pytest.mark.parametrize("k", range(len(CASES)), ids=[f"seed{c[0]}" for c in CASES])


def describe(tensor):
    return tensor.dtype, tensor.shape, sha(tensor)


def initial_latents(k):
    return ref.initial_noise(CASES[k][1], CASES[k][2], CASES[k][0])


@functools.cache
def valid_replay():
    latents = initial_latents(0)
    return latents, ref.rollout(stub, *latents, CASES[0][0])[2]


def test_fixture_baselines():
    assert FX["upstream"]["blob_sha1"] == BLOB_SHA
    assert {"NO AVX", "AVX2", "AVX512"} <= set(FX["profiles"])
    # An x86 runner must resolve to a baseline, so a new dispatch level fails here instead of
    # letting every parity test skip.
    assert isinstance(GOLD, dict) or platform.machine() not in ("x86_64", "AMD64"), CAPABILITY


@golden
def test_sigma_tables():
    video, audio = ref.sigma_tables()
    assert video.dtype is audio.dtype is torch.float32
    assert len(GOLD["video_sigmas"]) == len(GOLD["audio_sigmas"]) == ref.STEPS + 1 == 31
    assert bits(video) == GOLD["video_sigmas"] and bits(audio) == GOLD["audio_sigmas"]


def test_sigma_one_exact():
    one = torch.ones(1)  # at shift 0.1 the fp32 formula gives 0.99999976; upstream's where() pins 1
    assert (0.1 * one / (1 + (0.1 - 1) * one)).item() != 1.0
    assert ref.shift_sigma(one, 0.1).item() == 1.0


def test_default_dtype_ignored():
    def build():  # eta=0 still consumes both draws of the nonterminal update, as upstream
        tensors = [*ref.sigma_tables(), *initial_latents(0)]
        ledger = ref.rollout(lambda v, a, *_: (v, a), *tensors[2:], steps=2, eta=0)[2]
        return [describe(t) for t in tensors + [d[2] for d in ledger]]

    expected, previous = build(), torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        assert build() == expected and len(expected) == 6
    finally:
        torch.set_default_dtype(previous)
    assert all(dtype is torch.float32 for dtype, _, _ in expected)


@golden
@each_case
def test_rollout_parity(k):
    case, calls = GOLD["cases"][k], []

    def velocity_fn(v, a, sigma_v, sigma_a, step):
        calls.append([sha(v), sha(a)])
        return stub(v, a, sigma_v, sigma_a)

    video, audio, ledger = ref.rollout(velocity_fn, *initial_latents(k), CASES[k][0])
    assert calls == case["calls"] and len(calls) == 30  # calls[0] is the initial noise
    assert [[step, stream, sha(noise)] for step, stream, noise in ledger] == case["draws"]
    assert [sha(video), sha(audio)] == case["final"]
    assert (video.shape, audio.shape) == (CASES[k][1], CASES[k][2])


@each_case
@torch.random.fork_rng(devices=[])
def test_draw_order_and_replay(k, monkeypatch):
    torch.rand(1)  # move the global generator off any freshly seeded state before recording it
    randn, shapes, steps, rng_state = torch.randn, [], [], torch.get_rng_state()
    monkeypatch.setattr(torch, "randn", lambda size, **kw: shapes.append(size) or randn(size, **kw))

    def velocity_fn(v, a, sigma_v, sigma_a, step):
        assert sigma_v.shape == sigma_a.shape == (len(v),) and not torch.is_grad_enabled()
        steps.append(step)
        return stub(v, a, sigma_v, sigma_a)

    latents = initial_latents(k)
    video, audio, ledger = ref.rollout(velocity_fn, *latents, CASES[k][0])
    # One video then one audio draw for the initial noise and for each of the 29 nonterminal
    # updates; the final update draws nothing.
    assert shapes == [CASES[k][1], CASES[k][2]] * 30 and steps == list(range(30))
    order = [(step, stream) for step in range(29) for stream in ("video", "audio")]
    assert [(step, stream) for step, stream, _ in ledger] == order
    # Replay may not touch an RNG: no randn, no generator, and a seed whose offset overflows.
    # Float64 latents exercise upstream's ``.float()`` on the way in.
    latents, draws = [x.double() for x in latents], [(*d[:2], d[2].clone()) for d in ledger]
    monkeypatch.setattr(torch, "randn", None)
    monkeypatch.setattr(torch, "Generator", None)
    out = ref.rollout(stub, *latents, 2**64 - 1, draws=draws)
    assert [describe(out[0]), describe(out[1])] == [describe(video), describe(audio)]
    assert [(i, n, describe(d)) for i, n, d in out[2]] == [
        (i, n, describe(d)) for i, n, d in ledger
    ]
    assert torch.equal(torch.get_rng_state(), rng_state)  # neither run used the global generator


def test_seed_default():
    video, audio = ref.initial_noise((1, 2, 1, 2, 2), (1, 3, 2), 0)

    def velocity_fn(v, a, sigma_v, sigma_a, step):  # the video velocity broadcasts to batch 2
        return 0.5 * v.expand(2, -1, -1, -1, -1), 0.5 * a

    default, explicit = (
        ref.rollout(velocity_fn, video, audio, *seed, steps=2) for seed in ((), (0,))
    )
    digest = sha(default[0])
    assert digest == sha(explicit[0]) and sha(default[1]) == sha(explicit[1])
    assert digest != sha(ref.rollout(velocity_fn, video, audio, 1, steps=2)[0])
    assert default[2][0][2].shape == video.shape  # drawn with the latent's shape, as upstream


def test_seed_overflow():
    latents = ref.initial_noise((1, 2, 1, 2, 2), (1, 3, 2), 2**64 - 1)  # audio seed wraps mod 2**64
    generator = torch.Generator().manual_seed(0x9E3779B97F4A7C14)
    expected = torch.randn((1, 3, 2), dtype=torch.float32, generator=generator)
    assert sha(latents[1]) == sha(expected)
    wrapped, plain = (ref.initial_noise(2, 2, seed) for seed in (2**64 + 42, 42))
    assert [sha(t) for t in wrapped] == [sha(t) for t in plain]  # the seed itself wraps too
    # seed + 7919 is not reduced; the exception type depends on the PyTorch version.
    with pytest.raises((OverflowError, RuntimeError, ValueError), match="Overflow"):
        ref.rollout(lambda v, a, *_: (v, a), *latents, 2**64 - 1)


def test_sigma_read_order():
    video, audio = initial_latents(0)

    def velocity_fn(v, a, sigma_v, sigma_a, step):  # sigma is 1 at step 0; halve it in place
        return torch.ones_like(v) * sigma_v.mul_(0.5), torch.ones_like(a) * sigma_a.mul_(0.5)

    out_video, out_audio, ledger = ref.rollout(velocity_fn, video, audio, 42, steps=1)
    assert torch.equal(out_video, video - 0.5) and torch.equal(out_audio, audio - 0.5)
    assert ledger == []


REPLAY_EDITS = {  # name: (edit of a valid ledger, error it must raise)
    "A02 swapped order": (lambda d: [d[1], d[0], *d[2:]], r"draw 0 \(step 0, video\)"),
    "wrong stream": (lambda d: [(0, "audio", d[0][2]), *d[1:]], r"draw 0 \(step 0, video\)"),
    "wrong shape": (lambda d: [(0, "video", d[0][2][:, :1]), *d[1:]], r"draw 0 \(step 0, video\)"),
    "wrong dtype": (
        lambda d: [(0, "video", d[0][2].double()), *d[1:]],
        r"draw 0 \(step 0, video\)",
    ),
    "wrong device": (
        lambda d: [(0, "video", d[0][2].to("meta")), *d[1:]],
        r"draw 0 \(step 0, video\)",
    ),
    "steps reordered": (lambda d: d[:4] + d[6:8] + d[4:6] + d[8:], r"draw 4 \(step 2, video\)"),
    "truncated": (lambda d: d[:-1], r"draw 57 \(step 28, audio\)"),
    "extra draw": (lambda d: [*d, d[-1]], "1 supplied re-noise draws were not consumed"),
}


@pytest.mark.parametrize(("edit", "match"), REPLAY_EDITS.values(), ids=REPLAY_EDITS)
def test_replay_mismatch(edit, match):
    with pytest.raises(ValueError, match=match):
        ref.rollout(stub, *valid_replay()[0], draws=edit(valid_replay()[1]))


def test_device_mismatch():
    video, audio = initial_latents(0)
    with pytest.raises(ValueError, match="video is on meta but audio is on cpu"):
        ref.rollout(stub, video.to("meta"), audio)
