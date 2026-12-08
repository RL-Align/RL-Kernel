# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 26: Euler steps, the sealed CPU noise schedule and its ledger."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.vidu_s3.config import NUMERICS
from rl_engine.reference.vidu_s3 import ops
from rl_engine.validation.models.vidu_s3_trajectory import Ledger, gate_report

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
BF = torch.bfloat16
TOKENS = 3 * 32 * 32


def _fs():
    from rl_engine.backends.cuda.vidu_s3 import flow_step

    return flow_step


def _pairs(variant):
    ts = NUMERICS[variant].timesteps
    return [(ts[s], ts[s - 1]) for s in range(len(ts) - 1, 0, -1)]


@cuda
@pytest.mark.parametrize("dt_pair", _pairs("avatar-pro") + [(0.3, 0.1)])
def test_pro_step_bitwise_vs_golden(dt_pair):
    fs = _fs()
    t, nt = dt_pair
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(TOKENS, 48, generator=g).cuda()
    for v in (
        torch.randn(TOKENS, 48, generator=g).cuda(),
        torch.randn(TOKENS, 48, generator=g).to(BF).cuda(),
    ):
        assert torch.equal(fs.euler_step_pro(x, v, t, nt), ops.euler_step_pro(x, v, t, nt))


@cuda
@pytest.mark.parametrize("dt_pair", _pairs("avatar-mini"))
def test_mini_step_bitwise_vs_golden(dt_pair):
    fs = _fs()
    t, nt = dt_pair
    g = torch.Generator(device="cpu").manual_seed(1)
    x = torch.randn(TOKENS, 48, generator=g).to(BF).float().cuda()
    v = (2 * torch.randn(TOKENS, 48, generator=g)).to(BF).cuda()
    x32, xbf = fs.euler_step_mini(x, v, t, nt)
    ref = ops.euler_step_mini(x, v, t, nt)
    assert ref.dtype == torch.float32 and torch.equal(x32, ref)
    assert torch.equal(xbf, ref.to(BF))


@cuda
def test_mini_chunk_matches_released_loop():
    """Noise -> bf16 -> three Euler steps -> bf16 latent, as the dense backbone runs it."""
    fs = _fs()
    seed = 1234
    released_gen = torch.Generator(device="cpu").manual_seed(seed)
    sealed = fs.SealedNoise(seed, bf16_round=True)
    ts = NUMERICS["avatar-mini"].timesteps
    g = torch.Generator(device="cpu").manual_seed(2)
    for chunk in (1, 2):
        video = torch.randn((TOKENS, 48), generator=released_gen, device="cpu", dtype=torch.float32)
        video = video.cuda().to(BF).float()
        ours = sealed.chunk_noise(chunk, TOKENS).cuda()
        assert torch.equal(ours, video)
        for step in range(len(ts) - 1, 0, -1):
            s, t = ts[step - 1], ts[step]
            v = torch.randn(TOKENS, 48, generator=g).to(BF).cuda()
            video = video + v * (s - t)
            ours, ours_bf = fs.euler_step_mini(ours, v, t, s)
            assert torch.equal(ours, video)
        assert torch.equal(ours_bf, video.to(BF))


def test_sealed_noise_order_and_ledger():
    fs = _fs()
    a, b = Ledger("stream"), Ledger("replay")
    na = fs.SealedNoise(7, bf16_round=False, ledger=a)
    nb = fs.SealedNoise(7, bf16_round=False, ledger=b)
    head = torch.randn(16, 48)
    ra, rb = na.renoise_head(head, 0.25), nb.renoise_head(head, 0.25)
    assert torch.equal(ra, rb) and torch.equal(ra, ops.renoise_head(head, 0.25, 7))
    for chunk in (1, 2, 3):
        assert torch.equal(na.chunk_noise(chunk, 64), nb.chunk_noise(chunk, 64))
    report = gate_report(a, b)
    assert report["pass"] and report["noise_draws"] == 4
    with pytest.raises(RuntimeError):
        na.chunk_noise(3, 64)
    with pytest.raises(RuntimeError):
        na.chunk_noise(5, 64)
    with pytest.raises(RuntimeError):
        na.renoise_head(head, 0.25)
    # One generator, one draw per chunk: chunk 2 of a fresh schedule is the second draw.
    gen = torch.Generator(device="cpu").manual_seed(7)
    ops.chunk_noise(gen, 64, 48, bf16_round=False)
    second = ops.chunk_noise(gen, 64, 48, bf16_round=False)
    fresh = fs.SealedNoise(7, bf16_round=False)
    fresh.chunk_noise(1, 64)
    assert torch.equal(fresh.chunk_noise(2, 64), second)


def test_ledger_catches_a_shifted_draw():
    fs = _fs()
    a, b = Ledger("stream"), Ledger("replay")
    na = fs.SealedNoise(11, bf16_round=True, ledger=a)
    nb = fs.SealedNoise(12, bf16_round=True, ledger=b)
    na.chunk_noise(1, 32)
    nb.chunk_noise(1, 32)
    report = gate_report(a, b)
    assert not report["pass"] and report["noise_drift"]["reason"].startswith("noise draw 0")


def test_mini_noise_is_bf16_valued():
    fs = _fs()
    n = fs.SealedNoise(3, bf16_round=True).chunk_noise(1, 128)
    assert n.dtype == torch.float32 and torch.equal(n, n.to(BF).float())


@cuda
def test_euler_backward():
    fs = _fs()
    g = torch.Generator(device="cpu").manual_seed(4)
    x = torch.randn(64, 48, generator=g).cuda().requires_grad_(True)
    v = torch.randn(64, 48, generator=g).cuda().requires_grad_(True)
    out = fs.euler_step_pro(x, v, 0.953125, 0.75)
    cot = torch.randn(64, 48, generator=g).cuda()
    out.backward(cot)
    assert torch.equal(x.grad, cot)
    assert torch.equal(v.grad, cot * -0.203125)
