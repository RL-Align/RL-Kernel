# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The full strict kernel set in the streaming path, and the TMA dense GEMM it uses."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.vidu_s3 import streaming as S

from .conftest import fa4_available

BF = torch.bfloat16
needs_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="the TMA GEMM needs SM90 or later",
)


def _rand(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, generator=g, device="cuda") * scale).to(BF)


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


@needs_sm90
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("n,k", [(384, 256), (48, 256), (256, 48), (300, 260)])
def test_strict_linear_matches_fp64_and_ignores_other_rows(n, k, bias):
    from rl_engine.backends.cuda.vidu_s3.dense_mlp import strict_linear

    x, w = _rand(333, k, seed=1), _rand(n, k, seed=2, scale=k**-0.5)
    b = _rand(n, seed=3) if bias else None
    dy = _rand(333, n, seed=4)

    def run(rows):
        leaves = [t.clone().requires_grad_(True) for t in (x[rows], w)]
        y = strict_linear(leaves[0], leaves[1], b)
        y.backward(dy[rows])
        return y.detach(), leaves[0].grad, leaves[1].grad

    y, dx, dw = run(slice(None))
    for rows in (slice(0, 1), slice(7, 140), slice(332, 333)):
        py, pdx, _ = run(rows)
        assert torch.equal(py, y[rows]) and torch.equal(pdx, dx[rows])
    exact = x.double() @ w.double().t() + (0 if b is None else b.double())
    assert _rel(y, exact) < 5e-3
    assert _rel(dx, dy.double() @ w.double()) < 5e-3
    assert _rel(dw, dy.double().t() @ x.double()) < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_strict_linear_refuses_a_gpu_without_tma(monkeypatch):
    from rl_engine.backends.cuda.vidu_s3.dense_mlp import strict_linear

    x, w = _rand(2, 128, seed=1), _rand(16, 128, seed=2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 0))
    with pytest.raises(ValueError, match="SM90"):
        strict_linear(x, w)


@needs_sm90
@pytest.mark.parametrize("kind", ["gelu", "swiglu"])
@pytest.mark.parametrize("rank", [8, 5])
def test_tma_mlp_lora_gradients_match_fp64(kind, rank):
    from rl_engine.backends.cuda.vidu_s3 import dense_mlp as dm

    width, ff = 512, 512 if kind == "gelu" else 256
    x = _rand(70, 256, seed=1)
    w1, w2 = _rand(width, 256, seed=2, scale=1 / 16), _rand(256, ff, seed=3, scale=ff**-0.5)
    fac = [
        _rand(rank, 256, seed=4, scale=1 / 16),
        _rand(width, rank, seed=5, scale=rank**-0.5),
        _rand(rank, ff, seed=6, scale=ff**-0.5),
        _rand(256, rank, seed=7, scale=rank**-0.5),
    ]
    cot = _rand(70, 256, seed=8)
    leaves = [t.clone().requires_grad_(True) for t in (x, *fac)]
    l1, l2 = dm.LoRA(leaves[1], leaves[2], 0.5), dm.LoRA(leaves[3], leaves[4], 0.5)
    y = dm.dense_mlp(leaves[0], w1, w2, kind=kind, lora1=l1, lora2=l2, gemm="tma")
    y.backward(cot)

    e = [t.double().requires_grad_(True) for t in (x, *fac)]
    h = F.linear(e[0], w1.double()) + 0.5 * e[0] @ e[1].t() @ e[2].t()
    act = F.gelu(h) if kind == "gelu" else F.silu(h.chunk(2, -1)[0]) * h.chunk(2, -1)[1]
    out = F.linear(act, w2.double()) + 0.5 * act @ e[3].t() @ e[4].t()
    out.backward(cot.double())
    assert _rel(y, out) < 1e-2
    for got, want in zip(leaves, e):
        assert _rel(got.grad, want.grad) < 1.5e-2

    zero = dm.dense_mlp(
        x, w1, w2, kind=kind, gemm="tma", lora1=dm.LoRA(fac[0], torch.zeros_like(fac[1]), 0.5)
    )
    assert torch.equal(zero, dm.dense_mlp(x, w1, w2, kind=kind, gemm="tma"))


def _config(variant):
    cfg = S.tiny_config(variant)
    return S.strict_moe_geometry(cfg) if cfg.is_moe else cfg


@pytest.mark.skipif(not fa4_available(), reason="needs FA4 on CUDA")
@needs_sm90
@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini"])
def test_full_strict_streaming_equals_replay_and_ignores_packing(variant):
    from rl_engine.models.vidu_s3.joint_attention import BatchPlacement
    from rl_engine.models.vidu_s3.strict_kernels import packed_kernels, strict_kernels

    cfg = _config(variant)
    fx = S.random_fixture(cfg, seed=1, device="cuda")
    inputs = S.random_inputs(
        cfg, chunks=8, seed=2, prompt_changes=(4,), reference_changes=(6,), device="cuda"
    )
    ro = S.rollout(fx, inputs, kernels=strict_kernels(cfg), keep=True)
    assert ro.evicted
    grads = []
    for kernels in (
        strict_kernels(cfg, replay=True),
        strict_kernels(cfg, replay=True),
        packed_kernels(
            strict_kernels(cfg, replay=True, placement=BatchPlacement(3, 1, seed=3)), 37, 200
        ),
    ):
        tfx = fx.trainable()
        rp = S.replay(tfx, inputs, ro.trace, (5, 6), kernels=kernels, keep=True)
        report = S.parity_report(ro.ledger, rp.ledger, (5, 6))
        assert report["pass"], report["first_drift"] if "first_drift" in report else report
        S.probe_loss(rp.velocities).backward()
        names = ("self_attention.x_qkv.weight", "self_attention.x_proj.weight")
        grads.append(S.grad_digests(tfx, names))
    assert None not in grads[0].values() and grads[0] == grads[1]


@pytest.mark.skipif(not fa4_available(), reason="needs FA4 on CUDA")
@needs_sm90
@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini"])
def test_full_strict_set_stays_close_to_the_golden(variant):
    from rl_engine.models.vidu_s3.strict_kernels import strict_kernels

    cfg = _config(variant)
    fx = S.random_fixture(cfg, seed=1, device="cuda")
    inputs = S.random_inputs(cfg, chunks=2, seed=2, device="cuda")
    golden = S.rollout(fx, inputs).latents[-1]
    strict = S.rollout(fx, inputs, kernels=strict_kernels(cfg)).latents[-1]
    assert math.isfinite(_rel(strict, golden)) and _rel(strict, golden) < 5e-2


@pytest.mark.skipif(not fa4_available(), reason="needs FA4 on CUDA")
@needs_sm90
@pytest.mark.parametrize("variant", ["editing-pro", "editing-mini"])
def test_full_strict_editing_streaming_equals_replay(variant):
    from rl_engine.models.vidu_s3.strict_kernels import strict_kernels

    cfg = _config(variant)
    fx = S.random_fixture(cfg, seed=1, device="cuda")
    inputs = S.random_editing_inputs(
        cfg, chunks=10, grid=(3, 4), seed=2, references=2, device="cuda"
    )
    ro = S.rollout(fx, inputs, kernels=strict_kernels(cfg), keep=True)
    golden = S.rollout(fx, inputs).latents[0]
    assert ro.evicted and _rel(ro.latents[0], golden) < 5e-2
    rp = S.replay(
        fx.trainable(), inputs, ro.trace, (6, 9), kernels=strict_kernels(cfg, replay=True)
    )
    report = S.parity_report(ro.ledger, rp.ledger, (6, 9))
    assert report["pass"], report["first_drift"]


@pytest.mark.skipif(not fa4_available(), reason="needs FA4 on CUDA")
@needs_sm90
@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini", "editing-pro", "editing-mini"])
def test_adapter_updates_keep_parity_under_the_full_strict_set(variant):
    from benchmarks.vidu_s3 import row44_full_model_gate as R
    from benchmarks.vidu_s3._gate import Gate
    from benchmarks.vidu_s3.row53_full_mini_gate import session_for

    fx = S.random_fixture(_config(variant), seed=1, device="cuda")
    _, inputs, windows = session_for(fx.cfg, None, "cuda", grid=(3, 4))
    g = Gate("t")
    with S.deterministic_algorithms():
        R.run(g, fx, inputs, windows[-1], steps=3, rank=4, lr=2e-3, arm="full")
    assert all(c["pass"] for c in g.checks), [c for c in g.checks if not c["pass"]]
