# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 24: patch embed, audio embed, velocity head, patchify and its inverse."""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.config import preset
from rl_engine.reference.vidu_s3 import block as B
from rl_engine.reference.vidu_s3 import ops

BF = torch.bfloat16
VARIANTS = ("avatar-mini", "avatar-pro", "editing-mini", "editing-pro")
needs_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="the TMA GEMM needs SM90 or later",
)


# ------------------------------------------------------------------------------- patchify


@pytest.mark.parametrize("grid", [(1, 3, 4), (3, 2, 5), (2, 1, 1)])
def test_unpatchify_is_the_exact_inverse(grid):
    ids = torch.arange(48 * grid[0] * grid[1] * grid[2]).view(1, 48, *grid)
    tokens = B.patchify(ids)
    assert tokens.shape == (grid[0] * grid[1] * grid[2], 48)
    assert torch.equal(B.unpatchify(tokens, grid), ids)
    assert torch.equal(B.patchify(B.unpatchify(tokens, grid)), tokens)
    # token (f, y, x) holds that cell's channels
    f, y, x = (n - 1 for n in grid)
    assert torch.equal(tokens[(f * grid[1] + y) * grid[2] + x], ids[0, :, f, y, x])


def test_patchify_keeps_every_bf16_bit_pattern_and_transposes_gradients():
    bits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(1, 16, 4, 32, 32)
    there = B.unpatchify(B.patchify(bits.view(BF)), (4, 32, 32))
    assert torch.equal(there.view(torch.int16), bits)
    latent = torch.randn(1, 48, 2, 3, 4, requires_grad=True)
    g = torch.randn(24, 48)
    B.patchify(latent).backward(g)
    assert torch.equal(latent.grad, B.unpatchify(g, (2, 3, 4)))


def test_patchify_and_audio_tokens_refuse_bad_shapes():
    with pytest.raises(ValueError, match="latent"):
        B.patchify(torch.zeros(2, 48, 1, 2, 2))
    with pytest.raises(ValueError, match="grid"):
        B.unpatchify(torch.zeros(5, 48), (1, 2, 2))
    with pytest.raises(ValueError, match="lengths"):
        B.audio_tokens(torch.zeros(1, 64, 3), torch.zeros(1, 768, 4))


def test_audio_tokens_put_dac_before_speech():
    dac, speech = torch.randn(1, 64, 5), torch.randn(1, 768, 5)
    tokens = B.audio_tokens(dac, speech)
    assert tokens.shape == (5, 832)
    assert torch.equal(tokens[2, :64], dac[0, :, 2]) and torch.equal(
        tokens[2, 64:], speech[0, :, 2]
    )


# ------------------------------------------------------------------------------- the seam


def test_default_kernels_still_compose_linear_and_norm():
    cfg = S.tiny_config("avatar-mini")
    w = S.random_global_weights(cfg, seed=1)
    x = torch.randn(7, 48).to(BF)
    want = ops.rms_norm(
        F.linear(x, w["patch_embed.0.weight"], w["patch_embed.0.bias"]),
        w["patch_embed.1.weight"],
        weight_in_fp32=True,
    )
    assert B.GOLDEN.embed is None and B.GOLDEN.velocity_head is None
    assert torch.equal(B.patch_embed(cfg, w, x), want)
    seen = []
    k = B.Kernels(
        embed=lambda cfg, x, *rest: seen.append(len(rest)) or x,
        velocity_head=lambda cfg, x, *rest: seen.append(len(rest)) or x,
    )
    B.patch_embed(cfg, w, x, "a_embed", kernels=k)
    B.final_layer(cfg, w, x, x, 0, kernels=k)
    assert seen == [3, 4]


def test_audio_embed_weights_do_not_move_the_other_draws():
    avatar = S.tiny_config("avatar-mini")
    silent = dataclasses.replace(avatar, dac_channels=0, speech_channels=0)
    a, b = (S.random_global_weights(c, seed=4) for c in (avatar, silent))
    assert set(a) - set(b) == {f"a_embed.{n}" for n in ("0.weight", "0.bias", "1.weight")}
    assert all(torch.equal(a[k], b[k]) for k in b)


@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini"])
def test_audio_features_replay_and_embed_head_gradients(variant):
    cfg = S.tiny_config(variant)
    fx = S.random_fixture(cfg, seed=1)
    inputs = S.random_inputs(cfg, chunks=2, seed=2, audio_features=True)
    assert inputs.audio[1].shape[-1] == 832
    ro = S.rollout(fx, inputs, keep=True)
    hidden = tuple(B.patch_embed(cfg, fx.globals, a, "a_embed") for a in inputs.audio)
    same = dataclasses.replace(inputs, audio=hidden, audio_features=False)
    assert torch.equal(S.rollout(fx, same).latents[-1], ro.latents[-1])
    assert not any(t.requires_grad for t in fx.trainable().globals.values())
    tfx = fx.trainable(embed_head=True)
    rp = S.replay(tfx, inputs, ro.trace, (1, 2), keep=True)
    assert S.parity_report(ro.ledger, rp.ledger, (1, 2))["pass"]
    S.probe_loss(rp.velocities).backward()
    assert None not in S.embed_head_grad_digests(tfx).values()


# ------------------------------------------------------------------------------- strict kernels


def _rand(*shape, seed, scale=1.0, dtype=BF):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, generator=g, device="cuda") * scale).to(dtype)


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def _case(variant, kind, tokens, hidden=256):
    """``(run(kernels, rows), exact)``; both give output, dx and weight gradients."""
    cfg = dataclasses.replace(
        preset(variant), hidden_size=hidden, num_attention_heads=hidden // 128
    )
    width = {"patch": 48, "audio": 832, "head": hidden}[kind]
    out = 48 if kind == "head" else hidden
    x, g = _rand(tokens, width, seed=1), _rand(tokens, out, seed=2)
    if kind == "head":
        w = {
            "final_layer.linear.weight": _rand(48, hidden, seed=3, scale=hidden**-0.5),
            "final_layer.linear.bias": _rand(48, seed=4, scale=0.1),
            "table": 1 + _rand(4, hidden, seed=5, scale=0.1),
        }
    else:
        w = {
            "e.0.weight": _rand(hidden, width, seed=3, scale=width**-0.5),
            "e.0.bias": _rand(hidden, seed=4, scale=0.1),
            "e.1.weight": 1 + _rand(hidden, seed=5, scale=0.1),
        }

    def run(kernels, rows=slice(None)):
        leaves = {k: t.clone().requires_grad_(True) for k, t in w.items()}
        xi = x[rows].clone().requires_grad_(True)
        if kind == "head":
            y = B.final_layer(cfg, leaves, leaves["table"], xi, 2, kernels=kernels)
        else:
            y = B.patch_embed(cfg, leaves, xi, "e", kernels=kernels)
        y.backward(g[rows])
        return [y.detach(), xi.grad, *(t.grad for t in leaves.values())]

    d = [t.double().requires_grad_(True) for t in (x, *w.values())]

    def norm(z):
        return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)

    if kind == "head":
        y = F.linear(norm(d[0]) * d[3][2], d[1], d[2])
    else:
        y = norm(F.linear(d[0], d[1], d[2])) * d[3]
    y.backward(g.double())
    return run, [y.detach(), *(t.grad for t in d)]


def _strict():
    from rl_engine.models.vidu_s3.strict_kernels import with_embed_head

    return with_embed_head(B.Kernels())


@needs_sm90
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("kind,tokens", [("patch", 333), ("audio", 25), ("head", 333)])
def test_strict_matches_fp64_and_repeats(variant, kind, tokens):
    run, exact = _case(variant, kind, tokens)
    ours, again, eager = run(_strict()), run(_strict()), run(B.GOLDEN)
    for a, b, e, x in zip(ours, again, eager, exact):
        assert torch.equal(a, b)
        assert a.dtype == BF and _rel(a, x) <= max(1.05 * _rel(e, x), 4e-3)


@needs_sm90
@pytest.mark.parametrize("variant", ["avatar-mini", "avatar-pro"])
@pytest.mark.parametrize("kind", ["patch", "audio", "head"])
def test_a_row_does_not_depend_on_the_other_rows(variant, kind):
    run, _ = _case(variant, kind, 200)
    y, dx = run(_strict())[:2]
    perm = torch.randperm(200, generator=torch.Generator().manual_seed(0)).cuda()
    for rows in (slice(0, 1), slice(5, 22), slice(63, 200), perm):
        py, pdx = run(_strict(), rows)[:2]
        assert torch.equal(py, y[rows]) and torch.equal(pdx, dx[rows])


@needs_sm90
@pytest.mark.parametrize("hidden", [256, 512, 4096])
@pytest.mark.parametrize("kind", ["patch", "audio", "head"])
def test_pro_forward_equals_the_strict_chain(kind, hidden):
    from rl_engine.backends.cuda.vidu_s3.dense_mlp import strict_linear
    from rl_engine.models.vidu_s3.strict_kernels import _norm

    run, _ = _case("avatar-pro", kind, 130, hidden)
    chain = B.Kernels(linear=strict_linear, norm=_norm)
    assert torch.equal(run(_strict())[0], run(chain)[0])


@needs_sm90
def test_no_tokens_and_bad_arguments():
    from rl_engine.backends.cuda.vidu_s3 import embed_head as eh

    w, b = _rand(256, 48, seed=1).requires_grad_(True), _rand(256, seed=2)
    y = eh.embed(w.new_empty((0, 48)), w, b, b, order="pro")
    y.sum().backward()
    assert y.shape == (0, 256) and not w.grad.any()
    x, fw, fb = _rand(3, 256, seed=3), _rand(48, 256, seed=4), _rand(48, seed=5)
    with pytest.raises(ValueError, match="order"):
        eh.embed(_rand(3, 48, seed=1), w, b, b, order="other")
    with pytest.raises(ValueError, match="bias"):
        eh.embed(_rand(3, 48, seed=1), w, fb, b, order="pro")
    with pytest.raises(TypeError, match="bf16"):
        eh.velocity_head(x.float(), x, 0, fw, fb)
    with pytest.raises(IndexError):
        eh.velocity_head(x, x, 3, fw, fb)
    with pytest.raises(ValueError, match="table"):
        eh.velocity_head(x, x[:, :128], 0, fw, fb)


@needs_sm90
def test_scale_table_is_the_release_and_trains_through_the_head():
    from rl_engine.backends.cuda.vidu_s3 import embed_head as eh

    t, w, b = _rand(4, 256, seed=1), _rand(256, 256, seed=2, scale=0.02), _rand(256, seed=3)
    golden = ops.final_scale_table(tuple(t.cpu().split(1)), w.cpu(), b.cpu())
    x, fw, fb = _rand(90, 256, seed=4), _rand(48, 256, seed=5, scale=1 / 16), _rand(48, seed=6)
    g = _rand(90, 48, seed=7)

    def run():
        leaves = [z.clone().requires_grad_(True) for z in (t, w, b)]
        table = eh.final_scale_table(*leaves, dtype=torch.float32)
        assert torch.equal(table.detach().to(BF).cpu(), golden)
        (eh.velocity_head(x, table, 1, fw, fb) + eh.velocity_head(x, table, 3, fw, fb)).backward(g)
        return [z.grad for z in leaves]

    d = [z.double().requires_grad_(True) for z in (t, w, b)]
    table = 1 + F.linear(F.silu(d[0]), d[1], d[2])
    n = x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + 1e-6)
    y = sum(F.linear(n * table[s], fw.double(), fb.double()) for s in (1, 3))
    y.backward(g.double())
    for a, again, e in zip(run(), run(), d):
        assert torch.equal(a, again) and _rel(a, e.grad) < 1e-2


@needs_sm90
@pytest.mark.parametrize("dtype", [BF, torch.float32])
def test_scale_table_bias_gradient_keeps_the_bias_device_and_dtype(dtype):
    from rl_engine.backends.cuda.vidu_s3 import embed_head as eh

    t, w, b = _rand(4, 256, seed=1), _rand(256, 256, seed=2, scale=0.02), _rand(256, seed=3)
    g = _rand(4, 256, seed=8).float()

    def run(bias):
        eh.final_scale_table(t, w.clone().requires_grad_(True), bias, dtype=torch.float32).backward(
            g
        )
        return bias.grad

    got = run(b.to("cpu", dtype).requires_grad_(True))
    assert (got.device.type, got.dtype) == ("cpu", dtype)
    assert torch.equal(got.to("cuda", BF), run(b.clone().requires_grad_(True)))


@needs_sm90
@pytest.mark.parametrize("variant", ["avatar-mini", "avatar-pro"])
def test_head_weight_gradient_alone_equals_the_full_backward(variant):
    from rl_engine.backends.cuda.vidu_s3 import embed_head as eh

    x, table = _rand(70, 512, seed=1), _rand(4, 512, seed=2)
    w, b, g = _rand(48, 512, seed=3), _rand(48, seed=4), _rand(70, 48, seed=5)

    def grad_w(train):
        leaves = [t.clone().requires_grad_(train or t is w) for t in (x, table, w, b)]
        eh.velocity_head(leaves[0], leaves[1], 2, leaves[2], leaves[3]).backward(g)
        return leaves[2].grad

    assert torch.equal(grad_w(False), grad_w(True))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_embed_and_head_run_on_a_gpu_that_is_not_the_current_one():
    from rl_engine.backends.cuda.vidu_s3 import embed_head as eh

    x, w, b, n = (
        _rand(9, 64, seed=1),
        _rand(256, 64, seed=2),
        _rand(256, seed=3),
        _rand(256, seed=4),
    )
    h, table = _rand(9, 256, seed=5), _rand(4, 256, seed=6)
    hw, hb = _rand(48, 256, seed=7), _rand(48, seed=8)

    def run(dev):
        leaves = [t.detach().to(dev).requires_grad_(True) for t in (x, w, b, n, h, table, hw, hb)]
        out = eh.embed(*leaves[:4], order="pro")
        head = eh.velocity_head(leaves[4], leaves[5], 1, leaves[6], leaves[7])
        (out.float().sum() + head.float().sum()).backward()
        return [t.detach().to("cuda:0") for t in (out, head, *(q.grad for q in leaves))]

    assert torch.cuda.current_device() == 0
    assert all(torch.equal(a, c) for a, c in zip(run("cuda:0"), run("cuda:1"), strict=True))
    with pytest.raises(ValueError, match="bias must be on"):
        eh.embed(x, w, b.to("cuda:1"), n, order="pro")
