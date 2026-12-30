# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Avatar reference conditioning: identities, FFN/MoE pass, cached KV (RFC #1015 row 27)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from rl_engine.models.vidu_s3 import references as R
from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.config import preset
from rl_engine.models.vidu_s3.joint_attention import BatchPlacement, JointAttention
from rl_engine.reference.vidu_s3 import block as B
from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest

from .conftest import fa4_available

VARIANTS = ["avatar-pro", "avatar-mini"]
R_EMBED = "self_attention.r_embed.weight"


def _session(variant, *, refs=2, chunks=6, layers=2, device="cpu", **kw):
    cfg = S.tiny_config(variant, layers)
    fx = S.random_fixture(cfg, seed=layers, device=device)
    inputs = S.random_inputs(cfg, chunks=chunks, seed=5, num_references=refs, device=device, **kw)
    return cfg, fx, inputs


def _replay_kernels(cfg, backend="golden", placement=None):
    return B.Kernels(
        joint_attention=JointAttention.for_numerics(
            cfg.numerics, backend=backend, self_replay=True, placement=placement
        )
    )


def _video_view(ro):
    """Digests of everything a reference-cache hit must leave unchanged."""
    return {
        e.key: e.digest
        for e in ro.ledger.entries
        if e.key.stream in ("video", "kv") or e.key.name == "latent"
    }


# ------------------------------------------------------------------ identities


def test_identity_table_geometry():
    for variant in VARIANTS:
        assert R.capacity(preset(variant)) == 7  # 8 rows: row 0 is the identity
    assert R.capacity(S.tiny_config("avatar-pro")) == 7
    assert R.reference_ids([(1, 2, 3), (1, 1, 2), (1, 1, 1)]) == [1] * 6 + [2] * 2 + [3]
    cfg = S.tiny_config("avatar-mini")
    R.check_references(cfg, [(1, 1, 1)] * 7)
    with pytest.raises(ValueError):
        R.check_references(cfg, [(1, 1, 1)] * 8)  # no row left
    with pytest.raises(ValueError):
        R.check_references(cfg, [(1, 1, 1)] * 4, limit=R.RELEASED_MAX_REFERENCES)
    with pytest.raises(ValueError):
        R.check_references(cfg, [(0, 1, 1)])
    with pytest.raises(ValueError):
        R.check_references(S.tiny_config("editing-mini"), [(1, 1, 1)])


def test_session_rejects_more_references_than_identity_rows():
    cfg = S.tiny_config("avatar-pro")
    fx = S.random_fixture(cfg, seed=1)
    inputs = S.random_inputs(cfg, chunks=1, num_references=7, seed=1)
    S.rollout(fx, inputs, record_layers=False)  # table capacity is fine
    refs = S.References([torch.zeros(1, 48)] * 8, [(1, 1, 1)] * 8)
    with pytest.raises(ValueError):
        S.rollout(fx, replace(inputs, references=(refs,) * len(inputs.references)))


@pytest.mark.parametrize("variant", VARIANTS)
def test_identity_row_k_tags_exactly_reference_k(variant):
    cfg, fx, inputs = _session(variant, refs=3, chunks=2)
    base = S.rollout(fx, inputs, record_layers=False)

    def with_row(k):
        blocks = []
        for w in fx.blocks:
            w = dict(w)
            t = w[R_EMBED].clone()
            t[k] = t[k] + 1.0
            w[R_EMBED] = t
            blocks.append(w)
        return replace(fx, blocks=tuple(blocks))

    changed = {k: S.rollout(with_row(k), inputs, record_layers=False) for k in range(0, 6)}
    digests = lambda r: [tensor_digest(t) for t in r.latents]  # noqa: E731
    for k in (0, 1, 2, 3):  # identity row and the three used reference rows
        assert digests(changed[k]) != digests(base), k
    for k in (4, 5):  # unused rows are never read
        assert digests(changed[k]) == digests(base), k


@pytest.mark.parametrize("variant", VARIANTS)
def test_reference_order_is_part_of_the_identity(variant):
    cfg, fx, inputs = _session(variant, refs=2, chunks=2)
    swapped_refs = S.References(
        inputs.references[0].latents[::-1], inputs.references[0].grids[::-1]
    )
    swapped = replace(inputs, references=(swapped_refs,) * len(inputs.references))
    a = S.rollout(fx, inputs, record_layers=False)
    b = S.rollout(fx, swapped, record_layers=False)
    assert [tensor_digest(t) for t in a.latents] != [tensor_digest(t) for t in b.latents]


# ------------------------------------------------------------------ FFN / MoE pass


def test_pro_reference_tokens_pass_through_the_video_ffn_and_moe():
    cfg, fx, inputs = _session("avatar-pro", refs=3, chunks=1, layers=3)
    refs_obj = inputs.references[0]
    sess = S._Session(fx, inputs, B.GOLDEN, S.Ledger("t"))
    tokens = sess._ref_tokens(refs_obj)
    n = tokens.shape[0]
    x = torch.randn(6, cfg.hidden_size).bfloat16()
    audio = inputs.audio[1]
    pos = B.avatar_positions(
        cfg,
        frames=1,
        grid=inputs.grid,
        past_frames=0,
        past_audio=0,
        audio_tokens=len(audio),
        reference_grids=refs_obj.grids,
    )
    caption = inputs.prompts[0]
    out = []
    for layer in (0, 1, 2):  # block 0 dense GELU FFN, block 1 MoE, block 2 is the last block
        out.append(
            B.pro_avatar_block(
                cfg,
                fx.blocks[layer],
                layer,
                fx.tables[layer],
                x,
                audio,
                tokens,
                caption,
                2,
                pos,
                [],
                kernels=B.GOLDEN,
            )
        )
    assert "refs" not in out[0].routing and "video" not in out[0].routing  # dense layer: no routing
    assert out[1].routing["refs"].indices.shape == (n, cfg.top_k)  # every ref token is routed
    assert out[1].routing["video"].indices.shape == (6, cfg.top_k)
    for o in out[:2]:  # residual stream of the references actually changed (attention + FFN)
        assert o.refs.shape == tokens.shape and not torch.equal(o.refs, tokens)
    # the last block never updates the references (their output is not read after it)
    assert out[2].refs is tokens and "refs" not in out[2].routing
    assert out[0].reference_kv is not None and out[0].reference_kv[0].shape[0] == n


def test_cached_reference_kv_skips_the_reference_stream():
    cfg, fx, inputs = _session("avatar-pro", refs=2, chunks=1, layers=2)
    refs_obj = inputs.references[0]
    sess = S._Session(fx, inputs, B.GOLDEN, S.Ledger("t"))
    tokens = sess._ref_tokens(refs_obj)
    x = torch.randn(6, cfg.hidden_size).bfloat16()
    audio = inputs.audio[1]
    args = (cfg, fx.blocks[1], 1, fx.tables[1], x, audio)
    pos = B.avatar_positions(
        cfg,
        frames=1,
        grid=inputs.grid,
        past_frames=0,
        past_audio=0,
        audio_tokens=len(audio),
        reference_grids=refs_obj.grids,
    )
    first = B.pro_avatar_block(*args, tokens, inputs.prompts[0], 2, pos, [])
    cached = B.pro_avatar_block(
        *args,
        tokens[:0],
        inputs.prompts[0],
        2,
        pos._replace(references=None),
        [],
        reference_kv=first.reference_kv,
    )
    assert cached.reference_kv is None and "refs" not in cached.routing
    assert torch.equal(cached.video, first.video)  # same video bytes from the cached KV


# ------------------------------------------------------------------ cache behavior


def test_reference_cache_hits_stores_and_invalidation():
    cfg, fx, inputs = _session(
        "avatar-pro", refs=2, chunks=6, reference_changes=[4], prompt_changes=[2]
    )
    ro = S.rollout(fx, inputs, record_layers=False)
    st = ro.condition_stats
    assert st["reference_stores"] == 2  # head references + the update at chunk 4
    assert st["reference_drops"] == 1  # the update invalidated the first cache
    assert st["reference_hits"] > st["reference_stores"]
    off = S.rollout(fx, replace(inputs, cache_references=False), record_layers=False)
    assert (
        off.condition_stats["reference_stores"] == 0 and off.condition_stats["reference_hits"] == 0
    )
    mini = _session("avatar-mini", chunks=3)
    assert S.rollout(mini[1], mini[2], record_layers=False).condition_stats["reference_hits"] == 0


def test_prompt_update_keeps_reference_kv_reference_update_drops_it():
    cfg, fx, inputs = _session("avatar-pro", refs=2, chunks=5, prompt_changes=[2, 4])
    st = S.rollout(fx, inputs, record_layers=False).condition_stats
    assert st["reference_stores"] == 1 and st["reference_drops"] == 0
    cfg, fx, inputs = _session("avatar-pro", refs=2, chunks=5, reference_changes=[2, 4])
    st = S.rollout(fx, inputs, record_layers=False).condition_stats
    assert st["reference_stores"] == 3 and st["reference_drops"] == 2


def test_cache_on_equals_cache_off_bitwise():
    cfg, fx, inputs = _session("avatar-pro", refs=3, chunks=6, reference_changes=[3])
    on = S.rollout(fx, inputs, keep=True)
    off = S.rollout(fx, replace(inputs, cache_references=False), keep=True)
    assert _video_view(on) == _video_view(off)
    assert [tensor_digest(t) for t in on.latents] == [tensor_digest(t) for t in off.latents]


def test_reference_update_changes_outputs_from_that_chunk_only():
    cfg, fx, inputs = _session("avatar-pro", refs=2, chunks=6)
    base = S.rollout(fx, inputs)
    swap = _session("avatar-pro", refs=2, chunks=6, reference_changes=[4])[2]
    swap = replace(swap, seed=inputs.seed)
    # the shared prefix (chunks < 4) must be unchanged: same noise, same references so far
    swapped = S.rollout(
        fx, replace(inputs, references=swap.references[:1] * 0 + _mix(inputs, swap, 4))
    )
    same = [tensor_digest(a) == tensor_digest(b) for a, b in zip(base.latents, swapped.latents)]
    assert all(same[:4]) and not same[4]
    # a rebuilt object with identical content misses the cache but gives identical bytes
    clone = S.References(
        [t.clone() for t in inputs.references[0].latents], inputs.references[0].grids
    )
    refs = tuple(clone if i >= 3 else r for i, r in enumerate(inputs.references))
    again = S.rollout(fx, replace(inputs, references=refs))
    assert again.condition_stats["reference_stores"] == 2
    assert [tensor_digest(t) for t in again.latents] == [tensor_digest(t) for t in base.latents]


def _mix(a, b, at):
    return tuple(a.references[i] if i < at else b.references[i] for i in range(len(a.references)))


# ------------------------------------------------------------------ streaming == replay


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("refs", [1, 3, 7])
def test_replay_matches_rollout_with_references(variant, refs):
    cfg, fx, inputs = _session(
        variant, refs=refs, chunks=7, reference_changes=[5], prompt_changes=[3]
    )
    ro = S.rollout(fx, inputs, keep=True)
    for window in [(1, 2), (4, 4), (5, 7)]:
        rp = S.replay(
            fx.trainable(), inputs, ro.trace, window, kernels=_replay_kernels(cfg), keep=True
        )
        report = S.parity_report(ro.ledger, rp.ledger, window)
        assert report["pass"], report


@pytest.mark.parametrize("variant", VARIANTS)
def test_replay_with_caching_off_and_reference_gradient_freeze(variant):
    cfg, fx, inputs = _session(variant, refs=3, chunks=4, cache_references=False)
    ro = S.rollout(fx, inputs, keep=True)
    tfx = fx.trainable()
    rp = S.replay(tfx, inputs, ro.trace, (2, 4), kernels=_replay_kernels(cfg), keep=True)
    assert S.parity_report(ro.ledger, rp.ledger, (2, 4))["pass"]
    S.probe_loss(rp.velocities).backward()
    for w in tfx.blocks:
        grad = w[R_EMBED].grad
        assert grad is not None and grad[0].abs().sum() > 0  # the video identity is trained
        assert torch.count_nonzero(grad[1:]) == 0  # reference identities sit in frozen segments


@pytest.mark.skipif(not fa4_available(), reason="needs CUDA and the FA4 CuTe core")
@pytest.mark.parametrize("variant", VARIANTS)
def test_strict_replay_with_references_and_batch_placement(variant):
    cfg, fx, inputs = _session(variant, refs=3, chunks=7, reference_changes=[6], device="cuda")
    strict = B.Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend="fa4"))
    with S.deterministic_algorithms():
        ro = S.rollout(fx, inputs, kernels=strict, keep=True)
        for placement in (None, BatchPlacement(3, 1, seed=1)):
            rp = S.replay(
                fx.trainable(),
                inputs,
                ro.trace,
                (5, 7),
                kernels=_replay_kernels(cfg, "fa4", placement),
                keep=True,
            )
            assert S.parity_report(ro.ledger, rp.ledger, (5, 7))["pass"]
