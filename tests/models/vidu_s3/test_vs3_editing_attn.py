# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Editing Mini frame-aligned attention and streaming/replay parity (RFC #1015 row 28)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.config import NUMERICS
from rl_engine.models.vidu_s3.joint_attention import BatchPlacement, JointAttention
from rl_engine.reference.vidu_s3 import block as B
from rl_engine.reference.vidu_s3.rope import temporal_rotary, video_rotary
from rl_engine.validation.models.vidu_s3_trajectory import Ledger, tensor_digest

from .conftest import fa4_available


def _session(*, device="cpu", chunks=10, layers=2, references=2):
    cfg = S.tiny_config("editing-mini", layers)
    fx = S.random_fixture(cfg, seed=layers, device=device)
    inputs = S.random_editing_inputs(
        cfg, chunks=chunks, seed=5, references=references, device=device
    )
    return cfg, fx, inputs


def _replay_kernels(cfg, backend="golden", placement=None):
    return B.Kernels(
        joint_attention=JointAttention.for_numerics(
            cfg.numerics, backend=backend, self_replay=True, placement=placement
        )
    )


def _digests(result):
    return [tensor_digest(t) for t in result.latents]


# ------------------------------------------------------------------ geometry / positions


def test_editing_positions_are_compacted_m_rope_pow_tables():
    cfg = S.tiny_config("editing-mini")
    assert NUMERICS["editing-mini"].rope_mode == "pow"
    for cached in (0, 1, 3, 7):
        pos = B.editing_positions(cfg, grid=(2, 3), cached=cached)
        want = video_rotary(((1, 2, 3),), cached, 128, "cpu", mode="pow")
        assert torch.equal(pos.video.cos, want.cos) and torch.equal(pos.video.sin, want.sin)
        sink = min(1, cached)
        assert pos.sink_chunks == sink
        if cached > sink:
            win = video_rotary(((cached - sink, 2, 3),), sink, 128, "cpu", mode="pow")
            assert torch.equal(pos.window.cos, win.cos)
        else:
            assert pos.window is None
        seg = temporal_rotary(1, 1, 128, "cpu", mode="pow", dtype=torch.bfloat16)
        assert torch.equal(pos.source_segment.cos, seg.cos)
    rp = B.editing_reference_positions(cfg, [(1, 2, 3), (1, 1, 2)])
    pinned = video_rotary(((1, 2, 3), (1, 1, 2)), 0, 128, "cpu", mode="pow", pinned=True)
    assert torch.equal(rp.refs.cos, pinned.cos)
    with pytest.raises(ValueError):
        B.editing_reference_positions(cfg, [(1, 1, 1)] * 3)


def test_every_frame_commits_the_last_evaluation():
    cfg, fx, inputs = _session(chunks=9)
    ro = S.rollout(fx, inputs, keep=True)
    assert [t.commit_step for t in ro.trace] == [1] * 9  # no clean head in Editing
    assert ro.evicted == [1, 2]  # sink 1 + window 6 of 9 frames
    # first denoised frame is a sink: roped K; later frames are stored normed and un-roped
    s = S._Session(fx, inputs, B.GOLDEN, Ledger("x"))
    assert s.cache.layout == "editing" and s.cache.commit_step(0) == 1


# ------------------------------------------------------------------ streaming == replay


def test_replay_windows_match_rollout_bitwise():
    cfg, fx, inputs = _session()
    ro = S.rollout(fx, inputs, keep=True)
    for window in [(0, 1), (2, 4), (0, 9), (7, 9), (9, 9)]:
        rp = S.replay(
            fx.trainable(), inputs, ro.trace, window, kernels=_replay_kernels(cfg), keep=True
        )
        report = S.parity_report(ro.ledger, rp.ledger, window)
        assert report["pass"], report
        assert report["compared_entries"] > 0 and report["noise_draws"] == window[1] + 1


@pytest.mark.parametrize("references", [1, 2])
def test_reference_count_and_joint_order_do_not_change_parity(references):
    cfg, fx, inputs = _session(chunks=8, references=references)
    ro = S.rollout(fx, inputs, kernels=_replay_kernels(cfg), keep=True)
    plain = S.rollout(fx, inputs, keep=True)  # un-segmented golden attention, one concat
    assert _digests(ro) == _digests(plain)
    rp = S.replay(fx.trainable(), inputs, ro.trace, (3, 7), kernels=_replay_kernels(cfg), keep=True)
    assert S.parity_report(ro.ledger, rp.ledger, (3, 7))["pass"]


def test_gate_locates_first_drift_in_editing():
    cfg, fx, inputs = _session(chunks=6)
    ro = S.rollout(fx, inputs, keep=True)
    trace = list(ro.trace)
    bad = trace[2].committed_latent.clone()
    bad[0, 0] += 1.0
    trace[2] = replace(trace[2], committed_latent=bad)
    rp = S.replay(fx, inputs, trace, (4, 5), grad=False, keep=True)
    drift = S.parity_report(ro.ledger, rp.ledger, (4, 5))["first_drift"]
    assert (drift["chunk"], drift["stream"], drift["layer"]) == (2, "kv", 0)
    # a stale prefill (different references) drifts in the recomputed reference KV (chunk -1)
    other = replace(inputs, references=S.random_editing_inputs(cfg, chunks=6, seed=9).references)
    rp = S.replay(fx, other, ro.trace, (4, 5), grad=False, keep=True)
    drift = S.parity_report(ro.ledger, rp.ledger, (4, 5))["first_drift"]
    assert drift["chunk"] == -1


def test_replay_window_validation():
    cfg, fx, inputs = _session(chunks=3)
    ro = S.rollout(fx, inputs)
    for bad in [(-1, 1), (2, 1), (1, 3)]:
        with pytest.raises(ValueError):
            S.replay(fx, inputs, ro.trace, bad)
    S.replay(fx, inputs, ro.trace, (0, 0), grad=False)  # chunk 0 is a normal chunk


# ------------------------------------------------------------------ frame alignment


def test_target_frame_t_sees_source_frame_t_only():
    cfg, fx, inputs = _session(chunks=6)
    base = S.rollout(fx, inputs)
    t = 3
    src = list(inputs.source)
    src[t] = src[t] + 0.5
    moved = S.rollout(fx, replace(inputs, source=tuple(src)))
    same = [a == b for a, b in zip(_digests(base), _digests(moved))]
    assert same[:t] == [True] * t  # earlier frames never see a later source frame
    assert not same[t]  # the aligned frame does
    # swapping the source frames of two chunks changes both chunks (alignment is by index)
    sw = list(inputs.source)
    sw[1], sw[2] = sw[2], sw[1]
    swapped = S.rollout(fx, replace(inputs, source=tuple(sw)))
    d = [a != b for a, b in zip(_digests(base), _digests(swapped))]
    assert d[1] and d[2] and not d[0]


def _block_inputs(cfg, fx, cached=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = 6
    x, src = (torch.randn(n, cfg.hidden_size, generator=g).bfloat16() for _ in range(2))
    pos = B.editing_positions(cfg, grid=(2, 3), cached=cached)
    refs = torch.randn(4, cfg.hidden_size, generator=g).bfloat16()
    cap = torch.randn(5, cfg.hidden_size, generator=g).bfloat16()
    rpos = B.editing_reference_positions(cfg, [(1, 2, 2)])
    _, _, cond = B.mini_editing_prefill(cfg, fx.blocks[0], 0, fx.tables[0], refs, cap, rpos)
    hk = [
        torch.randn(n, cfg.num_attention_heads, 128, generator=g).bfloat16() for _ in range(cached)
    ]
    hv = [
        torch.randn(n, cfg.num_attention_heads, 128, generator=g).bfloat16() for _ in range(cached)
    ]
    sink = pos.sink_chunks
    keys = hk[:sink] + ([torch.cat(hk[sink:])] if cached > sink else [])
    vals = hv[:sink] + ([torch.cat(hv[sink:])] if cached > sink else [])
    return x, src, cond, (keys, vals), pos


def test_source_stream_attends_only_itself_and_target_reads_source():
    cfg, fx, _ = _session()
    x, src, cond, hist, pos = _block_inputs(cfg, fx)
    w, tb = fx.blocks[0], fx.tables[0]
    base = B.mini_editing_block(cfg, w, tb, x, src, 2, cond, hist, pos, cache_sink=False)
    # history, references and caption are invisible to the source stream
    hk, hv = hist
    other_hist = ([k + 1 for k in hk], [v - 1 for v in hv])
    other_cond = B.EditingConditions(
        (cond.reference[0] + 1, cond.reference[1] - 1), (cond.caption[0] + 1, cond.caption[1])
    )
    o1 = B.mini_editing_block(cfg, w, tb, x, src, 2, cond, other_hist, pos, cache_sink=False)
    o2 = B.mini_editing_block(cfg, w, tb, x, src, 2, other_cond, hist, pos, cache_sink=False)
    assert torch.equal(o1.source, base.source) and torch.equal(o2.source, base.source)
    assert not torch.equal(o1.target, base.target) and not torch.equal(o2.target, base.target)
    # the target reads the source frame (and the source does not read the target)
    o3 = B.mini_editing_block(cfg, w, tb, x, src + 1, 2, cond, hist, pos, cache_sink=False)
    assert not torch.equal(o3.target, base.target)
    o4 = B.mini_editing_block(cfg, w, tb, x + 1, src, 2, cond, hist, pos, cache_sink=False)
    assert torch.equal(o4.source, base.source)


def test_cache_sink_stores_roped_k_other_frames_store_normed_k():
    cfg, fx, _ = _session()
    x, src, cond, hist, pos = _block_inputs(cfg, fx)
    w, tb = fx.blocks[0], fx.tables[0]
    sink = B.mini_editing_block(cfg, w, tb, x, src, 1, cond, hist, pos, cache_sink=True)
    raw = B.mini_editing_block(cfg, w, tb, x, src, 1, cond, hist, pos, cache_sink=False)
    assert torch.equal(sink.current[1], raw.current[1])  # V identical
    assert not torch.equal(sink.current[0], raw.current[0])
    assert torch.equal(B.apply_rotary(raw.current[0], pos.video), sink.current[0])
    assert torch.equal(sink.target, raw.target)  # what is cached never changes the output


# ------------------------------------------------------------------ gradients


def test_replay_gradients_reach_window_weights_not_frozen_streams():
    cfg, fx, inputs = _session(chunks=5)
    ro = S.rollout(fx, inputs)
    tfx = fx.trainable()
    rp = S.replay(tfx, inputs, ro.trace, (3, 4), kernels=_replay_kernels(cfg))
    assert len(rp.velocities) == 2 * (len(cfg.numerics.timesteps) - 1)
    S.probe_loss(rp.velocities).backward()
    grads = S.grad_digests(tfx, ["self_attention.x_qkv.weight", "self_attention.c_qkv.weight"])
    assert all(grads[f"{i}.self_attention.x_qkv.weight"] for i in range(cfg.num_layers))
    # caption / reference KV are prefilled once and frozen: no loss path reaches c_qkv
    assert all(grads[f"{i}.self_attention.c_qkv.weight"] is None for i in range(cfg.num_layers))
    tfx2 = fx.trainable()
    rp2 = S.replay(tfx2, inputs, ro.trace, (3, 4), kernels=_replay_kernels(cfg))
    S.probe_loss(rp2.velocities).backward()
    assert S.grad_digests(tfx2, ["self_attention.x_qkv.weight"]) == {
        k: v for k, v in grads.items() if k.endswith("x_qkv.weight")
    }


def test_editing_pro_is_out_of_scope():
    with pytest.raises(ValueError):
        S.tiny_config("editing-pro")


@pytest.mark.skipif(not fa4_available(), reason="needs CUDA and the FA4 CuTe core")
def test_strict_replay_with_batch_placement():
    cfg, fx, inputs = _session(device="cuda", chunks=9)
    strict = B.Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend="fa4"))
    with S.deterministic_algorithms():
        ro = S.rollout(fx, inputs, kernels=strict, keep=True)
        for placement in (None, BatchPlacement(3, 1, seed=1)):
            rp = S.replay(
                fx.trainable(),
                inputs,
                ro.trace,
                (5, 8),
                kernels=_replay_kernels(cfg, "fa4", placement),
                keep=True,
            )
            report = S.parity_report(ro.ledger, rp.ledger, (5, 8))
            assert report["pass"], report
