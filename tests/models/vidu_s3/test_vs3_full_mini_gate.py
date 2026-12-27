# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 53: sessions and the lean training view of the full-Mini gate (CPU)."""

from __future__ import annotations

import pytest
import torch

from benchmarks.vidu_s3.row53_full_mini_gate import LeanFixture, session_for
from benchmarks.vidu_s3.streaming_replay_gate import GRAD_NAMES
from rl_engine.models.vidu_s3 import streaming as S


def _lean(layers: int = 2, variant: str = "avatar-mini") -> LeanFixture:
    cfg = S.tiny_config(variant, layers)
    fx = S.random_fixture(cfg, seed=3, device="cpu")
    return LeanFixture(
        fx.cfg, fx.layer_ids, fx.blocks, fx.globals, fx.tables, fx.final_scale, fx.device
    )


def test_trainable_clones_only_probe_weights_and_shares_the_rest():
    fx = _lean()
    tr = fx.trainable()
    for base, view in zip(fx.blocks, tr.blocks):
        for name, t in base.items():
            v = view[name]
            if name in GRAD_NAMES and t.is_floating_point():
                assert v.requires_grad and v.data_ptr() != t.data_ptr()
                assert torch.equal(v, t)
            else:
                assert v.data_ptr() == t.data_ptr() and not v.requires_grad


def test_probe_gradients_reach_every_block():
    fx = _lean(3)
    inputs = S.random_inputs(fx.cfg, chunks=3, grid=(2, 3), seed=5, device="cpu")
    with S.deterministic_algorithms():
        ro = S.rollout(fx, inputs, keep=True)
        tr = fx.trainable()
        rp = S.replay(tr, inputs, ro.trace, (1, 2), keep=True)
        S.probe_loss(rp.velocities).backward()
    grads = S.grad_digests(tr, GRAD_NAMES)
    # AdaLN tables are precomputed from the fixture, so modulate_proj has no gradient by design
    probed = {k: v for k, v in grads.items() if "modulate_proj" not in k}
    assert len(probed) == 2 * len(fx.blocks) and all(v is not None for v in probed.values())
    assert S.parity_report(ro.ledger, rp.ledger, (1, 2))["pass"]
    # the frozen weights stay shared and gradient free
    assert all(w.grad is None for b in fx.blocks for w in b.values())


@pytest.mark.parametrize(
    ("variant", "name", "first", "chunks"),
    [("avatar-mini", "evict+prompt4+refs7", 1, 10), ("editing-mini", "evict+2refs", 0, 10)],
)
def test_session_covers_the_stream_from_its_first_chunk(variant, name, first, chunks):
    session, inputs, windows = session_for(S.tiny_config(variant), None, "cpu")
    assert session == name and inputs.num_chunks == chunks
    assert windows[0][0] == first and windows[-1][1] < chunks


def test_editing_replay_matches_and_probe_gradients_reach_every_block():
    fx = _lean(3, "editing-mini")
    inputs = S.random_editing_inputs(fx.cfg, chunks=3, grid=(2, 3), seed=5, device="cpu")
    with S.deterministic_algorithms():
        ro = S.rollout(fx, inputs, keep=True)
        tr = fx.trainable()
        rp = S.replay(tr, inputs, ro.trace, (0, 2), keep=True)
        S.probe_loss(rp.velocities).backward()
    grads = S.grad_digests(tr, GRAD_NAMES)
    probed = {k: v for k, v in grads.items() if "modulate_proj" not in k}
    assert len(probed) == 2 * len(fx.blocks) and all(v is not None for v in probed.values())
    assert S.parity_report(ro.ledger, rp.ledger, (0, 2))["pass"]
    assert all(w.grad is None for b in fx.blocks for w in b.values())
