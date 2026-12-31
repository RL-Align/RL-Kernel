# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 54: block placement and the lean training view of the full-Pro gate (CPU)."""

from __future__ import annotations

import json

import pytest
import torch

from benchmarks.vidu_s3.row54_full_pro_gate import ProFixture, split_layers
from benchmarks.vidu_s3.streaming_replay_gate import GRAD_NAMES
from rl_engine.models.vidu_s3 import streaming as S


@pytest.mark.parametrize("layers,gpus", [(29, 1), (29, 2), (29, 4), (29, 8), (3, 8), (8, 8)])
def test_split_is_contiguous_balanced_and_complete(layers, gpus):
    out = split_layers(layers, gpus)
    assert len(out) == layers and out == sorted(out)
    used = sorted(set(out))
    assert used == list(range(len(used)))
    counts = [out.count(d) for d in used]
    assert max(counts) - min(counts) <= 1 and counts == sorted(counts, reverse=True)


def test_split_rejects_nonsense():
    with pytest.raises(ValueError):
        split_layers(0, 4)
    with pytest.raises(ValueError):
        split_layers(4, 0)


def test_pro_training_view_keeps_placement_and_clones_only_probe_weights():
    cfg = S.tiny_config("avatar-pro", 2)
    base = S.random_fixture(cfg, seed=3, device="cpu")
    fx = ProFixture(
        base.cfg,
        base.layer_ids,
        base.blocks,
        base.globals,
        base.tables,
        base.final_scale,
        base.device,
        (torch.device("cpu"),) * 2,
    )
    assert not any(t.requires_grad for t in fx.trainable().globals.values())
    tr = fx.trainable(embed_head=True)  # as ``run_fixture`` calls it
    assert {k for k, t in tr.globals.items() if t.requires_grad} == set(S.GLOBAL_GRAD_NAMES)
    assert tr.layer_devices == fx.layer_devices
    for base_w, view in zip(fx.blocks, tr.blocks):
        for name, t in base_w.items():
            if name in GRAD_NAMES and t.is_floating_point():
                assert view[name].requires_grad and view[name].data_ptr() != t.data_ptr()
            else:
                assert view[name].data_ptr() == t.data_ptr()


def test_layout_gate_reference_round_trip_and_mismatch():
    from benchmarks.vidu_s3 import row54_full_layout_gate as G
    from rl_engine.validation.models.vidu_s3_trajectory import gate_report

    cfg = S.tiny_config("editing-pro", 2)
    fx = S.random_fixture(cfg, seed=3)
    inputs = S.random_editing_inputs(cfg, chunks=2, seed=5, references=2)
    ledger = S.rollout(fx, inputs).ledger
    back = G.ledger_from_json(json.loads(json.dumps(ledger.to_json())))
    assert gate_report(ledger, back)["pass"]
    back.entries[3].digest = "0"
    assert not gate_report(ledger, back)["pass"]

    run = {k: 1 for k in G.SAME_RUN}
    G.check_same_run({**run, "layout": "tp4"}, {**run, "layout": "tp1"})
    with pytest.raises(ValueError, match="not tp1"):
        G.check_same_run({**run, "layout": "tp4"}, {**run, "layout": "tp2"})
    with pytest.raises(ValueError, match="different run"):
        G.check_same_run({**run, "layout": "tp4"}, {**run, "layout": "tp1", "layers": 2})


@pytest.mark.parametrize("variant,last", [("avatar-pro", 9), ("editing-pro", 9)])
def test_pro_sessions_evict_and_end_at_the_last_window(variant, last):
    from benchmarks.vidu_s3.row53_full_mini_gate import session_for

    cfg = S.tiny_config(variant, 2)
    _, inputs, windows = session_for(cfg, None, "cpu")
    assert windows[-1][1] == last == inputs.num_chunks - 1
    ro = S.rollout(S.random_fixture(cfg, seed=2), inputs, record_layers=False)
    assert ro.evicted
