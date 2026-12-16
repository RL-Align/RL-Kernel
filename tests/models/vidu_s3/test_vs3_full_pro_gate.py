# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 54: block placement and the lean training view of the full-Pro gate (CPU)."""

from __future__ import annotations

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
    tr = fx.trainable()
    assert tr.layer_devices == fx.layer_devices
    for base_w, view in zip(fx.blocks, tr.blocks):
        for name, t in base_w.items():
            if name in GRAD_NAMES and t.is_floating_point():
                assert view[name].requires_grad and view[name].data_ptr() != t.data_ptr()
            else:
                assert view[name].data_ptr() == t.data_ptr()
